"""The target track's filter: the properties its gate and coasting rest on, checked on data drawn from its own
model (a consistent filter) and on the cases that broke a lock in flight on 2026-12-18."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import pytest

from swarm_payload.track import NS, Motion, Track, chi2_2dof, rotation_shift

PERIOD_NS = 40_000_000  # 25 fps


@dataclass(frozen=True)
class P:
    subject: str
    u: float
    v: float
    capture_mono_ns: int


def test_the_gate_is_the_chi_square_quantile_of_two_degrees_of_freedom() -> None:
    assert chi2_2dof(0.99) == pytest.approx(9.2103, abs=1e-4)
    assert chi2_2dof(0.999) == pytest.approx(13.8155, abs=1e-4)
    for p in (0.5, 0.9, 0.99, 0.999):
        assert 1 - math.exp(-chi2_2dof(p) / 2) == pytest.approx(p)
    with pytest.raises(ValueError):
        chi2_2dof(1.0)


def _simulate(motion: Motion, steps: int, seed: int) -> tuple[list[float], int]:
    """A target moving exactly as the model says (white acceleration a, measurement noise r), filtered; the
    normalised innovation squared of every step and how many fell outside the gate."""
    rng = random.Random(seed)
    dt = PERIOD_NS / NS
    pos, vel = [0.5, 0.3], [rng.gauss(0, motion.velocity_sigma), rng.gauss(0, motion.velocity_sigma)]
    track = Track("t", P("red", pos[0] + rng.gauss(0, motion.meas_sigma), pos[1] + rng.gauss(0, motion.meas_sigma),
                         0), replace_gate(motion))
    nis, outside = [], 0
    for k in range(1, steps + 1):
        for axis in range(2):
            accel = rng.gauss(0, motion.accel_sigma)  # constant over the step: the model's discrete Q
            pos[axis] += vel[axis] * dt + accel * dt * dt / 2
            vel[axis] += accel * dt
        z = P("red", pos[0] + rng.gauss(0, motion.meas_sigma), pos[1] + rng.gauss(0, motion.meas_sigma),
              k * PERIOD_NS)
        pu, pv, su, sv = track.predicted(z.capture_mono_ns)
        d2 = (z.u - pu) ** 2 / su + (z.v - pv) ** 2 / sv
        nis.append(d2)
        outside += d2 > motion.threshold
        track.take(z)  # the truth is always taken: the statistics are the filter's, not the gate's
    return nis, outside


def replace_gate(motion: Motion) -> Motion:
    return Motion(motion.accel_sigma, motion.meas_sigma, motion.velocity_sigma, motion.gate_probability, 10.0)


@pytest.mark.parametrize("probability", [0.99, 0.999])
def test_on_its_own_model_the_filter_is_consistent_and_the_gate_keeps_its_probability(probability: float) -> None:
    motion = Motion(accel_sigma=1.0, meas_sigma=0.003, velocity_sigma=0.2, gate_probability=probability)
    nis, outside = _simulate(motion, 40_000, seed=7)
    settled = nis[50:]
    # Chi-square of 2 dof: mean 2. 40,000 correlated-free samples put the mean within a few percent.
    assert sum(settled) / len(settled) == pytest.approx(2.0, rel=0.05)
    # Outside the gate: binomial(n, 1 - P); 4 sigma either side.
    n, q = len(nis), 1 - probability
    sd = math.sqrt(n * q * (1 - q))
    assert n * q - 4 * sd <= outside <= n * q + 4 * sd


def test_a_coasting_track_widens_its_gate_with_time_and_keeps_its_ceiling() -> None:
    motion = Motion()
    track = Track("t", P("red", 0.5, 0.3, 0), motion)
    for k in range(1, 26):  # one second of a target standing still
        track.take(P("red", 0.5, 0.3, k * PERIOD_NS))
    last = 25 * PERIOD_NS
    spreads = [track.predicted(last + int(s * NS))[2] for s in (0.04, 0.5, 1.0, 2.0)]
    assert spreads == sorted(spreads) and spreads[-1] > 100 * spreads[0]
    # Two seconds blind: back 2 px away, it is the same object (2026-12-18, flight 3, 288.55 s) ...
    assert track.distance2(P("red", 0.5 + 2 / 1280, 0.3, last + 2 * NS)) is not None
    # ... but never further than the ceiling, however wide the filter's own gate has grown.
    assert track.distance2(P("red", 0.5 + 0.16, 0.3, last + 2 * NS)) is None
    assert track.distance2(P("blue", 0.5, 0.3, last + 2 * NS)) is None


def test_right_after_a_detection_the_gate_is_tight() -> None:
    track = Track("t", P("red", 0.5, 0.3, 0), Motion())
    for k in range(1, 50):
        track.take(P("red", 0.5, 0.3, k * PERIOD_NS))
    t = 50 * PERIOD_NS
    radius = math.sqrt(Motion().threshold * track.predicted(t)[2])
    assert 10 / 1280 < radius < 40 / 1280  # about 24 px at 25 fps (README "Lock continuity")
    assert track.distance2(P("red", 0.5 + 60 / 1280, 0.3, t)) is None


def test_the_nearest_in_the_mahalanobis_distance_wins_not_the_most_confident() -> None:
    track = Track("t", P("red", 0.5, 0.3, 0), Motion())
    for k in range(1, 10):
        track.take(P("red", 0.5 + 0.004 * k, 0.3, k * PERIOD_NS))  # moving right at 0.1 frame widths/s
    t = 10 * PERIOD_NS
    ahead, behind = P("red", 0.5 + 0.04, 0.3, t), P("red", 0.5 + 0.03, 0.3, t)  # the prediction is at 0.54
    assert track.nearest([behind, ahead]) == 1
    assert track.nearest([P("red", 0.9, 0.3, t)]) is None


def test_a_moving_target_is_followed_and_its_velocity_learnt() -> None:
    track = Track("t", P("red", 0.2, 0.3, 0), Motion())
    for k in range(1, 100):
        z = P("red", 0.2 + 0.3 * k * PERIOD_NS / NS, 0.3, k * PERIOD_NS)
        assert track.distance2(z) is not None
        track.take(z)
    pu, _, _, _ = track.predicted(100 * PERIOD_NS + NS // 10)  # a tenth of a second ahead, no detection
    assert pu == pytest.approx(0.2 + 0.3 * (100 * PERIOD_NS / NS + 0.1), abs=0.005)


def test_a_reordered_detection_is_judged_at_the_last_update() -> None:
    track = Track("t", P("red", 0.5, 0.3, NS), Motion())
    assert track.unseen_s(0) == 0.0 and track.distance2(P("red", 0.5, 0.3, 0)) is not None


def _moving_track(speed: float = 0.1) -> tuple[Track, int]:
    track = Track("t", P("red", 0.3, 0.3, 0), Motion())
    for k in range(1, 60):
        track.take(P("red", 0.3 + speed * k * PERIOD_NS / NS, 0.3, k * PERIOD_NS))
    return track, 59 * PERIOD_NS


def test_the_velocity_is_believed_for_a_third_of_a_second_and_no_longer() -> None:
    track, last = _moving_track()
    near = track.predicted(last + int(0.3 * NS))[0]
    assert near == pytest.approx(track.u + 0.1 * 0.3, abs=0.005)
    for seconds in (1.0, 10.0, 100.0):  # the position is held, however long it has been
        assert track.predicted(last + int(seconds * NS))[0] == pytest.approx(near, abs=1e-9)


def test_a_lost_picture_for_ten_seconds_does_not_reach_a_red_object_636_px_away() -> None:
    # Review of 2026-12-18: 10 s at 0.1 frame widths/s predicted 1280 px ahead and a red at 636 px was taken.
    track, last = _moving_track()
    t = last + 10 * NS
    far = P("red", track.u + 636 / 1280, 0.3, t)
    assert track.predicted(t)[0] < track.u + 0.04  # held where it was last seen, not 1280 px on
    assert track.distance2(far) is None  # and past the ceiling (association_gate) whatever the uncertainty
    assert track.distance2(P("red", track.u + 0.02, 0.3, t)) is not None  # near the last place: kept


def test_the_gate_grows_with_the_stated_drift_past_the_horizon() -> None:
    track, last = _moving_track(0.0)
    sigma = [track.predicted(last + int(s * NS))[2] ** 0.5 for s in (0.3, 1.0, 2.0, 4.0)]
    assert sigma == sorted(sigma)
    assert sigma[-1] > Motion().drift_sigma * (4.0 - 0.3) * 0.9  # the drift term is in it


def test_a_known_rotation_replaces_the_drift_with_its_residual() -> None:
    track, last = _moving_track(0.0)
    t = last + 3 * NS
    plain = track.predicted(t)
    shifted = track.predicted(t, (0.2, 0.0))
    assert shifted[0] == pytest.approx(plain[0] + 0.2) and shifted[2] < plain[2] / 5
    p = P("red", track.u + 0.2, 0.3, t)  # reappears 0.2 away: outside the ceiling as it was, inside as turned
    assert track.distance2(p) is None and track.distance2(p, shift=(0.2, 0.0)) is not None


def test_a_track_silent_past_the_horizon_restarts_its_velocity() -> None:
    track, last = _moving_track()
    track.take(P("red", track.u, 0.3, last + 5 * NS))
    assert track.predicted(last + 5 * NS + PERIOD_NS)[0] == pytest.approx(track.u, abs=0.01)  # not 0.1 fw/s on


def test_the_smoothed_position_barely_moves_with_a_box_jitter() -> None:
    track = Track("t", P("red", 0.5, 0.3, 0), Motion())
    for k in range(1, 80):
        track.take(P("red", 0.5 + (0.004 if k % 2 else -0.004), 0.3, k * PERIOD_NS))
    assert abs(track.position[0] - 0.5) < 0.0025 and track.sigma[0] < 0.003


FOV = (math.radians(90), math.radians(60))


def test_rotation_shift_has_the_signs_of_a_turned_camera() -> None:
    cv = 0.5 * math.tan(FOV[1] / 2) / math.tan(FOV[0] / 2)  # the picture's vertical centre in frame widths
    du, dv = rotation_shift(0.5, cv, (0, 0, 0), (5, 0, 0), FOV)  # yawing right moves a far object left
    assert du == pytest.approx(-0.0437, abs=0.001) and dv == pytest.approx(0, abs=1e-3)
    du, dv = rotation_shift(0.5, cv, (0, 0, 0), (0, 5, 0), FOV)  # pitching up moves it down the picture
    assert dv > 0.04 and du == pytest.approx(0, abs=1e-9)
    du, dv = rotation_shift(0.9, cv, (0, 0, 0), (0, 0, 5), FOV)  # rolling right-wing-down: the right side goes up
    assert dv < -0.03
    assert rotation_shift(0.3, 0.2, (10, -40, 3), (10, -40, 3), FOV) == pytest.approx((0.0, 0.0), abs=1e-12)
    with pytest.raises(ValueError):
        rotation_shift(0.5, cv, (0, 0, 0), (120, 0, 0), FOV)


def test_a_box_cut_off_by_the_border_is_less_sure_and_the_gate_is_wider() -> None:
    from swarm_payload.track import measurement_sigma  # noqa: PLC0415

    @dataclass(frozen=True)
    class Box(P):
        width: float = 0.0
        edge: bool = False

    m = Motion()
    assert measurement_sigma(m, Box("red", 0, 0, 0)) == m.meas_sigma
    assert measurement_sigma(m, Box("red", 0, 0, 0, edge=True)) == pytest.approx(1.6 * m.meas_sigma)
    wide = Motion(size_sigma=0.05)
    assert measurement_sigma(wide, Box("red", 0, 0, 0, width=0.2)) == pytest.approx(m.meas_sigma + 0.01)
    track = Track("t", P("red", 0.5, 0.3, 0), m)
    for k in range(1, 30):
        track.take(P("red", 0.5, 0.3, k * PERIOD_NS))
    t = 30 * PERIOD_NS
    off = Box("red", 0.5 + 0.0035, 0.3, t)
    assert track.distance2(Box("red", 0.5 + 0.0035, 0.3, t, edge=True)) < track.distance2(off)


def test_a_velocity_learnt_over_frames_without_a_motion_matrix_is_not_counted_again_when_the_matrix_returns() -> None:
    """Review 2 (d): the world-stationary target seen through a camera that pans 10 px a frame. Over ten frames
    whose matrix could not be measured the detections moved with the pan, which taught a velocity of the pan;
    carried through the matrix again, position and velocity both moved it."""
    width = 1000.0
    pan = (1.0, 0.0, -10.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    u0 = 0.5
    track = Track("t", P("red", u0, 0.5, 0), Motion())
    for i in range(1, 6):  # matrix measured: the target is where the matrix says, no velocity learnt
        track.coast(i * PERIOD_NS, pan, width)
        track.take(P("red", u0 - 0.01 * i, 0.5, i * PERIOD_NS), None)
    for i in range(6, 16):  # matrix lost, detections present
        track.coast(i * PERIOD_NS, None, width)
        track.take(P("red", u0 - 0.01 * i, 0.5, i * PERIOD_NS), None)
    for i in range(16, 21):  # matrix back, no detections: the target stays where the world puts it
        track.coast(i * PERIOD_NS, pan, width)
    assert track.position[0] == pytest.approx(u0 - 0.20, abs=0.0015)


def test_a_scene_whose_motion_is_never_measured_keeps_learning_the_velocity_from_its_detections() -> None:
    """Review 3: the velocity restarted at every detection while the matrix failed on every frame, so a target moving
    at 0.25 frame widths a second was predicted still. Dropping it where the matrix returns is enough."""
    width = 1000.0
    track = Track("t", P("red", 0.2, 0.5, 0), Motion())
    for i in range(1, 30):
        track.coast(i * PERIOD_NS, None, width)
        track.take(P("red", 0.2 + 0.01 * i, 0.5, i * PERIOD_NS), None)
    for i in range(30, 34):  # four frames without a detection, the matrix still failing
        track.coast(i * PERIOD_NS, None, width)
    assert track.position[0] == pytest.approx(0.2 + 0.01 * 33, abs=0.008)  # HEAD: held at the last detection, 0.04 behind
