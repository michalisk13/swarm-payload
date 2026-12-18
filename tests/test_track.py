"""The target track's filter: the properties its gate and coasting rest on, checked on data drawn from its own
model (a consistent filter) and on the cases that broke a lock in flight on 2026-12-18."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import pytest

from swarm_payload.track import NS, Motion, Track, chi2_2dof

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
    pu, _, _, _ = track.predicted(100 * PERIOD_NS + NS // 2)  # half a second ahead, no detection
    assert pu == pytest.approx(0.2 + 0.3 * (100 * PERIOD_NS / NS + 0.5), abs=0.005)


def test_a_reordered_detection_is_judged_at_the_last_update() -> None:
    track = Track("t", P("red", 0.5, 0.3, NS), Motion())
    assert track.unseen_s(0) == 0.0 and track.distance2(P("red", 0.5, 0.3, 0)) is not None
