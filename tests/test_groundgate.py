"""The ground-distance check (groundgate.py, guidance.ground_gate): geometry, fail-closed fallbacks, the switch, and a
lookalike behind the target pad on a controlled clock. The numbers of the real flights are in the README."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import pytest

pytest.importorskip("jsonschema", reason="the contract's schema needs jsonschema (pyproject extra dev)")
from conftest import make_config
from guidance_fakes import acquire, frame, granted, pad, released
from test_guidance import MODEL, PERIOD_S, SUBJECTS, Rig, pan

from swarm_payload.config import GroundGateConfig
from swarm_payload.groundgate import GroundView, HeightSource, check, delta, make_view
from swarm_payload.guidance import observe

# No spacing stated (the default since 2026-12-20, owner: no assumed distance between target pads): there is no
# ceiling, the chi-square test alone refuses. CFG_25 states the 25 m that used to be assumed: the 12.5 m ceiling of
# before, unchanged. Every test that sees a refusal runs under both (`gate`) and says which of the two it relies on.
CFG = GroundGateConfig(enabled=True)
CFG_25 = replace(CFG, spacing_m=25.0)


@pytest.fixture(params=[None, 25.0], ids=["no-spacing", "spacing-25"])
def gate(request: pytest.FixtureRequest) -> GroundGateConfig:
    return CFG if request.param is None else CFG_25


def never_the_ceiling(gate: GroundGateConfig, counts: Any) -> None:
    """With no spacing stated the reason `ceiling` cannot occur, whatever the scenario."""
    if gate.spacing_m is None:
        assert not any("ceiling" in key for key in counts), dict(counts)
FX = 712.55  # the A8's focal length in pixels (the session tests use the conftest camera's own)


def view(height: float = 30.0, depression: float = 45.0, **kw: Any) -> GroundView:
    made, why = make_view(CFG, height, 0.0, -depression, False, **kw)
    assert made is not None, why
    return made


def ray(px: float, py: float) -> tuple[float, float]:
    return math.atan((px - 640) / FX), math.atan((py - 360) / FX)


def test_the_geometry_places_the_axis_where_height_and_depression_say() -> None:
    """Height 30 m, camera 45 degrees down: the optical axis meets the ground 30 m ahead, a ray 10 degrees nearer the
    horizon meets it at 30 / tan(35 deg), and a pixel 100 px right is 100 / f of its range sideways."""
    v = view()
    ahead = delta(v, (0.0, math.radians(-10)), (0.0, 0.0))  # up in the picture = further
    assert ahead is not None
    assert ahead[0] == pytest.approx(30 / math.tan(math.radians(35)) - 30, abs=0.01) and ahead[1] == 0
    side = delta(v, ray(740, 360), (0.0, 0.0))
    assert side is not None
    assert side[1] == pytest.approx(30 * math.sqrt(2) * 100 / FX, rel=0.02)  # range 30 sqrt 2, small angle


def test_a_lookalike_behind_the_target_pad_is_refused_and_the_target_pad_is_not(gate: GroundGateConfig) -> None:
    """The failure of the pixel gate (README): 10 m and 25 m behind the target pad along the line of sight are close in
    the picture. The check refuses them, with the height wrong by 3 m or the pitch by 3 degrees as well (the bad
    end), and accepts the target pad itself under the same errors.

    Relies on the CHI-SQUARE test: with a few pixels of carried error and from 30 m both objects are refused `far`
    with no ceiling at all; a stated spacing may name its ceiling as the reason instead."""
    var = (1e-5, 1e-5)  # a few pixels of carried error, radians^2 per axis
    for dh, dp in ((0, 0), (3, 0), (-3, 0), (0, 3), (0, -3)):
        v = view(30.0 + dh, 45.0 + dp)
        pad_ray = ray(640, 360)
        assert check(v, gate, pad_ray, pad_ray, var, gate.ceiling_m).ok, (dh, dp)
        for metres in (10, 25):
            forward = 30.0 + metres  # the true ground place, measured with the TRUE height and pitch
            t = view()
            zc = forward * math.cos(math.radians(45)) + 30 * math.sin(math.radians(45))
            yc = -forward * math.sin(math.radians(45)) + 30 * math.cos(math.radians(45))
            behind = (0.0, math.atan(yc / zc))
            verdict = check(v, gate, behind, pad_ray, var, gate.ceiling_m)
            assert not verdict.ok and verdict.why in ("far", "ceiling"), (dh, dp, metres, verdict)
            assert gate.spacing_m is not None or verdict.why == "far"  # no spacing: never the ceiling
            assert t is not None


@pytest.mark.parametrize(("args", "why"), [
    ((None, 0.0, -45.0, False), "no-height"),
    ((30.0, 9.0, -45.0, False), "height-stale"),
    ((1.0, 0.0, -45.0, False), "on-the-ground"),
    ((30.0, 0.0, None, False), "no-pitch"),
    ((float("nan"), 0.0, -45.0, False), "no-height"),
])
def test_without_a_usable_height_or_pitch_there_is_no_view(args: tuple[Any, ...], why: str) -> None:
    assert make_view(CFG, *args) == (None, why)


def test_a_ray_near_the_horizon_is_unavailable_not_accepted_as_proven() -> None:
    v = view(30.0, 5.0)  # the optical axis only 5 degrees down: below `min_depression_deg`
    verdict = check(v, CFG, ray(640, 300), ray(640, 360), (1e-5, 1e-5))
    assert verdict.ok and verdict.why == "unavailable:ray-near-horizon"


class FakeNode:
    def __init__(self, height: float | None) -> None:
        self.height, self.asked = height, []

    def pose_at(self, ns: int) -> dict[str, Any]:
        self.asked.append(ns)
        return {"position": {"alt_rel_home_m": self.height}}


def test_the_height_source_polls_at_its_rate_and_says_how_old_the_reading_is() -> None:
    now = [10_000_000_000]
    node = FakeNode(31.5)
    src = HeightSource(replace(CFG, height_poll_s=1.0), node.pose_at, lambda: now[0], 0.5)
    assert src.height_at(now[0]) == (None, 0.0)
    assert src.step() and not src.step()  # one lookup, then not due
    now[0] += 1_000_000_000
    assert src.step() and len(node.asked) == 2 and node.asked[1] == now[0] - 500_000_000
    height, age = src.height_at(now[0] + 1_500_000_000)
    assert height == 31.5 and age == pytest.approx(2.0)
    errors: list[str] = []
    bad = HeightSource(CFG, FakeNode(None).pose_at, lambda: now[0], 0.5, errors.append)
    bad.step()
    assert errors == ["no-height-in-pose"] and bad.height_at(now[0]) == (None, 0.0)


# ---- the session: a lost lock, a lookalike behind the target pad -------------------------------------------


def see(r: Rig, ground: GroundView | None, why: str, *detections: Any) -> list[dict[str, Any]]:
    r.clock.advance(PERIOD_S)
    obs = observe(frame(age_ms=r.age_ms, now_ns=r.clock(), sigma_us=r.sigma_us), detections, MODEL, SUBJECTS)
    # The camera's motion is measured every frame (here: none), as when the picture has features: the track is
    # carried exactly and its carried error is only the measure's own (track.carry_var).
    obs = replace(obs, ground=ground, ground_why=why, ego=pan(0.0), frame_width_px=1280)
    return r._keep(r.s.on_frame(obs, r.clock()))


def lost_lock_then(r: Rig, ground: GroundView | None, why: str, *after: Any) -> list[dict[str, Any]]:
    r.lock()
    for _ in range(10):
        see(r, ground, why, pad(x=640, y=360))
    for _ in range(40):  # hidden for 1.6 s: past the velocity horizon, a re-acquisition
        see(r, ground, why)
    return see(r, ground, why, *after)


def behind_y(metres: float) -> float:
    """The picture row of a point `metres` further along the line of sight than the target pad at the centre (height 30
    m, 45 degrees down, f of CAMERA)."""
    f = MODEL.fx
    forward = 30.0 + metres
    zc = forward * math.cos(math.radians(45)) + 30 * math.sin(math.radians(45))
    yc = -forward * math.sin(math.radians(45)) + 30 * math.cos(math.radians(45))
    return float(360 + f * yc / zc)


def test_the_pixel_gate_alone_takes_the_lookalike_and_the_ground_gate_refuses_it(gate: GroundGateConfig) -> None:
    """Fails without the ground gate (the lookalike is taken: the 2026-12-18 failure the README measures).
    Relies on the chi-square test (10 m behind is inside the 12.5 m a stated 25 m spacing allows)."""
    y = behind_y(10)
    assert 360 - y > 30  # it is a different place in the picture, but well inside the gate
    off, on = Rig(), Rig()
    on.s.ground_cfg = gate
    v = view()
    lost_lock_then(off, None, "", pad(x=640, y=y))
    assert off.counts["track-reattached"] == 1  # taken by the pixel gate: the wrong red object holds the lock
    lost_lock_then(on, v, "", pad(x=640, y=y))
    assert on.counts["track-reattached"] == 0
    assert on.counts["ground-refused:far"] >= 1 and on.counts["ground-refused:ceiling"] == 0
    assert on.s.ground_counts and on.s.status()["ground_gate"] == on.s.ground_counts
    see(on, v, "", pad(x=640, y=360))  # the target pad itself comes back
    assert on.counts["track-reattached"] == 1
    assert on.counts["ground-accepted"] >= 1


def test_without_a_view_the_pixel_gate_decides_and_the_reason_is_counted() -> None:
    on = Rig()
    on.s.ground_cfg = CFG
    lost_lock_then(on, None, "no-height", pad(x=640, y=behind_y(10)))
    assert on.counts["track-reattached"] == 1  # never refused for lack of data
    assert on.counts["ground-gate-unavailable:no-height"] >= 1


def test_off_is_the_pixel_gate_exactly() -> None:
    """ground_cfg None (guidance.ground_gate.enabled false): whatever the frames carry, every message is the one sent
    when they carry nothing."""
    a, b = Rig(), Rig()
    v = view()
    for rig, ground in ((a, None), (b, v)):
        rig.lock()
        for _ in range(10):
            see(rig, ground, "", pad(x=640, y=360))
        for _ in range(40):
            see(rig, ground, "")
        see(rig, ground, "", pad(x=640, y=behind_y(10)))
        for _ in range(5):
            see(rig, ground, "", pad(x=640, y=behind_y(10)))
    assert a.sent == b.sent and a.counts == b.counts
    assert not any(k.startswith("ground") for k in b.counts)


def test_the_switch_is_a_config_setting_off_by_default() -> None:
    assert make_config().guidance.ground_gate.enabled is False
    on = make_config(guidance={"enabled": True, "ground_gate": {"enabled": True, "sigma_height_m": 4}})
    assert on.guidance.ground_gate.enabled and on.guidance.ground_gate.sigma_height_m == 4
    from swarm_payload.config import ConfigError  # noqa: PLC0415

    with pytest.raises(ConfigError, match=r"ground_gate"):
        make_config(guidance={"ground_gate": {"enabled": True, "chi2": -1}})


def test_no_distance_between_target_pads_is_assumed_and_a_stated_one_gives_the_ceiling_of_before() -> None:
    """Owner, 2026-12-20: the 25 m that sized a 12.5 m ceiling was one site's layout, not a fact of a mission."""
    from swarm_payload.config import ConfigError  # noqa: PLC0415

    default = make_config(guidance={"ground_gate": {"enabled": True}}).guidance.ground_gate
    assert default.spacing_m is None and default.ceiling_m is None and GroundGateConfig().ceiling_m is None
    assert make_config(guidance={"ground_gate": {"spacing_m": None}}).guidance.ground_gate.ceiling_m is None
    stated = make_config(guidance={"ground_gate": {"spacing_m": 25}}).guidance.ground_gate
    assert stated.spacing_m == 25.0 and stated.ceiling_m == 12.5  # as before: 0.5 of it
    assert make_config(guidance={"ground_gate": {"spacing_m": 35, "ceiling_frac": 0.4}}).guidance.ground_gate \
        .ceiling_m == pytest.approx(14.0)
    for bad in (0.5, 1001, "far", True):  # the range of before
        with pytest.raises(ConfigError, match=r"ground_gate\.spacing_m"):
            make_config(guidance={"ground_gate": {"spacing_m": bad}})
    with pytest.raises(ConfigError, match=r"ceiling_frac: only with config\.guidance\.ground_gate\.spacing_m"):
        make_config(guidance={"ground_gate": {"ceiling_frac": 0.5}})


def test_the_ceiling_is_the_callers_argument_and_without_one_only_the_chi_square_test_refuses() -> None:
    """`check(..., ceiling_m=)`: the seam for the value's proper source (the mission, through the node's acquire).
    A box 20 m beyond the predicted place with a carried place so unsure that the chi-square test accepts it: taken
    with no ceiling, refused `ceiling` at 12.5 m, taken again at 25 m. And at a low height the chi-square test alone
    is weak, which is said here rather than hidden: from 10 m (3 m of height sigma on 10) it accepts a box more than
    12.5 m away even with a carried place known to a pixel."""
    v = view(35.0, 35.0)
    place = ray(640, 360)
    beyond = ray(640, 260)  # 100 px up: about 20 m further along the ground
    loose = (2e-3, 2e-3)  # radians^2: tens of pixels of carried error
    free = check(v, CFG, beyond, place, loose)
    assert free.ok and free.why == "" and free.metres is not None and 15 < free.metres < 25
    assert check(v, CFG, beyond, place, loose, None).ok
    capped = check(v, CFG, beyond, place, loose, 12.5)
    assert not capped.ok and capped.why == "ceiling" and capped.chi2 == free.chi2
    assert check(v, CFG, beyond, place, loose, 25.0).ok
    assert check(v, CFG, beyond, place, (1e-5, 1e-5)).why == "far"  # a sure place: the chi-square test refuses
    low = view(10.0, 35.0)
    near = check(low, CFG, ray(640, 160), place, (1e-5, 1e-5))  # 200 px up
    assert near.ok and near.metres is not None and near.metres > 12.5
    assert check(low, CFG, ray(640, 160), place, (1e-5, 1e-5), 12.5).why == "ceiling"


def test_every_refusal_and_every_fallback_is_logged_with_its_reason_and_counted(gate: GroundGateConfig) -> None:
    """What Monday's logs show without new tooling: `guidance-ground-refused` (track, why, metres, chi2, height_m,
    depression_deg) per refusal, `guidance-ground-fallback` (why) when the reason changes, and the counters
    `guidance:ground-refused:<far|ceiling>`, `guidance:ground-gate-unavailable:<why>` in the status."""
    notes: list[tuple[str, dict[str, Any]]] = []
    r = Rig()
    r.s.ground_cfg = gate
    r.s.note = lambda event, fields: notes.append((event, fields))
    lost_lock_then(r, None, "no-height", pad(x=640, y=behind_y(10)))
    assert ("guidance-ground-fallback", {"why": "no-height"}) in notes
    assert sum(1 for e, _ in notes if e == "guidance-ground-fallback") == 1  # logged once for its reason
    assert r.counts["ground-gate-unavailable:no-height"] >= 1
    r2 = Rig()
    r2.s.ground_cfg = gate
    r2.s.note = lambda event, fields: notes.append((event, fields))
    lost_lock_then(r2, view(), "", pad(x=640, y=behind_y(10)))
    refused = [f for e, f in notes if e == "guidance-ground-refused"]
    assert refused and set(refused[0]) == {"track", "why", "metres", "chi2", "height_m", "depression_deg"}
    assert refused[0]["why"] == "far" and refused[0]["height_m"] == 30.0  # the chi-square test, under both
    never_the_ceiling(gate, r2.counts)


# ---- time alignment: the height of a dive or a climb, the pitch at capture, the roll ---------------------------


@pytest.mark.parametrize("rate", [-6.0, 5.0])
def test_a_dive_and_a_climb_of_several_metres_a_second_are_carried_to_the_capture(rate: float,
                                                                                 gate: GroundGateConfig) -> None:
    """The node's height is read for an instant ~0.5 s old and polled once a second: at 6 m/s that is up to 9 m. The
    readings' own rate carries it to the capture time; and with the carried height the target pad is accepted and the
    lookalike 10 m behind refused, which they are not reliably with the old height."""
    now = [0]
    truth = lambda ns: 30.0 + rate * ns / 1e9  # noqa: E731

    class Node:
        def pose_at(self, ns: int) -> dict[str, Any]:
            return {"position": {"alt_rel_home_m": truth(ns)}}

    src = HeightSource(CFG, Node().pose_at, lambda: now[0], 0.5)
    for second in (1, 2, 3):
        now[0] = second * 1_000_000_000
        src.step()
    capture = now[0] - 100_000_000  # the frame is 0.1 s old; the last reading was for 0.5 s before `now`
    height, age = src.height_at(capture)
    assert height is not None and abs(age - 0.4) < 1e-9
    assert height == pytest.approx(truth(capture), abs=0.01)  # carried at the rate: exact on a steady dive or climb
    stale = truth(now[0] - 500_000_000)  # what the last reading says without the rate
    assert abs(stale - truth(capture)) >= 2.0
    v, _ = make_view(CFG, height, age, -45.0, False)
    assert v is not None and v.sigma_height_m > CFG.sigma_height_m  # the age widens sigma
    t = truth(capture)
    pad_ray = ray(640, 360)
    assert check(v, gate, pad_ray, pad_ray, (1e-5, 1e-5), gate.ceiling_m).ok
    zc = (t + 10) * math.cos(math.radians(45)) + t * math.sin(math.radians(45))
    yc = -(t + 10) * math.sin(math.radians(45)) + t * math.cos(math.radians(45))
    behind = check(v, gate, (0.0, math.atan(yc / zc)), pad_ray, (1e-5, 1e-5), gate.ceiling_m)
    assert not behind.ok and behind.why == "far"  # 10 m behind: the chi-square test, with a spacing stated or not


def test_a_pitch_step_never_refuses_the_target_pad_and_the_pitch_sigma_covers_the_read_back(
        gate: GroundGateConfig) -> None:
    """Dynamic tilt, -30 -> -50 degrees. Frames captured while the gimbal moves are dropped upstream (the keeper is
    unconfirmed: tests/test_gimbal.py), so the gate sees only a pitch within the confirmation's tolerance of its
    read-back. A stale-by-a-step pitch (the OLD one, 20 degrees off) is not a case the gate can meet; a pitch off by
    the tolerance, and an old read-back, only widen sigma, and the target pad is still accepted."""
    for read, true, age in ((-50.0, -50.0, 0.0), (-50.0, -48.0, 0.0), (-50.0, -47.5, 30.0)):
        v, _ = make_view(CFG, 30.0, 0.5, read, False, 0.0, age, 2.0)  # tolerance_deg 2 as gimbal.tolerance_deg
        assert v is not None
        dep = math.radians(-true)  # the camera really points at `true`; the gate was told `read`

        def ground_ray(forward: float, dep: float = dep) -> tuple[float, float]:
            zc = forward * math.cos(dep) + 30.0 * math.sin(dep)
            return 0.0, math.atan((-forward * math.sin(dep) + 30.0 * math.cos(dep)) / zc)

        pad_ray = ground_ray(30.0 / math.tan(dep))  # the target pad 30 m of height away from the point below
        assert check(v, gate, pad_ray, pad_ray, (1e-5, 1e-5), gate.ceiling_m).ok  # a pitch error moves both alike
        behind = ground_ray(30.0 / math.tan(dep) + 10.0)  # 10 m further along the line of sight
        verdict = check(v, gate, behind, pad_ray, (1e-5, 1e-5), gate.ceiling_m)
        assert not verdict.ok and verdict.why == "far", (read, true, age)  # the chi-square test under both
    assert make_view(CFG, 30.0, 0.5, -50.0, False, 0.0, 61.0, 2.0) == (None, "pitch-stale")
    wide, _ = make_view(CFG, 30.0, 0.5, -50.0, False, 0.0, 30.0, 2.0)
    base, _ = make_view(CFG, 30.0, 0.5, -50.0, False, 0.0, 0.0, 0.0)
    assert wide is not None and base is not None and wide.sigma_pitch_deg > base.sigma_pitch_deg


def test_roll_of_ten_degrees_moves_the_sideways_offset_and_the_covariance_covers_it() -> None:
    """A gust rolls the camera 10 degrees: a pixel 300 px right of the axis and 100 px below it swings sideways on the
    ground by metres. The check is a DIFFERENCE of two points of one frame, so a roll error that both share cancels to
    first order; the target pad is accepted whether the read-back roll is right or 10 degrees wrong, while the sideways
    offset of the same pixel differs by metres between the two."""
    right = ray(940, 460)
    plain, _ = make_view(CFG, 30.0, 0.0, -45.0, False, 0.0)
    rolled, _ = make_view(CFG, 30.0, 0.0, -45.0, False, 10.0)
    assert plain is not None and rolled is not None
    a, b = delta(plain, right, (0.0, 0.0)), delta(rolled, right, (0.0, 0.0))
    assert a is not None and b is not None and abs(a[1] - b[1]) > 1.5  # measured 2.0 m
    # read-back roll wrong by 10 degrees: the target pad (same pixel as its prediction, 5 px of carried error) passes
    for v in (plain, rolled):
        assert check(v, CFG, right, ray(945, 460), (1e-5, 1e-5)).ok
    # and the roll sigma is part of the covariance: removing it makes the chi-square larger for a pixel offset
    tight = replace(CFG, sigma_roll_deg=0.0)
    narrow, _ = make_view(tight, 30.0, 0.0, -45.0, False, 10.0)
    assert narrow is not None
    loose = check(rolled, CFG, right, ray(800, 460), (1e-6, 1e-6)).chi2
    hard = check(narrow, tight, right, ray(800, 460), (1e-6, 1e-6)).chi2
    assert loose is not None and hard is not None and loose < hard


# ---- a prior that cannot be trusted: frames whose camera motion was not measured ---------------------------
#
# The defect (review of 2026-12-20, proven with a real guidance.Session): the gate compared a box with the carried
# place also when the place had only been HELD (no homography for a frame: a Pi over `ego_budget_ms`, blur, a
# restarted chain, `guidance.ego_motion: false`, OpenCV missing). A refused box never corrects the place, so the true
# target pad was refused on every frame until `relock_window_s` (15 s), longer than the node keeps asking.

# The node's side of a standoff, as swarm-orchestrator's mission/visit.py states it (the export of 2026-12-20):
# a lock is released `lost` after the contract's lost_after_ms (3 s) without a visible measurement, an acquire waits
# `acquire_expires_ms` (5 s), and STANDOFF_ATTEMPTS is 3 target servos per standoff.
NODE_LOST_AFTER_S, NODE_ACQUIRE_MS, NODE_ATTEMPTS = 3.0, 5000, 3
STILL = pan(0.0)  # the camera's motion, measured: none
HIDDEN_FRAMES = 10  # 0.4 s without a detection: past the velocity horizon (0.3 s), so its return is a re-acquisition


def comes_back(on: GroundGateConfig | None, dx: float, dy: float, hidden: Any,
               seconds: float = 20.0) -> tuple[float | None, int, Rig]:
    """A lock on the target pad at (640, 300), from 35 m with the camera 35 degrees down; no detection for
    HIDDEN_FRAMES frames whose camera motion is `hidden` (an EgoResult, or None: nobody measures it); then the SAME
    target pad is detected (dx, dy) pixels from where it was, on every frame, with the camera's motion measured as
    none. The node is played as above. Returns (seconds until the next visible measurement or None, target servos
    the node used, the rig)."""
    r = Rig(confirm=(3, 5))
    if on is not None:
        r.s.ground_cfg = on  # None: the gate off
    ground, why = make_view(CFG, 35.0, 0.5, -35.0, False, 0.0, 15.0, 1.0)
    grants = [0]

    def step(*detections: Any, ego: Any = STILL) -> list[dict[str, Any]]:
        r.clock.advance(PERIOD_S)
        obs = observe(frame(age_ms=r.age_ms, now_ns=r.clock(), sigma_us=r.sigma_us), detections, MODEL, SUBJECTS)
        obs = replace(obs, ground=ground, ground_why=why)
        if ego is not None:
            obs = replace(obs, ego=ego, frame_width_px=1280)
        out = r._keep(r.s.on_frame(obs, r.clock()))
        for m in out:
            if m["type"] == "candidate" and r.s.lock is None:
                grants[0] += 1
                r.node(granted(m["track_id"], f"L{grants[0]}"))
        return out

    r.node(acquire("req-1"))
    for _ in range(25):
        step(pad(x=640, y=300), ego=STILL if hidden is not None else None)
    assert r.s.lock is not None
    for _ in range(HIDDEN_FRAMES):
        step(ego=hidden)
    start = r.clock()
    last_visible, servos = start - HIDDEN_FRAMES * int(PERIOD_S * 1e9), 1
    while (r.clock() - start) / 1e9 < seconds:
        out = step(pad(x=640 + dx, y=300 + dy), ego=STILL if hidden is not None else None)
        if any(m["type"] == "measurement" and m["visible"] for m in out):
            return (r.clock() - start) / 1e9, servos, r
        lost = r.s.lock is not None and (r.clock() - last_visible) / 1e9 > NODE_LOST_AFTER_S
        if lost:
            assert r.s.lock is not None
            r.node(released(r.s.lock.lock_id, "lost"))
            last_visible = r.clock()
        if r.s.lock is None and r.s.acquire is None and servos < NODE_ATTEMPTS:
            servos += 1
            r.node(acquire(f"req-{servos}", expires_ms=NODE_ACQUIRE_MS))
        r.s.last_rx_ns = r.clock()  # the node's 2 Hz guidance_state, not played
        r.tick()
    return None, servos, r


@pytest.mark.parametrize(("dx", "dy"), [(0, -70), (0, -100), (150, 0)])
def test_the_true_target_pad_is_measured_again_at_once_after_frames_whose_motion_was_not_measured(
        dx: float, dy: float, gate: GroundGateConfig) -> None:
    """Fails before the fix: with the gate on (and the 25 m then assumed) the target pad was refused
    (`ground-refused:ceiling`, 315 times) for the whole 20 s, all three of the node's target servos were spent and no
    visible measurement was ever sent again; with the gate off it was measured on its first frame back. Now the gate
    says it has no prior and the pixel gate decides, as with the gate off, with a spacing stated or not."""
    from swarm_payload.egomotion import EgoResult  # noqa: PLC0415

    off_back, off_servos, _ = comes_back(None, dx, dy, EgoResult(None))
    back, servos, r = comes_back(gate, dx, dy, EgoResult(None))
    assert off_back == pytest.approx(PERIOD_S) and off_servos == 1  # the pixel gate takes it on the first frame
    assert back == off_back and servos == 1  # and so does the ground gate now
    assert r.counts["ground-gate-unavailable:camera-motion-unmeasured"] >= 1
    assert not any(k.startswith("ground-refused") for k in r.counts) and r.counts["track-lost"] == 0
    assert r.s.status()["ground_gate"]["ground-gate-unavailable:camera-motion-unmeasured"] >= 1


def test_without_any_camera_motion_measure_the_ground_gate_never_refuses(gate: GroundGateConfig) -> None:
    """`guidance.ego_motion: false`, OpenCV missing, frames without pixels: no frame carries a measure at all, the
    track's place is never moved and `carry_var` stays 0, so before the fix a target pad only 30 px from where it was
    (a drone's own drift in 0.4 s) was refused `far` on every frame for 20 s."""
    back, servos, r = comes_back(gate, 0, -30, None)
    assert back == pytest.approx(PERIOD_S) and servos == 1
    assert r.counts["ground-gate-unavailable:camera-motion-unmeasured"] >= 1
    assert not any(k.startswith("ground-refused") for k in r.counts)


def test_with_the_motion_measured_on_every_frame_a_box_far_from_the_carried_place_is_still_refused(
        gate: GroundGateConfig) -> None:
    """The gate keeps its teeth where it has a prior: the camera's motion was measured (as none) on every frame, so a
    red box 100 px up the picture (about 20 m further along the ground from 35 m at 35 degrees) is another object
    (this is the lookalike's case: the position alone cannot tell it from a target pad whose carried place is wrong,
    see the README's known limits).

    **This one relies on the CEILING, and shows what it costs to have none.** With 25 m stated (12.5 m allowed) the
    box is refused for as long as it is the only one, as before. With no spacing stated the chi-square test refuses it
    while the carried place is sure enough (`far`, here 1.2 s: 1.5 px of carried error a frame) and then takes it:
    the gate delays such an object, it does not keep it out. That is the stated, accepted weakness of judging without
    an assumed distance (owner, 2026-12-20), not a defect of this test's subject."""
    back, _, r = comes_back(gate, 0, -100, STILL, seconds=6.0)
    assert r.counts["ground-gate-unavailable:camera-motion-unmeasured"] == 0
    never_the_ceiling(gate, r.counts)
    if gate.spacing_m is not None:
        assert back is None
        assert r.counts["ground-refused:ceiling"] + r.counts["ground-refused:far"] > 100
    else:
        assert back == pytest.approx(1.24) and r.counts["ground-refused:far"] == 30  # 30 frames refused, then taken


def test_one_unmeasured_frame_is_enough_and_the_next_real_detection_restores_the_prior(
        gate: GroundGateConfig) -> None:
    """`Track.carry_measured`: one frame without a matrix among measured ones leaves the place un-carried (the gate
    is unavailable, the pixel gate takes the box); the detection taken makes the place a measured one again, and
    from there the gate refuses a lookalike 10 m behind as it always did."""
    from swarm_payload.egomotion import EgoResult  # noqa: PLC0415

    r = Rig()
    r.s.ground_cfg = gate
    v = view()

    def step(*detections: Any, ego: Any = STILL) -> None:
        r.clock.advance(PERIOD_S)
        obs = observe(frame(age_ms=r.age_ms, now_ns=r.clock(), sigma_us=r.sigma_us), detections, MODEL, SUBJECTS)
        r._keep(r.s.on_frame(replace(obs, ground=v, ground_why="", ego=ego, frame_width_px=1280), r.clock()))

    r.lock()
    for _ in range(10):
        step(pad(x=640, y=360))
    for i in range(40):
        step(ego=EgoResult(None) if i == 20 else pan(0.0))  # one overrun in 1.6 s
    assert r.s.track is not None and not r.s.track.carry_measured
    step(pad(x=640, y=360))  # the target pad, where it was
    assert r.counts["ground-gate-unavailable:camera-motion-unmeasured"] == 1 and r.counts["track-reattached"] == 1
    assert r.s.track.carry_measured and r.s.track.carry_var == 0.0
    for _ in range(40):
        step()
    step(pad(x=640, y=behind_y(10)))
    assert r.counts["track-reattached"] == 1
    assert r.counts["ground-refused:far"] == 1 and r.counts["ground-refused:ceiling"] == 0  # the chi-square test


def test_a_frame_the_session_drops_out_of_order_leaves_the_place_uncarried() -> None:
    """The camera's motion was measured INTO a frame the session then drops (captured no later than the last one):
    that motion is never applied, so the next matrix carries the place from the wrong picture. The place is marked
    un-carried instead of trusted."""
    r = Rig()
    r.s.ground_cfg = CFG
    r.lock()
    r.see(pad(), ego=pan(0.0))
    assert r.s.track is not None and r.s.track.carry_measured
    r.see(ego=pan(0.0))
    assert r.s.track.carry_measured
    stale = observe(frame(age_ms=500.0, now_ns=r.clock(), sigma_us=500), [], MODEL, SUBJECTS)
    assert r.s.on_frame(replace(stale, ego=pan(30.0), frame_width_px=1280), r.clock()) == []
    assert r.counts["dropped:out-of-order-frame"] == 1 and not r.s.track.carry_measured


def test_the_ground_gate_without_the_motion_measure_is_refused_when_the_configuration_is_read() -> None:
    """A dependent option, like `gimbal.tilt.dynamic` without follow: the gate has no prior without the measure."""
    from swarm_payload.config import ConfigError  # noqa: PLC0415

    with pytest.raises(ConfigError, match=r"ground_gate\.enabled: needs config\.guidance\.ego_motion"):
        make_config(guidance={"ego_motion": False, "ground_gate": {"enabled": True}})
    assert make_config(guidance={"ego_motion": False}).guidance.ground_gate.enabled is False  # each alone is fine
    assert make_config(guidance={"ground_gate": {"enabled": True}}).guidance.ego_motion is True
