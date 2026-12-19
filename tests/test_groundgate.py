"""The ground-distance check (groundgate.py, guidance.ground_gate): geometry, fail-closed fallbacks, the switch, and a
lookalike behind the target pad on a controlled clock. The numbers of the real flights are in the README."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import pytest

pytest.importorskip("jsonschema", reason="the contract's schema needs jsonschema (pyproject extra dev)")
from conftest import make_config
from guidance_fakes import frame, pad
from test_guidance import MODEL, PERIOD_S, SUBJECTS, Rig, pan

from swarm_payload.config import GroundGateConfig
from swarm_payload.groundgate import GroundView, HeightSource, check, delta, make_view
from swarm_payload.guidance import observe

CFG = GroundGateConfig(enabled=True)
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


def test_a_lookalike_behind_the_target_pad_is_refused_and_the_target_pad_is_not() -> None:
    """The failure of the pixel gate (README): 10 m and 25 m behind the target pad along the line of sight are close in
    the picture. The check refuses them, with the height wrong by 3 m or the pitch by 3 degrees as well (the bad
    end), and accepts the target pad itself under the same errors."""
    var = (1e-5, 1e-5)  # a few pixels of carried error, radians^2 per axis
    for dh, dp in ((0, 0), (3, 0), (-3, 0), (0, 3), (0, -3)):
        v = view(30.0 + dh, 45.0 + dp)
        pad_ray = ray(640, 360)
        assert check(v, CFG, pad_ray, pad_ray, var).ok, (dh, dp)
        for metres in (10, 25):
            forward = 30.0 + metres  # the true ground place, measured with the TRUE height and pitch
            t = view()
            zc = forward * math.cos(math.radians(45)) + 30 * math.sin(math.radians(45))
            yc = -forward * math.sin(math.radians(45)) + 30 * math.cos(math.radians(45))
            behind = (0.0, math.atan(yc / zc))
            verdict = check(v, CFG, behind, pad_ray, var)
            assert not verdict.ok and verdict.why in ("far", "ceiling"), (dh, dp, metres, verdict)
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
    obs = replace(obs, ground=ground, ground_why=why, ego=pan(0.0), frame_width=1280)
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


def test_the_pixel_gate_alone_takes_the_lookalike_and_the_ground_gate_refuses_it() -> None:
    """Fails without the ground gate (the lookalike is taken: the 2026-12-18 failure the README measures)."""
    y = behind_y(10)
    assert 360 - y > 30  # it is a different place in the picture, but well inside the gate
    off, on = Rig(), Rig()
    on.s.ground_cfg = CFG
    v = view()
    lost_lock_then(off, None, "", pad(x=640, y=y))
    assert off.counts["track-reattached"] == 1  # taken by the pixel gate: the wrong red object holds the lock
    lost_lock_then(on, v, "", pad(x=640, y=y))
    assert on.counts["track-reattached"] == 0
    assert on.counts["ground-refused:far"] + on.counts["ground-refused:ceiling"] >= 1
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


def test_every_refusal_and_every_fallback_is_logged_with_its_reason_and_counted() -> None:
    """What Monday's logs show without new tooling: `guidance-ground-refused` (track, why, metres, chi2, height_m,
    depression_deg) per refusal, `guidance-ground-fallback` (why) when the reason changes, and the counters
    `guidance:ground-refused:<far|ceiling>`, `guidance:ground-gate-unavailable:<why>` in the status."""
    notes: list[tuple[str, dict[str, Any]]] = []
    r = Rig()
    r.s.ground_cfg = CFG
    r.s.note = lambda event, fields: notes.append((event, fields))
    lost_lock_then(r, None, "no-height", pad(x=640, y=behind_y(10)))
    assert ("guidance-ground-fallback", {"why": "no-height"}) in notes
    assert sum(1 for e, _ in notes if e == "guidance-ground-fallback") == 1  # logged once for its reason
    assert r.counts["ground-gate-unavailable:no-height"] >= 1
    r2 = Rig()
    r2.s.ground_cfg = CFG
    r2.s.note = lambda event, fields: notes.append((event, fields))
    lost_lock_then(r2, view(), "", pad(x=640, y=behind_y(10)))
    refused = [f for e, f in notes if e == "guidance-ground-refused"]
    assert refused and set(refused[0]) == {"track", "why", "metres", "chi2", "height_m", "depression_deg"}
    assert refused[0]["why"] in ("far", "ceiling") and refused[0]["height_m"] == 30.0


# ---- time alignment: the height of a dive or a climb, the pitch at capture, the roll ---------------------------


@pytest.mark.parametrize("rate", [-6.0, 5.0])
def test_a_dive_and_a_climb_of_several_metres_a_second_are_carried_to_the_capture(rate: float) -> None:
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
    assert check(v, CFG, pad_ray, pad_ray, (1e-5, 1e-5)).ok
    zc = (t + 10) * math.cos(math.radians(45)) + t * math.sin(math.radians(45))
    yc = -(t + 10) * math.sin(math.radians(45)) + t * math.cos(math.radians(45))
    assert not check(v, CFG, (0.0, math.atan(yc / zc)), pad_ray, (1e-5, 1e-5)).ok


def test_a_pitch_step_never_refuses_the_target_pad_and_the_pitch_sigma_covers_the_read_back() -> None:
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
        assert check(v, CFG, pad_ray, pad_ray, (1e-5, 1e-5)).ok  # carried exactly: a pitch error moves both alike
        behind = ground_ray(30.0 / math.tan(dep) + 10.0)  # 10 m further along the line of sight
        assert not check(v, CFG, behind, pad_ray, (1e-5, 1e-5)).ok, (read, true, age)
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
