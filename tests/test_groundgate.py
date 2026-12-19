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
