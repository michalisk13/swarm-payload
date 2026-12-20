"""The real 2.0 s blind spell of drone 1's flight of 2026-12-18 (recording 20261208T055553Z-11, segment 00004, frames
560..760: 51 concealed frames from 622) through guidance.Session with the ground-distance gate on.

**What is recorded and real** (tests/data/blind_spell_seg4_560_760.json.gz, written by tools/groundgate_replay.py
--save): per frame, whether the default `camera.blind` check called it blind, and the camera motion the service's own
`EgoMotion` measured from the pictures (the matrix, or none). **What is not** (AGENTS.md rules 1 and 4): the box is a
red-blob stand-in for the Hailo model, the height (35 m) and depression (35 degrees) are ASSUMED (the recording does
not carry them; 20 to 40 m and 30 to 47 degrees were flown), frame times are nominal, the node is played. So this
proves the decisions on these recorded inputs, not a flight and not the detector."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("jsonschema", reason="the contract's schema needs jsonschema (pyproject extra dev)")
from guidance_fakes import valid

HERE = Path(__file__).parent
DATA = HERE / "data" / "blind_spell_seg4_560_760.json.gz"


def tool() -> Any:
    name = "groundgate_replay"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, HERE.parent / "tools" / "groundgate_replay.py")
        assert spec is not None and spec.loader is not None
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    return sys.modules[name]


def records() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = tool().load(DATA)
    return out


def test_the_recording_is_the_blind_spell_and_its_motion_was_measured_across_it() -> None:
    frames = records()
    blind = [r["i"] for r in frames if r["blind"] is not None]
    assert (frames[0]["i"], frames[-1]["i"]) == (560, 760)
    assert len(blind) == 51 and (blind[0], blind[-1]) == (622, 672)  # 2.04 s at 25 frames/s
    back = next(r for r in frames if r["i"] > 672)
    # The first frame after the spell: the service's measure found the matrix from the last frame before it (the
    # drone hovered), 100 features followed and 99 of them agreeing.
    assert back["h"] is not None and (back["tracked"], back["inliers"]) == (100, 99)


@pytest.mark.parametrize(("height", "depression"), [(35.0, 35.0), (20.0, 47.0), (40.0, 30.0)])
def test_the_real_blind_spell_is_bridged_and_the_target_pad_is_never_refused(height: float, depression: float) -> None:
    """One lock, one track id from the first frame to the last, the frames of the spell sent as nothing, and the
    target pad taken back on the first frame after it with the ground gate's own agreement (it had a prior: the motion
    across the spell was measured). The height and depression are assumed: the middle and both ends of what flew."""
    replay = tool().play(records(), height, depression)
    for _, message in replay.sent:
        valid(message, "app")
    measured = [(i, m) for i, m in replay.sent if m["type"] == "measurement"]
    assert replay.locks == 1 and replay.requests == 1 and replay.counts["track-lost"] == 0
    assert {m["track_id"] for _, m in measured if m["visible"]} == {"trk-1"}
    assert not [i for i, _ in measured if 622 <= i <= 672]  # blind: silence, not `visible: false`
    assert next(m for i, m in measured if i > 672)["visible"]  # back on the first frame after the spell
    assert replay.counts["ground-accepted"] == 1
    assert not any(k.startswith(("ground-refused", "relock-refused", "ground-gate-unavailable")) for k in replay.counts)


def test_the_same_spell_with_its_motion_measure_lost_is_bridged_by_the_pixel_gate() -> None:
    """The labelled bad end (ASSUMED, not recorded): the one measure that spans the spell is lost, as on a Pi that ran
    over `ego_budget_ms` on that frame. The gate has no prior and says so; the target pad is taken back by the pixel
    gate on the same frame. (On this recording it returned 2 px from where it was, so the gate of before the fix
    would have accepted it too: the refusal the fix removes needs a picture that moved, tests/test_groundgate.py.)"""
    frames = records()
    back = next(r for r in frames if r["i"] > 672)
    lost = [{**r, "h": None} if r is back else r for r in frames]
    replay = tool().play(lost, 35.0, 35.0)
    measured = [(i, m) for i, m in replay.sent if m["type"] == "measurement"]
    assert next(m for i, m in measured if i > 672)["visible"]
    assert {m["track_id"] for _, m in measured if m["visible"]} == {"trk-1"} and replay.locks == 1
    assert replay.counts["ground-gate-unavailable:camera-motion-unmeasured"] == 1
    assert not any(k.startswith("ground-refused") for k in replay.counts)
