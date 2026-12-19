"""tools/identity_calibrate.py: the A8's identity numbers are reproducible from the saved evidence, and the evidence
collection works on a recording (round 6)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from swarm_payload.config import load
from swarm_payload.identity_calibration import Recording, collect, derive, find_blobs, render, table

HERE = Path(__file__).parent
A8 = HERE.parent / "deploy" / "config.siyi_a8.yaml"


def _records() -> dict:  # type: ignore[type-arg]
    return json.loads((HERE / "fixtures" / "identity_records.json").read_text(encoding="utf-8"))


def test_the_a8_block_is_what_the_tool_derives_from_the_recordings_evidence() -> None:
    """tests/fixtures/identity_records.json: the evidence of four real drone-1 locks (2026-12-08 recordings, analysed
    2026-12-18) as `collect` wrote it. The shipped camera.identity must be exactly what `derive` gives from it."""
    cfg, rows = derive(_records())
    shipped = load(A8).camera.identity
    assert (cfg.size_boundary_px, cfg.try_penalties, cfg.veto, cfg.hue_tolerance) == (
        shipped.size_boundary_px, shipped.try_penalties, shipped.veto, shipped.hue_tolerance)
    by = {r["lock"]: r for r in rows}
    assert set(by) == {"11_4", "8_4", "8_2", "8_13"}
    for r in rows:  # colour decides at every size here: the real target pad is never refused, turned or later
        assert r["turned_refused"][0] == 0 and r["real_refused"][0] == 0, r
    assert by["8_2"]["lock_px"] == [31.0, 44.0]
    text = render(cfg, rows)
    assert "size_boundary_px: 1e+07" in text and "try_penalties: [[1200, 0.45], [2500, 0.41], [null, 0.31]]" in text


def test_a_boundary_is_found_when_structure_separates_and_the_table_follows_it() -> None:
    """Synthetic evidence where structure is informative from 4,000 px up (target pad 0.9, strangers 0.1) and not below
    (target pad 0.3, strangers 0.3): the tool puts the boundary at the lowest candidate size that is informative."""
    rng = np.random.default_rng(1)
    def rec(px: float, grey: float, match: float) -> list[float]:
        g = float(np.clip(grey + rng.normal(0, 0.02), 0, 1))
        return [px, g, g, match, 1.0]
    big, small = [3500.0, 5000.0, 9000.0], [400.0, 900.0, 1500.0]
    lock = {"lock": [60.0, 60.0],
            "turned": [rec(p, 0.9, 1.0) for p in big for _ in range(20)]
            + [rec(p, 0.3, 1.0) for p in small for _ in range(20)],
            "real": [rec(p, 0.9, 1.0) for p in big for _ in range(10)],
            "ground": [rec(p, 0.1, 0.0) for p in big + small for _ in range(20)],
            "other": [], "same_colour": [rec(p, 0.1, 1.0) for p in big for _ in range(10)]}
    cfg, rows = derive({"locks": {"x": lock}})
    assert cfg.size_boundary_px == 2000.0  # the lowest candidate size above the small boxes (1,500 and under)
    assert rows[0]["same_colour"][0] == 0  # structure above the boundary rejects the same-coloured stranger
    assert rows[0]["turned_refused"][0] == 0
    assert table({"locks": {"x": lock}}, cfg)[0] == rows[0]


def test_collect_finds_the_pad_in_a_recording_and_writes_evidence_of_every_kind() -> None:
    rng = np.random.default_rng(3)
    frames, pads, others = {}, {}, {}
    for k in range(0, 40, 5):
        grey = rng.integers(90, 100, (200, 320, 1), dtype=np.uint8)  # texture, but no colour
        image = np.repeat(grey, 3, axis=2)
        image[60:100, 100:150] = (20, 20, 220)  # a red target pad (BGR)
        image[120:160, 200:240] = (30, 200, 30)  # something green
        frames[k] = image
        pads[k], others[k] = find_blobs(image, "red", "green")
    assert len(pads[0]) == 1 and len(others[0]) == 1
    rec = Recording("synthetic", frames, pads, others)
    out = collect([rec, Recording("second", frames, pads, others)], ground_per_frame=4, stranger_stride=1)
    lock = out["locks"]["synthetic"]
    assert lock["lock"][0] == pytest.approx(55.0, abs=1)
    assert all(lock[kind] for kind in ("turned", "real", "ground", "other", "same_colour"))
    assert all(len(r) == 5 for r in lock["turned"])
    assert out["locks"]["synthetic"]["real"][0][3] == pytest.approx(1.0)  # the target pad against its own colour
    assert max(r[3] for r in lock["ground"] + lock["other"]) < 0.5  # grey ground, green: not its colour
