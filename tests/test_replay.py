"""python -m swarm_payload.replay: a recorded detection log through the service's own report filters."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from conftest import make_config

from swarm_payload import replay

MS = 1_000_000


def picture(ms: int, *boxes: list[object]) -> dict[str, object]:
    return {"t": "f", "seq": ms, "capture_mono_ns": ms * MS, "received_mono_ns": (ms + 100) * MS, "start_mono_ns": 0,
            "done_mono_ns": 0, "size": [1280, 720], "looked": True, "boxes": list(boxes)}


SHEET = ["red", 0.84, 600.0, 300.0, 640.0, 330.0]
LEG = ["red", 0.93, 0.0, 529.0, 26.0, 569.0]
WEAK = ["red", 0.35, 900.0, 100.0, 920.0, 115.0]
OTHER = ["blue", 0.9, 300.0, 300.0, 340.0, 330.0]
# 10 s at 25 pictures a second: the sheet in every picture, the leg in every fifth, one weak stray.
PICTURES = [picture(1000 + 40 * i, SHEET, OTHER, *([LEG] if i % 5 == 0 else []), *([WEAK] if i == 7 else []))
            for i in range(250)]


def test_the_counts_are_those_of_the_services_own_filters() -> None:
    plain = make_config(reports={"subjects": {"red": "red"}, "min_confidence": 0.3}).reports
    out = replay.replay(plain, -60.0, PICTURES)
    assert out["pictures"] == 250 and out["boxes"] == 250 * 2 + 50 + 1
    assert out["counters"] == {"ignored:label": 250, "sightings": 301}
    assert out["sightings_to_publisher"] == {"red": 301} and out["reports"] == {"red": 5}  # 10 s at 2 s
    assert out["min_height"] == "off"

    tuned = make_config(reports={"subjects": {"red": "red"}, "min_confidence": 0.5,
                                 "airframe_mask": [{"rect": [0.0, 0.55, 0.08, 1.0], "pitch_max_deg": -50}],
                                 "confirm": {"count": 3}}).reports
    out = replay.replay(tuned, -60.0, PICTURES)
    assert out["counters"] == {"ignored:airframe": 50, "ignored:label": 250, "ignored:low-confidence": 1,
                               "ignored:unconfirmed": 2, "sightings": 250}
    assert out["sightings_to_publisher"] == {"red": 248}
    assert replay.replay(tuned, -35.0, PICTURES)["counters"].get("ignored:airframe", 0) == 0  # the pitch bound


def test_the_minimum_height_is_applied_only_with_heights_and_says_so() -> None:
    rc = make_config(reports={"subjects": {"red": "red"}, "min_height_m": 10}).reports
    assert replay.replay(rc, 0.0, PICTURES)["min_height"] == "not applied"
    # A sample a second: on the ground up to 5 s, at 30 m from 6 s on, nothing after 11 s.
    climb = replay.Heights([float(t) for t in range(12)], [0.3] * 6 + [30.0] * 6)
    out = replay.replay(rc, 0.0, [*PICTURES, picture(40_000, SHEET)], climb)
    assert out["min_height"] == "applied"
    # The nearest sample decides: the 113 pictures up to 5.48 s are on the ground (the sheet in each, the leg in
    # 23 of them); the one at 40 s has no sample within 3 s.
    assert out["counters"]["skipped:below-min-height"] == 136 and out["counters"]["skipped:height-unknown"] == 1
    assert out["sightings_to_publisher"] == {"red": 301 - 136 - 1}


def test_the_command_reads_logs_and_a_config_and_prints_json(tmp_path: Path,
                                                             capsys: pytest.CaptureFixture[str]) -> None:
    log = tmp_path / "20261218T084231Z-0.jsonl"
    start = {"t": "start", "subjects": {"red": "red"}, "min_confidence": 0.3, "gimbal": ["follow", -60.0]}
    log.write_text("\n".join(json.dumps(x) for x in (start, *PICTURES[:50])) + '\n{"t": "f", "cut by a power lo')
    config = tmp_path / "config.yaml"
    config.write_text("reports:\n  subjects: {red: red}\n  airframe_mask:\n    - rect: [0.0, 0.55, 0.08, 1.0]\n"
                      "      pitch_max_deg: -50\n")
    heights = tmp_path / "heights.txt"
    heights.write_text("# seconds metres\n0.0 30.0\n3.0 30.0\n")
    assert replay.main([str(log), "--config", str(config), "--heights", str(heights)]) == 0
    (out,) = json.loads(capsys.readouterr().out)
    assert out["pitch_deg"] == -60.0 and out["pictures"] == 50  # the pitch as flown, from the log's start line
    assert out["counters"]["ignored:airframe"] == 10 and out["sightings_to_publisher"] == {"red": 50}
    # Without a config: the defaults, with the log's own subjects.
    assert replay.main([str(log), "--pitch", "-35"]) == 0
    (out,) = json.loads(capsys.readouterr().out)
    assert out["pitch_deg"] == -35.0 and out["counters"] == {"ignored:label": 50, "ignored:low-confidence": 1,
                                                          "sightings": 60}


def test_a_missing_log_or_a_bad_config_is_an_error_not_a_traceback(tmp_path: Path,
                                                                   capsys: pytest.CaptureFixture[str]) -> None:
    assert replay.main([str(tmp_path / "none.jsonl")]) == 2
    bad = tmp_path / "config.yaml"
    bad.write_text("reports:\n  subjects: {red: red}\n  airframe_mask: left\n")
    assert replay.main([str(tmp_path / "none.jsonl"), "--config", str(bad)]) == 2
    assert "airframe_mask" in capsys.readouterr().err
