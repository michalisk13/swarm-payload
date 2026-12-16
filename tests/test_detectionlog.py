"""The detection log: every picture's boxes and times on disk, bounded, and never the detector's problem."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest
from conftest import ScriptedNode, make_config

from swarm_payload.app import App
from swarm_payload.detectionlog import QUEUE, DetectionLog
from swarm_payload.model import Detection, Frame

BOX = Detection("red", 0.42, 1.0, 2.0, 30.04, 40.0)


def frame(seq: int) -> Frame:
    return Frame(seq, 1000 + seq, 2000 + seq, "receipt_estimate", 640, 480, object())  # type: ignore[arg-type]


def lines(directory: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for path in sorted(directory.glob("*.jsonl")) for line in path.read_text().splitlines()]


def made(directory: Path, **kwargs: Any) -> DetectionLog:
    return DetectionLog(directory, {"min_confidence": 0.5}, **{"min_free_bytes": 0, **kwargs})


def test_every_picture_is_written_with_its_times_and_all_its_boxes(tmp_path: Path) -> None:
    out = made(tmp_path / "d")
    out.start()
    out.show(frame(1), [BOX], True, 2100, 2200)  # below the report floor: kept all the same
    out.show(frame(2), [], True, 2300, 2400)
    out.show(frame(3), [], False, 2500, 2600)
    out.status({"ready": True})
    out.status({"ready": False})  # within the 10 s: not written
    out.close()
    start, one, two, three, status = lines(tmp_path / "d")
    assert start["t"] == "start" and start["min_confidence"] == 0.5 and start["wall_s"] > 0
    assert one == {"t": "f", "seq": 1, "capture_mono_ns": 1001, "received_mono_ns": 2001, "start_mono_ns": 2100,
                   "done_mono_ns": 2200, "size": [640, 480], "looked": True,
                   "boxes": [["red", 0.42, 1.0, 2.0, 30.0, 40.0]]}
    assert two["boxes"] == [] and two["looked"] and not three["looked"]
    assert status["status"] == {"ready": True} and {"mono_ns", "wall_s"} <= status.keys()
    assert out.stats()["written"] == 4 and out.stats()["dropped"] == 0 and out.error is None


def test_old_files_make_room_and_only_ours(tmp_path: Path) -> None:
    other = tmp_path / "notes.txt"
    other.write_text("x" * 5000)
    out = made(tmp_path, file_bytes=1000, total_bytes=3000)
    out.start()
    for seq in range(100):
        out.show(frame(seq), [BOX], True, 0, 0)
    out.close()
    assert out.error is None and other.exists()
    files = list(tmp_path.glob("*.jsonl"))
    assert 2 <= len(files) <= 3 and sum(p.stat().st_size for p in files) < 4000
    assert max(line["seq"] for line in lines(tmp_path) if line["t"] == "f") == 99  # the newest are kept


def test_a_card_that_cannot_be_written_ends_the_log_and_nothing_else(tmp_path: Path) -> None:
    (tmp_path / "file").write_text("")
    for out in (made(tmp_path / "file" / "d"), made(tmp_path / "full", min_free_bytes=1 << 62)):
        out.start()
        out._thread.join(5)
        assert out.error is not None
        out.show(frame(1), [], True, 0, 0)  # never raises
        out.close()
        assert out.stats()["written"] == 0


def test_a_slow_card_drops_lines_and_never_waits(tmp_path: Path) -> None:
    out = made(tmp_path)  # not started: nothing empties the queue
    began = time.monotonic()
    for seq in range(QUEUE + 7):
        out.show(frame(seq), [], True, 0, 0)
    assert out.dropped == 7 and time.monotonic() - began < 1.0


def test_the_service_logs_only_where_systemd_gives_it_a_directory(node: ScriptedNode, tmp_path: Path,
                                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("STATE_DIRECTORY", raising=False)
    assert App(make_config(node={"url": node.url}), token="t").detection_log is None
    monkeypatch.setenv("STATE_DIRECTORY", str(tmp_path))
    app = App(make_config(node={"url": node.url}), token="t")
    assert app.detection_log is not None
    app.detection_log.min_free_bytes = 0
    app.start()
    deadline = time.monotonic() + 15
    while app.detection_log.written < 5 and time.monotonic() < deadline:
        app.supervise_once()
        time.sleep(0.05)
    assert app.shutdown()
    kinds = [line["t"] for line in lines(tmp_path / "detections")]
    assert kinds[0] == "start" and "f" in kinds and "status" in kinds
    assert app.status()["detection_log"]["error"] is None
