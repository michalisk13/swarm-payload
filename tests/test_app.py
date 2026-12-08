"""The whole app in process: supervised workers, degraded readiness, clean shutdown releasing devices."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import ScriptedNode, make_config

from swarm_payload.app import App
from swarm_payload.cameras import SyntheticSource
from swarm_payload.detectors import MockDetector
from swarm_payload.model import Detection, Frame


def wait_for(predicate: object, timeout_s: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():  # type: ignore[operator]
            return True
        time.sleep(0.05)
    return False


class CountingSource(SyntheticSource):
    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]
        self.closes = 0

    def close(self) -> None:
        self.closes += 1
        super().close()


def test_runs_publishes_and_shuts_down_releasing_camera_and_detector(node: ScriptedNode, tmp_path: Path) -> None:
    status = tmp_path / "status.json"
    cfg = make_config(node={"url": node.url}, status={"path": str(status), "interval_s": 0.5})
    source, detector = CountingSource(cfg.camera), MockDetector(cfg.detector)
    app = App(cfg, token="t", source=source, detector=detector)
    app.start()
    try:
        assert wait_for(lambda: app.health.counters["accepted"] >= 1)
        snap = app.supervise_once()
        assert snap["ready"], snap["reasons"]
        assert json.loads(status.read_text())["ready"] is True
    finally:
        started = time.monotonic()
        assert app.shutdown()
    assert time.monotonic() - started < 3.0
    assert source.closes == 1 and detector.closed == 1
    assert not any(t.is_alive() for n, t in app.threads.items() if n != "watcher")
    final = json.loads(status.read_text())
    assert final["stopped"] is True and final["ready"] is False


def test_a_detector_that_always_fails_degrades_but_never_stops_the_app(node: ScriptedNode) -> None:
    cfg = make_config(node={"url": node.url}, detector={"failure_streak": 2})

    def boom(frame: Frame) -> list[Detection]:
        raise RuntimeError("HAILO_STREAM_ABORTED")

    detector = MockDetector(cfg.detector, boom)
    app = App(cfg, token="t", detector=detector)
    app.start()
    try:
        assert wait_for(lambda: app.health.counters["detector-reopened"] >= 3)
        snap = app.supervise_once()
        assert not snap["ready"] and "detector" in snap["reasons"]
        assert all(snap["workers_alive"].values())
        assert app.health.counters["frames"] > 0  # the camera keeps running
    finally:
        assert app.shutdown()
    assert detector.closed == detector.opened  # every open was released


def test_an_unreachable_node_degrades_readiness(tmp_path: Path) -> None:
    cfg = make_config(node={"url": "http://127.0.0.1:9", "timeout_s": 0.5})
    app = App(cfg, token="t")
    app.start()
    try:
        assert wait_for(lambda: app.health.has("node-unreachable"))
        assert not app.supervise_once()["ready"]
    finally:
        assert app.shutdown()


def test_the_status_file_respects_the_free_space_floor(node: ScriptedNode, tmp_path: Path,
                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    status = tmp_path / "status.json"
    cfg = make_config(node={"url": node.url}, status={"path": str(status), "min_free_mb": 8})
    app = App(cfg, token="t")
    real = os.statvfs
    monkeypatch.setattr(os, "statvfs", lambda p: SimpleNamespace(f_bavail=1024, f_frsize=4096))  # 4 MB free
    app.supervise_once()
    assert not status.exists()
    monkeypatch.setattr(os, "statvfs", real)
    app.supervise_once()
    assert status.exists()
