"""Shutdown is bounded even when the camera's event loop is wedged, and a capture request signalled late
(after close() stopped waiting for it) is still released.

The wedge is the fake's `wedge()`: the event loop takes picamera2's `lock` and never returns, as a
libcamera call stuck in a driver would. cancel_all_and_flush() and stop() both need that loop, so an
unbounded close() blocks for ever, and the non-daemon camera worker then holds interpreter exit too."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from conftest import make_config
from fake_picamera2 import FakePicamera2

from swarm_payload.app import App
from swarm_payload.cameras import CLOSE_TIMEOUT_S, DRAIN_TIMEOUT_S, CameraCloseTimeout, Picamera2Source
from swarm_payload.detectors import MockDetector

TESTS = Path(__file__).resolve().parent
INFOS = [{"Model": "imx477", "Id": "/base/imx477@1a", "Num": 0}]


def opened(cam: FakePicamera2) -> Picamera2Source:
    cfg = make_config(camera={"backend": "picamera2", "width": 96, "height": 64, "fps": 50}).camera
    src = Picamera2Source(cfg, factory=lambda num: cam, infos=lambda: [dict(i) for i in INFOS])
    src.open()
    deadline = time.monotonic() + 10
    frames = 0
    while frames < 3 and time.monotonic() < deadline:
        frames += src.read(0.5) is not None
    assert frames == 3
    return src


def test_close_on_a_wedged_event_loop_returns_within_its_bound_and_says_so(
        caplog: pytest.LogCaptureFixture) -> None:
    cam = FakePicamera2(fps=100)
    src = opened(cam)
    try:
        cam.wedge()
        assert cam.wedged.wait(2.0)
        errors: list[BaseException] = []

        def close() -> None:
            try:
                src.close()
            except BaseException as error:  # collected for the assertion
                errors.append(error)

        closer = threading.Thread(target=close, daemon=True)
        started = time.monotonic()
        closer.start()
        closer.join(CLOSE_TIMEOUT_S + 3.0)
        assert not closer.is_alive(), "close() hung on the wedged event loop"
        assert CLOSE_TIMEOUT_S - 0.5 <= time.monotonic() - started <= CLOSE_TIMEOUT_S + 1.0
        assert len(errors) == 1 and isinstance(errors[0], CameraCloseTimeout)
        timeouts = [r for r in caplog.records if r.getMessage() == "camera-close-timeout"]
        assert len(timeouts) == 1
        fields: dict[str, Any] = getattr(timeouts[0], "fields")  # noqa: B009
        assert fields["step"] == "cancel_all_and_flush" and fields["timeout_s"] == CLOSE_TIMEOUT_S
        assert fields["model"] == "imx477" and fields["num"] == 0
        src.close()  # a second close is a no-op, not a second wait
    finally:
        cam.unwedge.set()


def test_a_request_signalled_after_the_drain_wait_is_still_released() -> None:
    """The carried Job has taken its request but the loop signals it only 2 s later: cancel_all_and_flush
    can no longer cancel it and close()'s 1 s drain wait times out. The request must still be released
    when the signal comes, or the buffer is lost for good."""
    cam = FakePicamera2(fps=100)
    src = opened(cam)
    cam.signal_delay_s = 2 * DRAIN_TIMEOUT_S
    cam.executed.clear()
    src._job = cam.capture_request(wait=False)  # the Job the next read would have waited on
    assert cam.executed.wait(2.0)  # it has taken a request; its signal is 2 s away
    src.close()
    deadline = time.monotonic() + 5.0
    while cam.live_requests() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert cam.live_requests() == 0, "the late-signalled request was never released"
    assert src.requests_taken == src.requests_released


SCRIPT = textwrap.dedent("""
    import os, signal, sys, threading, time
    sys.path[:0] = [{tests!r}]
    from fake_picamera2 import FakePicamera2
    import swarm_payload.__main__ as entry
    from swarm_payload.app import App
    from swarm_payload.cameras import Picamera2Source
    from swarm_payload.detectors import MockDetector

    infos = [{{"Model": "imx477", "Id": "/base/imx477@1a", "Num": 0}}]
    cam = FakePicamera2(fps=50)
    entry.camera_infos = lambda: [dict(i) for i in infos]

    class WedgedDetector(MockDetector):
        def close(self):  # a HailoRT release stuck in the driver
            threading.Event().wait()

    def make_app(cfg, token):
        source = Picamera2Source(cfg.camera, factory=lambda num: cam, infos=entry.camera_infos)
        detector = (WedgedDetector if {wedge!r} == "detector" else MockDetector)(cfg.detector)
        app = App(cfg, token=token, source=source, detector=detector)

        def wedge_then_stop():
            while source.requests_taken < 3:
                time.sleep(0.05)
            if {wedge!r} == "camera":
                cam.wedge()
                cam.wedged.wait(5)
            os.kill(os.getpid(), signal.SIGTERM)  # what systemd sends on stop

        threading.Thread(target=wedge_then_stop, daemon=True).start()
        return app

    entry.App = make_app
    raise SystemExit(entry.main(["--config", {config!r}]))
""")


@pytest.mark.parametrize("wedge, event", [("camera", "camera-close-timeout"), ("detector", "exit-with-stuck-workers")])
def test_the_service_exits_non_zero_within_its_stop_timeout_when_a_device_is_wedged(
        tmp_path: Path, wedge: str, event: str) -> None:
    """The real entry point in its own process, stopped with SIGTERM while the camera loop (or the
    detector's release) is wedged: it must exit 1 (systemd Restart=on-failure restarts it) well inside
    TimeoutStopSec=20, not hang in close() or in the interpreter's join of a stuck non-daemon worker."""
    token = tmp_path / "token"
    token.write_text("t\n")
    token.chmod(0o640)
    config = tmp_path / "config.yaml"
    config.write_text(json.dumps({
        "node": {"url": "http://127.0.0.1:9", "token_file": str(token)},
        "camera": {"backend": "picamera2", "camera_id": "front", "sensor_model": "imx477",
                   "width": 96, "height": 64, "fps": 50},
        "detector": {"backend": "mock"}, "reports": {"subjects": {"target": "red"}}, "status": {"path": None}}))
    script = tmp_path / "run.py"
    script.write_text(SCRIPT.format(tests=str(TESTS), config=str(config), wedge=wedge))
    started = time.monotonic()
    try:
        done = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=30, check=False,
                              env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    except subprocess.TimeoutExpired as hung:
        pytest.fail(f"the service did not exit within 30 s of SIGTERM: {hung.stderr!r}"[-2000:])
    elapsed = time.monotonic() - started
    events = [json.loads(line) for line in done.stderr.splitlines() if line.startswith("{")]
    names = [e["event"] for e in events]
    assert done.returncode == 1, done.stderr[-2000:]
    assert elapsed < 15, f"took {elapsed:.1f} s: too close to TimeoutStopSec=20"
    assert event in names, names
    stopped = next(e for e in events if e["event"] == "stopped")
    assert stopped["clean"] is False


def test_a_camera_wedged_while_running_stops_the_app_for_a_restart() -> None:
    """Mid-flight the loop wedges: no frames, so the stage closes the camera to reopen it. That close
    times out; libcamera still holds the device, so no reopen can work in this process. The stage must
    say so and stop the app (exit 1, restarted by systemd), not retry opens against a held device."""
    cfg = make_config(camera={"backend": "picamera2", "sensor_model": "imx477", "width": 96, "height": 64,
                              "fps": 50})
    cam = FakePicamera2(fps=50)
    source = Picamera2Source(cfg.camera, factory=lambda num: cam, infos=lambda: [dict(i) for i in INFOS])
    app = App(cfg, token="t", source=source, detector=MockDetector(cfg.detector))
    app.start()
    try:
        deadline = time.monotonic() + 10
        while source.requests_taken < 3 and time.monotonic() < deadline:
            time.sleep(0.05)
        # The wedge must find a capture already waiting. Between two captures the worker would block in picamera2's
        # lock instead (the next test): on a slow CPU that happened in 1 of 3 runs.
        cam.stalled.set()
        job, since = source._job, time.monotonic()
        while (job is None or time.monotonic() - since < 0.3) and time.monotonic() < deadline:
            time.sleep(0.01)
            if source._job is not job:
                job, since = source._job, time.monotonic()
        cam.wedge()
        assert app.stop.wait(20.0), "the app was not stopped after the camera close timed out"
        assert app.camera.wedged and app.health.counters["camera-close-timeout"] == 1
        assert "camera-wedged" in app.supervise_once()["reasons"]
        assert app.health.counters["camera-open-failed"] == 0  # no reopen against the held device
    finally:
        assert app.shutdown() is False
        cam.unwedge.set()
    assert not app.threads["camera"].is_alive()


def test_a_camera_wedged_between_two_captures_stops_the_watchdog_pings(monkeypatch: pytest.MonkeyPatch) -> None:
    """The loop wedges with no capture waiting: the next capture_request() blocks in picamera2's lock, so the stage
    never gets to close the camera. The supervisor must see the silent worker, say so and stop pinging systemd, which
    then kills and restarts the service (WatchdogSec)."""
    cfg = make_config(camera={"backend": "picamera2", "sensor_model": "imx477", "width": 96, "height": 64,
                              "fps": 50})
    cam = FakePicamera2(fps=50)
    source = Picamera2Source(cfg.camera, factory=lambda num: cam, infos=lambda: [dict(i) for i in INFOS])
    app = App(cfg, token="t", source=source, detector=MockDetector(cfg.detector))
    pings: list[str] = []
    monkeypatch.setattr("swarm_payload.app.sd_notify", pings.append)
    request = cam.capture_request

    def wedged_first(*args: Any, **kwargs: Any) -> Any:
        if source.requests_taken >= 3:
            cam.wedge()
            assert cam.wedged.wait(10.0)
        return request(*args, **kwargs)

    monkeypatch.setattr(cam, "capture_request", wedged_first)
    app.start()
    try:
        assert cam.wedged.wait(20.0)
        assert "WATCHDOG=1" not in pings
        # the worker's last beat, moved back instead of waiting hang_timeout_s
        monkeypatch.setattr(app.health, "_now", lambda: time.monotonic_ns() + 10**9 * 3600)
        app.health.beat("detector")
        assert "hung:camera" in app.supervise_once()["reasons"]
        assert "WATCHDOG=1" not in pings
        assert app.threads["camera"].is_alive()
    finally:
        cam.unwedge.set()
        app.shutdown()
    assert not app.threads["camera"].is_alive()
