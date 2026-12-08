"""Hardware tests on the Pi (`python -m pytest -m hardware`, docs/bench-pi.md): the real front camera,
the Hailo-8 and the Pi's sensors, selected by the app's own config ($SWARM_PAYLOAD_CONFIG, default
/etc/swarm-payload/config.yaml). Missing hardware FAILS with the reason; nothing here skips.

Each test names the bench test (T1-T13 of the 2026-12-08 review) it automates and why its threshold.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from swarm_payload import thermal
from swarm_payload.config import Config, load

pytestmark = pytest.mark.hardware

CONFIG = Path(os.environ.get("SWARM_PAYLOAD_CONFIG", "/etc/swarm-payload/config.yaml"))
LEAK_S = float(os.environ.get("SWARM_PAYLOAD_LEAK_S", "300"))


@pytest.fixture(scope="module")
def cfg() -> Config:
    if not CONFIG.exists():
        pytest.fail(f"no config at {CONFIG} (set SWARM_PAYLOAD_CONFIG)")
    return load(CONFIG)


def camera(cfg: Config, fps: float | None = None):  # type: ignore[no-untyped-def]
    from dataclasses import replace  # noqa: PLC0415

    try:
        import picamera2  # noqa: F401, PLC0415

        from swarm_payload.cameras import Picamera2Source  # noqa: PLC0415
    except ImportError as error:
        pytest.fail(f"FAIL: picamera2 is not importable: {error}")
    c = cfg.camera if fps is None else replace(cfg.camera, fps=fps)
    if c.backend != "picamera2":
        pytest.fail(f"FAIL: camera.backend is {c.backend}, not picamera2")
    src = Picamera2Source(c)
    try:
        src.open()
    except Exception as error:
        pytest.fail(f"FAIL: no front camera: {type(error).__name__}: {error}")
    return src


def test_t1_capture_clock_is_the_sensors_and_precedes_arrival(cfg: Config) -> None:
    """T1: every frame's capture time comes from its own SensorTimestamp (not arrival) and lies between
    0 and two frame periods (plus the exposure) before its arrival: the same CLOCK_MONOTONIC as the node."""
    src = camera(cfg)
    try:
        frames = []
        deadline = time.monotonic() + 15
        while len(frames) < 50 and time.monotonic() < deadline:
            f = src.read(1.0)
            if f is not None:
                frames.append(f)
    finally:
        src.close()
    assert len(frames) == 50, f"only {len(frames)} frames in 15 s"
    period_ns = 1e9 / cfg.camera.fps
    for f in frames:
        assert f.basis in ("mid_exposure_row", "frame_start"), f.basis
        assert 0 < f.received_mono_ns - f.capture_mono_ns < 3 * period_ns, (f.received_mono_ns - f.capture_mono_ns)
    assert src.requests_taken == src.requests_released


def test_t5_no_buffer_leak_at_1_fps(cfg: Config) -> None:
    """T5: at 1 fps with the app's 0.5 s read timeout every other read times out; the old code leaked a
    buffer per timeout and stopped after four. LEAK_S seconds (300 in the bench) give LEAK_S +- 2 frames
    and every request released."""
    src = camera(cfg, fps=1.0)
    n = 0
    try:
        t0 = time.monotonic()
        while time.monotonic() - t0 < LEAK_S:
            n += src.read(0.5) is not None
    finally:
        src.close()
    assert abs(n - LEAK_S) <= 2, n
    assert src.requests_taken == src.requests_released


def test_t3_the_model_opens_on_hailort_4_23_and_detects(cfg: Config) -> None:
    """T3: the configured .hef loads on the pinned HailoRT through the scheduler, its sidecars give the
    labels and threshold, and a frame runs through inference (with its time)."""
    if not Path("/dev/hailo0").exists():
        pytest.fail("FAIL: no Hailo device (/dev/hailo0)")
    if cfg.detector.backend != "hailo":
        pytest.fail(f"FAIL: detector.backend is {cfg.detector.backend}, not hailo")
    from swarm_payload.hailo import HailoDetector  # noqa: PLC0415
    from swarm_payload.model import Frame  # noqa: PLC0415

    det = HailoDetector(cfg.detector.hailo)
    det.open()
    try:
        info = det.info or {}
        assert info["hailort_supported"], info["hailort_version"]
        t = time.monotonic_ns()
        image = np.zeros((cfg.camera.height, cfg.camera.width, 3), np.uint8)
        det.detect(Frame(1, t, t, "frame_start", cfg.camera.width, cfg.camera.height, image))
        assert det.last_infer_s is not None and det.last_infer_s < 0.2
    finally:
        det.close()
    print(f"RESULT t3 {info}")


def test_thermal_sources_exist_on_the_pi() -> None:
    """The temperature and under-voltage files the status reads exist on this Pi and give sane values
    (pre-mortem 4; T8 compares them with `vcgencmd get_throttled` and `measure_temp`)."""
    t = thermal.read()
    assert t.soc_temp_c is not None and 20.0 < t.soc_temp_c < 100.0, t
    assert t.undervoltage is not None, "no rpi_volt hwmon"
    if shutil.which("vcgencmd"):
        out = subprocess.run(["vcgencmd", "measure_temp"], capture_output=True, text=True, timeout=5, check=True).stdout
        firmware = float(out.split("=")[1].split("'")[0])
        assert abs(firmware - t.soc_temp_c) < 3.0, (out, t)


def test_threads_and_camera_released_after_close(cfg: Config) -> None:
    """Opening and closing the camera ten times leaves no thread and no request behind."""
    before = threading.active_count()
    for _ in range(10):
        src = camera(cfg)
        src.read(1.0)
        src.close()
        assert src.requests_taken == src.requests_released
    time.sleep(1.0)
    assert threading.active_count() <= before + 1
