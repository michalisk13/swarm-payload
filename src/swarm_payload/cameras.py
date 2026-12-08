"""Frame sources: picamera2 (the Pi's cameras), a video file, and synthetic frames.

Pixels are H x W x 3 uint8 in B, G, R order on every real source: picamera2's "RGB888" is B,G,R in
memory, as OpenCV's frames are. Getting the order wrong does not raise; it swaps red and blue, which on
a colour-target model swaps classes, so it is fixed here once and the detector converts.
"""

from __future__ import annotations

import itertools
import logging
import time
from collections.abc import Callable
from typing import Any

from .config import CameraConfig
from .logs import log
from .model import Frame, FrameSource

LOG = logging.getLogger("swarm_payload.camera")
# A sensor stamp further than this from the arrival time is not trusted as CLOCK_MONOTONIC.
MAX_SENSOR_SKEW_NS = 2_000_000_000


class _Paced:
    """Paces a source at `fps` on the monotonic clock without drifting (next = previous + period)."""

    def __init__(self, fps: float, now_ns: Callable[[], int], sleep: Callable[[float], None]) -> None:
        self.period_ns = int(1e9 / fps)
        self.now_ns, self.sleep = now_ns, sleep
        self.next_ns = 0

    def wait(self, timeout_s: float) -> bool:
        now = self.now_ns()
        if self.next_ns == 0 or now - self.next_ns > self.period_ns:
            self.next_ns = now  # first frame, or we fell behind: do not burst to catch up
        delay = (self.next_ns - now) / 1e9
        if delay > timeout_s:
            self.sleep(timeout_s)
            return False
        if delay > 0:
            self.sleep(delay)
        self.next_ns += self.period_ns
        return True


class SyntheticSource:
    """Blank frames at a steady rate, stamped with the monotonic clock at "capture" (for tests and the
    conformance run; pair it with the mock detector)."""

    name = "synthetic"

    def __init__(self, cfg: CameraConfig, now_ns: Callable[[], int] = time.monotonic_ns,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.cfg, self.now_ns = cfg, now_ns
        self._pace = _Paced(cfg.fps, now_ns, sleep)
        self._seq = itertools.count(1)
        self._open = False

    def open(self) -> None:
        self._open = True

    def read(self, timeout_s: float) -> Frame | None:
        if not self._open:
            raise RuntimeError("synthetic source is closed")
        if not self._pace.wait(timeout_s):
            return None
        t = self.now_ns()
        return Frame(next(self._seq), t, t, "frame_start", self.cfg.width, self.cfg.height, None)

    def close(self) -> None:
        self._open = False


class VideoFileSource:
    """A recorded video replayed at the configured rate. The file has no capture clock of ours, so
    frames are stamped on arrival (basis "arrival": the node widens the timing sigma for it)."""

    name = "video"

    def __init__(self, cfg: CameraConfig, now_ns: Callable[[], int] = time.monotonic_ns,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.cfg, self.now_ns = cfg, now_ns
        self._pace = _Paced(cfg.fps, now_ns, sleep)
        self._seq = itertools.count(1)
        self._cap: Any = None

    def open(self) -> None:
        import cv2  # noqa: PLC0415  (Raspberry Pi OS python3-opencv; only this backend needs it)

        self._cap = cv2.VideoCapture(str(self.cfg.video_path))
        if not self._cap.isOpened():
            self.close()
            raise RuntimeError(f"cannot open video {self.cfg.video_path}")

    def read(self, timeout_s: float) -> Frame | None:
        if self._cap is None:
            raise RuntimeError("video source is closed")
        if not self._pace.wait(timeout_s):
            return None
        ok, image = self._cap.read()
        if not ok and self.cfg.loop:
            self._cap.set(1, 0)  # cv2.CAP_PROP_POS_FRAMES
            ok, image = self._cap.read()
        if not ok:
            raise EOFError(f"end of video {self.cfg.video_path}")
        t = self.now_ns()
        height, width = image.shape[:2]
        return Frame(next(self._seq), t, t, "arrival", int(width), int(height), image)

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class CameraSelectionError(RuntimeError):
    """The configured camera is absent, ambiguous, or one the detector must never open."""


def select_camera(infos: list[dict[str, Any]], cfg: CameraConfig) -> int:
    """The picamera2 camera number of the configured camera, chosen from `Picamera2.global_camera_info()`
    by libcamera's stable camera Id or by sensor model, never by position in the list. Refuses (rather
    than falling back to another camera) when the camera is absent, the model matches several, or the
    match is a forbidden camera: the downward OV9281 is the visual odometry's, and a detector holding it
    would starve the VIO of its frames."""
    forbidden = {m.lower() for m in cfg.forbidden_models}
    seen = [f"{i.get('Model')} ({i.get('Id')})" for i in infos]
    if cfg.sensor_id is not None:
        matches = [i for i in infos if i.get("Id") == cfg.sensor_id]
        wanted = f"camera Id {cfg.sensor_id!r}"
    else:
        matches = [i for i in infos if str(i.get("Model", "")).lower() == (cfg.sensor_model or "").lower()]
        wanted = f"sensor model {cfg.sensor_model!r}"
    if not matches:
        raise CameraSelectionError(f"{wanted} not found; cameras present: {', '.join(seen) or 'none'}")
    if len(matches) > 1:
        raise CameraSelectionError(f"{wanted} matches {len(matches)} cameras: configure sensor_id instead")
    info = matches[0]
    if str(info.get("Model", "")).lower() in forbidden or info.get("Id") in cfg.forbidden_ids:
        raise CameraSelectionError(f"{wanted} is {info.get('Model')} ({info.get('Id')}), a camera the "
                                   "detector must never open (the downward VIO camera)")
    num = info.get("Num", infos.index(info))
    if not isinstance(num, int):
        raise CameraSelectionError(f"{wanted}: libcamera gave no camera number")
    return num


def camera_infos() -> list[dict[str, Any]]:
    from picamera2 import Picamera2  # noqa: PLC0415  (Raspberry Pi OS python3-picamera2)

    infos = [dict(i) for i in Picamera2.global_camera_info() or []]
    for n, info in enumerate(infos):
        info.setdefault("Num", n)
    return infos


class Picamera2Source:
    """A Pi camera through picamera2 (libcamera). The capture time is the frame's SensorTimestamp
    (libcamera stamps the frame start on CLOCK_MONOTONIC, the clock API v2 maps), so the node pairs the
    detection with its pose at the instant the frame was exposed, not when we got around to it."""

    name = "picamera2"

    def __init__(self, cfg: CameraConfig, now_ns: Callable[[], int] = time.monotonic_ns) -> None:
        self.cfg, self.now_ns = cfg, now_ns
        self._cam: Any = None
        self._seq = itertools.count(1)
        self.unstamped = 0  # frames whose sensor stamp was missing or implausible (arrival used)

    def open(self) -> None:
        from picamera2 import Picamera2  # noqa: PLC0415  (Raspberry Pi OS python3-picamera2)

        num = select_camera(camera_infos(), self.cfg)  # re-checked at every (re)open
        try:
            self._cam = Picamera2(num)
            frame_us = int(1e6 / self.cfg.fps)
            config = self._cam.create_video_configuration(
                main={"size": (self.cfg.width, self.cfg.height), "format": "RGB888"},
                controls={"FrameDurationLimits": (frame_us, frame_us)},
                buffer_count=4,
            )
            self._cam.configure(config)
            self._cam.start()
            log(LOG, logging.INFO, "camera-open", num=num, model=self._cam.camera_properties.get("Model"),
                size=[self.cfg.width, self.cfg.height], fps=self.cfg.fps)
        except BaseException:
            self.close()  # a half-opened camera holds the device: the next open would fail "busy"
            raise

    def read(self, timeout_s: float) -> Frame | None:
        if self._cam is None:
            raise RuntimeError("camera is closed")
        # Asynchronous request plus a bounded wait: a camera that stops delivering must not block this
        # thread past the stop flag or the hang watchdog's view of it.
        job = self._cam.capture_request(wait=False)
        try:
            request = self._cam.wait(job, timeout=timeout_s)
        except TimeoutError:
            return None
        if request is None:
            return None
        try:
            metadata = request.get_metadata()
            image = request.make_array("main").copy()
        finally:
            request.release()  # an unreleased request starves the camera of buffers
        arrival = self.now_ns()
        stamp = metadata.get("SensorTimestamp")
        if not isinstance(stamp, int) or not 0 <= arrival - stamp <= MAX_SENSOR_SKEW_NS:
            self.unstamped += 1
            return Frame(next(self._seq), arrival, arrival, "arrival", image.shape[1], image.shape[0], image)
        return Frame(next(self._seq), stamp, arrival, "frame_start", image.shape[1], image.shape[0], image)

    def close(self) -> None:
        cam, self._cam = self._cam, None
        if cam is not None:
            for step in (cam.stop, cam.close):
                try:
                    step()
                except Exception as error:  # closing must release what it can, whatever failed first
                    log(LOG, logging.WARNING, "camera-close-error", step=step.__name__, error=str(error))


def make_source(cfg: CameraConfig) -> FrameSource:
    if cfg.backend == "picamera2":
        return Picamera2Source(cfg)
    if cfg.backend == "video":
        return VideoFileSource(cfg)
    return SyntheticSource(cfg)
