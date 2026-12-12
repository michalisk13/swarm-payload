"""Frame sources: picamera2 (the Pi's cameras), a video file, and synthetic frames.

Pixels are H x W x 3 uint8 in B, G, R order on every real source: picamera2's "RGB888" is B,G,R in
memory, as OpenCV's frames are. Getting the order wrong does not raise; it swaps red and blue, which on
a colour-target model swaps classes, so it is fixed here once and the detector converts.
"""

from __future__ import annotations

import itertools
import logging
import threading
import time
from collections.abc import Callable
from typing import Any

from .config import CameraConfig
from .logs import log
from .model import CaptureBasis, Frame, FrameSource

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


# The frame-start basis' 1-sigma in API v2 (swarm/apps/reports.py CAPTURE_BASES): sent explicitly with a
# mid-exposure stamp whose row term is unknown, so the node does not assume the 1 ms of a full one.
FRAME_START_SIGMA_US = 20_000
MAX_EXPOSURE_US = 1_000_000  # longer than any frame this app configures: a larger value is not trusted
# How long close() waits for a capture job that cancel_all_and_flush() could no longer cancel: that job
# has already taken its request in the camera's event loop and is signalled right after it.
DRAIN_TIMEOUT_S = 1.0
# The bound on the whole of close(). cancel_all_and_flush() takes picamera2's lock and stop() is a Job for
# the event loop, so an event loop wedged in a driver call blocks both for ever, and the camera worker
# with them. Below app.JOIN_TIMEOUT_S (5 s), so a wedge is reported by the camera stage and not as a
# worker that would not stop, and well inside the unit's TimeoutStopSec=20.
CLOSE_TIMEOUT_S = 4.0
# How long a request signalled after the drain wait is still collected and released (the loop was slow,
# not wedged). Bounded so a Job that is never signalled does not keep a thread for the process lifetime.
LATE_RELEASE_TIMEOUT_S = 60.0


class CameraCloseTimeout(RuntimeError):
    """close() did not finish within CLOSE_TIMEOUT_S: the camera's event loop is wedged and libcamera
    still holds the device, so it cannot be reopened in this process."""


def capture_time(metadata: dict[str, Any], arrival_ns: int,
                 readout_us: int | None) -> tuple[int, CaptureBasis, int, int | None]:
    """The capture time of a picamera2 frame from its own request's metadata, as
    (capture_mono_ns, basis, readout_ns, sigma_us).

    `SensorTimestamp` is the start of readout of the first row on CLOCK_MONOTONIC (rp1-cfe stamps the
    CSI frame-start interrupt; the Picamera2 manual: "the time ... that the first pixel was read out";
    picamera2's own wait_for_timestamp_ takes SensorTimestamp - 1000 * ExposureTime as the start of
    exposure, so ExposureTime is in microseconds). Each row is exposed for ExposureTime ending at its
    readout, so the first row's mid-exposure is SensorTimestamp - ExposureTime / 2 and row r's is that
    plus r's share of the readout (orchestrator docs/research/time-sync-and-timestamps.md §1.1; the few
    embedded-data lines before row 0, ~20 µs, are inside the 1 ms the node assumes).

    Fallbacks, never silent (the basis says which): no ExposureTime -> frame_start; no plausible sensor
    stamp (missing, or not within MAX_SENSOR_SKEW_NS before arrival: not CLOCK_MONOTONIC) -> arrival."""
    stamp = metadata.get("SensorTimestamp")
    if isinstance(stamp, bool) or not isinstance(stamp, int) or not 0 <= arrival_ns - stamp <= MAX_SENSOR_SKEW_NS:
        return arrival_ns, "arrival", 0, None
    exposure = metadata.get("ExposureTime")
    if isinstance(exposure, bool) or not isinstance(exposure, int) or not 0 < exposure <= MAX_EXPOSURE_US:
        return stamp, "frame_start", 0, None
    mid_first_row = stamp - exposure * 500  # E/2 in ns: E is in µs
    if readout_us is None:
        # The basis names the instant, and this is mid-exposure (of the first row). API v2 has no label for
        # "mid-exposure, row unknown" (CAPTURE_BASES: mid_exposure_row, frame_start, arrival), and
        # frame_start would name SensorTimestamp itself, E/2 later than this value; the node reads the basis
        # only for its default sigma, so the uncertainty of the unknown row goes in the explicit sigma.
        return mid_first_row, "mid_exposure_row", 0, FRAME_START_SIGMA_US
    return mid_first_row, "mid_exposure_row", readout_us * 1000, None


class Picamera2Source:
    """A Pi camera through picamera2 (libcamera), frames stamped by `capture_time`.

    The read is built on picamera2 0.3.39's job semantics (picamera2.py dispatch_functions,
    process_requests, cancel_all_and_flush; job.py):

    - `capture_request(wait=False)` appends a Job to the camera's job list and returns it. The camera's
      event loop runs it when a request completes: the Job pops that CompletedRequest, and from then on
      the request is ours to release. `wait(job, timeout)` raising TimeoutError does NOT remove the Job:
      it stays queued and later takes a request. A Job abandoned on a timeout therefore leaks one camera
      buffer each time (4 here), and a stalled camera stops for good.
    - So at most one Job is outstanding, and it is carried across reads: a read that times out keeps the
      Job and the next read waits on the same Job. Every request a Job hands back is released in a
      `finally`, so each acquired request is released exactly once.
    - close() first cancels queued Jobs (`cancel_all_and_flush`, under the camera lock: a Job either is
      still queued and gets CancelledError, or has already taken its request and is signalled at once),
      collects and releases a request the carried Job may hold, then stops the camera. Cancelling first
      also matters for stop(): it is itself a Job queued behind ours, and on a stalled camera our Job
      would never finish, so stop() would wait for ever.
    - close() is bounded (CLOSE_TIMEOUT_S): the teardown runs on a daemon thread, and an event loop wedged
      in a driver call raises CameraCloseTimeout instead of holding the camera worker (and with it the
      process exit) for ever. A Job signalled after the drain wait is collected on another daemon thread
      and its request released then (up to LATE_RELEASE_TIMEOUT_S).

    The camera is also checked after it opens: the camera libcamera opened must be the one selected
    (Model and Id from its own camera_properties, not the enumeration) and a colour sensor, and every
    frame must be height x width x 3 (RGB888, B,G,R in memory): a frame that is not is refused, never
    guessed, because a swapped channel order swaps classes on a colour-target model without any error.
    """

    name = "picamera2"

    def __init__(self, cfg: CameraConfig, now_ns: Callable[[], int] = time.monotonic_ns,
                 factory: Callable[[int], Any] | None = None,
                 infos: Callable[[], list[dict[str, Any]]] = camera_infos) -> None:
        self.cfg, self.now_ns = cfg, now_ns
        self._factory, self._infos = factory, infos
        self._cam: Any = None
        self._job: Any = None
        self._seq = itertools.count(1)
        self._last_stamp = 0
        self.unstamped = 0  # frames whose sensor stamp was missing or implausible (arrival used)
        self.repeated = 0  # requests whose SensorTimestamp did not advance (a held frame, not a new one)
        self.requests_taken = 0  # CompletedRequests handed to us...
        self.requests_released = 0  # ...and released: equal whenever the source is closed
        self._count_lock = threading.Lock()  # a late request is released on a reaper thread
        self._opened: dict[str, Any] = {}  # num and model of the open camera, for close-timeout logs

    def open(self) -> None:
        infos = self._infos()
        num = select_camera(infos, self.cfg)  # re-checked at every (re)open
        selected = next((i for i in infos if i.get("Num") == num), {})
        factory = self._factory
        if factory is None:
            from picamera2 import Picamera2  # noqa: PLC0415  (Raspberry Pi OS python3-picamera2)

            factory = Picamera2
        try:
            self._opened = {"num": num, "model": selected.get("Model")}
            self._cam = factory(num)
            props = dict(self._cam.camera_properties or {})
            model, cam_id = str(props.get("Model", "")).strip(), props.get("Id")
            if str(selected.get("Model", "")).strip().lower() != model.lower() or (
                    selected.get("Id") is not None and cam_id is not None and cam_id != selected.get("Id")):
                raise CameraSelectionError(f"asked for camera {num} ({selected.get('Model')}, {selected.get('Id')}) "
                                           f"but libcamera opened {model} ({cam_id})")
            if model.lower() in {m.lower() for m in self.cfg.forbidden_models} or cam_id in self.cfg.forbidden_ids:
                raise CameraSelectionError(f"libcamera opened {model} ({cam_id}), "
                                           "a camera the detector must never open")
            if props.get("ColorFilterArrangement") == 5:  # libcamera: 5 = MONO
                raise CameraSelectionError(f"{model} is a monochrome sensor: not the detector's colour camera")
            frame_us = int(1e6 / self.cfg.fps)
            config = self._cam.create_video_configuration(
                main={"size": (self.cfg.width, self.cfg.height), "format": "RGB888"},
                controls={"FrameDurationLimits": (frame_us, frame_us)},
                buffer_count=4,
            )
            self._cam.configure(config)
            main = (self._cam.camera_config or {}).get("main") or {}
            if main.get("format") != "RGB888" or tuple(main.get("size") or ()) != (self.cfg.width, self.cfg.height):
                raise RuntimeError(f"the camera configured {main.get('format')} {main.get('size')}, "
                                   f"not RGB888 {self.cfg.width}x{self.cfg.height}")
            self._cam.start()
            self._last_stamp = 0
            log(LOG, logging.INFO, "camera-open", num=num, model=model, id=cam_id,
                size=[self.cfg.width, self.cfg.height], fps=self.cfg.fps)
        except BaseException:
            self.close()  # a half-opened camera holds the device: the next open would fail "busy"
            raise

    def read(self, timeout_s: float) -> Frame | None:
        cam = self._cam
        if cam is None:
            raise RuntimeError("camera is closed")
        if self._job is None:
            self._job = cam.capture_request(wait=False)
        try:
            request = cam.wait(self._job, timeout=timeout_s)
        except TimeoutError:
            return None  # the Job stays outstanding; the next read waits on it, nothing is lost or leaked
        except Exception:
            self._job = None  # the Job failed or was cancelled: it holds no request
            raise
        self._job = None
        if request is None:
            return None
        self._took()
        try:
            metadata = request.get_metadata()
            image = request.make_array("main")  # already a copy (picamera2 request.py make_array)
        finally:
            self._release(request)  # an unreleased request starves the camera of buffers
        arrival = self.now_ns()
        if getattr(image, "shape", None) != (self.cfg.height, self.cfg.width, 3):
            raise ValueError(f"frame is {getattr(image, 'shape', None)}, expected "
                             f"{(self.cfg.height, self.cfg.width, 3)} (RGB888): channel order cannot be trusted")
        stamp = metadata.get("SensorTimestamp")
        if isinstance(stamp, int) and not isinstance(stamp, bool) and stamp <= self._last_stamp:
            self.repeated += 1  # not a new exposure: a held frame must look like no frame (stall detection)
            return None
        capture, basis, readout_ns, sigma_us = capture_time(metadata, arrival, self.cfg.readout_us)
        if basis == "arrival":
            self.unstamped += 1
        else:
            self._last_stamp = int(stamp)  # an int: capture_time checked it
        return Frame(next(self._seq), capture, arrival, basis, self.cfg.width, self.cfg.height, image,
                     readout_ns, sigma_us)

    def _took(self) -> None:
        with self._count_lock:
            self.requests_taken += 1

    def _release(self, request: Any) -> None:
        try:
            request.release()
        finally:
            with self._count_lock:
                self.requests_released += 1

    def close(self) -> None:
        """Release the camera, within CLOSE_TIMEOUT_S. The teardown runs on its own daemon thread so a
        wedged event loop holds only that thread: CameraCloseTimeout is raised (and logged) instead, and
        the caller ends the process for systemd to restart, the one way libcamera lets go of the device."""
        cam, self._cam = self._cam, None
        job, self._job = self._job, None
        if cam is None:
            return
        step = ["start"]  # the teardown step in progress, for the timeout log
        opened = dict(self._opened)
        teardown = threading.Thread(target=self._teardown, args=(cam, job, step, opened), name="camera-close",
                                    daemon=True)
        teardown.start()
        teardown.join(CLOSE_TIMEOUT_S)
        if teardown.is_alive():
            log(LOG, logging.ERROR, "camera-close-timeout", step=step[0], timeout_s=CLOSE_TIMEOUT_S,
                pending_job=job is not None, requests_taken=self.requests_taken,
                requests_released=self.requests_released, **opened)
            raise CameraCloseTimeout(f"camera close did not finish within {CLOSE_TIMEOUT_S} s "
                                     f"(stuck in {step[0]}): the camera's event loop is wedged")

    def _teardown(self, cam: Any, job: Any, step: list[str], opened: dict[str, Any]) -> None:
        step[0] = "cancel_all_and_flush"
        try:
            cam.cancel_all_and_flush()
        except Exception as error:
            log(LOG, logging.WARNING, "camera-close-error", step="cancel_all_and_flush", error=str(error))
        if job is not None:
            step[0] = "drain"
            try:
                request = cam.wait(job, timeout=DRAIN_TIMEOUT_S)
            except TimeoutError:
                # The Job took its request in the event loop but is not signalled yet (a slow loop). Its
                # request is ours to release whenever the signal comes, after the camera stops or not.
                threading.Thread(target=self._release_late, args=(cam, job, opened), name="camera-late-release",
                                 daemon=True).start()
                request = None
            except Exception:  # cancelled (the usual case) or failed: holds nothing
                request = None
            if request is not None:
                self._took()
                self._release(request)
        for close_step in (cam.stop, cam.close):
            step[0] = close_step.__name__
            try:
                close_step()
            except Exception as error:  # closing must release what it can, whatever failed first
                log(LOG, logging.WARNING, "camera-close-error", step=close_step.__name__, error=str(error))
        step[0] = "done"

    def _release_late(self, cam: Any, job: Any, opened: dict[str, Any]) -> None:
        try:
            request = cam.wait(job, timeout=LATE_RELEASE_TIMEOUT_S)
        except Exception as error:  # never signalled within the bound, cancelled or failed: holds nothing
            if isinstance(error, TimeoutError):
                log(LOG, logging.WARNING, "camera-late-request-abandoned", timeout_s=LATE_RELEASE_TIMEOUT_S,
                    **opened)
            return
        if request is not None:
            self._took()
            self._release(request)
            log(LOG, logging.INFO, "camera-late-request-released", **opened)


def make_source(cfg: CameraConfig) -> FrameSource:
    if cfg.backend == "picamera2":
        return Picamera2Source(cfg)
    if cfg.backend == "video":
        return VideoFileSource(cfg)
    return SyntheticSource(cfg)
