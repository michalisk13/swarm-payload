"""Frame sources: picamera2 (the Pi's cameras), an RTSP stream (an Ethernet camera), a video file, and
synthetic frames.

Pixels are H x W x 3 uint8 in B, G, R order on every real source: picamera2's "RGB888" is B,G,R in
memory, as OpenCV's frames are (the video file and the RTSP stream). Getting the order wrong does not
raise; it swaps red and blue, which on a colour-target model swaps classes, so it is fixed here once and
the detector converts.
"""

from __future__ import annotations

import itertools
import logging
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .config import CameraConfig, RtspConfig
from .logs import log
from .model import CaptureBasis, Frame, FrameSource
from .streamclock import LATE_MS, MIN_S, StreamClock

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


# --- RTSP (an Ethernet camera: the SIYI A8 mini) ----------------------------------------------------

FFMPEG_OPTIONS_ENV = "OPENCV_FFMPEG_CAPTURE_OPTIONS"
# How long close() waits for the reader thread. A reader inside a blocking cv2 call cannot be interrupted
# from Python; it is then abandoned (a daemon thread that releases its own capture when the call returns)
# so that close() stays inside app.JOIN_TIMEOUT_S (5 s) and the unit's TimeoutStopSec.
RTSP_CLOSE_TIMEOUT_S = 2.0
# Abandoned readers still alive at one time. Each holds a thread, a socket and a decoder: past this the
# stream is not reopened again in this process (CameraCloseTimeout: the app exits 1 and systemd restarts it).
MAX_ABANDONED_READERS = 2
# Consecutive failed reads that end a stream. One failed read is not yet a lost stream, but a capture that
# keeps failing must be reopened, not polled for ever.
READ_FAILURE_LIMIT = 5
READ_RETRY_S = 0.02  # the pause after a failed read, so a dead capture is never spun on
# Decoder threads for the FFmpeg backend. OpenCV's default is one per core, and FFmpeg then decodes
# frame-threaded: a picture is returned only when `threads - 1` later ones have been handed in. On the Pi 5
# (4 cores) that was 3 pictures: measured on drone 1 on 2026-12-15, the same picture arrived 112 ms later
# (p5 105, p95 120; 426 of 426 pictures matched) than with one thread. One thread decodes 1280x720 H.265
# in about a quarter of a core, so nothing is lost. Only an open parameter sets it: a `threads` entry in
# OPENCV_FFMPEG_CAPTURE_OPTIONS goes to the demuxer and is ignored.
DECODER_THREADS = 1
# While the stream clock is not known (not enough frames since the open, or since the timestamps stepped, wrapped or
# were re-set), a frame is DROPPED rather than timed from its arrival: a frame that came seconds late would be taken for
# one captured 132 ms ago, and in a turn that puts its ray tens of degrees off (a defensive guard: none seen in the
# payload's own arrivals). Past this long without a clock the
# stream's timestamps are taken as unusable (a camera that does not tick evenly) and frames keep their arrival times
# and the wider sigma, counted, as before the clock existed.
UNSURE_DROP_S = 1.8  # at least: below the camera stage's 2 s stall, and more than the clock's 25 frames at 25 fps
CAP_PROP_POS_MSEC = 0  # cv2's number: the stream timestamp of the frame last read, on both backends


@dataclass
class _ClockState:
    """What the reader remembers between frames about how long the stream clock has been unknown."""

    unsure_ns: int
    unsure_since: int | None = None
    unusable: bool = False


class RtspStalled(TimeoutError):
    """The stream is open but no frame was decoded for `stall_timeout_s`."""


def ffmpeg_capture_options(cfg: RtspConfig) -> str:
    """The value of OPENCV_FFMPEG_CAPTURE_OPTIONS for a low-delay RTSP read: `key;value` pairs joined by
    `|` (OpenCV's syntax), handed to FFmpeg's demuxer when the capture opens.

    `timeout` is the RTSP demuxer's socket I/O timeout in microseconds in FFmpeg 5 and later (it replaced
    `stimeout`; in FFmpeg 4 `timeout` meant something else). It bounds a connect and a read on a camera
    that went away."""
    return "|".join((
        f"rtsp_transport;{cfg.transport}",
        "fflags;nobuffer",  # no demuxer-side buffering of packets before decode
        # Kept for FFmpeg builds that read it, but OpenCV 4.10 hands these options to the demuxer only, so
        # this one never reaches the decoder: the decoder's delay is set in open_cv_capture (DECODER_THREADS).
        "flags;low_delay",
        f"timeout;{round(cfg.open_timeout_s * 1e6)}",
    ))


def gstreamer_pipeline(cfg: RtspConfig) -> str:
    """The GStreamer description OpenCV opens for `transport_api: gstreamer`: software decode, no jitter
    buffer (latency=0), and an appsink that keeps one buffer and drops the rest, in BGR.

    `gstreamer_pipeline` in the config replaces all of it (the hook for hardware decode, which is not
    built here because it has not been tried on the Pi)."""
    if cfg.gstreamer_pipeline is not None:
        return cfg.gstreamer_pipeline
    depay, parse, decode = {"h264": ("rtph264depay", "h264parse", "avdec_h264"),
                            "h265": ("rtph265depay", "h265parse", "avdec_h265")}[cfg.codec]
    # buffer-mode=none: picture times straight from the camera's RTP timestamps. The default mode also corrects
    # them for clock skew, in steps of 2-5 ms that restart the stream clock (A8, 2026-12-16, side by side for
    # 270 s: 6 steps and 1 picture lost, against none and none). streamclock.py follows the skew itself.
    return (f"rtspsrc location={cfg.url} protocols={cfg.transport} latency=0 buffer-mode=none ! "
            f"{depay} ! {parse} ! {decode} ! videoconvert ! "
            "video/x-raw,format=BGR ! appsink drop=true max-buffers=1 sync=false")


def open_cv_capture(target: str, api: str, timeout_ms: int) -> Any:
    """`cv2.VideoCapture` on the chosen OpenCV backend. With FFmpeg, OpenCV's own open and read timeouts
    are set too where this OpenCV has them (its interrupt callback: independent of FFmpeg's option names)."""
    import cv2  # noqa: PLC0415  (Raspberry Pi OS python3-opencv; only the video and rtsp backends need it)

    if api == "gstreamer":
        return cv2.VideoCapture(target, cv2.CAP_GSTREAMER)
    params: list[int] = []
    threads_prop = getattr(cv2, "CAP_PROP_N_THREADS", None)
    if threads_prop is not None:
        params += [threads_prop, DECODER_THREADS]
    open_prop = getattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC", None)
    read_prop = getattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC", None)
    if open_prop is not None and read_prop is not None:
        params += [open_prop, timeout_ms, read_prop, timeout_ms]
    return cv2.VideoCapture(target, cv2.CAP_FFMPEG, params) if params else cv2.VideoCapture(target, cv2.CAP_FFMPEG)


class _RtspSession:
    """One open of the stream: its reader thread and that thread's stop flag. A reader only ever writes
    into the source while its own session is the current one, so an abandoned reader that wakes up late
    cannot hand an old frame to a newer open."""

    def __init__(self) -> None:
        self.stop = threading.Event()
        self.opened = threading.Event()  # the open attempt finished (see open_error)
        self.open_error: Exception | None = None
        self.thread: threading.Thread | None = None


class RtspSource:
    """An RTSP camera through `cv2.VideoCapture` (FFmpeg or GStreamer), one frame in flight.

    - **Newest frame only.** cv2.VideoCapture queues decoded frames internally, so a consumer slower than
      the stream falls seconds behind. A reader thread therefore reads as fast as frames come and keeps
      only the newest in a one-frame slot (an unread frame is overwritten and counted); `read` hands on
      the newest frame not yet returned, and drops (and counts) one older than `max_frame_age_ms`.
    - **Capture time.** The arrival time (the monotonic clock, when the decoded frame came out of cv2)
      minus the declared, measured `latency_ms`. With `stream_clock_sigma_ms` set, the arrival is first
      freed of its jitter with the stream's own timestamps (streamclock.StreamClock) and that sigma is
      sent; a frame whose timestamp cannot be used falls back to its own arrival and the wider sigma,
      and is counted. It is sent with basis "arrival" (API v2's name for a time taken from the arrival; the
      node uses the basis only for its default sigma) and the declared `latency_sigma_ms` as an explicit
      sigma, so no API change is needed.
    - **Faults use the camera stage's one mechanism** (pipeline.CameraStage): `open` raises when the
      stream does not open within `open_timeout_s`; `read` raises when the reader ended (read errors, a
      frame of the wrong size) or no frame was decoded for `stall_timeout_s` (RtspStalled). The stage
      then closes the source, degrades readiness and reopens it after 1, 2, 4 ... 30 s. Nothing here
      retries on its own.
    - **Bounded close.** Every cv2 call is made on the reader thread, which may block inside one. `close`
      waits RTSP_CLOSE_TIMEOUT_S and then abandons the thread (see MAX_ABANDONED_READERS).
    - Frames must be `height` x `width` x 3 uint8, as configured: another size is refused, never resized
      (the declared intrinsics are for the configured size) and never guessed.
    """

    name = "rtsp"

    def __init__(self, cfg: CameraConfig, now_ns: Callable[[], int] = time.monotonic_ns,
                 sleep: Callable[[float], None] = time.sleep,
                 capture_factory: Callable[[str, str, int], Any] = open_cv_capture) -> None:
        if cfg.rtsp is None:
            raise ValueError("the rtsp backend needs camera.rtsp")
        self.cfg, self.rtsp, self.now_ns, self.sleep = cfg, cfg.rtsp, now_ns, sleep
        self._factory = capture_factory
        self._latency_ns = round(self.rtsp.latency_ms * 1e6)
        self._sigma_us = round(self.rtsp.latency_sigma_ms * 1e3)
        self._max_age_ns = round(self.rtsp.max_frame_age_ms * 1e6)
        self._stall_ns = round(self.rtsp.stall_timeout_s * 1e9)
        self._seq = itertools.count(1)
        self._cond = threading.Condition()  # guards everything below
        self._session: _RtspSession | None = None
        # The newest decoded frame not yet handed on, its arrival, and its capture time from the stream's clock
        self._slot: tuple[Any, int, int | None] | None = None
        self._error: Exception | None = None  # why the current session's reader ended
        self._last_arrival_ns = 0
        self._abandoned: list[threading.Thread] = []
        self.decoded = 0  # frames the reader decoded
        self.overwritten = 0  # decoded frames replaced by a newer one before the consumer took them
        self.stale_dropped = 0  # frames older than max_frame_age_ms when handed on
        self.read_failures = 0  # reads that returned no frame
        self.readers_abandoned = 0  # reader threads close() could not wait for
        self.stream_clock_fallbacks = 0  # frames stamped from their arrival although the stream clock is on
        self.stream_clock_steps = 0  # times the stream's timestamps stepped and the offset was started again
        self.stream_clock_dropped = 0  # frames dropped while the stream clock was not known (UNSURE_DROP_S)
        self.stream_clock_late = 0  # frames that arrived 100 ms or more behind their typical arrival, timed true
        self.stream_clock_unusable = False  # the clock stayed unknown past UNSURE_DROP_S: arrival times are in use

    @property
    def stats(self) -> dict[str, int]:
        """The source's counters, for the status file."""
        with self._cond:
            stats = {"decoded": self.decoded, "overwritten": self.overwritten, "stale_dropped": self.stale_dropped,
                     "read_failures": self.read_failures, "readers_abandoned": self.readers_abandoned}
            if self.rtsp.stream_clock_sigma_ms is not None:
                stats |= {"stream_clock_fallbacks": self.stream_clock_fallbacks,
                          "stream_clock_steps": self.stream_clock_steps,
                          "stream_clock_dropped": self.stream_clock_dropped,
                          "stream_clock_late": self.stream_clock_late,
                          "stream_clock_unusable": int(self.stream_clock_unusable)}
            return stats

    def _scrub(self, error: BaseException) -> str:
        """An error's text with the URL's credentials removed."""
        return f"{type(error).__name__}: {error}".replace(self.rtsp.url, self.rtsp.safe_url)

    def open(self) -> None:
        self.close()  # an open on an open source starts again; a no-op when closed
        session = _RtspSession()
        session.thread = threading.Thread(target=self._run, args=(session,), name="rtsp-reader", daemon=True)
        with self._cond:
            self._session, self._slot, self._error = session, None, None
        session.thread.start()
        if not session.opened.wait(self.rtsp.open_timeout_s):
            self.close()  # abandons the reader stuck in the open
            raise TimeoutError(f"{self.rtsp.safe_url} did not open within {self.rtsp.open_timeout_s:g} s")
        if session.open_error is not None:
            self.close()
            raise RuntimeError(f"cannot open {self.rtsp.safe_url}: {self._scrub(session.open_error)}")
        with self._cond:
            self._last_arrival_ns = self.now_ns()  # the stall time counts from the open
        log(LOG, logging.INFO, "camera-open", backend="rtsp", url=self.rtsp.safe_url, api=self.rtsp.transport_api,
            transport=self.rtsp.transport, codec=self.rtsp.codec, size=[self.cfg.width, self.cfg.height],
            latency_ms=self.rtsp.latency_ms, latency_sigma_ms=self.rtsp.latency_sigma_ms)

    def _open_capture(self) -> Any:
        timeout_ms = round(self.rtsp.open_timeout_s * 1000)
        if self.rtsp.transport_api == "gstreamer":
            return self._factory(gstreamer_pipeline(self.rtsp), "gstreamer", timeout_ms)
        # OpenCV reads this variable when a capture opens, and it is process-wide: it is set (never
        # setdefault: a value left by anything else would silently replace the configured transport and
        # timeout) immediately before the open, on the thread that opens. This process opens one RTSP
        # stream; a second FFmpeg capture opened elsewhere in the process would inherit these options.
        os.environ[FFMPEG_OPTIONS_ENV] = ffmpeg_capture_options(self.rtsp)
        return self._factory(self.rtsp.url, "ffmpeg", timeout_ms)

    def _run(self, session: _RtspSession) -> None:
        """The reader thread: open, then read until stopped or failed, then release (all cv2 calls here)."""
        cap: Any = None
        try:
            try:
                cap = self._open_capture()
                if not cap.isOpened():
                    raise RuntimeError("the stream did not open")
            except Exception as error:
                session.open_error = error
                return
            finally:
                session.opened.set()
            self._read_loop(cap, session)
        except Exception as error:
            with self._cond:
                if self._session is session:
                    self._error = error
                    self._cond.notify_all()
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception as error:
                    log(LOG, logging.WARNING, "camera-close-error", step="release", error=self._scrub(error))

    def _stamp(self, clock: StreamClock, pts_ms: float, arrival: int,
               state: _ClockState) -> tuple[int | None, int, bool] | None:
        """(capture time, steps of the clock, late) of a frame by the stream clock, or None to drop it: while the clock
        is not known (UNSURE_DROP_S) a frame is not timed from its arrival."""
        before = clock.steps
        typical = clock.typical_arrival(pts_ms, arrival)
        steps = clock.steps - before
        if typical is not None:
            state.unsure_since, state.unusable = None, False
            late = clock.late_ms >= LATE_MS
            if late:
                self._note_late(clock.late_ms)
            return typical - self._latency_ns, steps, late
        state.unsure_since = arrival if state.unsure_since is None else state.unsure_since
        # Past UNSURE_DROP_S the arrival is used only when the TIMESTAMPS are in doubt (they do not tick evenly): a
        # clock that is merely not sure yet (a lag in the first seconds keeps the on-time frames too few) goes on
        # dropping, as a camera with no on-time frames is a camera the stage should reopen.
        if arrival - state.unsure_since <= state.unsure_ns or clock.grid_run >= clock.min_frames:
            self._drop_unsure(arrival, steps)
            return None
        if not state.unusable:
            state.unusable = True
            log(LOG, logging.WARNING, "stream-clock-unusable", url=self.rtsp.safe_url,
                unsure_s=round(state.unsure_ns / 1e9, 2), action="frames keep their arrival times and the wider sigma")
        return None, steps, False

    def _note_late(self, late_ms: float) -> None:
        """A frame that arrived `late_ms` behind its typical arrival, timed by its stream timestamp: logged the first
        time and every hundredth."""
        if self.stream_clock_late % 100 == 0:
            log(LOG, logging.WARNING, "stream-late-frame", late_ms=round(late_ms),
                counted=self.stream_clock_late + 1)

    def _drop_unsure(self, arrival: int, steps: int) -> None:
        with self._cond:
            self.stream_clock_dropped += 1
            self.decoded += 1
            self.stream_clock_steps += steps
            self._last_arrival_ns = arrival  # alive: dropped on purpose, not a stall

    def _read_loop(self, cap: Any, session: _RtspSession) -> None:
        expected = (self.cfg.height, self.cfg.width, 3)
        failures = 0
        clock = StreamClock(self.cfg.fps) if self.rtsp.stream_clock_sigma_ms is not None else None  # new for each open
        state = _ClockState(round(max(UNSURE_DROP_S, MIN_S + 0.4) * 1e9))
        while not session.stop.is_set():
            ok, image = cap.read()
            arrival = self.now_ns()
            if session.stop.is_set():
                return
            if not ok or image is None:
                failures += 1
                with self._cond:
                    self.read_failures += 1
                if failures >= READ_FAILURE_LIMIT:
                    raise RuntimeError(f"{failures} reads in a row returned no frame")
                self.sleep(READ_RETRY_S)
                continue
            failures = 0
            shape, dtype = getattr(image, "shape", None), str(getattr(image, "dtype", ""))
            if shape != expected or dtype != "uint8":
                raise ValueError(f"the stream decodes to {shape} {dtype or 'unknown type'}, the configuration says "
                                 f"{expected} uint8 (camera.width, camera.height): refused, not resized")
            stamped: tuple[int | None, int, bool] | None = (None, 0, False)
            if clock is not None:
                stamped = self._stamp(clock, float(cap.get(CAP_PROP_POS_MSEC)), arrival, state)
            if stamped is None:
                continue  # dropped: not timed from the arrival, it may have come seconds after its capture
            capture, steps, late = stamped
            with self._cond:
                if self._session is not session:
                    return
                self.stream_clock_late += late
                self.stream_clock_unusable = state.unusable
                if self._slot is not None:
                    self.overwritten += 1
                self._slot = (image, arrival, capture)
                self.decoded += 1
                self.stream_clock_steps += steps
                if clock is not None and capture is None:
                    self.stream_clock_fallbacks += 1
                self._last_arrival_ns = arrival
                self._cond.notify_all()

    def read(self, timeout_s: float) -> Frame | None:
        with self._cond:
            if self._session is None:
                raise RuntimeError("rtsp source is closed")
            if self._slot is None and self._error is None:
                self._cond.wait(timeout_s)
            slot, self._slot = self._slot, None
            error, last_arrival = self._error, self._last_arrival_ns
        now = self.now_ns()
        if slot is None:
            if error is not None:
                raise RuntimeError(f"the rtsp reader stopped: {self._scrub(error)}") from error
            if now - last_arrival > self._stall_ns:
                raise RtspStalled(f"no frame from {self.rtsp.safe_url} for {(now - last_arrival) / 1e9:.1f} s "
                                  f"(stall_timeout_s {self.rtsp.stall_timeout_s:g})")
            return None
        image, arrival, capture = slot
        if now - arrival > self._max_age_ns:
            with self._cond:
                self.stale_dropped += 1
            return None
        sigma_us = self._sigma_us
        if capture is None:
            capture = arrival - self._latency_ns
        else:
            assert self.rtsp.stream_clock_sigma_ms is not None
            sigma_us = round(self.rtsp.stream_clock_sigma_ms * 1e3)
        return Frame(next(self._seq), capture, arrival, "arrival", self.cfg.width, self.cfg.height, image, 0,
                     sigma_us)

    def close(self) -> None:
        """Stop the reader and release the stream, within RTSP_CLOSE_TIMEOUT_S. A reader stuck in a cv2
        call is abandoned (logged, counted); with more than MAX_ABANDONED_READERS still alive,
        CameraCloseTimeout is raised so that the app stops and systemd restarts the process."""
        with self._cond:
            session, self._session = self._session, None
            self._slot = None
            self._cond.notify_all()
        if session is None or session.thread is None:
            return
        session.stop.set()
        session.thread.join(RTSP_CLOSE_TIMEOUT_S)
        if not session.thread.is_alive():
            return
        with self._cond:
            self.readers_abandoned += 1
            self._abandoned = [t for t in self._abandoned if t.is_alive()] + [session.thread]
            alive = len(self._abandoned)
        log(LOG, logging.WARNING, "camera-close-timeout", backend="rtsp", url=self.rtsp.safe_url,
            timeout_s=RTSP_CLOSE_TIMEOUT_S, readers_still_alive=alive,
            action="the reader is abandoned; it releases the stream when its cv2 call returns")
        if alive > MAX_ABANDONED_READERS:
            raise CameraCloseTimeout(f"{alive} rtsp readers are stuck in OpenCV calls "
                                     f"(more than {MAX_ABANDONED_READERS}): not reopening in this process")


def make_source(cfg: CameraConfig) -> FrameSource:
    if cfg.backend == "picamera2":
        return Picamera2Source(cfg)
    if cfg.backend == "rtsp":
        return RtspSource(cfg)
    if cfg.backend == "video":
        return VideoFileSource(cfg)
    return SyntheticSource(cfg)
