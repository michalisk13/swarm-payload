"""`python -m swarm_payload.preview --config FILE [--seconds N] [--no-detector]`: the camera, the detector,
the overlay and video out on their own, with no swarm node.

For testing the AI app before the node is involved: it opens the configured camera, runs the configured
detector (or none), draws the detections on the frame they were found in, hands the picture to video
out, and prints one status line a second and a JSON summary at the end. It needs no token and no node
API, **publishes nothing**, writes no status file and opens no listener.

What is the service's own code here: the frame sources and detectors (`make_source`, `make_detector`),
`CameraStage` and `DetectorStage` with their reopen and backoff rules, the `FrameQueue`, `Health` and
`Metrics`. The detector stage runs unchanged: its sightings go to a counter where the Publisher would
be, and the configured detector is wrapped so that each frame's detections are seen with their frame.
The picture is made by `videofeed.py`, the module the service uses for its own video out (the same tap on
the detector, the same three checks that decide which detections are drawn, the same overlay and
hand-off). What is repeated from the service: the worker loop (app.App._loop, without the watchdog beats).

Exit status: 0 after a run that showed frames, 1 when a worker would not stop or the camera could not
be closed, 2 for a bad configuration, 3 when the camera never delivered a frame (one line on stderr
says why).
"""

from __future__ import annotations

import argparse
import json
import logging
import signal
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, TextIO

from . import logs
from .cameras import make_source
from .config import Config, ConfigError, load
from .detectors import make_detector
from .framequeue import FrameQueue
from .health import Health
from .logs import log
from .metrics import Metrics
from .model import Detection, Detector, Frame, FrameSource, Sighting
from .pipeline import READ_TIMEOUT_S, CameraStage, DetectorStage
from .streamhealth import StreamHealth
from .videofeed import DetectorTap, FrameSink, VideoFeed
from .videoout import VideoOut

LOG = logging.getLogger("swarm_payload.preview")
NS = 1_000_000_000
JOIN_TIMEOUT_S = 5.0
FIRST_FRAME_TIMEOUT_S = 15.0
STAGES = ("capture_to_detector_in_ms", "detector_ms", "overlay_ms", "handoff_ms")
EXIT_OK, EXIT_UNCLEAN, EXIT_CONFIG, EXIT_NO_FRAME = 0, 1, 2, 3


class _Counted:
    """Stands where the Publisher is: the preview publishes nothing, it counts what would be offered."""

    def __init__(self) -> None:
        self.offered = 0

    def offer(self, s: Sighting) -> None:
        self.offered += 1


class Preview:
    def __init__(self, cfg: Config, *, detector_on: bool = True, source: FrameSource | None = None,
                 detector: Detector | None = None, video: FrameSink | None = None,
                 now_ns: Callable[[], int] = time.monotonic_ns, out: TextIO | None = None) -> None:
        self.cfg, self.now_ns, self.detector_on = cfg, now_ns, detector_on
        self.out = out if out is not None else sys.stdout
        self.stop = threading.Event()
        self.health = Health(lambda: now_ns() / 1e9)
        self.metrics = Metrics()
        self.queue = FrameQueue(cfg.pipeline.queue_size)
        self.counted = _Counted()
        self.stream = StreamHealth(cfg.camera.blind, self.health, now_ns)
        self.camera = CameraStage(source or make_source(cfg.camera), self.queue, self.health, self.stop, now_ns,
                                  cfg.camera.fps, self.metrics, self.stream)
        self.detector: DetectorStage | None = None
        if detector_on:
            tap = DetectorTap(detector or make_detector(cfg.detector), self._show, now_ns)
            self.detector = DetectorStage(tap, cfg, self.queue, self.counted, self.health, self.stop, now_ns,
                                          self.metrics)
        if video is None and cfg.video_out.enabled:
            video = VideoOut(cfg.video_out, cfg.camera.width, cfg.camera.height, now_ns=now_ns)
        self.video = video
        self.feed = VideoFeed(cfg, video, self.health, now_ns)
        self.threads: dict[str, threading.Thread] = {}
        self._lock = threading.Lock()  # guards everything below (the detector thread and the main thread)
        self._window = dict.fromkeys(STAGES, 0.0)
        self._window_n = 0
        self._window_detections = 0
        self.shown = 0
        self.detections_drawn = 0
        self.detections_not_reported = 0  # found by the model, but not ones the service would report
        self._detector_fps = 0.0
        self._tick_ns = 0
        self._tick_counts = (0, 0)

    # ---- one frame: draw and hand over (videofeed.py, as the service does) --------------------------

    def _show(self, frame: Frame, detections: list[Detection], looked: bool, start_ns: int, done_ns: int) -> None:
        shown = self.feed.show(frame, detections, looked, f"{self._detector_fps:.0f} fps" if looked else "")
        values = ((start_ns - frame.capture_mono_ns) / 1e6, (done_ns - start_ns) / 1e6 if looked else 0.0,
                  shown.overlay_ms, shown.handoff_ms)
        with self._lock:
            self.shown += 1
            self.detections_drawn += shown.kept
            self.detections_not_reported += shown.extra
            for name, value in zip(STAGES, values, strict=True):
                self.metrics.observe(name, value)
                self._window[name] += value
            self._window_n += 1
            self._window_detections += shown.kept

    # ---- the workers -------------------------------------------------------------------------------

    def detector_step(self) -> None:
        stage = self.detector
        if stage is not None:
            stage.step()
            if stage.is_open:
                return
        # No detector (asked for, or it will not open): the picture still goes out, marked NO DETECTOR.
        frame = self.queue.get(READ_TIMEOUT_S if stage is None else 0.0)
        if frame is not None:
            now = self.now_ns()
            self._show(frame, [], False, now, now)

    def _loop(self, name: str, step: Callable[[], None], close: Callable[[], None] | None) -> None:
        try:
            while not self.stop.is_set():
                try:
                    step()
                except Exception:
                    LOG.exception("worker-error", extra={"fields": {"worker": name}})
                    self.health.count(f"worker-errors:{name}")
                    self.stop.wait(1.0)
        finally:
            if close is not None:
                close()  # on this thread: the device was opened here

    def start(self) -> None:
        if self.video is not None:
            self.video.start()
        workers: dict[str, tuple[Callable[[], None], Callable[[], None] | None]] = {
            "camera": (self.camera.step, self.camera.close),
            "detector": (self.detector_step, self.detector.close if self.detector is not None else None),
        }
        for name, (step, close) in workers.items():
            self.threads[name] = threading.Thread(target=self._loop, args=(name, step, close), name=name)
            self.threads[name].start()

    # ---- the status line and the summary -----------------------------------------------------------

    def tick(self, elapsed_s: float) -> str:
        """The status line for the time since the last tick; also repeats a picture that went quiet."""
        now = self.now_ns()
        frames, detected = self.health.counters["frames"], self.health.counters["frames-detected"]
        span = max(1e-9, (now - self._tick_ns) / NS) if self._tick_ns else max(1e-9, elapsed_s)
        camera_fps = (frames - self._tick_counts[0]) / span
        detector_fps = (detected - self._tick_counts[1]) / span
        self._tick_ns, self._tick_counts = now, (frames, detected)
        with self._lock:
            self._detector_fps = detector_fps
            n = self._window_n
            means = {name: (self._window[name] / n if n else 0.0) for name in STAGES}
            detections = self._window_detections
            self._window, self._window_n, self._window_detections = dict.fromkeys(STAGES, 0.0), 0, 0
        # The camera or the detector went quiet: the last picture again, with its age as it is now, so
        # the viewer sees STALE and not a frozen picture that looks live.
        self.feed.repeat_if_quiet(f"{detector_fps:.0f} fps")
        video = self.video.stats() if self.video is not None else {}
        return (f"preview t={elapsed_s:4.0f}s cam {camera_fps:.1f} fps det {detector_fps:.1f} fps "
                f"detections {detections} drops {video.get('dropped', 0)} enc-restarts {video.get('restarts', 0)} "
                f"| ms capture>det-in {means['capture_to_detector_in_ms']:.1f} detector {means['detector_ms']:.1f} "
                f"overlay {means['overlay_ms']:.2f} hand-off {means['handoff_ms']:.3f}")

    def summary(self, elapsed_s: float, reason: str) -> dict[str, Any]:
        snap = self.health.snapshot()
        counters = snap["counters"]
        latency = {name: h for name, h in self.metrics.snapshot().items() if name in STAGES or name in (
            "capture_to_receipt_ms", "queue_wait_ms")}
        for h in latency.values():
            h.pop("buckets_ms", None)
        rtsp = self.cfg.camera.rtsp if self.cfg.camera.backend == "rtsp" else None
        return {
            "seconds": round(elapsed_s, 3),
            "ended": reason,
            "camera": {"backend": self.cfg.camera.backend, "frames": counters.get("frames", 0),
                       "fps": round(counters.get("frames", 0) / elapsed_s, 2) if elapsed_s > 0 else 0.0,
                       "queue_dropped_oldest": self.queue.dropped_oldest,
                       "source": getattr(self.camera.source, "stats", None),
                       "stream": self.stream.status(),
                       # For an RTSP camera the capture time is the arrival minus this declared number, so
                       # capture_to_detector_in_ms contains it: it is a setting, not a measurement.
                       "declared_latency_ms": rtsp.latency_ms if rtsp is not None else None},
            "detector": {"backend": self.cfg.detector.backend if self.detector_on else None,
                         "frames": counters.get("frames-detected", 0),
                         "fps": round(counters.get("frames-detected", 0) / elapsed_s, 2) if elapsed_s > 0 else 0.0,
                         "errors": counters.get("detector-errors", 0),
                         "open_failures": counters.get("detector-open-failed", 0),
                         "detections_drawn": self.detections_drawn,
                         "detections_not_reported": self.detections_not_reported,
                         "sightings_not_published": self.counted.offered},
            "frames_shown": self.shown,
            "video_out": self.video.stats() if self.video is not None else None,
            "latency_ms": latency,
            "reasons": snap["reasons"],
            "counters": counters,
        }

    # ---- running -----------------------------------------------------------------------------------

    def run(self, seconds: float | None = None, first_frame_timeout_s: float = FIRST_FRAME_TIMEOUT_S) -> int:
        self.start()
        begin = self.now_ns()
        next_tick_s = 1.0
        reason = "stopped"
        try:
            while not self.stop.wait(0.05):
                elapsed = (self.now_ns() - begin) / NS
                if not self.health.counters["frames"] and elapsed >= first_frame_timeout_s:
                    reason = "no-frame"
                    break
                if seconds is not None and elapsed >= seconds:
                    reason = "time"
                    break
                if elapsed >= next_tick_s:
                    next_tick_s = float(int(elapsed)) + 1.0
                    print(self.tick(elapsed), file=self.out, flush=True)
        finally:
            clean = self.shutdown()
        elapsed = (self.now_ns() - begin) / NS
        frames = self.health.counters["frames"]
        code = EXIT_OK if clean else EXIT_UNCLEAN
        if not frames:
            code = EXIT_NO_FRAME
            why = self.health.snapshot()["reasons"]
            detail = "; ".join(f"{k}: {v}" for k, v in why.items() if k.startswith("camera")) or "no fault reported"
            print(f"swarm-payload preview: no frame from the camera ({self.cfg.camera.backend}) in "
                  f"{elapsed:.1f} s: {detail}", file=sys.stderr)
        print(json.dumps({**self.summary(elapsed, reason), "exit": code}, sort_keys=True, default=str),
              file=self.out, flush=True)
        return code

    def shutdown(self) -> bool:
        self.stop.set()
        clean = True
        for name, thread in self.threads.items():
            thread.join(timeout=JOIN_TIMEOUT_S)
            if thread.is_alive():
                clean = False
                log(LOG, logging.ERROR, "worker-did-not-stop", worker=name)
        if self.video is not None and not self.video.close():
            clean = False
        return clean and not self.camera.wedged


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="swarm-payload-preview",
        description="Camera, detector, overlay and video out with no swarm node (publishes nothing)")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=None, help="stop after this long (default: until Ctrl-C)")
    parser.add_argument("--no-detector", action="store_true", help="the camera's picture only, marked NO DETECTOR")
    parser.add_argument("--first-frame-timeout", type=float, default=FIRST_FRAME_TIMEOUT_S, metavar="S",
                        help="exit 3 when the camera has delivered no frame after this long (default %(default)s)")
    args = parser.parse_args(argv)
    if (args.seconds is not None and not 0 < args.seconds <= 86400) or not 0 < args.first_frame_timeout <= 600:
        print("swarm-payload preview: --seconds must be within 0..86400 and --first-frame-timeout within 0..600",
              file=sys.stderr)
        return EXIT_CONFIG
    try:
        cfg = load(args.config)  # the configuration only: the node's token is neither read nor needed
    except ConfigError as error:
        print(f"swarm-payload preview: {error}", file=sys.stderr)
        return EXIT_CONFIG
    logs.setup(cfg.log_level)
    try:
        preview = Preview(cfg, detector_on=not args.no_detector)
    except (ImportError, OSError, ValueError) as error:  # a backend that cannot even be constructed
        print(f"swarm-payload preview: {type(error).__name__}: {error}", file=sys.stderr)
        return EXIT_CONFIG
    signal.signal(signal.SIGTERM, lambda *_: preview.stop.set())
    signal.signal(signal.SIGINT, lambda *_: preview.stop.set())
    return preview.run(args.seconds, args.first_frame_timeout)


if __name__ == "__main__":
    raise SystemExit(main())
