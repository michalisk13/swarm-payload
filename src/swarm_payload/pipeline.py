"""The camera and detector stages. Each owns its device: it opens it, reopens it after faults with
backoff, and closes it on its own thread at shutdown (HailoRT and libcamera objects stay on the thread
that made them).

The rule from the prototype that is kept: **the detector never crashes the pipeline.** A failing
detector is counted; a streak of failures degrades readiness and reopens the backend; a success
recovers. A camera that stops delivering is degraded after a bounded silence and then closed and
reopened, with backoff, until frames come again.

Backoff never blocks a stage for long: a stage that must wait returns after at most one read timeout,
so the worker keeps beating and the hang watchdog sees only real hangs (a call stuck in a driver).
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from typing import Protocol

from . import accelerator
from .accelerator import RecoveryClient
from .cameras import CameraCloseTimeout
from .config import Config
from .filters import COUNTERS, camera_pitch_deg, verdict
from .framequeue import FrameQueue
from .health import Health
from .logs import log
from .metrics import Metrics
from .model import Detector, FrameSource, Sighting
from .node import backoff
from .streamhealth import StreamHealth, blind_unless_seen

LOG = logging.getLogger("swarm_payload.pipeline")
NS = 1_000_000_000
READ_TIMEOUT_S = 0.5
MAX_READ_TIMEOUT_S = 2.0  # a read never blocks longer: the stop flag and the beat are checked between reads
# A camera silent this long is degraded (T6: degrade within 3 s), and this long is closed and reopened
# (T6: recover within 10 s); both stretch to whole frame periods at low frame rates so that a slow
# camera's normal gap between frames is never taken for a stall.
STALL_S = 2.0
STALL_PERIODS = 3
REOPEN_S = 5.0
REOPEN_PERIODS = 6
BACKOFF_CAP_S = 30.0
RECOVERY_POLL_S = 1.0  # how often a closed detector reads the accelerator helper's state (a 4 kB file at most)
ACCELERATOR_REASONS = ("accelerator:recovering", "accelerator:failed")


class SightingSink(Protocol):
    """Where the detector stage offers what it accepted: the Publisher in the service, a counter in the
    standalone preview (which publishes nothing)."""

    def offer(self, s: Sighting) -> None: ...


class Retry:
    """When a closed device may be opened again: doubling from `floor_s` to the cap, on the stage's clock."""

    def __init__(self, floor_s: float, now_ns: Callable[[], int]) -> None:
        self.floor_s, self.now_ns = floor_s, now_ns
        self.wait_s = 0.0
        self.at_ns = 0

    def failed(self) -> float:
        self.wait_s = backoff(self.wait_s, self.floor_s, BACKOFF_CAP_S)
        self.at_ns = self.now_ns() + int(self.wait_s * NS)
        return self.wait_s

    def remaining_s(self) -> float:
        return max(0.0, (self.at_ns - self.now_ns()) / NS)

    def reset(self) -> None:
        self.wait_s, self.at_ns = 0.0, 0


class CameraStage:
    def __init__(self, source: FrameSource, queue: FrameQueue, health: Health, stop: threading.Event,
                 now_ns: Callable[[], int], fps: float = 10.0, metrics: Metrics | None = None,
                 stream: StreamHealth | None = None) -> None:
        self.source, self.queue, self.health, self.stop, self.now_ns = source, queue, health, stop, now_ns
        self.metrics, self.stream = metrics, stream
        period = 1.0 / fps
        self.read_timeout_s = min(max(READ_TIMEOUT_S, 1.5 * period), MAX_READ_TIMEOUT_S)
        self.stall_s = max(STALL_S, STALL_PERIODS * period)
        self.reopen_s = max(REOPEN_S, REOPEN_PERIODS * period)
        self.is_open = False
        # Set when the source could not be closed in time (an event loop wedged in a driver): the device
        # stays held, so no reopen can succeed in this process. The stage then asks the app to stop, and
        # the app exits non-zero for systemd to restart it (Restart=on-failure).
        self.wedged = False
        # Reset only by a frame, not by a successful open: a camera that opens and then never delivers
        # is reopened ever less often, not every reopen_s for ever.
        self.retry = Retry(1.0, now_ns)
        self._last_frame_ns = 0

    def step(self) -> None:
        if not self.is_open:
            if (left := self.retry.remaining_s()) > 0:
                self.stop.wait(min(left, self.read_timeout_s))
                return
            try:
                self.source.open()
            except CameraCloseTimeout as error:  # open() failed and closing the half-open camera hung
                self._wedged(error)
                return
            except Exception as error:
                self._fault("camera-open-failed", "camera", error)
                return
            self.is_open, self._last_frame_ns = True, self.now_ns()
            self.health.recover("starting:camera")
        try:
            frame = self.source.read(self.read_timeout_s)
        except Exception as error:
            self._close()
            self._fault("camera-read-failed", "camera", error)
            return
        if frame is None:
            silent_s = (self.now_ns() - self._last_frame_ns) / NS
            if silent_s > self.stall_s:
                self.health.degrade("camera-stalled", f"no frame for {silent_s:.1f} s")
            if silent_s > self.reopen_s:
                self._close()
                self._fault("camera-stall-reopen", "camera-stalled",
                            TimeoutError(f"no frame for {silent_s:.1f} s: closed, reopening"))
            return
        self._last_frame_ns = frame.received_mono_ns
        self.retry.reset()
        self.health.recover("camera-stalled")
        self.health.recover("camera")
        self.health.count("frames")
        stats = getattr(self.source, "stats", None)
        if isinstance(stats, dict) and stats.get("stream_clock_unusable"):
            # Frames are timed from their arrival again: a late one would be mis-timed (cameras.py UNSURE_DROP_S).
            self.health.degrade("camera-clock", "stream timestamps unusable: frames are timed from their arrival")
        else:
            self.health.recover("camera-clock")
        if self.metrics is not None:
            self.metrics.observe("capture_to_receipt_ms", (frame.received_mono_ns - frame.capture_mono_ns) / 1e6)
        if self.stream is not None:
            frame = self.stream.check(frame)  # marks a corrupt or blank picture: every consumer then knows
        self.queue.put(frame)

    def _fault(self, event: str, reason: str, error: Exception) -> None:
        self.health.count(event)
        self.health.degrade(reason, f"{type(error).__name__}: {error}")
        wait = self.retry.failed()
        log(LOG, logging.WARNING, event, source=self.source.name, error=f"{type(error).__name__}: {error}",
            retry_in_s=wait)

    def _wedged(self, error: CameraCloseTimeout) -> None:
        self.wedged = True
        self.health.count("camera-close-timeout")
        self.health.degrade("camera-wedged", str(error))
        log(LOG, logging.ERROR, "camera-wedged", source=self.source.name, error=str(error),
            action="stopping the service for systemd to restart it")
        self.stop.set()

    def _close(self) -> None:
        if self.is_open:
            self.is_open = False
            try:
                self.source.close()
            except CameraCloseTimeout as error:
                self._wedged(error)
            except Exception as error:
                log(LOG, logging.WARNING, "camera-close-failed", error=str(error))

    def close(self) -> None:
        self._close()


class DetectorStage:
    def __init__(self, detector: Detector, cfg: Config, queue: FrameQueue, publisher: SightingSink, health: Health,
                 stop: threading.Event, now_ns: Callable[[], int], metrics: Metrics | None = None,
                 recovery: RecoveryClient | None = None) -> None:
        self.detector, self.cfg, self.queue, self.publisher = detector, cfg, queue, publisher
        self.health, self.stop, self.now_ns, self.metrics = health, stop, now_ns, metrics
        self.is_open = False
        self.streak = 0
        # The AI accelerator's recovery (accelerator.py): failed opens in a row, and what the video shows.
        self.recovery = recovery
        self.open_failures = 0
        self.note = ""
        self._open_error = ""  # the last failed open's error, for the readiness detail
        self._polled_ns: int | None = None
        # Reset only by a successful detect: a backend that opens but fails deterministically on every
        # frame is reopened after 1, 2, 4 ... 30 s, never every failure_streak frames (a reopen storm).
        self.retry = Retry(1.0, now_ns)

    def step(self) -> None:
        if not self.is_open:
            if self.recovery is not None and self.open_failures:
                self._watch_recovery()
            if (left := self.retry.remaining_s()) > 0:
                self.stop.wait(min(left, READ_TIMEOUT_S))
                return
            try:
                self.detector.open()
            except Exception as error:
                self._open_failed(error)
                return
            self.is_open = True
            self._opened()
            self.health.recover("starting:detector")
        frame = self.queue.get(READ_TIMEOUT_S)
        if frame is None:
            return
        start = self.now_ns()
        if start - frame.received_mono_ns > self.cfg.pipeline.max_frame_age_s * NS:
            self.health.count("dropped:stale-frame")
            return
        try:
            detections = self.detector.detect(frame)
        except Exception as error:
            self._failed(error)
            return
        done = self.now_ns()
        self.streak = 0
        self.retry.reset()
        self.health.recover("detector")
        self.health.count("frames-detected")
        blind = blind_unless_seen(frame, detections, self.cfg.camera.blind)
        if frame.blind is not None and blind is None:
            self.health.count("blind-seen")  # a target on real content: the camera sees (streamhealth.py)
        if blind is not None:
            # Boxes found in a decoder's concealment are not sightings (the picture is still drawn and logged).
            if detections:
                self.health.count("dropped:camera-blind")
            return
        rc, pitch = self.cfg.reports, camera_pitch_deg(self.cfg)
        for d in detections:
            why = verdict(rc, d, frame.width, frame.height, pitch)
            if why is not None:
                self.health.count(COUNTERS[why])
                continue
            subject = rc.subjects[d.label]
            self.health.count("sightings")
            # The sighting's own instant: with a known rolling-shutter readout, its box centre's row.
            capture = frame.capture_at_row((d.y_min + d.y_max) / 2)
            self.publisher.offer(Sighting(subject, d, capture, frame.received_mono_ns, frame.basis,
                                          frame.width, frame.height, frame.sigma_us))
        if self.metrics is not None:
            self.metrics.observe("queue_wait_ms", (start - frame.received_mono_ns) / 1e6)
            self.metrics.observe("detect_ms", (done - start) / 1e6)
            self.metrics.observe("detector_overhead_ms", (self.now_ns() - done) / 1e6)

    def _open_failed(self, error: Exception) -> None:
        self.open_failures += 1
        self._open_error = f"{type(error).__name__}: {error}"
        self.health.count("detector-open-failed")
        self._degrade_open()
        wait = self.retry.failed()
        log(LOG, logging.ERROR, "detector-open-failed", detector=self.detector.name, error=str(error),
            retry_in_s=wait, open_failures=self.open_failures)
        if (self.recovery is not None and self.open_failures >= self.cfg.detector.recovery.after_open_failures
                and self.recovery.wants(error)):
            self.recovery.request(self.open_failures, self._open_error)
            self._polled_ns = None  # show the helper's answer at the next step

    def _degrade_open(self) -> None:
        if self.recovery is not None and self.recovery.settled:
            # The helper opened the device itself after our request: not an accelerator fault to wait on.
            self.health.degrade("detector", f"detector open failing; accelerator healthy: {self._open_error}")
        else:
            self.health.degrade("detector", f"open: {self._open_error}")

    def _watch_recovery(self) -> None:
        """While the detector is closed after failed opens: show the helper's state, and open again at once
        when the helper reloaded the device since our request (instead of waiting out a backoff of up to 30 s).
        A device that opens for the helper without a reload is not waited on (accelerator.RecoveryClient)."""
        assert self.recovery is not None
        now = self.now_ns()
        if self._polled_ns is not None and now - self._polled_ns < RECOVERY_POLL_S * NS:
            return
        self._polled_ns = now
        state = self.recovery.state()
        answer = self.recovery.answer(state)  # clears the request once answered
        requested = self.recovery.requested_mono is not None
        shown = accelerator.reasons(state, requested)
        for code in ACCELERATOR_REASONS:
            if code in shown:
                self.health.degrade(code, shown[code])
            else:
                self.health.recover(code)
        self.note = accelerator.video_note(state, requested)
        if answer == accelerator.REOPEN and self.retry.remaining_s() > 0:
            log(LOG, logging.INFO, "detector-reopen-after-recovery", accelerator=state.state if state else None)
            self.retry.reset()
        elif answer == accelerator.SETTLED:
            # The backoff stays: an open that fails while the device opens for the helper will fail again.
            self._degrade_open()

    def _opened(self) -> None:
        if self.open_failures and self.recovery is not None:
            log(LOG, logging.INFO, "detector-opened-after-failures", open_failures=self.open_failures,
                recovery_requested=self.recovery.requested_mono is not None)
        self.open_failures = 0
        self.note = ""
        if self.recovery is not None:
            self.recovery.reset()
        for code in ACCELERATOR_REASONS:
            self.health.recover(code)

    def _failed(self, error: Exception) -> None:
        self.streak += 1
        self.health.count("detector-errors")
        if self.streak == 1 or self.streak % self.cfg.detector.failure_streak == 0:
            log(LOG, logging.WARNING, "detector-failed", streak=self.streak, error=f"{type(error).__name__}: {error}")
        if self.streak % self.cfg.detector.failure_streak == 0:
            # A streak, not one bad frame: degrade, and reopen the backend (a wedged Hailo pipeline or a
            # lost device recovers only through a fresh open) after a growing pause.
            self.health.degrade("detector", f"{self.streak} consecutive failures: {type(error).__name__}: {error}")
            self.health.count("detector-reopened")
            self.close()
            wait = self.retry.failed()
            log(LOG, logging.WARNING, "detector-reopen-scheduled", streak=self.streak, retry_in_s=wait)

    def close(self) -> None:
        if self.is_open:
            self.is_open = False
            try:
                self.detector.close()
            except Exception as error:
                log(LOG, logging.WARNING, "detector-close-failed", error=str(error))
