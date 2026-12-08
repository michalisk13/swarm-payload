"""The camera and detector stages. Each owns its device: it opens it, reopens it after faults with
backoff, and closes it on its own thread at shutdown (HailoRT and libcamera objects stay on the thread
that made them).

The rule from the prototype that is kept: **the detector never crashes the pipeline.** A failing
detector is counted; a streak of failures degrades readiness and reopens the backend; a success
recovers.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable

from .config import Config
from .framequeue import FrameQueue
from .health import Health
from .logs import log
from .model import Detector, FrameSource, Sighting
from .node import backoff
from .publisher import Publisher

LOG = logging.getLogger("swarm_payload.pipeline")
READ_TIMEOUT_S = 0.5
STALL_S = 3.0  # no frame for this long degrades the camera


class CameraStage:
    def __init__(self, source: FrameSource, queue: FrameQueue, health: Health, stop: threading.Event,
                 now_ns: Callable[[], int]) -> None:
        self.source, self.queue, self.health, self.stop, self.now_ns = source, queue, health, stop, now_ns
        self.is_open = False
        self._wait = 0.0
        self._last_frame_ns = 0

    def step(self) -> None:
        if not self.is_open:
            try:
                self.source.open()
            except Exception as error:
                self._fault("camera-open-failed", error)
                return
            self.is_open, self._wait, self._last_frame_ns = True, 0.0, self.now_ns()
            self.health.recover("starting:camera")
        try:
            frame = self.source.read(READ_TIMEOUT_S)
        except Exception as error:
            self._close()
            self._fault("camera-read-failed", error)
            return
        if frame is None:
            if self.now_ns() - self._last_frame_ns > STALL_S * 1e9:
                self.health.degrade("camera-stalled", f"no frame for {STALL_S:g} s")
            return
        self._last_frame_ns = frame.received_mono_ns
        self.health.recover("camera-stalled")
        self.health.recover("camera")
        self.health.count("frames")
        self.queue.put(frame)

    def _fault(self, event: str, error: Exception) -> None:
        self.health.count(event)
        self.health.degrade("camera", f"{type(error).__name__}: {error}")
        log(LOG, logging.WARNING, event, source=self.source.name, error=f"{type(error).__name__}: {error}")
        self._wait = backoff(self._wait, 1.0)
        self.stop.wait(self._wait)

    def _close(self) -> None:
        if self.is_open:
            self.is_open = False
            try:
                self.source.close()
            except Exception as error:
                log(LOG, logging.WARNING, "camera-close-failed", error=str(error))

    def close(self) -> None:
        self._close()


class DetectorStage:
    def __init__(self, detector: Detector, cfg: Config, queue: FrameQueue, publisher: Publisher, health: Health,
                 stop: threading.Event, now_ns: Callable[[], int]) -> None:
        self.detector, self.cfg, self.queue, self.publisher = detector, cfg, queue, publisher
        self.health, self.stop, self.now_ns = health, stop, now_ns
        self.is_open = False
        self.streak = 0
        self._wait = 0.0

    def step(self) -> None:
        if not self.is_open:
            try:
                self.detector.open()
            except Exception as error:
                self.health.count("detector-open-failed")
                self.health.degrade("detector", f"open: {type(error).__name__}: {error}")
                log(LOG, logging.ERROR, "detector-open-failed", detector=self.detector.name, error=str(error))
                self._wait = backoff(self._wait, 2.0)
                self.stop.wait(self._wait)
                return
            self.is_open, self._wait = True, 0.0
            self.health.recover("starting:detector")
        frame = self.queue.get(READ_TIMEOUT_S)
        if frame is None:
            return
        if self.now_ns() - frame.received_mono_ns > self.cfg.pipeline.max_frame_age_s * 1e9:
            self.health.count("dropped:stale-frame")
            return
        try:
            detections = self.detector.detect(frame)
        except Exception as error:
            self._failed(error)
            return
        self.streak = 0
        self.health.recover("detector")
        self.health.count("frames-detected")
        rc = self.cfg.reports
        for d in detections:
            if not d.valid_for(frame.width, frame.height):
                self.health.count("dropped:invalid-detection")
                continue
            subject = rc.subjects.get(d.label)
            if subject is None:
                self.health.count("ignored:label")
                continue
            if d.confidence < rc.min_confidence:
                self.health.count("ignored:low-confidence")
                continue
            self.health.count("sightings")
            self.publisher.offer(Sighting(subject, d, frame.capture_mono_ns, frame.received_mono_ns, frame.basis,
                                          frame.width, frame.height))

    def _failed(self, error: Exception) -> None:
        self.streak += 1
        self.health.count("detector-errors")
        if self.streak == 1 or self.streak % self.cfg.detector.failure_streak == 0:
            log(LOG, logging.WARNING, "detector-failed", streak=self.streak, error=f"{type(error).__name__}: {error}")
        if self.streak % self.cfg.detector.failure_streak == 0:
            # A streak, not one bad frame: degrade, and reopen the backend (a wedged Hailo pipeline or a
            # lost device recovers only through a fresh open).
            self.health.degrade("detector", f"{self.streak} consecutive failures: {type(error).__name__}: {error}")
            self.health.count("detector-reopened")
            self.close()

    def close(self) -> None:
        if self.is_open:
            self.is_open = False
            try:
                self.detector.close()
            except Exception as error:
                log(LOG, logging.WARNING, "detector-close-failed", error=str(error))
