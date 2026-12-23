"""From a detected frame to video out: which detections are drawn, the overlay, the hand-off.

Shared by the service (`app.App`) and the standalone preview (`preview.Preview`), so the picture a viewer
sees is made the same way in both:

- `DetectorTap` wraps the configured detector and shows each frame's result as it is produced (the
  detector stage itself runs unchanged);
- `reported()` is the detector stage's checks (filters.py: a valid box, a mapped label, not in the airframe
  mask, the confidence floor), so the boxes drawn as counting are the ones the service reports; `judged()` also
  gives the others with the reason, which are drawn dimmed (`video_out.show_ignored`);
- `VideoFeed.show()` draws the overlay on the frame the detections were found in and hands the picture to
  the sink (`videoout.VideoOut`: one slot, never waits). `repeat_if_quiet()` sends the last picture again
  with its real age when no new one came, so a viewer sees STALE and not a frozen picture that looks live.
  The header also carries the frame's capture time in UTC (the monotonic capture stamp moved onto the wall
  clock when drawn), so a picture delayed after drawing, in the link, cannot look live either.

**Video can never slow or stop detection.** `show()` costs the overlay (a copy and a few rectangles) and one
slot assignment on the detector's thread; every fault of the overlay or the sink is caught here, counted
(`overlay-errors`) and logged once. Nothing here touches readiness: video is not needed for a sighting.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from . import overlay
from .config import Config
from .filters import camera_pitch_deg, verdict
from .health import Health
from .logs import log
from .model import Detection, Detector, Frame

LOG = logging.getLogger("swarm_payload.videofeed")
NS = 1_000_000_000
STALE_AFTER_MS = 1000.0  # a frame older than this when drawn says STALE
REPEAT_AFTER_S = 1.0  # no new picture for this long: the last one is sent again, with its real age

Show = Callable[[Frame, list[Detection], bool, int, int], None]
Ignored = tuple[Detection, str]  # a detection that is not reported, and why (filters.Reason)


class FrameSink(Protocol):
    """Video out as the feed uses it (videoout.VideoOut; tests give a fake)."""

    def start(self) -> None: ...

    def submit(self, image: Any) -> bool: ...

    def stats(self) -> dict[str, Any]: ...

    def close(self) -> bool: ...


class DetectorTap:
    """The configured detector, with each frame's result shown as it is produced: `show(frame, detections,
    looked, start_ns, done_ns)`."""

    def __init__(self, inner: Detector, show: Show, now_ns: Callable[[], int]) -> None:
        self.inner, self.name, self._show, self._now_ns = inner, inner.name, show, now_ns

    def __getattr__(self, name: str) -> Any:
        # What the wrapped detector exposes beyond the Protocol (the Hailo backend's `info` in the status).
        return getattr(self.inner, name)

    def open(self) -> None:
        self.inner.open()

    def detect(self, frame: Frame) -> list[Detection]:
        start = self._now_ns()
        try:
            detections = self.inner.detect(frame)
        except Exception:
            # The stage counts the failure; the picture still goes out, marked as not looked at.
            self._show(frame, [], False, start, self._now_ns())
            raise
        self._show(frame, detections, True, start, self._now_ns())
        return detections

    def close(self) -> None:
        self.inner.close()


def judged(cfg: Config, frame: Frame, detections: list[Detection]) -> tuple[list[Detection], list[Ignored]]:
    """The detections the service reports (pipeline.DetectorStage's checks: filters.verdict), and the others
    with why. A box that is not inside the picture (`invalid`) is in neither list: it cannot be drawn."""
    rc, pitch = cfg.reports, camera_pitch_deg(cfg)
    kept: list[Detection] = []
    ignored: list[Ignored] = []
    for d in detections:
        why = verdict(rc, d, frame.width, frame.height, pitch)
        if why is None:
            kept.append(d)
        elif why != "invalid":
            ignored.append((d, why))
    return kept, ignored


def reported(cfg: Config, frame: Frame, detections: list[Detection]) -> list[Detection]:
    """The detections the service reports."""
    return judged(cfg, frame, detections)[0]


@dataclass(frozen=True)
class Shown:
    kept: int  # detections drawn as counting (the ones the service reports)
    extra: int  # found by the model, but not ones the service reports (drawn dimmed with video_out.show_ignored)
    overlay_ms: float
    handoff_ms: float


class VideoFeed:
    """`sink` None: nothing is drawn or sent, the counts and timings are still returned (the preview's
    numbers without video out)."""

    def __init__(self, cfg: Config, sink: FrameSink | None, health: Health, now_ns: Callable[[], int],
                 wall_ns: Callable[[], int] = time.time_ns) -> None:
        self.cfg, self.sink, self.health, self.now_ns, self.wall_ns = cfg, sink, health, now_ns, wall_ns
        self._lock = threading.Lock()  # the detector's thread and the supervisor's (repeat_if_quiet)
        self._last: tuple[Frame, list[Detection], list[Ignored], bool] | None = None
        self._last_shown_ns = 0
        self._blank: Any = None

    def _image(self, frame: Frame) -> Any:
        if getattr(frame.image, "shape", None) is not None:
            return frame.image
        if self._blank is None:  # the synthetic source has no pixels: a dark canvas of its size
            import numpy as np  # noqa: PLC0415

            self._blank = np.full((frame.height, frame.width, 3), 32, dtype=np.uint8)
            self._blank.flags.writeable = False
        return self._blank

    def show(self, frame: Frame, detections: list[Detection], looked: bool, note: str = "") -> Shown:
        """One detected frame (`looked` False: no detector looked at it). Never raises."""
        kept, ignored = judged(self.cfg, frame, detections) if looked else ([], [])
        if not self.cfg.video_out.show_ignored:
            ignored = []
        with self._lock:
            self._last = (frame, kept, ignored, looked)
            overlay_ms, handoff_ms = self._draw(frame, kept, ignored, looked, note)
        return Shown(len(kept), len(detections) - len(kept), overlay_ms, handoff_ms)

    def repeat_if_quiet(self, note: str = "") -> bool:
        """Send the last picture again when none was shown for REPEAT_AFTER_S. True when it was."""
        with self._lock:
            if self._last is None or (self.now_ns() - self._last_shown_ns) / NS <= REPEAT_AFTER_S:
                return False
            frame, kept, ignored, looked = self._last
            self._draw(frame, kept, ignored, looked, note)
            return True

    def _draw(self, frame: Frame, kept: list[Detection], ignored: list[Ignored], looked: bool,
              note: str) -> tuple[float, float]:
        """Called with the lock held. Returns the overlay's and the hand-off's milliseconds."""
        t0 = self.now_ns()
        image = None
        if self.sink is not None:
            try:
                image = self._image(frame)
                if self.cfg.video_out.overlay:
                    # The capture instant on the UTC clock: now minus the frame's monotonic age. Both clocks
                    # are read here, so a wall-clock step moves only this label, never the age.
                    captured_utc = self.wall_ns() - (t0 - frame.capture_mono_ns)
                    header = overlay.Header(frame.seq, (t0 - frame.capture_mono_ns) / 1e6,
                                            "live" if looked else "none", STALE_AFTER_MS, note, captured_utc)
                    image = overlay.draw(image, kept, header, ignored=ignored)
            except Exception as error:  # OpenCV missing, or a frame that is not an image: no picture, counted
                image = None
                self._fault(error)
        t1 = self.now_ns()
        if image is not None and self.sink is not None:
            try:
                self.sink.submit(image)
            except Exception as error:  # the sink's own fault must never reach the detector's thread
                self._fault(error)
        t2 = self.now_ns()
        self._last_shown_ns = t2
        return (t1 - t0) / 1e6, (t2 - t1) / 1e6

    def _fault(self, error: Exception) -> None:
        self.health.count("overlay-errors")
        if self.health.counters["overlay-errors"] == 1:
            log(LOG, logging.ERROR, "overlay-failed", error=f"{type(error).__name__}: {error}")
