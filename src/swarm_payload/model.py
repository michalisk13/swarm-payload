"""The pipeline's data and the Protocols its backends implement.

Times are kept apart on purpose: `capture_mono_ns` is the source time (the camera's own stamp on
CLOCK_MONOTONIC, the clock API v2's `captured_at.mono_ns` and `?at_mono_ns=` use), `received_mono_ns`
is when this process got the frame. Freshness is judged on receipt time, the report carries capture time.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

# What the capture time marks (API v2 CaptureBasis): picamera2's SensorTimestamp is the frame start;
# a source with no sensor stamp says "arrival" so the node widens the timing sigma accordingly.
CaptureBasis = Literal["mid_exposure_row", "frame_start", "arrival"]


@dataclass(frozen=True, slots=True)
class Frame:
    seq: int
    capture_mono_ns: int
    received_mono_ns: int
    basis: CaptureBasis
    width: int
    height: int
    image: object  # backend-specific pixels (numpy array on the Pi; opaque for synthetic frames)


@dataclass(frozen=True, slots=True)
class Detection:
    """One object in one frame, in that frame's pixels (x right, y down)."""

    label: str
    confidence: float  # 0..1
    x_min: float
    y_min: float
    x_max: float
    y_max: float

    def valid_for(self, width: int, height: int) -> bool:
        return (
            0.0 <= self.confidence <= 1.0
            and 0.0 <= self.x_min < self.x_max <= width
            and 0.0 <= self.y_min < self.y_max <= height
        )


@dataclass(frozen=True, slots=True)
class Sighting:
    """A detection the report mapping accepted, tied to its frame's times and size."""

    subject: str
    detection: Detection
    capture_mono_ns: int
    received_mono_ns: int
    basis: CaptureBasis
    frame_width: int
    frame_height: int


class FrameSource(Protocol):
    """A camera. `read` blocks for at most `timeout_s` and returns None when no frame came."""

    name: str

    def open(self) -> None: ...

    def read(self, timeout_s: float) -> Frame | None: ...

    def close(self) -> None: ...


class Detector(Protocol):
    """An object detector. `detect` may raise: the pipeline counts it and carries on."""

    name: str

    def open(self) -> None: ...

    def detect(self, frame: Frame) -> list[Detection]: ...

    def close(self) -> None: ...
