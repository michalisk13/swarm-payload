"""The pipeline's data and the Protocols its backends implement.

Times are kept apart on purpose: `capture_mono_ns` is the source time (the camera's own stamp on
CLOCK_MONOTONIC, the clock API v2's `captured_at.mono_ns` and `?at_mono_ns=` use), `received_mono_ns`
is when this process got the frame. Freshness is judged on receipt time, the report carries capture time.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

# What the capture time marks (API v2 CaptureBasis, swarm/apps/reports.py CAPTURE_BASES): the sighting's
# own instant, the mid-exposure of its rows ("mid_exposure_row", the node assumes 1 ms); the frame start
# ("frame_start", 20 ms: half a rolling-shutter readout off); or the frame's arrival in the app
# ("arrival", 50 ms). A source with no sensor stamp says "arrival"; so does the RTSP source, whose
# capture time is the arrival minus its declared latency, with that latency's sigma in `sigma_us` (the
# API has these three names only, and the node reads the basis only for its default sigma).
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
    # Rolling-shutter row term: with basis mid_exposure_row and readout_ns > 0, `capture_mono_ns` is the
    # mid-exposure of the first row and row y is exposed readout_ns * y / height later.
    readout_ns: int = 0
    # The capture time's own 1-sigma, sent in place of the API's default for the basis: a mid-exposure
    # stamp whose row is unknown, or an RTSP frame's declared latency sigma.
    sigma_us: int | None = None
    # Set by the camera stage (streamhealth.py) when the picture is not one the target could be seen in:
    # "grey" (the decoder's concealment of a corrupt stream) or "flat" (a blank frame). None: a picture.
    blind: str | None = None

    def capture_at_row(self, y: float) -> int:
        """The capture time of the pixels at row `y` (clamped to the frame): the sighting's own instant."""
        if self.readout_ns <= 0 or self.height <= 0:
            return self.capture_mono_ns
        return self.capture_mono_ns + round(self.readout_ns * min(max(y, 0.0), float(self.height)) / self.height)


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
        # NaN fails every comparison, so a NaN score or coordinate is invalid here too.
        return (
            0.0 <= self.confidence <= 1.0
            and 0.0 <= self.x_min < self.x_max <= width
            and 0.0 <= self.y_min < self.y_max <= height
        )


@dataclass(frozen=True, slots=True)
class CameraAttitude:
    """The camera's attitude as its gimbal measured it for one picture (gimbal_stream.py), in the contract's terms
    (swarm-orchestrator docs/api/guidance-stream.md, `camera_attitude`): `yaw_deg` grows to the right (clockwise seen
    from above), -180..180, against `yaw_frame`: `airframe` (0 = along the nose) or `earth` (the gimbal's own inertial
    zero, arbitrary; the node subtracts its heading). `pitch_deg` against the horizon, negative down. `age_ms`: from
    the capture instant to the nearest gimbal sample used; `quality`: the capture lay between two samples
    (`interpolated`) or past the newest (`extrapolated`)."""

    yaw_deg: float
    yaw_frame: str
    pitch_deg: float
    age_ms: float
    quality: str

    def as_dict(self) -> dict[str, float | str]:
        return {"yaw_deg": round(self.yaw_deg, 2), "yaw_frame": self.yaw_frame, "pitch_deg": round(self.pitch_deg, 2),
                "age_ms": round(self.age_ms, 1), "quality": self.quality}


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
    sigma_us: int | None = None
    # The camera's pitch as the gimbal measured it for this frame (negative down), stated only when the gimbal's
    # tilt follows the height (gimbal.SightingGate): the node then turns the bearing with it.
    camera_pitch_deg: float | None = None
    # The gimbal's attitude at the capture, from its stream (gimbal.attitude_stream in use, and the node declares
    # that it knows the field): the node may turn the bearing with the measured yaw.
    camera_attitude: CameraAttitude | None = None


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
