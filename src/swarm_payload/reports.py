"""The report mapping: a sighting becomes one API v2 report. The one module that knows a kind's fields.

Implemented: `bearing_sighting.v1` (API v2 §4.4, §5.1). The app sends image angles and the capture
time; the node pairs them with its own pose at that time and the declared camera mount, and sends the
ray. Angles follow the API's convention (MAVLink LANDING_TARGET): camera frame x right, y down, z out
of the lens, angle_x = atan(x/z), angle_y = atan(y/z), from exactly the intrinsics the node declares.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from .config import IntrinsicsConfig
from .model import Sighting

KIND = "bearing_sighting.v1"
MAX_ANGLE_RAD = 1.553  # the kind's bound on |angle_x_rad|, |angle_y_rad|
EDGE_PX = 2.0  # a box this close to the border is clipped by it (its centre is biased)
FILLS_FRACTION = 0.9


class MappingError(ValueError):
    """The sighting cannot be expressed in the kind (counted and dropped, never sent)."""


@dataclass(frozen=True)
class CameraModel:
    """One camera of GET /api/v2/self/cameras, as a pinhole (plus OpenCV distortion when declared)."""

    camera_id: str
    width_px: int
    height_px: int
    fx: float
    fy: float
    cx: float
    cy: float
    distortion: tuple[float, ...] = ()

    @classmethod
    def from_api(cls, camera: dict[str, Any]) -> CameraModel:
        i = camera["intrinsics"]
        w, h = int(i["width_px"]), int(i["height_px"])
        if w <= 0 or h <= 0:
            raise MappingError(f"camera {camera.get('id')}: bad size {w}x{h}")
        if "fx_px" in i:  # calibrated: use exactly what the node declares
            return cls(camera["id"], w, h, float(i["fx_px"]), float(i["fy_px"]), float(i["cx_px"]),
                       float(i["cy_px"]), tuple(float(v) for v in i.get("distortion") or ()))
        # Uncalibrated: the ideal pinhole of the declared fields of view, centred.
        fx = (w / 2) / math.tan(math.radians(float(i["hfov_deg"])) / 2)
        fy = (h / 2) / math.tan(math.radians(float(i["vfov_deg"])) / 2)
        return cls(camera["id"], w, h, fx, fy, w / 2, h / 2)

    @classmethod
    def from_config(cls, camera_id: str, i: IntrinsicsConfig) -> CameraModel:
        return cls(camera_id, i.width_px, i.height_px, i.fx_px, i.fy_px, i.cx_px, i.cy_px, i.distortion)

    def normalised(self, u: float, v: float) -> tuple[float, float]:
        """Pixel (in this camera's declared resolution) -> undistorted (x/z, y/z)."""
        x, y = (u - self.cx) / self.fx, (v - self.cy) / self.fy
        if not any(self.distortion):
            return x, y
        k1, k2, p1, p2, k3 = (*self.distortion[:5], 0.0, 0.0, 0.0, 0.0, 0.0)[:5]
        if len(self.distortion) > 5 and any(self.distortion[5:]):
            raise MappingError("only the 5-coefficient OpenCV model (k1 k2 p1 p2 k3) is supported")
        # Fixed-point inversion of the OpenCV model, as cv2.undistortPoints does; it converges in a
        # few iterations for any lens a bearing is useful through.
        xu, yu = x, y
        for _ in range(20):
            r2 = xu * xu + yu * yu
            radial = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
            dx = 2 * p1 * xu * yu + p2 * (r2 + 2 * xu * xu)
            dy = p1 * (r2 + 2 * yu * yu) + 2 * p2 * xu * yu
            xu, yu = (x - dx) / radial, (y - dy) / radial
        return xu, yu


def bearing_body(s: Sighting, camera: CameraModel) -> dict[str, Any]:
    """The `bearing_sighting.v1` body for a sighting. Frame pixels are scaled to the declared
    resolution first: the camera may stream at a different size than it was calibrated at, with the
    same field of view."""
    d = s.detection
    sx, sy = camera.width_px / s.frame_width, camera.height_px / s.frame_height
    x0, y0 = camera.normalised(d.x_min * sx, d.y_min * sy)
    x1, y1 = camera.normalised(d.x_max * sx, d.y_max * sy)
    xc, yc = camera.normalised((d.x_min + d.x_max) / 2 * sx, (d.y_min + d.y_max) / 2 * sy)
    angle_x, angle_y = math.atan(xc), math.atan(yc)
    if not (abs(angle_x) <= MAX_ANGLE_RAD and abs(angle_y) <= MAX_ANGLE_RAD):
        raise MappingError("angle outside the kind's bounds")
    size = max(abs(math.atan(x1) - math.atan(x0)), abs(math.atan(y1) - math.atan(y0)))
    body: dict[str, Any] = {
        "angle_x_rad": round(angle_x, 6),
        "angle_y_rad": round(angle_y, 6),
        "camera_id": camera.camera_id,
        "confidence_pct": round(100 * d.confidence),
    }
    if s.camera_pitch_deg is not None:
        body["camera_pitch_deg"] = round(s.camera_pitch_deg, 2)
    if s.camera_attitude is not None:
        body["camera_attitude"] = s.camera_attitude.as_dict()
    if 0 < size <= 3.14:
        body["angular_size_rad"] = round(size, 6)
    w, h = s.frame_width, s.frame_height
    if d.x_min <= EDGE_PX or d.y_min <= EDGE_PX or d.x_max >= w - EDGE_PX or d.y_max >= h - EDGE_PX:
        body["edge_clipped"] = True
    if d.x_max - d.x_min >= FILLS_FRACTION * w or d.y_max - d.y_min >= FILLS_FRACTION * h:
        body["fills_frame"] = True
    return body


def build_report(s: Sighting, camera: CameraModel, ttl_s: int, capture_sigma_us: int | None) -> dict[str, Any]:
    """The full POST /api/v2/reports request (without the Idempotency-Key, which the publisher owns)."""
    captured: dict[str, Any] = {"mono_ns": s.capture_mono_ns, "basis": s.basis}
    # The configured sigma wins; otherwise the source's own (a mid-exposure stamp without its row term
    # carries the frame-start sigma, an RTSP frame its declared latency sigma); otherwise the API's
    # default for the basis.
    sigma = capture_sigma_us if capture_sigma_us is not None else s.sigma_us
    if sigma is not None:
        captured["sigma_us"] = sigma
    return {"kind": KIND, "subject": s.subject, "captured_at": captured, "ttl_s": ttl_s,
            "body": bearing_body(s, camera)}
