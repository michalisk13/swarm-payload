from __future__ import annotations

import math

import pytest
from conftest import CAMERA

from swarm_payload.model import Detection, Sighting
from swarm_payload.reports import CameraModel, MappingError, bearing_body, build_report


def sighting(x0: float, y0: float, x1: float, y1: float, w: int = 1280, h: int = 720,
             confidence: float = 0.873) -> Sighting:
    return Sighting("red", Detection("target", confidence, x0, y0, x1, y1), 123_456_789, 123_999_999,
                    "frame_start", w, h)


def test_centre_pixel_is_zero_angle() -> None:
    body = bearing_body(sighting(630, 350, 650, 370), CameraModel.from_api(CAMERA))
    assert body["angle_x_rad"] == pytest.approx(0.0, abs=1e-9)
    assert body["angle_y_rad"] == pytest.approx(0.0, abs=1e-9)
    assert body["camera_id"] == "front" and body["confidence_pct"] == 87
    assert "edge_clipped" not in body and "fills_frame" not in body


def test_uncalibrated_camera_edge_is_half_the_fov() -> None:
    cam = CameraModel.from_api(CAMERA)  # hfov 90, vfov 60
    assert math.atan((1280 - cam.cx) / cam.fx) == pytest.approx(math.radians(45))
    assert math.atan((0 - cam.cy) / cam.fy) == pytest.approx(math.radians(-30))


def test_frame_pixels_are_scaled_to_the_declared_resolution() -> None:
    cam = CameraModel.from_api(CAMERA)
    full = bearing_body(sighting(900, 100, 960, 160), cam)
    half = bearing_body(sighting(450, 50, 480, 80, w=640, h=360), cam)
    assert half["angle_x_rad"] == pytest.approx(full["angle_x_rad"])
    assert half["angle_y_rad"] == pytest.approx(full["angle_y_rad"])
    assert full["angle_x_rad"] > 0 and full["angle_y_rad"] < 0  # right of and above the centre


def test_calibrated_distortion_is_undone() -> None:
    k = (-0.3, 0.1, 0.001, -0.002, -0.02)
    cam = CameraModel("front", 1280, 720, 1000.0, 1000.0, 640.0, 360.0, k)
    x, y = 0.25, -0.15  # an undistorted direction; distort it as OpenCV does, then map the pixel back
    r2 = x * x + y * y
    radial = 1 + k[0] * r2 + k[1] * r2**2 + k[4] * r2**3
    xd = x * radial + 2 * k[2] * x * y + k[3] * (r2 + 2 * x * x)
    yd = y * radial + k[2] * (r2 + 2 * y * y) + 2 * k[3] * x * y
    xu, yu = cam.normalised(640 + 1000 * xd, 360 + 1000 * yd)
    assert (xu, yu) == pytest.approx((x, y), abs=1e-6)


def test_flags_for_clipped_and_frame_filling_boxes() -> None:
    cam = CameraModel.from_api(CAMERA)
    assert bearing_body(sighting(0, 300, 100, 400), cam)["edge_clipped"] is True
    assert bearing_body(sighting(10, 10, 1270, 700), cam)["fills_frame"] is True


def test_rational_distortion_is_refused_not_guessed() -> None:
    cam = CameraModel("front", 1280, 720, 1000.0, 1000.0, 640.0, 360.0, (0.1, 0, 0, 0, 0, 0.2))
    with pytest.raises(MappingError):
        bearing_body(sighting(100, 100, 200, 200), cam)


def test_report_shape() -> None:
    report = build_report(sighting(630, 350, 650, 370), CameraModel.from_api(CAMERA), 20, 400)
    assert report["kind"] == "bearing_sighting.v1" and report["subject"] == "red" and report["ttl_s"] == 20
    assert report["captured_at"] == {"mono_ns": 123_456_789, "basis": "frame_start", "sigma_us": 400}
    assert set(report["body"]) <= {"angle_x_rad", "angle_y_rad", "angular_size_rad", "camera_id", "confidence_pct",
                                   "occupied", "edge_clipped", "fills_frame", "size_mismatch"}


def test_the_capture_sigma_comes_from_the_config_then_the_source_then_the_api_default() -> None:
    s = Sighting("red", Detection("t", 0.9, 300, 200, 340, 240), 10**12, 10**12, "mid_exposure_row", 640, 480, 20_000)
    captured = build_report(s, CameraModel.from_api(CAMERA), 20, None)["captured_at"]
    assert captured == {"mono_ns": 10**12, "basis": "mid_exposure_row", "sigma_us": 20_000}
    assert build_report(s, CameraModel.from_api(CAMERA), 20, 500)["captured_at"]["sigma_us"] == 500
    full = Sighting("red", s.detection, 10**12, 10**12, "mid_exposure_row", 640, 480, None)
    assert "sigma_us" not in build_report(full, CameraModel.from_api(CAMERA), 20, None)["captured_at"]
