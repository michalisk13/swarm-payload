"""Which detections count (filters.py): the checks, their order, and the airframe mask's geometry."""

from __future__ import annotations

import pytest
from conftest import make_config

from swarm_payload.config import ConfigError, MaskRegion
from swarm_payload.filters import COUNTERS, camera_pitch_deg, in_airframe_mask, verdict
from swarm_payload.model import Detection

W, H = 1280, 720
# Drone 1's landing leg as recorded on 2026-12-18 (boxes of the detection log, 1280 x 720), and the sheet.
LEG_AT_60 = Detection("red", 0.93, 0, 529, 26, 569)
LEG_AT_35 = Detection("red", 0.87, 32, 514, 78, 548)
SHEET = Detection("red", 0.84, 244, 390, 287, 407)
LEFT = {"rect": [0.0, 0.55, 0.08, 1.0]}


def reports(**more: object) -> dict[str, object]:
    return {"subjects": {"red": "red", "blue": "blue"}, **more}


def test_without_a_mask_nothing_changes() -> None:
    cfg = make_config(reports=reports())
    assert cfg.reports.airframe_mask == ()
    assert verdict(cfg.reports, LEG_AT_60, W, H, -60.0) is None
    assert verdict(cfg.reports, SHEET, W, H, -60.0) is None


def test_a_box_centred_in_the_mask_is_the_airframe_and_one_beside_it_is_not() -> None:
    rc = make_config(reports=reports(airframe_mask=[LEFT])).reports
    assert verdict(rc, LEG_AT_60, W, H, -60.0) == "airframe"
    assert verdict(rc, LEG_AT_35, W, H, -35.0) == "airframe"
    assert verdict(rc, SHEET, W, H, -35.0) is None
    # The centre decides, not an overlap: a target whose box reaches into the region still counts.
    assert verdict(rc, Detection("red", 0.8, 60, 500, 180, 560), W, H, -35.0) is None
    # Above the region, at the same border.
    assert verdict(rc, Detection("red", 0.8, 0, 100, 40, 140), W, H, -35.0) is None


def test_the_mask_is_in_fractions_of_the_picture_so_it_holds_at_another_stream_size() -> None:
    rc = make_config(reports=reports(airframe_mask=[LEFT])).reports
    half = Detection("red", 0.93, 0, 264.5, 13, 284.5)  # LEG_AT_60 in a 640 x 360 picture
    assert verdict(rc, half, 640, 360, -60.0) == "airframe"


def test_a_region_applies_only_within_its_pitch_bounds() -> None:
    steep = {"rect": [0.0, 0.4, 0.12, 1.0], "pitch_max_deg": -50}
    rc = make_config(reports=reports(airframe_mask=[steep])).reports
    high_leg = Detection("red", 0.84, 1, 339, 130, 407)
    assert verdict(rc, high_leg, W, H, -60.0) == "airframe"
    assert verdict(rc, high_leg, W, H, -50.0) == "airframe"  # the bound itself is inside
    assert verdict(rc, high_leg, W, H, -35.0) is None
    band = MaskRegion((0.0, 0.0, 1.0, 1.0), pitch_min_deg=-40.0, pitch_max_deg=-30.0)
    assert [in_airframe_mask([band], SHEET, W, H, p) for p in (-45.0, -40.0, -35.0, -30.0, -25.0)] == [
        False, True, True, True, False]


def test_touching_edge_keeps_a_target_that_is_wholly_in_view_inside_the_region() -> None:
    rc = make_config(reports=reports(airframe_mask=[{**LEFT, "touching_edge": True}])).reports
    assert verdict(rc, LEG_AT_60, W, H, -60.0) == "airframe"  # x_min 0: clipped by the left border
    assert verdict(rc, LEG_AT_35, W, H, -35.0) is None  # x_min 32: in the region, not at the border
    assert verdict(rc, Detection("red", 0.8, 10, 690, 90, 720), W, H, -35.0) == "airframe"  # the bottom border


def test_the_order_of_the_checks_names_the_reason() -> None:
    rc = make_config(reports=reports(airframe_mask=[LEFT], min_confidence=0.5)).reports
    assert verdict(rc, Detection("red", 0.9, 200, 100, 1300, 150), W, H, 0.0) == "invalid"
    assert verdict(rc, Detection("tank", 0.9, 0, 529, 26, 569), W, H, 0.0) == "label"  # before the mask
    assert verdict(rc, Detection("red", 0.3, 0, 529, 26, 569), W, H, 0.0) == "airframe"  # before the floor
    assert verdict(rc, Detection("red", 0.3, 300, 300, 340, 330), W, H, 0.0) == "low-confidence"
    assert verdict(rc, Detection("red", 0.5, 300, 300, 340, 330), W, H, 0.0) is None
    assert set(COUNTERS) == {"invalid", "label", "airframe", "low-confidence"}


def test_the_pitch_is_the_gimbals_when_the_service_keeps_one_else_the_mounts() -> None:
    assert camera_pitch_deg(make_config(camera={"mount": {"pitch_deg": -20}})) == -20.0
    cfg = make_config(camera={"mount": {"pitch_deg": -58}}, gimbal={"mode": "follow", "pitch_deg": -60})
    assert camera_pitch_deg(cfg) == -60.0


@pytest.mark.parametrize("mask", [
    "left", [[0, 0.5, 0.1, 1]], [{}], [{"rect": [0, 0.5, 0.1]}], [{"rect": [0.2, 0.5, 0.1, 1.0]}],
    [{"rect": [0, 0.5, 0.1, 1.2]}], [{"rect": [0, 0.5, 0.1, True]}], [{"rect": [0, 0, 1, 1], "pitch": -50}],
    [{"rect": [0, 0, 1, 1], "pitch_min_deg": -30, "pitch_max_deg": -50}],
    [{"rect": [0, 0, 1, 1], "pitch_max_deg": -120}], [{"rect": [0, 0, 1, 1], "touching_edge": "yes"}],
    [{"rect": [0, 0, 0.1, 0.1]}] * 9,
])
def test_a_mask_that_is_not_understood_is_refused(mask: object) -> None:
    with pytest.raises(ConfigError, match="airframe_mask"):
        make_config(reports=reports(airframe_mask=mask))
