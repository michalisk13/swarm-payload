"""Which detections count (filters.py): the checks, their order, and the airframe mask's geometry."""

from __future__ import annotations

import pytest
from conftest import make_config

from swarm_payload.config import ConfigError, ConfirmConfig, MaskRegion
from swarm_payload.filters import CONFIRM_KEPT, COUNTERS, Confirmation, camera_pitch_deg, in_airframe_mask, verdict
from swarm_payload.health import Health
from swarm_payload.model import Detection, Sighting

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


# ---- confirmation over time ---------------------------------------------------------------------------

class Passed:
    def __init__(self) -> None:
        self.offers: list[Sighting] = []

    def offer(self, s: Sighting) -> None:
        self.offers.append(s)


MS = 1_000_000


def confirmation(count: int, window_s: float = 1.0, gate: float = 0.1) -> tuple[Confirmation, Passed, Health]:
    passed, health = Passed(), Health(lambda: 0.0)
    return Confirmation(passed, ConfirmConfig(count, window_s, gate), health), passed, health


def seen(picture_ms: int, x: float = 600.0, y: float = 300.0, subject: str = "red", row_ms: int = 0) -> Sighting:
    """A 40 x 30 box centred at (x, y) of a 1280 x 720 picture received at `picture_ms`."""
    t = picture_ms * MS
    return Sighting(subject, Detection(subject, 0.8, x - 20, y - 15, x + 20, y + 15), t - 100 * MS + row_ms * MS, t,
                    "arrival", W, H)


def test_a_target_seen_in_consecutive_pictures_passes_from_the_count_th_on_and_keeps_passing() -> None:
    c, passed, health = confirmation(3)
    offered = [seen(1000 + 40 * i, 600 + 3 * i) for i in range(10)]  # 25 fps, drifting 3 px a picture
    for s in offered:
        c.offer(s)
    assert passed.offers == offered[2:] and health.counters["ignored:unconfirmed"] == 2


def test_a_stray_box_in_one_picture_never_passes_and_neither_do_boxes_that_jump_about() -> None:
    c, passed, health = confirmation(2)
    c.offer(seen(1000))
    c.offer(seen(5000))  # the same place, four seconds later: outside the window
    for i in range(10):  # every picture somewhere else: 200 px apart, the gate is 128 px
        c.offer(seen(6000 + 40 * i, 100 + 200 * (i % 5), 100 + 150 * (i % 3)))
    assert passed.offers == [] and health.counters["ignored:unconfirmed"] == 12


def test_two_boxes_of_one_picture_do_not_confirm_each_other() -> None:
    c, passed, _ = confirmation(2)
    # With a rolling-shutter readout two boxes of one picture have different capture times: the picture is
    # named by its receipt time.
    c.offer(seen(1000, 600, 300))
    c.offer(seen(1000, 610, 320, row_ms=3))
    assert passed.offers == []
    c.offer(seen(1040, 605, 310))
    assert len(passed.offers) == 1


def test_subjects_are_confirmed_apart_and_the_gate_is_in_frame_widths() -> None:
    c, passed, _ = confirmation(2, gate=0.1)
    c.offer(seen(1000, 600, 300, "red"))
    c.offer(seen(1040, 600, 300, "blue"))  # another subject at the same place confirms nothing
    assert passed.offers == []
    c.offer(seen(1080, 600 + 0.1 * W - 1, 300, "red"))  # just inside the gate of the first red
    c.offer(seen(1120, 600, 300 + 0.1 * W + 2, "blue"))  # just outside the gate of the first blue
    assert [s.subject for s in passed.offers] == ["red"]


def test_what_is_remembered_is_bounded() -> None:
    c, passed, _ = confirmation(2, window_s=10.0)
    for i in range(3 * CONFIRM_KEPT):
        c.offer(seen(1000 + i))
    assert len(c._seen["red"]) == CONFIRM_KEPT and len(passed.offers) == 3 * CONFIRM_KEPT - 1


def test_confirmation_is_off_by_default_and_its_settings_are_checked() -> None:
    assert make_config().reports.confirm == ConfirmConfig(1, 1.0, 0.1)
    assert make_config(reports=reports(confirm={"count": 3, "window_s": 0.5, "gate": 0.05})).reports.confirm == (
        ConfirmConfig(3, 0.5, 0.05))
    for bad in ({"count": 0}, {"count": 11}, {"count": 2.5}, {"window_s": 0.01}, {"gate": 0}, {"frames": 3}):
        with pytest.raises(ConfigError, match="confirm"):
            make_config(reports=reports(confirm=bad))
