"""The overlay on small synthetic frames: what is drawn, where, and that the caller's frame is left alone."""

from __future__ import annotations

from typing import Any

import pytest

from swarm_payload.model import Detection
from swarm_payload.overlay import (
    CLASS_COLOURS,
    MAX_HEADER_CHARS,
    Header,
    ascii_text,
    colour_for,
    dimmed,
    draw,
    header_height,
    header_text,
    ignored_text,
)

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")

W, H = 160, 120


def frame(value: int = 90) -> Any:
    return np.full((H, W, 3), value, dtype=np.uint8)


def changed(a: Any, b: Any) -> Any:
    return np.any(a != b, axis=2)


def test_a_box_changes_pixels_on_its_edges_in_the_class_colour_and_nowhere_far_from_it() -> None:
    image = frame()
    out = draw(image, [Detection("red", 0.87, 40, 50, 100, 100)])
    assert out is not image and np.array_equal(image, frame())  # the caller's frame is untouched
    assert out.shape == image.shape and out.dtype == np.uint8
    diff = changed(out, image)
    assert diff[50, 45:95].all() and diff[100, 45:95].all() and diff[55:95, 40].all() and diff[55:95, 100].all()
    assert tuple(int(v) for v in out[75, 40]) == CLASS_COLOURS["red"]  # B, G, R: red is (0, 0, 255)
    assert not diff[60:95, 50:90].any()  # the inside of the box is the picture, not paint
    assert not diff[:, 115:].any() and not diff[112:, :].any()  # nothing far to the right of or below it
    assert diff[30:50, 40:100].any()  # the label, above the box


def test_each_class_has_its_own_colour_and_an_unknown_class_another() -> None:
    colours = {label: colour_for(label) for label in ("red", "blue", "yellow", "tank")}
    assert len(set(colours.values())) == 4
    out = draw(frame(), [Detection("yellow", 0.6, 20, 60, 60, 100), Detection("blue", 0.9, 90, 60, 140, 100)])
    assert tuple(int(v) for v in out[80, 20]) == CLASS_COLOURS["yellow"]
    assert tuple(int(v) for v in out[80, 140]) == CLASS_COLOURS["blue"]


def test_no_detections_and_no_header_returns_an_equal_copy() -> None:
    image = frame()
    out = draw(image, [])
    assert out is not image and np.array_equal(out, image)


def test_in_place_draws_on_the_callers_frame_only_when_asked() -> None:
    image = frame()
    out = draw(image, [Detection("red", 0.9, 10, 40, 60, 90)], in_place=True)
    assert out is image and not np.array_equal(image, frame())
    locked = frame()
    locked.flags.writeable = False
    assert draw(locked, [Detection("red", 0.9, 10, 40, 60, 90)], in_place=True) is not locked  # copied, not failed


@pytest.mark.parametrize("box", [
    (-30.0, -20.0, 50.0, 60.0),  # off the top-left corner
    (120.0, 80.0, 400.0, 300.0),  # off the bottom-right corner
    (-1e12, 40.0, 1e12, 80.0),  # absurdly wide: the coordinates are bounded before OpenCV sees them
    (-50.0, -50.0, 500.0, 500.0),  # every edge off the frame: only the label can show
])
def test_a_box_partly_off_the_frame_is_drawn_where_visible_and_the_frame_keeps_its_size(
        box: tuple[float, float, float, float]) -> None:
    image = frame()
    out = draw(image, [Detection("blue", 0.5, *box)])
    assert out.shape == (H, W, 3) and out.dtype == np.uint8
    assert changed(out, image).any()


@pytest.mark.parametrize("box", [
    (200.0, 10.0, 300.0, 50.0),  # wholly to the right
    (10.0, -90.0, 50.0, -10.0),  # wholly above
    (float("nan"), 10.0, 50.0, 50.0),
    (10.0, 10.0, float("inf"), 50.0),
    (60.0, 60.0, 20.0, 20.0),  # inverted
])
def test_a_box_wholly_off_the_frame_or_not_a_number_draws_nothing(box: tuple[float, float, float, float]) -> None:
    image = frame()
    assert np.array_equal(draw(image, [Detection("red", 0.9, *box)]), image)


def test_a_label_longer_than_the_frame_is_cut_to_fit_and_stays_inside() -> None:
    image = frame()
    out = draw(image, [Detection("x" * 500 + "é\n", 0.9, 100, 60, 150, 100)])
    assert out.shape == image.shape
    diff = changed(out, image)
    assert diff[30:60, :].any()  # the tag is there, moved left to fit
    tiny = np.zeros((8, 8, 3), dtype=np.uint8)
    assert draw(tiny, [Detection("yellow", 1.0, 1, 1, 7, 7)], Header(1, 5.0)).shape == (8, 8, 3)


def test_the_label_goes_inside_the_box_when_there_is_no_room_above() -> None:
    image = frame()
    header = Header(7, 12.0)
    out = draw(image, [Detection("red", 0.9, 30, 2, 120, 90)], header)
    top = header_height(H)
    diff = changed(out, image)
    assert diff[top:top + 14, 30:90].any()  # the tag, just under the header
    assert not np.array_equal(out[:top], image[:top])  # and the header bar itself


def test_the_header_says_live_stale_or_no_detector() -> None:
    assert header_text(Header(12, 34.4), 2) == "AI 2 det  #12  age 34 ms"
    assert header_text(Header(12, 34.4, note="15 fps"), 0) == "AI 0 det  #12  age 34 ms  15 fps"
    assert header_text(Header(12, 80.0, "none"), 0) == "NO DETECTOR  #12  age 80 ms"
    assert header_text(Header(12, 2300.0), 1).startswith("STALE  AI 1 det  #12  age 2300 ms")
    assert header_text(Header(12, 2300.0, "none"), 0).startswith("STALE  NO DETECTOR")
    assert header_text(Header(3, None), 0).startswith("STALE") and "age ?" in header_text(Header(3, None), 0)
    assert header_text(Header(3, float("nan")), 0).startswith("STALE")
    assert not Header(1, 499.0).alert and Header(1, 501.0).alert and Header(1, 10.0, "none").alert
    assert len(header_text(Header(1, 1.0, note="n" * 500), 0)) == MAX_HEADER_CHARS
    assert ascii_text("réd\x00", 10) == "r?d?"
    # The capture time on the UTC clock, to a tenth of a second (2026-12-22: delayed video must not look live).
    assert header_text(Header(12, 34.4, captured_utc_ns=1_797_948_153_469_000_000), 2) == \
        "AI 2 det  #12  age 34 ms  cap 14:02:33.4Z"
    assert header_text(Header(12, 34.4, note="15 fps", captured_utc_ns=1_797_948_153_469_000_000), 2) == \
        "AI 2 det  #12  age 34 ms  15 fps  cap 14:02:33.4Z"


@pytest.mark.parametrize(("width", "height"), [(640, 480), (1280, 720)])
def test_the_longest_realistic_header_fits_whole(width: int, height: int) -> None:
    """Nothing is cut, neither the accelerator's note nor the capture time (review of c6e439d)."""
    import cv2  # noqa: PLC0415

    text = header_text(Header(123456, 12345.0, "none", note="AI ACCEL RECOVERING 1/3",
                              captured_utc_ns=1_797_948_153_469_000_000), 0)
    scale, thickness = max(0.35, height / 720 * 0.6), max(1, round(height / 360))
    assert text.endswith("AI ACCEL RECOVERING 1/3  cap 14:02:33.4Z")
    assert cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0][0] <= width - 4


def test_the_header_bar_is_dark_when_live_and_red_when_stale_or_without_a_detector() -> None:
    def bar(header: Header) -> tuple[int, ...]:
        out = draw(frame(), [], header)
        return tuple(int(v) for v in out[header_height(H) - 1, W - 1])  # the bar's corner, clear of the text

    live, stale, none = bar(Header(1, 20.0)), bar(Header(1, 5000.0)), bar(Header(1, 20.0, "none"))
    assert live[0] == live[1] == live[2] and live[2] < 100  # grey
    assert stale == none and stale[2] > 150 and stale[0] < 50  # red (B, G, R)
    below = draw(frame(), [], Header(1, 20.0))[header_height(H):]
    assert np.array_equal(below, frame()[header_height(H):])  # the header never paints below its bar


def test_many_boxes_are_bounded_and_the_header_counts_them_all() -> None:
    many = [Detection("red", i / 1000, 10, 30, 50, 70) for i in range(1000)]
    assert draw(frame(), many, Header(1, 1.0)).shape == (H, W, 3)
    assert header_text(Header(1, 1.0), len(many)).startswith("AI 1000 det")


@pytest.mark.parametrize("bad", [None, "frame", [[1, 2, 3]]])
def test_what_is_not_an_image_is_refused(bad: Any) -> None:
    with pytest.raises(ValueError, match="H x W x 3 uint8"):
        draw(bad, [])


def test_an_image_of_another_shape_or_type_is_refused() -> None:
    for image in (np.zeros((H, W), dtype=np.uint8), np.zeros((H, W, 4), dtype=np.uint8),
                  np.zeros((H, W, 3), dtype=np.float32)):
        with pytest.raises(ValueError, match="H x W x 3 uint8"):
            draw(image, [])
    with pytest.raises(ValueError, match="empty"):
        draw(np.zeros((0, 8, 3), dtype=np.uint8), [])


def test_an_ignored_detection_is_drawn_thin_and_dimmed_with_the_reason_and_never_in_the_class_colour() -> None:
    image = frame()
    leg = Detection("red", 0.93, 10, 40, 60, 80)
    out = draw(image, [], ignored=[(leg, "airframe")])
    diff = changed(out, image)
    assert diff[40, 15:55].all() and diff[80, 15:55].all() and diff[45:75, 10].all() and diff[45:75, 60].all()
    assert tuple(int(v) for v in out[60, 10]) == dimmed(CLASS_COLOURS["red"]) != CLASS_COLOURS["red"]
    assert not diff[60, 11] and not diff[60, 9]  # one pixel wide: a counting box has a wider line and an outline
    assert not diff[45:75, 15:55].any()  # the inside is the picture
    assert diff[81:100, 10:100].any() and not diff[20:39, :].any()  # the tag is below the box, not above it
    assert not (out == np.array(CLASS_COLOURS["red"], dtype=np.uint8)).all(axis=2).any()
    assert ignored_text(leg, "airframe") == "red 93% ignored: airframe"
    assert ignored_text(leg, "low-confidence") == "red 93% ignored: low conf"
    assert ignored_text(Detection("tank", 0.5, 0, 0, 1, 1), "label") == "tank 50% ignored: not a subject"


def test_a_counting_box_is_drawn_over_an_ignored_one_and_the_header_counts_both_apart() -> None:
    same = Detection("red", 0.9, 40, 50, 100, 100)
    out = draw(frame(), [same], Header(1, 1.0), ignored=[(Detection("red", 0.3, 40, 50, 100, 100), "low-confidence")])
    assert tuple(int(v) for v in out[75, 40]) == CLASS_COLOURS["red"]
    assert header_text(Header(1, 1.0), 1, 2) == "AI 1 det +2 ign  #1  age 1 ms"
    assert header_text(Header(1, 1.0), 1, 0) == "AI 1 det  #1  age 1 ms"


def test_ignored_boxes_share_the_bound_on_boxes_and_a_bad_one_is_skipped() -> None:
    image = frame()
    bad = [(Detection("red", 0.9, float("nan"), 0, 10, 10), "airframe"), (Detection("red", 0.9, 300, 300, 400, 400),
                                                                           "airframe")]
    assert np.array_equal(draw(image, [], ignored=bad), image)
    many = [Detection("red", 0.9, 40, 50, 100, 100)] * 100
    out = draw(image, many, ignored=[(Detection("blue", 0.9, 5, 5, 30, 30), "low-confidence")])
    assert not changed(out, image)[5, 10:25].any()  # the bound is spent on the counting ones
