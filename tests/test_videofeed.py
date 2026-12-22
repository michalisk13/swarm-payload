"""videofeed.py on its own: which detections are drawn, the picture handed to the sink, the repeat of a
picture that went quiet, and faults that must never reach the detector's thread."""

from __future__ import annotations

from typing import Any

import pytest
from conftest import FakeClock, make_config

from swarm_payload.detectors import MockDetector
from swarm_payload.health import Health
from swarm_payload.model import Detection, Frame
from swarm_payload.overlay import CLASS_COLOURS, dimmed, header_height
from swarm_payload.videofeed import REPEAT_AFTER_S, DetectorTap, VideoFeed, reported

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")
W, H = 320, 240
RED = Detection("red", 0.9, 100, 100, 200, 200)


class Sink:
    def __init__(self) -> None:
        self.images: list[Any] = []
        self.fail = False

    def start(self) -> None:
        return None

    def submit(self, image: Any) -> bool:
        if self.fail:
            raise OSError("the sink broke")
        self.images.append(image)
        return True

    def stats(self) -> dict[str, Any]:
        return {}

    def close(self) -> bool:
        return True


class Rig:
    def __init__(self, sink: Sink | None, **video: Any) -> None:
        self.clock = FakeClock()
        self.cfg = make_config(camera={"width": W, "height": H},
                               reports={"subjects": {"red": "red", "blue": "blue"}, "min_confidence": 0.5},
                               video_out={"width": W, "height": H, **video})
        self.health = Health(self.clock.seconds)
        self.feed = VideoFeed(self.cfg, sink, self.health, self.clock)
        self.seq = 0

    def frame(self, image: Any = "blank") -> Frame:
        self.seq += 1
        pixels = np.full((H, W, 3), 32, dtype=np.uint8) if isinstance(image, str) else image
        return Frame(self.seq, self.clock(), self.clock(), "arrival", W, H, pixels)


def is_red(pixel: Any) -> bool:
    return tuple(int(v) for v in pixel) == CLASS_COLOURS["red"]


def no_detector_bar(image: Any) -> bool:
    bar = image[header_height(H) - 1, W - 1]
    return int(bar[2]) > 150 and int(bar[0]) < 50


def test_reported_keeps_exactly_what_the_detector_stage_reports() -> None:
    rig = Rig(None)
    frame = rig.frame()
    found = [Detection("red", 0.4, 10, 100, 60, 150),  # under reports.min_confidence
             Detection("tank", 0.9, 100, 100, 150, 150),  # a label with no subject
             Detection("red", 0.9, 200, 100, 900, 150),  # not inside the frame
             Detection("blue", 0.8, 250, 150, 300, 200)]
    assert reported(rig.cfg, frame, found) == [found[3]]


def test_reported_leaves_out_what_lies_in_the_airframe_mask() -> None:
    cfg = make_config(camera={"width": W, "height": H},
                      reports={"subjects": {"red": "red"}, "airframe_mask": [{"rect": [0.0, 0.5, 0.1, 1.0]}]})
    frame = Rig(None).frame()
    leg, sheet = Detection("red", 0.9, 0, H * 0.7, W * 0.05, H * 0.8), Detection("red", 0.9, W * 0.4, 10, W * 0.5, 40)
    assert reported(cfg, frame, [leg, sheet]) == [sheet]


def test_a_frame_goes_to_the_sink_with_its_boxes_and_the_callers_frame_is_not_drawn_on() -> None:
    sink = Sink()
    rig = Rig(sink)
    frame = rig.frame()
    shown = rig.feed.show(frame, [RED, Detection("tank", 0.9, 10, 10, 20, 20)], True)
    assert (shown.kept, shown.extra) == (1, 1) and shown.overlay_ms >= 0 and shown.handoff_ms >= 0
    image = sink.images[0]
    assert image.shape == (H, W, 3) and is_red(image[150, 100]) and not no_detector_bar(image)
    assert not is_red(frame.image[150, 100])  # the detector's own frame stays as the camera gave it


def test_what_is_found_but_not_reported_is_drawn_dimmed_unless_turned_off() -> None:
    low = Detection("red", 0.3, 220, 60, 300, 90)  # under reports.min_confidence
    for show_ignored, drawn in ((True, True), (False, False)):
        sink = Sink()
        rig = Rig(sink, show_ignored=show_ignored)
        shown = rig.feed.show(rig.frame(), [RED, low], True)
        assert (shown.kept, shown.extra) == (1, 1)  # the counts do not depend on what is drawn
        image = sink.images[0]
        assert is_red(image[150, 100])  # the reported one, as ever
        edge = tuple(int(v) for v in image[75, 220])
        assert (edge == dimmed(CLASS_COLOURS["red"])) is drawn and (edge == (32, 32, 32)) is not drawn
    rig.clock.advance(REPEAT_AFTER_S + 0.1)  # the repeated picture carries the same boxes
    assert rig.feed.repeat_if_quiet() is True


def test_a_frame_no_detector_looked_at_is_marked_and_carries_no_box() -> None:
    sink = Sink()
    rig = Rig(sink)
    shown = rig.feed.show(rig.frame(), [RED], False)
    assert shown.kept == 0 and no_detector_bar(sink.images[0]) and not is_red(sink.images[0][150, 100])


def test_a_frame_no_detector_looked_at_carries_the_callers_note(monkeypatch: pytest.MonkeyPatch) -> None:
    """The accelerator's state ("AI ACCEL RECOVERING 1/3") reaches the header while no detector runs
    (accelerator.py); before 2026-12-21 a note was dropped from such a frame."""
    from swarm_payload import overlay  # noqa: PLC0415

    headers: list[Any] = []
    real = overlay.draw
    monkeypatch.setattr(overlay, "draw", lambda image, kept, header, **kw: headers.append(header) or real(
        image, kept, header, **kw))
    rig = Rig(Sink())
    rig.feed.show(rig.frame(), [], False, "AI ACCEL RECOVERING 1/3")
    assert headers[0].detector == "none" and headers[0].note == "AI ACCEL RECOVERING 1/3"
    assert "NO DETECTOR" in overlay.header_text(headers[0], 0)


def test_overlay_false_sends_the_cameras_picture_as_it_came() -> None:
    sink = Sink()
    rig = Rig(sink, overlay=False)
    frame = rig.frame()
    rig.feed.show(frame, [RED], True)
    assert sink.images[0] is frame.image


def test_without_a_sink_nothing_is_drawn_and_the_counts_are_still_given() -> None:
    rig = Rig(None)
    shown = rig.feed.show(rig.frame(), [RED], True)
    assert (shown.kept, shown.extra) == (1, 0) and rig.health.counters["overlay-errors"] == 0


def test_a_quiet_picture_is_sent_again_with_its_real_age_and_only_then() -> None:
    sink = Sink()
    rig = Rig(sink)
    assert rig.feed.repeat_if_quiet() is False  # nothing shown yet
    rig.feed.show(rig.frame(), [RED], True)
    rig.clock.advance(REPEAT_AFTER_S / 2)
    assert rig.feed.repeat_if_quiet() is False and len(sink.images) == 1
    rig.clock.advance(REPEAT_AFTER_S)
    assert rig.feed.repeat_if_quiet() is True and len(sink.images) == 2
    # Older than a second: the header bar turns red (STALE); the box is still the frame's own.
    assert no_detector_bar(sink.images[1]) and is_red(sink.images[1][150, 100])
    assert rig.feed.repeat_if_quiet() is False  # just sent: not again until another quiet second


def test_a_frame_that_is_not_an_image_and_a_broken_sink_are_counted_and_never_raise() -> None:
    sink = Sink()
    rig = Rig(sink)
    rig.feed.show(rig.frame(image=np.zeros((4,), dtype=np.uint8)), [RED], True)
    assert sink.images == [] and rig.health.counters["overlay-errors"] == 1
    sink.fail = True
    rig.feed.show(rig.frame(), [RED], True)
    assert rig.health.counters["overlay-errors"] == 2
    sink.fail = False
    rig.feed.show(rig.frame(), [RED], True)
    assert len(sink.images) == 1  # the feed carries on


def test_the_tap_shows_each_result_passes_it_on_and_shows_a_failed_frame_as_not_looked_at() -> None:
    cfg = make_config()
    seen: list[tuple[int, int, bool]] = []
    fail = False

    def script(frame: Frame) -> list[Detection]:
        if fail:
            raise RuntimeError("inference failed")
        return [RED]

    inner = MockDetector(cfg.detector, script)
    clock = FakeClock()
    tap = DetectorTap(inner, lambda frame, found, looked, start, done: seen.append((frame.seq, len(found), looked)),
                      clock)
    assert tap.name == "mock" and tap.opened == 0  # what the backend exposes (its `info`) is reachable
    assert getattr(tap, "info", None) is None
    tap.open()
    frame = Frame(7, clock(), clock(), "arrival", W, H, None)
    assert tap.detect(frame) == [RED]
    fail = True
    with pytest.raises(RuntimeError):  # the stage must still see the failure and count it
        tap.detect(frame)
    tap.close()
    assert seen == [(7, 1, True), (7, 0, False)] and (inner.opened, inner.closed) == (1, 1)


def test_the_header_carries_the_capture_time_in_utc_and_its_age(monkeypatch: pytest.MonkeyPatch) -> None:
    """A picture delayed in the link must not look live (2026-12-22): the header shows when the frame was
    captured on the UTC clock, and a repeated picture keeps that time while its age grows."""
    from swarm_payload import overlay  # noqa: PLC0415

    headers: list[Any] = []
    real = overlay.draw
    monkeypatch.setattr(overlay, "draw", lambda image, kept, header, **kw: headers.append(header) or real(
        image, kept, header, **kw))
    rig = Rig(Sink())
    utc0 = 1_797_948_153_400_000_000  # 2026-12-22 14:02:33.4 UTC
    rig.feed.wall_ns = lambda: utc0 + (rig.clock.ns - start)
    start = rig.clock.ns
    frame = rig.frame()  # captured now
    rig.clock.advance(0.120)  # drawn 120 ms later
    rig.feed.show(frame, [RED], True)
    text = overlay.header_text(headers[0], 1)
    assert "age 120 ms" in text and "cap 14:02:33.4Z" in text, text
    rig.clock.advance(2.0)
    rig.feed.repeat_if_quiet()
    text = overlay.header_text(headers[1], 1)
    assert text.startswith("STALE") and "age 2120 ms" in text and "cap 14:02:33.4Z" in text, text
