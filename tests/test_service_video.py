"""Video out in the service: off unless the block is enabled; on, every detected frame goes to the sink with
its boxes while sightings are published as before; a sink that fails or a detector that will not open
never stops detection or the picture."""

from __future__ import annotations

from typing import Any

import pytest
from conftest import ScriptedNode, make_config
from test_app import wait_for

from swarm_payload import app as app_module
from swarm_payload.app import App
from swarm_payload.detectors import MockDetector
from swarm_payload.model import Detection, Frame
from swarm_payload.overlay import header_height
from swarm_payload.videofeed import DetectorTap

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")
W, H = 320, 240
TARGET = Detection("target", 0.9, 100, 100, 200, 200)


class Sink:
    def __init__(self) -> None:
        self.images: list[Any] = []
        self.started = self.closed = 0
        self.fail = False

    def start(self) -> None:
        self.started += 1

    def submit(self, image: Any) -> bool:
        if self.fail:
            raise OSError("the encoder's pipe broke")
        self.images.append(image)
        return True

    def stats(self) -> dict[str, Any]:
        return {"submitted": len(self.images), "dropped": 0, "restarts": 0}

    def close(self) -> bool:
        self.closed += 1
        return True


def config(node: ScriptedNode, **video: Any) -> Any:
    return make_config(node={"url": node.url}, camera={"width": W, "height": H},
                       video_out={"width": W, "height": H, **video})


def test_video_out_is_off_by_default_and_the_detector_runs_untouched(node: ScriptedNode,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    made: list[Any] = []
    monkeypatch.setattr(app_module, "VideoOut", lambda *a, **k: made.append(a) or Sink())
    detector = MockDetector(make_config().detector)
    app = App(config(node), token="t", detector=detector)
    assert app.video is None and app.feed is None and made == []
    assert app.detector.detector is detector  # no tap, no overlay, no per-frame cost
    assert app.status()["video_out"] is None
    # A block that is written but not enabled is the same as no block.
    app = App(config(node, enabled=False, sink="udp", udp_target="192.168.144.30:5600"), token="t")
    assert app.video is None and made == []


def test_an_enabled_block_builds_video_out_for_the_cameras_frame_size(node: ScriptedNode,
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    made: list[tuple[Any, ...]] = []

    def fake(cfg: Any, width: int, height: int, **kwargs: Any) -> Sink:
        made.append((cfg.sink, cfg.udp_target, width, height))
        return Sink()

    monkeypatch.setattr(app_module, "VideoOut", fake)
    app = App(config(node, enabled=True, sink="udp", udp_target="192.168.144.30:5600"), token="t")
    assert made == [("udp", "192.168.144.30:5600", W, H)]
    assert isinstance(app.detector.detector, DetectorTap)


def test_with_video_on_frames_go_out_with_their_boxes_and_sightings_are_still_published(node: ScriptedNode) -> None:
    sink = Sink()
    app = App(config(node, enabled=True), token="t", detector=MockDetector(make_config().detector, lambda f: [TARGET]),
              video=sink)
    app.start()
    try:
        assert wait_for(lambda: app.health.counters["accepted"] >= 1 and len(sink.images) >= 5)
        snap = app.supervise_once()
        assert snap["ready"], snap["reasons"]  # video is never a readiness reason
        assert snap["video_out"]["submitted"] >= 5
        assert "video_overlay_ms" in snap["metrics"] and "video_handoff_ms" in snap["metrics"]
        image = sink.images[-1]
        assert image.shape == (H, W, 3)
        # "target" has no colour of its own: the box is drawn in the overlay's default colour, not the canvas grey.
        assert tuple(int(v) for v in image[150, 100]) != (32, 32, 32)
    finally:
        assert app.shutdown()
    assert (sink.started, sink.closed) == (1, 1)


def test_a_failing_sink_never_slows_or_stops_detection_or_publishing(node: ScriptedNode) -> None:
    sink = Sink()
    sink.fail = True
    app = App(config(node, enabled=True), token="t", video=sink)
    app.start()
    try:
        assert wait_for(lambda: app.health.counters["accepted"] >= 1)
        assert wait_for(lambda: app.health.counters["overlay-errors"] >= 5)
        snap = app.supervise_once()
        assert snap["ready"], snap["reasons"]
        assert app.health.counters["detector-errors"] == 0 and app.health.counters["worker-errors:detector"] == 0
    finally:
        assert app.shutdown()


def test_a_detector_that_will_not_open_still_gives_a_picture_marked_no_detector(node: ScriptedNode) -> None:
    class Closed(MockDetector):
        def open(self) -> None:
            raise RuntimeError("HAILO_OUT_OF_PHYSICAL_DEVICES")

    sink = Sink()
    app = App(config(node, enabled=True), token="t", detector=Closed(make_config().detector), video=sink)
    app.start()
    try:
        assert wait_for(lambda: len(sink.images) >= 3)
        assert "detector" in app.supervise_once()["reasons"]
        bar = sink.images[-1][header_height(H) - 1, W - 1]
        assert int(bar[2]) > 150 and int(bar[0]) < 50  # the red NO DETECTOR bar
    finally:
        assert app.shutdown()


def test_a_camera_that_goes_quiet_has_its_last_picture_repeated_by_the_supervisor(node: ScriptedNode) -> None:
    sink = Sink()
    app = App(config(node, enabled=True), token="t", video=sink)
    assert app.feed is not None
    frame = Frame(1, app.now_ns(), app.now_ns(), "arrival", W, H, np.full((H, W, 3), 32, dtype=np.uint8))
    app.feed.show(frame, [], True)
    app.supervise_once()
    assert len(sink.images) == 1  # shown a moment ago: nothing to repeat
    app.feed._last_shown_ns -= 2_000_000_000  # two quiet seconds
    app.supervise_once()
    assert len(sink.images) == 2


def test_the_header_shows_the_rate_the_detector_works_at(node: ScriptedNode, monkeypatch: pytest.MonkeyPatch) -> None:
    app = App(config(node, enabled=True), token="t", video=Sink())
    assert app.feed is not None
    notes: list[str] = []
    real = app.feed.show

    def show(frame: Frame, detections: Any, looked: bool, note: str = "") -> Any:
        notes.append(note)
        return real(frame, detections, looked, note)

    monkeypatch.setattr(app.feed, "show", show)
    start = app.now_ns()
    for i in range(60):
        step = 40_000_000 if i < 30 else 100_000_000  # 25 a second, then 10 a second
        start += step
        image = np.full((H, W, 3), 32, dtype=np.uint8)
        app._show(Frame(i, start, start, "arrival", W, H, image), [], True, start, start)
    assert notes[0] == "" and notes[29] == "25 fps" and notes[-1] == "10 fps"
