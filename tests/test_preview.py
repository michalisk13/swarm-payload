"""The standalone preview with the synthetic camera, a scripted detector and a fake video sink: the
service's own stages run, the boxes drawn are the ones the service would report, a missing or failing
detector still gives a picture (marked), and nothing touches a node."""

from __future__ import annotations

import io
import json
import signal
import socket
from pathlib import Path
from typing import Any

import pytest
import yaml
from conftest import FakeClock, make_config

from swarm_payload import preview as preview_module
from swarm_payload.cameras import SyntheticSource
from swarm_payload.config import Config
from swarm_payload.detectors import MockDetector
from swarm_payload.model import Detection, Frame
from swarm_payload.overlay import CLASS_COLOURS, colour_for, dimmed, header_height
from swarm_payload.preview import EXIT_CONFIG, EXIT_NO_FRAME, EXIT_OK, STAGES, Preview, main

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")
W, H = 320, 240
RED = Detection("red", 0.9, 100, 100, 200, 200)


class FakeSink:
    def __init__(self) -> None:
        self.images: list[Any] = []
        self.started = self.closed = 0

    def start(self) -> None:
        self.started += 1

    def submit(self, image: Any) -> bool:
        self.images.append(image)
        return True

    def stats(self) -> dict[str, Any]:
        return {"submitted": len(self.images), "dropped": 2, "restarts": 1}

    def close(self) -> bool:
        self.closed += 1
        return True


def config(**sections: dict[str, Any]) -> Config:
    base: dict[str, dict[str, Any]] = {
        "camera": {"width": W, "height": H, "fps": 20},
        "reports": {"subjects": {"red": "red", "blue": "blue"}, "min_confidence": 0.5},
        "video_out": {"enabled": False, "width": W, "height": H},
    }
    return make_config(**{**base, **sections})


class Rig:
    """A preview stepped by hand on a controlled clock (no threads)."""

    def __init__(self, script: Any = None, *, detector_on: bool = True, cfg: Config | None = None) -> None:
        self.clock = FakeClock()
        self.cfg = cfg or config()
        self.sink = FakeSink()
        self.detector = MockDetector(self.cfg.detector, script)
        self.source = SyntheticSource(self.cfg.camera, self.clock, self.clock.advance)
        self.out = io.StringIO()
        self.preview = Preview(self.cfg, detector_on=detector_on, source=self.source, detector=self.detector,
                               video=self.sink, now_ns=self.clock, out=self.out)

    def frames(self, n: int) -> None:
        for _ in range(n):
            self.preview.camera.step()
            self.preview.detector_step()


def is_red(pixel: Any) -> bool:
    return tuple(int(v) for v in pixel) == CLASS_COLOURS["red"]


def test_each_frame_goes_out_once_with_its_detections_drawn_on_it() -> None:
    rig = Rig(lambda frame: [RED] if frame.seq % 2 else [])
    rig.frames(6)
    assert len(rig.sink.images) == 6 and rig.preview.shown == 6
    for index, image in enumerate(rig.sink.images):
        assert image.shape == (H, W, 3)
        assert is_red(image[150, 100]) == (index % 2 == 0)  # seq 1, 3, 5 have the box; 2, 4, 6 do not
    assert rig.preview.detections_drawn == 3
    assert rig.preview.counted.offered == 3  # the stage offered them; nothing was published


def test_only_detections_the_service_would_report_are_drawn_as_counting() -> None:
    def script(frame: Frame) -> list[Detection]:
        return [Detection("red", 0.4, 10, 100, 60, 150),  # under reports.min_confidence
                Detection("tank", 0.9, 100, 100, 150, 150),  # a label with no subject
                Detection("red", 0.9, 200, 100, 900, 150),  # not inside the frame: invalid
                Detection("blue", 0.8, 250, 150, 300, 200)]

    rig = Rig(script)
    rig.frames(1)
    image = rig.sink.images[0]
    base = int(image[H - 1, 0, 0])
    assert tuple(int(v) for v in image[175, 250]) == CLASS_COLOURS["blue"]
    # Found but not reported: thin and dimmed, never in the class colour (video_out.show_ignored, the default).
    assert tuple(int(v) for v in image[125, 10]) == dimmed(CLASS_COLOURS["red"])
    assert tuple(int(v) for v in image[125, 100]) == dimmed(colour_for("tank"))
    assert tuple(int(v) for v in image[125, 200]) == (base, base, base)  # the invalid box is not drawn at all
    assert rig.preview.detections_drawn == 1 and rig.preview.detections_not_reported == 3
    assert rig.preview.counted.offered == 1  # the same one the stage accepted


def test_no_detector_shows_the_picture_marked_and_never_opens_the_detector() -> None:
    rig = Rig(lambda frame: [RED], detector_on=False)
    rig.frames(3)
    assert len(rig.sink.images) == 3 and rig.detector.opened == 0
    top = header_height(H)
    for image in rig.sink.images:
        assert not is_red(image[150, 100])
        bar = image[top - 1, W - 1]
        assert int(bar[2]) > 150 and int(bar[0]) < 50  # the red NO DETECTOR bar
    assert rig.preview.summary(1.0, "time")["detector"]["backend"] is None


def test_a_failing_detector_still_gives_a_picture_marked_no_detector() -> None:
    def boom(frame: Frame) -> list[Detection]:
        raise RuntimeError("inference failed")

    rig = Rig(boom)
    rig.frames(3)
    assert len(rig.sink.images) == 3
    bar = rig.sink.images[-1][header_height(H) - 1, W - 1]
    assert int(bar[2]) > 150 and int(bar[0]) < 50
    assert rig.preview.health.counters["detector-errors"] == 3 and rig.preview.detections_drawn == 0


def test_a_detector_that_will_not_open_still_gives_a_picture() -> None:
    rig = Rig()

    def refuse() -> None:
        raise RuntimeError("no /dev/hailo0")

    rig.detector.open = refuse  # type: ignore[method-assign]
    rig.frames(3)
    assert len(rig.sink.images) >= 2 and rig.preview.health.counters["detector-open-failed"] >= 1
    bar = rig.sink.images[-1][header_height(H) - 1, W - 1]
    assert int(bar[2]) > 150


def test_the_live_header_is_dark_and_overlay_false_sends_the_frame_as_it_came() -> None:
    rig = Rig(lambda frame: [RED])
    rig.frames(1)
    bar = rig.sink.images[0][header_height(H) - 1, W - 1]
    assert int(bar[0]) == int(bar[1]) == int(bar[2]) < 100
    plain = Rig(lambda frame: [RED], cfg=config(video_out={"overlay": False}))
    plain.frames(2)
    assert len(plain.sink.images) == 2 and len(np.unique(plain.sink.images[0])) == 1  # no box, no header


def test_a_picture_that_went_quiet_is_sent_again_marked_stale() -> None:
    rig = Rig(lambda frame: [RED])
    rig.frames(2)
    rig.preview.tick(1.0)
    assert len(rig.sink.images) == 2  # fresh: nothing repeated
    rig.clock.advance(3.0)  # the camera delivers nothing
    rig.preview.tick(4.0)
    assert len(rig.sink.images) == 3 and rig.preview.shown == 2  # sent again, not counted as a new frame
    again = rig.sink.images[-1]
    bar = again[header_height(H) - 1, W - 1]
    assert int(bar[2]) > 150 and int(bar[0]) < 50  # STALE: the red bar
    assert is_red(again[150, 100])  # the same frame's box


def test_the_status_line_and_the_summary_carry_rates_drops_restarts_and_stage_latencies() -> None:
    def slow(frame: Frame) -> list[Detection]:
        rig.clock.advance(0.012)  # the detector takes 12 ms
        return [RED]

    rig = Rig(slow)
    begin = rig.clock.ns
    rig.frames(20)
    elapsed = (rig.clock.ns - begin) / 1e9
    line = rig.preview.tick(elapsed)
    assert line.startswith("preview t=") and " detections 20 " in line
    assert " drops 2 " in line and " enc-restarts 1 " in line  # the sink's counters
    assert " detector 12.0 " in line and "capture>det-in" in line and "overlay" in line and "hand-off" in line
    rate = 20 / elapsed
    assert f"cam {rate:.1f} fps det {rate:.1f} fps" in line
    summary = rig.preview.summary(elapsed, "time")
    assert json.loads(json.dumps(summary, default=str))["ended"] == "time"
    assert set(STAGES) <= set(summary["latency_ms"])
    assert summary["latency_ms"]["detector_ms"]["n"] == 20 and summary["latency_ms"]["detector_ms"]["max"] == 12.0
    assert summary["camera"]["frames"] == 20 and summary["detector"]["frames"] == 20
    assert summary["detector"]["detections_drawn"] == 20 and summary["frames_shown"] == 20
    assert summary["video_out"] == rig.sink.stats() and summary["camera"]["declared_latency_ms"] is None
    assert " detections 0 " in rig.preview.tick(elapsed + 1)  # the window starts again each line


def test_without_video_out_nothing_is_drawn_and_the_numbers_are_still_reported() -> None:
    cfg = config()
    clock = FakeClock()
    preview = Preview(cfg, source=SyntheticSource(cfg.camera, clock, clock.advance),
                      detector=MockDetector(cfg.detector, lambda frame: [RED]), now_ns=clock, out=io.StringIO())
    assert preview.video is None  # video_out.enabled is false: no encoder object, no process
    for _ in range(3):
        preview.camera.step()
        preview.detector_step()
    assert preview.shown == 3 and preview.health.counters["overlay-errors"] == 0
    assert preview.summary(1.0, "time")["video_out"] is None


def test_a_run_with_real_threads_prints_lines_and_a_summary_and_touches_no_node(
        monkeypatch: pytest.MonkeyPatch) -> None:
    def no_network(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("the preview opened a socket")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(socket, "create_connection", no_network)
    cfg = config(camera={"width": W, "height": H, "fps": 30})
    sink, out = FakeSink(), io.StringIO()
    preview = Preview(cfg, detector=MockDetector(cfg.detector, lambda frame: [RED]), video=sink, out=out)
    code = preview.run(seconds=1.3)
    lines = out.getvalue().splitlines()
    assert code == EXIT_OK and lines[0].startswith("preview t=") and len(lines) == 2
    summary = json.loads(lines[-1])
    assert summary["exit"] == 0 and summary["ended"] == "time" and summary["frames_shown"] >= 10
    assert sink.started == 1 and sink.closed == 1 and len(sink.images) == summary["frames_shown"]
    assert not any(thread.is_alive() for thread in preview.threads.values())


def test_a_camera_that_never_delivers_exits_non_zero_with_one_line_saying_why(
        capsys: pytest.CaptureFixture[str]) -> None:
    class Dead(SyntheticSource):
        def open(self) -> None:
            raise RuntimeError("cannot open rtsp://192.168.144.25:8554/main.264: the stream did not open")

    cfg = config()
    out = io.StringIO()
    preview = Preview(cfg, source=Dead(cfg.camera), video=FakeSink(), out=out)
    code = preview.run(seconds=30, first_frame_timeout_s=0.3)
    err = capsys.readouterr().err.strip().splitlines()
    reason = [line for line in err if line.startswith("swarm-payload preview:")]
    assert code == EXIT_NO_FRAME and len(reason) == 1
    assert "no frame from the camera (synthetic)" in reason[0] and "the stream did not open" in reason[0]
    summary = json.loads(out.getvalue().splitlines()[-1])
    assert summary["exit"] == EXIT_NO_FRAME and summary["ended"] == "no-frame" and summary["camera"]["frames"] == 0


def test_the_command_line_runs_from_a_config_file_without_a_token(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                    capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(signal, "signal", lambda *args: None)
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump({
        "node": {"token_file": "/nonexistent/token"},  # never read
        "camera": {"backend": "synthetic", "width": W, "height": H, "fps": 30},
        "detector": {"backend": "mock", "mock": {"label": "red"}},
        "reports": {"subjects": {"red": "red"}},
        "status": {"path": None},
    }))
    assert main(["--config", str(path), "--seconds", "0.6", "--no-detector"]) == EXIT_OK
    summary = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert summary["detector"]["backend"] is None and summary["camera"]["frames"] >= 5
    assert summary["video_out"] is None and summary["detector"]["sightings_not_published"] == 0
    assert main(["--config", str(tmp_path / "missing.yaml")]) == EXIT_CONFIG
    assert main(["--config", str(path), "--seconds", "-1"]) == EXIT_CONFIG
    assert "swarm-payload preview:" in capsys.readouterr().err


def test_the_preview_module_imports_no_node_client() -> None:
    """It may not publish: neither the publisher nor the watcher nor the app is part of it."""
    names = set(vars(preview_module))
    assert not names & {"Publisher", "NodeApi", "Watcher", "App", "load_token"}
