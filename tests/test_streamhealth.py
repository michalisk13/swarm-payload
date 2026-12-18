"""The camera-blind check: a decoder's concealment grey and a blank frame are blind, a picture is not, a gap in
the stream is counted; and what the service does with a blind frame (no sighting, logged as blind)."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np
import pytest
from conftest import FakeClock, make_config

from swarm_payload.config import BlindConfig, ConfigError
from swarm_payload.detectionlog import DetectionLog
from swarm_payload.detectors import MockDetector
from swarm_payload.framequeue import FrameQueue
from swarm_payload.health import Health
from swarm_payload.model import Detection, Frame, Sighting
from swarm_payload.pipeline import DetectorStage
from swarm_payload.streamhealth import StreamHealth, blind_reason

CFG = BlindConfig()
RNG = np.random.default_rng(3)


def concealed(scene_rows: int = 0) -> np.ndarray:
    """What libavcodec shows for lost references: mid grey with faint texture; the top rows may still hold the
    picture (as on 2026-12-18, where the first concealed frames kept a strip of the scene)."""
    image = np.clip(128 + RNG.normal(0, 4, (720, 1280, 3)), 0, 255).astype(np.uint8)
    image[:scene_rows] = scene()[:scene_rows]
    return image


def scene() -> np.ndarray:
    """A textured outdoor-like picture: grass, a grey gravel road and a shadow."""
    image = np.empty((720, 1280, 3), np.uint8)
    image[:] = (40, 150, 60)
    image[:, :500] = (120, 125, 130)  # gravel: greyish but not the concealment's flat mid grey
    image[400:, 700:] = (20, 40, 25)
    noise = RNG.normal(0, 25, image.shape)
    return np.clip(image + noise, 0, 255).astype(np.uint8)


def test_concealment_grey_is_blind_and_a_picture_is_not() -> None:
    assert blind_reason(concealed(), CFG) == "grey"
    assert blind_reason(concealed(scene_rows=200), CFG) == "grey"  # 28 % of the frame still a picture
    assert blind_reason(scene(), CFG) is None


def test_a_blank_frame_is_blind() -> None:
    assert blind_reason(np.zeros((720, 1280, 3), np.uint8), CFG) == "flat"
    assert blind_reason(np.full((720, 1280, 3), 250, np.uint8), CFG) == "flat"


def test_no_pixels_is_not_judged() -> None:
    assert blind_reason(None, CFG) is None and blind_reason(object(), CFG) is None


def frame(clock: FakeClock, image: object, seq: int = 1) -> Frame:
    return Frame(seq, clock(), clock(), "arrival", 1280, 720, image)


def test_a_blind_spell_degrades_marks_its_frames_and_recovers() -> None:
    clock = FakeClock()
    health = Health(clock.seconds)
    stream = StreamHealth(CFG, health, clock)
    assert stream.check(frame(clock, scene())).blind is None
    marked = []
    for _ in range(3):
        clock.advance(0.04)
        marked.append(stream.check(frame(clock, concealed())).blind)
    assert marked == ["grey"] * 3 and health.has("camera-blind")
    clock.advance(0.04)
    assert stream.check(frame(clock, scene())).blind is None and not health.has("camera-blind")
    status = stream.status()
    assert (status["blind_frames"], status["blind_spells"], status["blind"]) == (3, 1, None)
    assert status["longest_blind_ms"] == pytest.approx(120.0)
    assert health.counters["camera-blind:grey"] == 3


def test_a_gap_in_the_stream_is_counted_and_its_length_kept() -> None:
    clock = FakeClock()
    health = Health(clock.seconds)
    stream = StreamHealth(CFG, health, clock)
    stream.check(frame(clock, None))
    clock.advance(0.2)  # 5 frame periods: within 250 ms
    stream.check(frame(clock, None))
    clock.advance(0.6)
    stream.check(frame(clock, None))
    assert health.counters["stream-gaps"] == 1 and stream.status()["longest_gap_ms"] == pytest.approx(600.0)


def test_off_judges_nothing() -> None:
    clock = FakeClock()
    stream = StreamHealth(BlindConfig(enabled=False), Health(clock.seconds), clock)
    assert stream.check(frame(clock, concealed())).blind is None


def test_the_config_is_checked() -> None:
    cfg = make_config(camera={"blind": {"grey_fraction": 0.5, "gap_ms": 300}})
    assert cfg.camera.blind.grey_fraction == 0.5 and cfg.camera.blind.gap_ms == 300
    with pytest.raises(ConfigError, match="grey_fraction"):
        make_config(camera={"blind": {"grey_fraction": 2}})
    with pytest.raises(ConfigError, match="unknown"):
        make_config(camera={"blind": {"grey": 0.4}})


class Offers:
    def __init__(self) -> None:
        self.offers: list[Sighting] = []

    def offer(self, s: Sighting) -> None:
        self.offers.append(s)


def test_boxes_in_a_blind_frame_are_not_sightings() -> None:
    clock = FakeClock()
    box = Detection("target", 0.9, 10, 10, 50, 50)
    cfg = make_config()
    queue, offers, health = FrameQueue(4), Offers(), Health(clock.seconds)
    st = DetectorStage(MockDetector(cfg.detector, lambda f: [box]), cfg, queue, offers, health, threading.Event(),
                       clock)
    queue.put(Frame(1, clock(), clock(), "arrival", 640, 480, None, blind="grey"))
    st.step()
    queue.put(Frame(2, clock(), clock(), "arrival", 640, 480, None))
    st.step()
    assert len(offers.offers) == 1 and health.counters["dropped:camera-blind"] == 1


def test_the_detection_log_marks_blind_frames(tmp_path: Path) -> None:
    out = DetectionLog(tmp_path, {}, min_free_bytes=0)
    out.start()
    out.show(Frame(1, 10, 20, "arrival", 640, 480, None, blind="grey"), [], True, 30, 40)
    out.show(Frame(2, 50, 60, "arrival", 640, 480, None), [], True, 70, 80)
    out.close()
    _, blind, seen = [json.loads(line) for path in tmp_path.glob("*.jsonl") for line in path.read_text().splitlines()]
    assert blind["blind"] == "grey" and "blind" not in seen
