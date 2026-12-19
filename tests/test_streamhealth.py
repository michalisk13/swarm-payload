"""The camera-blind check: a decoder's concealment grey and a blank frame are blind, a picture is not, a gap in
the stream is counted; and what the service does with a blind frame (no sighting, logged as blind)."""

from __future__ import annotations

import json
import threading
from dataclasses import replace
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
from swarm_payload.streamhealth import StreamHealth, blind_features, blind_reason, blind_unless_seen

CFG = BlindConfig()
RNG = np.random.default_rng(3)


MID = 130  # the decoder's fill in BGR: Y = U = V = 128


def concealed(scene_rows: int = 0, flat_share: float = 1.0) -> np.ndarray:
    """What libavcodec shows for lost references (frames 624..674 of the A8's recording of 2026-12-18): blocks of
    exactly (130, 130, 130); `flat_share` of the blocks are that, the others keep colourless luma texture (the
    share fell from 0.73 to 0.12 in the real spell). The top rows may still hold the picture."""
    image = np.full((720, 1280, 3), MID, np.uint8)
    textured = RNG.random((90, 160)) >= flat_share
    for by, bx in zip(*np.nonzero(textured), strict=True):
        image[by * 8:by * 8 + 8, bx * 8:bx * 8 + 8] = RNG.integers(100, 156, (8, 8, 1), dtype=np.uint8)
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
    assert blind_reason(concealed(flat_share=0.12), CFG) is None  # alone: a share this low is a scene ...
    assert blind_reason(concealed(flat_share=0.12), CFG, in_spell=True) == "grey"  # ... the tail of a spell is not
    assert blind_reason(scene(), CFG) is None


GREY_GROUND = ["concrete", "smooth_asphalt_grain", "overcast_sky", "sky_clipped_concrete"]


@pytest.mark.parametrize("name", GREY_GROUND)
def test_plain_grey_ground_through_a_real_encoder_is_not_blind(name: str) -> None:
    """Concrete, asphalt, an overcast sky and a clipped sky over concrete, as a camera makes them (luma texture,
    chroma 128 plus noise of 1) and libx265 at 600 kbit/s codes them (tests/fixtures: 20 frames of 1280 x 720
    each, the lowest rate tried; at it the codec zeroes the residual and leaves exactly flat blocks). The
    review of 2026-12-18 flagged these with a colourless-and-flat rule; the check needs the decoder's one value."""
    cv2 = pytest.importorskip("cv2")
    capture = cv2.VideoCapture(str(Path(__file__).with_name("fixtures") / f"grey_ground_{name}.mkv"))
    seen = 0
    while True:
        ok, image = capture.read()
        if not ok:
            break
        seen += 1
        mid, solid = blind_features(image, CFG)
        assert blind_reason(image, CFG) is None, (name, seen, mid, solid)
        assert mid < CFG.mid_fraction / 2 and solid < CFG.solid_fraction * 0.7  # margins of 2 and 1.4 or more
    assert seen == 20


def test_colourless_texture_and_blown_out_sky_are_not_the_concealment() -> None:
    luma = RNG.integers(60, 200, (720, 1280, 1), dtype=np.uint8)
    assert blind_reason(np.repeat(luma, 3, axis=2), CFG) is None  # a grey-scale-like picture, textured
    field = scene()
    field[:240] = 255  # a third of the frame blown out, flat blocks of 255, not the decoder's value
    assert blind_reason(field, CFG) is None
    odd_grey = np.full((720, 1280, 3), 150, np.uint8)
    odd_grey[::7] = RNG.integers(0, 255, (103, 1280, 3), dtype=np.uint8)  # flat blocks of 150: not 130 +- 3
    assert blind_reason(odd_grey, CFG) is None


def test_a_blank_frame_is_blind_in_any_colour() -> None:
    for colour in ((0, 0, 0), (250, 250, 250), (0, 135, 0), (0, 0, 200), (200, 30, 90)):
        image = np.empty((720, 1280, 3), np.uint8)
        image[:] = colour
        assert blind_reason(image, CFG) == "flat", colour
    # One value over nearly all of it, a strip of picture left: still blank.
    image = np.full((720, 1280, 3), (0, 135, 0), np.uint8)
    image[:48] = scene()[:48]
    assert blind_reason(image, CFG) == "flat"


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


TARGET_PAD_ON_GREY = ["sigma1", "sigma2", "sigma1_gradient"]


def _pad_box(image: np.ndarray) -> Detection:
    """The detector's box of the red target pad (the scene of tests/fixtures: 160 px, red, on luma-128 ground)."""
    ys, xs = np.nonzero((image[:, :, 2] > 200) & (image[:, :, 0] < 60))
    return Detection("target", 0.9, float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))


@pytest.mark.parametrize("name", TARGET_PAD_ON_GREY)
def test_a_red_target_pad_on_ground_of_the_decoders_own_mid_grey_is_used_not_dropped_as_blind(name: str) -> None:
    """Regression (review 2): luma 128 ground with noise of sigma 1 or 2 (a gradient of 3 levels in one), a red
    target pad of 160 px, libx265 at 600 kbit/s (tests/fixtures, 20 frames of 1280 x 720): the ground's flat blocks
    are exactly the decoder's (130, 130, 130) over up to 0.96 of the picture, every frame is flagged by the
    signature, and the target pad was dropped from the guidance stream in plain view. A detection on real content
    proves the camera sees; without a detection the flag stands."""
    cv2 = pytest.importorskip("cv2")
    capture = cv2.VideoCapture(str(Path(__file__).with_name("fixtures") / f"target_pad_on_mid_grey_{name}.mkv"))
    seen = flagged = 0
    while True:
        ok, image = capture.read()
        if not ok:
            break
        seen += 1
        flagged += blind_reason(image, CFG) is not None
        f = replace(frame(FakeClock(), image), blind="grey")  # as if flagged: the detection must decide
        assert blind_unless_seen(f, [_pad_box(image)], CFG) is None, (name, seen)
        assert blind_unless_seen(f, [], CFG) == f.blind  # nothing found: the flag stands
    assert seen == 20 and flagged >= 19 * (name != "sigma1_gradient")  # the signature fires on the flat ones


def test_a_detection_inside_the_concealment_does_not_excuse_it() -> None:
    """The detector may hallucinate on concealed blocks; a box there, or mostly there, proves nothing."""
    image = concealed(scene_rows=200)  # the top 200 rows are a picture, the rest the decoder's fill
    f = replace(frame(FakeClock(), image), blind=blind_reason(image, CFG))
    assert f.blind == "grey"
    inside = Detection("target", 0.9, 400.0, 400.0, 520.0, 520.0)
    assert blind_unless_seen(f, [inside], CFG) == "grey"
    on_picture = Detection("target", 0.9, 600.0, 40.0, 720.0, 160.0)  # on the grass (grey gravel proves no colour)
    assert blind_unless_seen(f, [on_picture], CFG) is None
    assert blind_unless_seen(f, [Detection("target", 0.9, 402.0, 402.0, 426.0, 426.0)], CFG) == "grey"  # under 4 blocks


def test_no_detection_anywhere_in_the_real_concealment_excuses_it() -> None:
    """Review 3, frame 634 of the real spell most boxes hold under 0.5 concealment blocks (the picture is still grey
    noise), so any detection, a false one too, cancelled the flag. Real crops of frames 634 to 674 (tests/fixtures,
    128 px, the ones with most colour and least concealment of each frame): a box of 32 px and more anywhere in them
    is not seen. The target pad on mid-grey fixtures still are (above); over whole frames 624..674 and 160 000 boxes
    of 32 to 300 px, none was (measured, README)."""
    crops = np.load(Path(__file__).with_name("fixtures") / "real_spell_crops.npz")
    assert len(crops.files) == 5
    for name in crops.files:
        image = crops[name]
        f = replace(frame(FakeClock(), image), blind="grey")
        for size in (32, 48, 64, 96, 128):
            for y in range(0, 128 - size + 1, 16):
                for x in range(0, 128 - size + 1, 16):
                    box = Detection("target", 0.9, float(x), float(y), float(x + size), float(y + size))
                    assert blind_unless_seen(f, [box], CFG) == "grey", (name, size, x, y)


def test_the_pipeline_uses_a_target_found_on_real_content_in_a_flagged_frame() -> None:
    cv2 = pytest.importorskip("cv2")
    capture = cv2.VideoCapture(str(Path(__file__).with_name("fixtures") / "target_pad_on_mid_grey_sigma1.mkv"))
    ok, image = capture.read()
    assert ok
    box = replace(_pad_box(image), label=next(iter(make_config().reports.subjects)))
    cfg = make_config()
    clock = FakeClock()
    queue, offers, health = FrameQueue(4), Offers(), Health(clock.seconds)
    st = DetectorStage(MockDetector(cfg.detector, lambda f: [box]), cfg, queue, offers, health, threading.Event(),
                       clock)
    queue.put(Frame(1, clock(), clock(), "arrival", 1280, 720, image, blind="grey"))
    st.step()
    assert len(offers.offers) == 1 and health.counters["blind-seen"] == 1


@pytest.mark.parametrize("name", ["sky128_1600k", "flatsky128_1600k"])
def test_smooth_grey_near_the_decoders_value_at_the_a8s_rate_is_not_a_blind_camera(name: str) -> None:
    """Review 2: smooth grey of luma 128 coded by libx265 at 1.6 Mbit/s (the A8's rate) was flagged in 18 and 17 of 20
    frames by a 0.06 share alone; its concealment share is 0.18 and 0.33 at most. Judged as the service judges."""
    cv2 = pytest.importorskip("cv2")
    capture = cv2.VideoCapture(str(Path(__file__).with_name("fixtures") / f"grey_ground_{name}.mkv"))
    clock = FakeClock()
    stream = StreamHealth(CFG, Health(clock.seconds), clock)
    seen = 0
    while True:
        ok, image = capture.read()
        if not ok:
            break
        seen += 1
        clock.advance(0.04)
        assert stream.check(frame(clock, image)).blind is None, (name, seen, blind_features(image, CFG))
    assert seen == 20


def test_a_spell_that_began_high_lasts_down_to_the_low_share_and_ends_below_it() -> None:
    clock = FakeClock()
    stream = StreamHealth(CFG, Health(clock.seconds), clock)
    marks = []
    for share in (0.0, 0.72, 0.4, 0.12, 0.07, 0.03, 0.12):  # the last: a new low share, no new spell
        clock.advance(0.04)
        marks.append(stream.check(frame(clock, scene() if share == 0.0 else concealed(flat_share=share))).blind)
    assert marks == [None, "grey", "grey", "grey", "grey", None, None]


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
    cfg = make_config(camera={"blind": {"mid_fraction": 0.6, "gap_ms": 300}})
    assert cfg.camera.blind.mid_fraction == 0.6 and cfg.camera.blind.gap_ms == 300
    with pytest.raises(ConfigError, match="mid_fraction"):
        make_config(camera={"blind": {"mid_fraction": 2}})
    with pytest.raises(ConfigError, match="unknown"):
        make_config(camera={"blind": {"grey_fraction": 0.4}})  # the first version's key is gone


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


def test_a_target_pad_in_shadow_still_proves_the_camera_sees_and_a_loose_box_does_not() -> None:
    """Round 4: the colour test was a channel difference of 50, which a shadow of x0.35 took from the real target pad's
    0.56 to 0.38 (refused). Saturation does not fall with the light."""
    rng = np.random.default_rng(4)
    for light in (1.0, 0.5, 0.3):
        image = np.full((200, 200, 3), 130, np.uint8)
        image[60:124, 60:124] = (np.array([40, 40, 200]) * light).astype(np.uint8)  # a red target pad, 64 px
        image = np.clip(image.astype(np.int16) + rng.integers(-2, 3, image.shape), 0, 255).astype(np.uint8)
        f = replace(frame(FakeClock(), image), blind="grey")
        tight = Detection("target", 0.9, 60.0, 60.0, 124.0, 124.0)
        assert blind_unless_seen(f, [tight], CFG) is None, light  # HEAD: refused at light 0.3 (spread 48 < 50)
        loose = Detection("target", 0.9, 28.0, 28.0, 156.0, 156.0)  # 2 times the target pad: a quarter of it is colour
        assert blind_unless_seen(f, [loose], CFG) == "grey", light  # the safe side: the frame stays flagged
