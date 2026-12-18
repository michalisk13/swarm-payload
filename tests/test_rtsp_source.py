"""The RTSP camera source (camera.backend: rtsp) against a fake capture and a controlled clock: no
network and no real stream. The fake's `read` blocks until the test feeds it, as a network read does."""

from __future__ import annotations

import os
import queue
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from conftest import CAMERA, FakeClock, make_config

import swarm_payload.__main__ as entry
from swarm_payload import cameras
from swarm_payload.cameras import (
    FFMPEG_OPTIONS_ENV,
    MAX_ABANDONED_READERS,
    READ_FAILURE_LIMIT,
    READ_RETRY_S,
    CameraCloseTimeout,
    RtspSource,
    RtspStalled,
    SyntheticSource,
    ffmpeg_capture_options,
    gstreamer_pipeline,
    make_source,
    open_cv_capture,
)
from swarm_payload.config import CameraConfig, ConfigError, load, parse
from swarm_payload.framequeue import FrameQueue
from swarm_payload.health import Health
from swarm_payload.model import Detection, Sighting
from swarm_payload.pipeline import BACKOFF_CAP_S, CameraStage
from swarm_payload.reports import CameraModel, build_report

URL = "rtsp://192.168.144.25:8554/main.264"
RTSP = {"url": URL, "latency_ms": 180, "latency_sigma_ms": 40}
FAIL = object()  # a read that returns (False, None)
EXAMPLE = Path(__file__).resolve().parent.parent / "deploy" / "config.example.yaml"


class Image:
    """Stands in for a decoded frame: the source looks only at shape and dtype."""

    def __init__(self, tag: int = 0, shape: tuple[int, ...] = (72, 128, 3), dtype: str = "uint8",
                 pts_ms: float = 0.0) -> None:
        self.tag, self.shape, self.dtype, self.pts_ms = tag, shape, dtype, pts_ms


class FakeCapture:
    def __init__(self, is_open: bool = True) -> None:
        self.items: queue.Queue[Any] = queue.Queue()
        self.is_open = is_open
        self.released = threading.Event()
        self.pts_ms = 0.0

    def get(self, prop: int) -> float:
        assert prop == cameras.CAP_PROP_POS_MSEC
        return self.pts_ms

    def isOpened(self) -> bool:  # cv2's name
        return self.is_open

    def read(self) -> tuple[bool, Any]:
        item = self.items.get()  # blocks until fed: a stream that sends nothing
        if item is FAIL:
            return False, None
        if isinstance(item, Exception):
            raise item
        self.pts_ms = getattr(item, "pts_ms", 0.0)
        return True, item

    def feed(self, *items: Any) -> None:
        for item in items:
            self.items.put(item)

    def release(self) -> None:
        self.released.set()


class Factory:
    """Hands out the scripted captures in order and records what each open was given."""

    def __init__(self, *captures: FakeCapture) -> None:
        self.captures = list(captures)
        self.given: list[FakeCapture] = []
        self.calls: list[tuple[str, str, int, str | None]] = []

    def __call__(self, target: str, api: str, timeout_ms: int) -> FakeCapture:
        self.calls.append((target, api, timeout_ms, os.environ.get(FFMPEG_OPTIONS_ENV)))
        cap = self.captures.pop(0) if self.captures else FakeCapture(is_open=False)
        self.given.append(cap)
        return cap


def camera_config(**rtsp: Any) -> CameraConfig:
    return make_config(camera={"backend": "rtsp", "width": 128, "height": 72, "fps": 30,
                               "rtsp": {**RTSP, **rtsp}}).camera


def wait_for(predicate: Callable[[], bool], timeout_s: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.002)
    return predicate()


@pytest.fixture
def fast_close(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cameras, "RTSP_CLOSE_TIMEOUT_S", 0.1)


@pytest.fixture
def clean_env() -> Iterator[None]:
    before = os.environ.get(FFMPEG_OPTIONS_ENV)
    yield
    if before is None:
        os.environ.pop(FFMPEG_OPTIONS_ENV, None)
    else:
        os.environ[FFMPEG_OPTIONS_ENV] = before


pytestmark = pytest.mark.usefixtures("clean_env")


class Rig:
    def __init__(self, *captures: FakeCapture, cfg: CameraConfig | None = None) -> None:
        self.clock = FakeClock()
        self.sleeps: list[float] = []
        self.factory = Factory(*captures)
        self.source = RtspSource(cfg or camera_config(), self.clock, self.sleeps.append, self.factory)

    def feed(self, cap: FakeCapture, *items: Any) -> None:
        """Feed frames and wait until the reader has taken each one (so the test's clock stamps them)."""
        for item in items:
            before = self.source.decoded
            cap.feed(item)
            assert wait_for(lambda before=before: self.source.decoded == before + 1)  # type: ignore[misc]

    def end(self) -> None:
        for cap in self.factory.given:
            cap.feed(*[FAIL] * READ_FAILURE_LIMIT)  # unblock any reader still inside read()
        self.source.close()


@pytest.fixture
def rig() -> Iterator[Callable[..., Rig]]:
    made: list[Rig] = []

    def make(*captures: FakeCapture, cfg: CameraConfig | None = None) -> Rig:
        made.append(Rig(*captures, cfg=cfg))
        return made[-1]

    yield make
    for r in made:
        r.end()


# --- frames ------------------------------------------------------------------------------------------

def test_a_slow_consumer_gets_only_the_newest_frame_and_the_rest_are_counted(rig: Callable[..., Rig]) -> None:
    cap = FakeCapture()
    r = rig(cap)
    r.source.open()
    r.feed(cap, Image(1), Image(2), Image(3))
    frame = r.source.read(0.5)
    assert frame is not None and frame.image.tag == 3 and frame.seq == 1  # type: ignore[attr-defined]
    assert r.source.overwritten == 2 and r.source.decoded == 3
    assert r.source.read(0.01) is None  # the same frame is never returned twice
    r.feed(cap, Image(4))
    frame = r.source.read(0.5)
    assert frame is not None and frame.image.tag == 4 and frame.seq == 2  # type: ignore[attr-defined]
    assert r.source.stats == {"decoded": 4, "overwritten": 2, "stale_dropped": 0, "read_failures": 0,
                              "readers_abandoned": 0}


def test_a_frame_older_than_max_frame_age_at_hand_off_is_dropped_and_counted(rig: Callable[..., Rig]) -> None:
    cap = FakeCapture()
    r = rig(cap, cfg=camera_config(max_frame_age_ms=200))
    r.source.open()
    r.feed(cap, Image(1))
    r.clock.advance(0.201)
    assert r.source.read(0.01) is None and r.source.stale_dropped == 1
    r.feed(cap, Image(2))
    r.clock.advance(0.2)  # exactly the limit is still fresh
    frame = r.source.read(0.5)
    assert frame is not None and frame.image.tag == 2 and r.source.stale_dropped == 1  # type: ignore[attr-defined]


def test_capture_time_is_arrival_minus_the_declared_latency_with_its_sigma_in_the_report(
        rig: Callable[..., Rig]) -> None:
    cap = FakeCapture()
    r = rig(cap, cfg=camera_config(latency_ms=180, latency_sigma_ms=40))
    r.source.open()
    arrival = r.clock()
    r.feed(cap, Image(1))
    r.clock.advance(0.03)  # handed on 30 ms later: the stamp is the arrival's, not the hand-off's
    frame = r.source.read(0.5)
    assert frame is not None
    assert frame.received_mono_ns == arrival and frame.capture_mono_ns == arrival - 180_000_000
    assert (frame.basis, frame.sigma_us, frame.readout_ns) == ("arrival", 40_000, 0)
    assert (frame.width, frame.height) == (128, 72)
    # The report: API v2's existing fields only (basis "arrival" and an explicit sigma_us).
    sighting = Sighting("red", Detection("target", 0.9, 10, 10, 30, 30), frame.capture_at_row(20),
                        frame.received_mono_ns, frame.basis, frame.width, frame.height, frame.sigma_us)
    report = build_report(sighting, CameraModel.from_api(CAMERA), 20, None)
    assert report["captured_at"] == {"mono_ns": arrival - 180_000_000, "basis": "arrival", "sigma_us": 40_000}


def test_with_the_stream_clock_a_late_frame_keeps_its_true_capture_time(rig: Callable[..., Rig]) -> None:
    cap = FakeCapture()
    cfg = replace(camera_config(latency_ms=90, latency_sigma_ms=25, stream_clock_sigma_ms=6), fps=25)
    r = rig(cap, cfg=cfg)
    r.source.open()
    start = r.clock()
    for i in range(40):
        r.feed(cap, Image(i, pts_ms=40.0 * i))
        frame = r.source.read(0.5)
        # Until enough frames were seen the stream clock is not known and the frame is dropped, never timed from its
        # arrival (it may have come seconds after its capture).
        assert (frame is None) == (i < 24)
        assert frame is None or frame.sigma_us == 6_000
        r.clock.advance(0.040)
    r.clock.advance(0.030)  # this one comes 30 ms late
    r.feed(cap, Image(40, pts_ms=1600.0))
    frame = r.source.read(0.5)
    assert frame is not None and frame.received_mono_ns == pytest.approx(start + 1_630_000_000, abs=10)
    assert frame.capture_mono_ns == pytest.approx(start + (1600 - 90) * 1_000_000, abs=10)
    assert r.source.stats["stream_clock_dropped"] == 24 and r.source.stats["stream_clock_steps"] == 0
    assert r.source.stats["stream_clock_fallbacks"] == 0 and r.source.stats["stream_clock_late"] == 0


def test_cv2_numbers_the_stream_timestamp_as_this_code_does() -> None:
    cv2 = pytest.importorskip("cv2")
    assert cv2.CAP_PROP_POS_MSEC == cameras.CAP_PROP_POS_MSEC


# --- faults at the source ----------------------------------------------------------------------------

def test_no_frame_for_stall_timeout_raises_a_stall_and_not_before(rig: Callable[..., Rig]) -> None:
    cap = FakeCapture()
    r = rig(cap, cfg=camera_config(stall_timeout_s=3))
    r.source.open()
    r.clock.advance(3.0)
    assert r.source.read(0.01) is None  # counted from the open: not yet
    r.feed(cap, Image(1))
    assert r.source.read(0.5) is not None
    r.clock.advance(3.0)
    assert r.source.read(0.01) is None  # counted from the last frame's arrival
    r.clock.advance(0.01)
    with pytest.raises(RtspStalled, match=r"no frame from rtsp://192\.168\.144\.25:8554/main\.264 for 3\.0 s"):
        r.source.read(0.01)


def test_one_failed_read_is_tolerated_and_a_run_of_them_ends_the_stream(rig: Callable[..., Rig]) -> None:
    cap = FakeCapture()
    r = rig(cap)
    r.source.open()
    cap.feed(FAIL)
    r.feed(cap, Image(1))
    assert r.source.read(0.5) is not None and r.source.read_failures == 1
    cap.feed(*[FAIL] * READ_FAILURE_LIMIT)
    assert cap.released.wait(5.0)  # the reader released the stream itself
    with pytest.raises(RuntimeError, match=f"{READ_FAILURE_LIMIT} reads in a row returned no frame"):
        r.source.read(0.5)
    assert r.source.read_failures == 1 + READ_FAILURE_LIMIT
    # A pause after each failed read but the last: a dead capture is never spun on.
    assert r.sleeps == [READ_RETRY_S] * READ_FAILURE_LIMIT


def test_an_exception_from_the_capture_is_raised_by_read_after_the_last_good_frame(rig: Callable[..., Rig]) -> None:
    cap = FakeCapture()
    r = rig(cap)
    r.source.open()
    r.feed(cap, Image(1))
    cap.feed(OSError("connection reset"))
    assert cap.released.wait(5.0)
    assert r.source.read(0.5) is not None  # the frame decoded before the error is still handed on
    with pytest.raises(RuntimeError, match="the rtsp reader stopped: OSError: connection reset"):
        r.source.read(0.5)


@pytest.mark.parametrize(("image", "message"), [
    (Image(1, (1080, 1920, 3)), r"\(1080, 1920, 3\) uint8.*\(72, 128, 3\) uint8.*refused, not resized"),
    (Image(1, (72, 128, 4)), r"\(72, 128, 4\)"),
    (Image(1, (72, 128)), r"\(72, 128\)"),
    (Image(1, (72, 128, 3), "uint16"), "uint16"),
])
def test_a_frame_of_another_size_or_type_is_refused_never_handed_on(rig: Callable[..., Rig], image: Image,
                                                                    message: str) -> None:
    cap = FakeCapture()
    r = rig(cap)
    r.source.open()
    cap.feed(image)
    assert cap.released.wait(5.0)
    with pytest.raises(RuntimeError, match=message):
        r.source.read(0.5)
    assert r.source.decoded == 0


def test_an_open_that_fails_raises_and_releases_without_naming_credentials(rig: Callable[..., Rig]) -> None:
    cap = FakeCapture(is_open=False)
    r = rig(cap, cfg=camera_config(url="rtsp://operator:hunter2@192.168.144.25:8554/main.264"))
    with pytest.raises(RuntimeError, match="cannot open rtsp://") as raised:
        r.source.open()
    assert "hunter2" not in str(raised.value) and "operator" not in str(raised.value)
    assert "***@192.168.144.25:8554" in str(raised.value)
    assert cap.released.wait(5.0)
    with pytest.raises(RuntimeError, match="closed"):
        r.source.read(0.01)


def test_credentials_are_not_logged_at_open_nor_in_a_capture_error(
        rig: Callable[..., Rig], caplog: pytest.LogCaptureFixture) -> None:
    url = "rtsp://operator:hunter2@192.168.144.25:8554/main.264"
    cap = FakeCapture()
    r = rig(cap, cfg=camera_config(url=url))
    with caplog.at_level("INFO"):
        r.source.open()
    opened = [rec for rec in caplog.records if rec.getMessage() == "camera-open"]
    assert len(opened) == 1 and "hunter2" not in str(getattr(opened[0], "fields"))  # noqa: B009
    assert r.factory.calls[0][0] == url  # the capture itself gets the real URL
    cap.feed(OSError(f"cannot read {url}"))
    assert cap.released.wait(5.0)
    with pytest.raises(RuntimeError) as raised:
        r.source.read(0.5)
    assert "hunter2" not in str(raised.value)


# --- bounded open and close --------------------------------------------------------------------------

@pytest.mark.usefixtures("fast_close")
def test_close_is_bounded_with_a_reader_stuck_in_a_read_and_says_so(
        rig: Callable[..., Rig], caplog: pytest.LogCaptureFixture) -> None:
    stuck, fresh = FakeCapture(), FakeCapture()
    r = rig(stuck, fresh)
    r.source.open()
    r.feed(stuck, Image(1))  # the reader is now blocked in the next read
    started = time.monotonic()
    r.source.close()  # returns: never raises for one stuck reader
    assert time.monotonic() - started < 2.0
    timeouts = [rec for rec in caplog.records if rec.getMessage() == "camera-close-timeout"]
    assert len(timeouts) == 1 and getattr(timeouts[0], "fields")["readers_still_alive"] == 1  # noqa: B009
    assert r.source.readers_abandoned == 1 and not stuck.released.is_set()
    started = time.monotonic()
    r.source.close()  # a second close is a no-op, not a second wait
    assert time.monotonic() - started < 0.05 and r.source.readers_abandoned == 1
    # Reopened while the old reader is still stuck: a frame the old reader delivers late belongs to the
    # closed session and must never reach the new one.
    r.source.open()
    stuck.feed(Image(99))
    assert stuck.released.wait(5.0)  # the abandoned reader woke, saw its stop flag and released its stream
    assert r.source.read(0.05) is None and r.source.decoded == 1
    r.feed(fresh, Image(2))
    frame = r.source.read(0.5)
    assert frame is not None and frame.image.tag == 2  # type: ignore[attr-defined]


@pytest.mark.usefixtures("fast_close")
def test_more_stuck_readers_than_the_bound_stop_the_reopening(rig: Callable[..., Rig]) -> None:
    captures = [FakeCapture() for _ in range(MAX_ABANDONED_READERS + 1)]
    r = rig(*captures)
    for _ in range(MAX_ABANDONED_READERS):
        r.source.open()
        r.source.close()
    r.source.open()
    with pytest.raises(CameraCloseTimeout, match="stuck in OpenCV calls"):
        r.source.close()
    # Two of them return: the count is of readers still alive, so the next stuck close is within the bound.
    for cap in captures[:2]:
        cap.feed(FAIL)
        assert cap.released.wait(5.0)
    assert wait_for(lambda: sum(t.is_alive() for t in r.source._abandoned) == MAX_ABANDONED_READERS - 1)
    r.factory.captures.append(FakeCapture())
    r.source.open()
    r.source.close()
    assert r.source.readers_abandoned == MAX_ABANDONED_READERS + 2


@pytest.mark.usefixtures("fast_close")
def test_an_open_that_blocks_is_given_up_within_open_timeout(rig: Callable[..., Rig]) -> None:
    release = threading.Event()
    late = FakeCapture()

    def blocking(target: str, api: str, timeout_ms: int) -> FakeCapture:
        release.wait(10.0)
        return late

    cfg = camera_config()
    assert cfg.rtsp is not None
    cfg = replace(cfg, rtsp=replace(cfg.rtsp, open_timeout_s=0.1))  # below the config's range: a fast test
    source = RtspSource(cfg, FakeClock(), lambda s: None, blocking)
    started = time.monotonic()
    with pytest.raises(TimeoutError, match=r"did not open within 0\.1 s"):
        source.open()
    assert time.monotonic() - started < 2.0 and source.readers_abandoned == 1
    release.set()
    assert late.released.wait(5.0)  # the capture that opened too late is released, not leaked


# --- the camera stage's one reopen mechanism ---------------------------------------------------------

def staged(r: Rig) -> tuple[CameraStage, FrameQueue, Health]:
    queue_, health = FrameQueue(4), Health(r.clock.seconds)
    health.degrade("starting:camera")
    stage = CameraStage(r.source, queue_, health, threading.Event(), r.clock, fps=30.0)
    stage.read_timeout_s = 0.02
    stage.stop.wait = lambda t=None: r.clock.advance(t or 0) or False  # type: ignore[method-assign, assignment, func-returns-value]
    return stage, queue_, health


def test_an_open_failure_degrades_and_is_retried_with_bounded_backoff_until_frames_come(
        rig: Callable[..., Rig]) -> None:
    r = rig()  # every open fails until a capture is scripted
    stage, queue_, health = staged(r)
    waits = []
    for _ in range(8):
        opens = len(r.factory.calls)
        stage.step()  # never raises
        assert len(r.factory.calls) == opens + 1 and health.has("camera") and not stage.is_open
        waits.append(stage.retry.wait_s)
        stage.step()  # inside the backoff: no open
        assert len(r.factory.calls) == opens + 1
        r.clock.advance(stage.retry.wait_s)
    assert waits == [1.0, 2.0, 4.0, 8.0, 16.0, BACKOFF_CAP_S, BACKOFF_CAP_S, BACKOFF_CAP_S]
    assert health.counters["camera-open-failed"] == 8
    good = FakeCapture()
    good.feed(Image(1))
    r.factory.captures.append(good)
    stage.step()
    if queue_.depth() == 0:  # the reader had not decoded it within the first read's 20 ms
        assert wait_for(lambda: r.source.decoded == 1)
        stage.step()
    assert queue_.depth() == 1 and not health.has("camera") and not health.has("starting:camera")
    assert stage.retry.wait_s == 0.0 and health.counters["frames"] == 1


@pytest.mark.usefixtures("fast_close")
def test_a_stalled_stream_is_closed_and_reopened_after_the_backoff_and_recovers(rig: Callable[..., Rig]) -> None:
    first, second = FakeCapture(), FakeCapture()
    r = rig(first, second)
    stage, queue_, health = staged(r)
    stage.step()
    r.feed(first, Image(1))
    stage.step()
    assert queue_.depth() == 1 and not health.has("camera")
    r.clock.advance(3.1)  # stall_timeout_s 3: the stream went silent, the reader is stuck in read()
    stage.step()  # never raises
    assert health.has("camera") and health.counters["camera-read-failed"] == 1 and not stage.is_open
    assert stage.retry.wait_s == 1.0 and r.source.readers_abandoned == 1 and not stage.wedged
    stage.step()  # inside the backoff
    assert len(r.factory.calls) == 1
    r.clock.advance(1.0)
    second.feed(Image(2))
    stage.step()
    assert len(r.factory.calls) == 2
    if queue_.depth() == 1:
        assert wait_for(lambda: r.source.decoded == 2)
        stage.step()
    assert queue_.depth() == 2 and not health.has("camera") and stage.retry.wait_s == 0.0


def test_a_read_error_mid_stream_recovers_through_a_reopen(rig: Callable[..., Rig]) -> None:
    first, second = FakeCapture(), FakeCapture()
    r = rig(first, second)
    stage, queue_, health = staged(r)
    stage.step()
    r.feed(first, Image(1))
    stage.step()
    first.feed(*[FAIL] * READ_FAILURE_LIMIT)
    assert first.released.wait(5.0)
    stage.step()
    assert health.has("camera") and health.counters["camera-read-failed"] == 1 and not stage.is_open
    r.clock.advance(1.0)
    second.feed(Image(2))
    stage.step()
    if queue_.depth() == 1:
        assert wait_for(lambda: r.source.decoded == 2)
        stage.step()
    assert queue_.depth() == 2 and not health.has("camera")
    assert [f.seq for f in (queue_.get(0), queue_.get(0)) if f is not None] == [1, 2]  # seq runs on across opens


def test_a_stream_of_the_wrong_size_degrades_with_the_reason_and_is_not_fed_to_the_detector(
        rig: Callable[..., Rig]) -> None:
    cap = FakeCapture()
    r = rig(cap)
    stage, queue_, health = staged(r)
    stage.step()
    cap.feed(Image(1, (1080, 1920, 3)))
    assert cap.released.wait(5.0)
    stage.step()
    assert queue_.depth() == 0 and health.has("camera")
    assert "refused, not resized" in health.snapshot()["reasons"]["camera"]


# --- what the capture is opened with -----------------------------------------------------------------

def test_the_ffmpeg_options_for_udp_and_tcp() -> None:
    udp = camera_config(transport="udp", open_timeout_s=5).rtsp
    tcp = camera_config(transport="tcp", open_timeout_s=2.5).rtsp
    assert udp is not None and tcp is not None
    assert ffmpeg_capture_options(udp) == "rtsp_transport;udp|fflags;nobuffer|flags;low_delay|timeout;5000000"
    assert ffmpeg_capture_options(tcp) == "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|timeout;2500000"


def test_the_ffmpeg_options_are_set_at_each_open_over_whatever_was_there(
        rig: Callable[..., Rig], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(FFMPEG_OPTIONS_ENV, "rtsp_transport;tcp|left;by-something-else")
    r = rig(FakeCapture(), cfg=camera_config(transport="udp"))
    r.source.open()
    assert r.factory.calls == [
        (URL, "ffmpeg", 5000, "rtsp_transport;udp|fflags;nobuffer|flags;low_delay|timeout;5000000")]


def test_the_gstreamer_pipeline_for_h265_and_h264() -> None:
    h265 = camera_config(transport_api="gstreamer", codec="h265", transport="udp").rtsp
    h264 = camera_config(transport_api="gstreamer", codec="h264", transport="tcp").rtsp
    assert h265 is not None and h264 is not None
    assert gstreamer_pipeline(h265) == (
        "rtspsrc location=rtsp://192.168.144.25:8554/main.264 protocols=udp latency=0 buffer-mode=none ! "
        "rtph265depay ! h265parse ! "
        "avdec_h265 ! videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1 sync=false")
    assert gstreamer_pipeline(h264) == (
        "rtspsrc location=rtsp://192.168.144.25:8554/main.264 protocols=tcp latency=0 buffer-mode=none ! "
        "rtph264depay ! h264parse ! "
        "avdec_h264 ! videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1 sync=false")


def test_gstreamer_opens_the_pipeline_or_the_configured_override_and_leaves_the_ffmpeg_options_alone(
        rig: Callable[..., Rig], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(FFMPEG_OPTIONS_ENV, "untouched")
    built = camera_config(transport_api="gstreamer")
    assert built.rtsp is not None
    r = rig(FakeCapture(), cfg=built)
    r.source.open()
    assert r.factory.calls == [(gstreamer_pipeline(built.rtsp), "gstreamer", 5000, "untouched")]
    custom = "rtspsrc location=rtsp://192.168.144.25:8554/main.264 ! decodebin ! videoconvert ! appsink"
    r = rig(FakeCapture(), cfg=camera_config(transport_api="gstreamer", gstreamer_pipeline=custom))
    r.source.open()
    assert r.factory.calls[0][:2] == (custom, "gstreamer")


# --- configuration -----------------------------------------------------------------------------------

def test_the_rtsp_block_is_read_whole_with_its_defaults() -> None:
    cfg = camera_config()
    assert cfg.backend == "rtsp" and cfg.rtsp is not None
    assert (cfg.rtsp.url, cfg.rtsp.latency_ms, cfg.rtsp.latency_sigma_ms) == (URL, 180.0, 40.0)
    assert (cfg.rtsp.transport, cfg.rtsp.transport_api, cfg.rtsp.codec) == ("udp", "ffmpeg", "h265")
    assert (cfg.rtsp.stall_timeout_s, cfg.rtsp.max_frame_age_ms, cfg.rtsp.open_timeout_s) == (3.0, 200.0, 5.0)
    assert cfg.rtsp.gstreamer_pipeline is None and cfg.rtsp.safe_url == URL
    assert isinstance(make_source(cfg), RtspSource)


@pytest.mark.parametrize(("values", "message"), [
    ({"url": None}, r"rtsp\.url: required"),
    ({"latency_ms": None}, r"rtsp\.latency_ms: required \(measured on the bench"),
    ({"latency_sigma_ms": None}, r"rtsp\.latency_sigma_ms: required \(measured on the bench"),
    ({"url": "http://192.168.144.25:8554/main.264"}, r"rtsp\.url: must be rtsp://"),
    ({"url": "rtsp://192.168.144.25:8554/a b"}, r"rtsp\.url: must be rtsp://"),
    ({"url": "rtsp://192.168.144.25:8554/a ! filesink location=/x"}, r"rtsp\.url: must be rtsp://"),
    ({"url": 'rtsp://192.168.144.25:8554/a"'}, r"rtsp\.url: must be rtsp://"),
    ({"url": "rtsp://192.168.144.25:99999/main.264"}, r"rtsp\.url: not a valid URL"),
    ({"url": "rtsp://:8554/main.264"}, r"rtsp\.url: must name the camera's host"),
    ({"url": 554}, r"rtsp\.url: must be a non-empty string"),
    ({"latency_ms": -1}, r"rtsp\.latency_ms: must be within 0\.\.2000"),
    ({"latency_ms": 2001}, r"rtsp\.latency_ms: must be within"),
    ({"latency_ms": "180"}, r"rtsp\.latency_ms: must be a number"),
    ({"latency_sigma_ms": 0}, r"rtsp\.latency_sigma_ms: must be within 1\.\.1000"),
    ({"stream_clock_sigma_ms": 0}, r"rtsp\.stream_clock_sigma_ms: must be within 1\.\.1000"),
    ({"stream_clock_sigma_ms": 41}, r"rtsp\.stream_clock_sigma_ms: must not be above latency_sigma_ms"),
    ({"latency_sigma_ms": 1001}, r"rtsp\.latency_sigma_ms: must be within"),
    ({"transport": "http"}, r"rtsp\.transport: must be one of udp, tcp"),
    ({"transport_api": "v4l2"}, r"rtsp\.transport_api: must be one of ffmpeg, gstreamer"),
    ({"codec": "mjpeg"}, r"rtsp\.codec: must be one of h264, h265"),
    ({"stall_timeout_s": 0.1}, r"rtsp\.stall_timeout_s: must be within 0\.5\.\.30"),
    ({"stall_timeout_s": 31}, r"rtsp\.stall_timeout_s: must be within"),
    ({"max_frame_age_ms": 5}, r"rtsp\.max_frame_age_ms: must be within 10\.\.5000"),
    ({"max_frame_age_ms": 5001}, r"rtsp\.max_frame_age_ms: must be within"),
    ({"open_timeout_s": 0.5}, r"rtsp\.open_timeout_s: must be within 1\.\.30"),
    ({"open_timeout_s": 31}, r"rtsp\.open_timeout_s: must be within"),
    ({"gstreamer_pipeline": "rtspsrc ! appsink"}, r"gstreamer_pipeline: only with transport_api: gstreamer"),
    ({"transport_api": "gstreamer", "gstreamer_pipeline": "rtspsrc ! fakesink"}, r"gstreamer_pipeline: one line"),
    ({"transport_api": "gstreamer", "gstreamer_pipeline": "rtspsrc !\n appsink"}, r"gstreamer_pipeline: one line"),
    ({"transport_api": "gstreamer", "gstreamer_pipeline": "appsink " * 400}, r"gstreamer_pipeline: one line"),
    ({"latency": 180}, r"camera\.rtsp: unknown key\(s\) latency"),
])
def test_each_rtsp_key_is_validated(values: dict[str, Any], message: str) -> None:
    block = {k: v for k, v in {**RTSP, **values}.items() if v is not None}
    for backend in ("rtsp", "synthetic"):  # the block is checked whichever backend is selected
        with pytest.raises(ConfigError, match=message):
            make_config(camera={"backend": backend, "rtsp": block})


def test_a_refused_url_is_not_repeated_in_the_error() -> None:
    with pytest.raises(ConfigError) as raised:
        make_config(camera={"backend": "rtsp", "rtsp": {**RTSP, "url": "rtsp://operator:hunter2@cam/a b"}})
    assert "hunter2" not in str(raised.value)


def test_the_rtsp_backend_needs_its_block_and_other_backends_do_not_use_it() -> None:
    with pytest.raises(ConfigError, match=r"camera\.rtsp: required for the rtsp backend"):
        make_config(camera={"backend": "rtsp"})
    with pytest.raises(ConfigError, match=r"camera\.rtsp: required for the rtsp backend"):
        make_config(camera={"backend": "rtsp", "rtsp": None})
    with pytest.raises(ConfigError, match=r"camera\.rtsp: must be a mapping"):
        make_config(camera={"backend": "rtsp", "rtsp": URL})
    other = make_config(camera={"backend": "synthetic", "rtsp": RTSP}).camera
    assert other.rtsp is not None and isinstance(make_source(other), SyntheticSource)
    assert make_config().camera.rtsp is None


def test_the_rtsp_backend_ignores_the_libcamera_selection_keys_and_refuses_a_second_sigma() -> None:
    # A picamera2 config's leftovers neither select nor refuse an RTSP camera.
    cfg = make_config(camera={"backend": "rtsp", "rtsp": RTSP, "sensor_model": "ov9281"}).camera
    assert cfg.backend == "rtsp"
    with pytest.raises(ConfigError, match="never open"):
        make_config(camera={"backend": "synthetic", "rtsp": RTSP, "sensor_model": "ov9281"})
    with pytest.raises(ConfigError, match=r"capture_sigma_us: not with the rtsp backend"):
        make_config(camera={"backend": "rtsp", "rtsp": RTSP, "capture_sigma_us": 1000})


def test_the_examples_commented_rtsp_block_is_a_valid_configuration(tmp_path: Path) -> None:
    """The example keeps the block commented out (its latency values are placeholders); uncommented, with
    the backend switched, it must load: the example never drifts from the validator."""
    lines = EXAMPLE.read_text().splitlines()
    start = lines.index("  # rtsp:")
    end = next(i for i in range(start + 1, len(lines)) if not lines[i].startswith("  #   "))
    block = [line.replace("  # ", "  ", 1) for line in lines[start:end]]
    text = "\n".join(lines[:start] + block + lines[end:]).replace("backend: picamera2", "backend: rtsp", 1)
    path = tmp_path / "config.yaml"
    path.write_text(text)
    cfg = load(path).camera
    assert cfg.backend == "rtsp" and cfg.rtsp is not None
    assert cfg.rtsp.url == URL and (cfg.rtsp.transport, cfg.rtsp.transport_api, cfg.rtsp.codec) == (
        "udp", "ffmpeg", "h265")
    assert "PLACEHOLDER" in lines[next(i for i in range(start, end) if "latency_ms:" in lines[i])]
    assert "IPAddressAllow=192.168.144.25" in EXAMPLE.read_text()
    assert load(EXAMPLE).camera.rtsp is None  # as shipped: picamera2, no rtsp block


def test_the_start_up_camera_selection_is_skipped_for_rtsp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def never() -> list[dict[str, Any]]:
        raise AssertionError("libcamera must not be enumerated for an RTSP camera")

    token = tmp_path / "token"
    token.write_text("t" * 32 + "\n")
    token.chmod(0o600)
    path = tmp_path / "config.yaml"
    path.write_text(
        f"node: {{url: 'http://127.0.0.1:9', token_file: {token}}}\n"
        f"camera: {{backend: rtsp, rtsp: {{url: '{URL}', latency_ms: 180, latency_sigma_ms: 40}}}}\n"
        "detector: {backend: mock}\nreports: {subjects: {target: red}}\nstatus: {path: null}\n")
    monkeypatch.setattr(entry, "camera_infos", never)
    assert entry.main(["--config", str(path), "--check"]) == 0


def test_parse_accepts_credentials_but_the_safe_url_hides_them() -> None:
    cfg = parse({"reports": {"subjects": {"a": "b"}}, "camera": {
        "backend": "rtsp", "rtsp": {**RTSP, "url": "rtsp://operator:hunter2@192.168.144.25:8554/main.264"}}})
    assert cfg.camera.rtsp is not None
    assert cfg.camera.rtsp.safe_url == "rtsp://***@192.168.144.25:8554/main.264"


# --- opt-in: the real cv2.VideoCapture on a local file (no network, no server) ------------------------

@pytest.mark.skipif(os.environ.get("SWARM_PAYLOAD_TEST_CV2") != "1",
                    reason="set SWARM_PAYLOAD_TEST_CV2=1 to read a local video file through OpenCV's FFmpeg")
def test_a_local_video_file_through_the_real_opencv_capture(tmp_path: Path) -> None:
    """The same code path as the stream (reader thread, cv2.VideoCapture with CAP_FFMPEG and its options,
    the size and type check, the stamps) on a file written here. It proves nothing about RTSP itself."""
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    clip = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (128, 72))
    assert writer.isOpened()
    for i in range(30):
        image = np.zeros((72, 128, 3), np.uint8)
        image[:, :, 0] = 200  # blue in B,G,R
        image[:, : 4 * (i + 1), 2] = 50
        writer.write(image)
    writer.release()

    def from_file(target: str, api: str, timeout_ms: int) -> Any:
        assert target == URL and api == "ffmpeg"
        return open_cv_capture(str(clip), api, timeout_ms)

    source = RtspSource(camera_config(max_frame_age_ms=5000), capture_factory=from_file)
    source.open()
    try:
        frames = []
        deadline = time.monotonic() + 10
        with pytest.raises(RuntimeError, match="reads in a row returned no frame"):  # the end of the file
            while time.monotonic() < deadline:
                frame = source.read(0.5)
                if frame is not None:
                    frames.append(frame)
        # Every decoded frame is either handed on or counted as overwritten (the reader outruns the consumer).
        assert frames and 25 <= source.decoded <= 30 and source.decoded == len(frames) + source.overwritten
        last = frames[-1]
        assert last.image.shape == (72, 128, 3) and str(last.image.dtype) == "uint8"  # type: ignore[attr-defined]
        assert last.image[36, 120, 0] > 150 > last.image[36, 120, 1]  # type: ignore[index]  # blue stayed first
        assert last.capture_mono_ns == last.received_mono_ns - 180_000_000 and last.sigma_us == 40_000
        assert os.environ[FFMPEG_OPTIONS_ENV] == ffmpeg_capture_options(source.rtsp)
    finally:
        source.close()


def test_the_ffmpeg_decoder_is_opened_with_one_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    """Frame-threaded decoding holds back one picture per extra thread (112 ms on drone 1): the capture
    must ask OpenCV for one decoder thread as an open parameter, the only place that reaches the decoder."""
    cv2 = pytest.importorskip("cv2")
    seen: list[tuple[Any, ...]] = []
    monkeypatch.setattr(cv2, "VideoCapture", lambda *args: seen.append(args))
    open_cv_capture(URL, "ffmpeg", 5000)
    (target, api, params), = seen
    assert (target, api) == (URL, cv2.CAP_FFMPEG)
    pairs = dict(zip(params[::2], params[1::2], strict=True))
    assert pairs[cv2.CAP_PROP_N_THREADS] == 1
    assert pairs[cv2.CAP_PROP_OPEN_TIMEOUT_MSEC] == 5000 and pairs[cv2.CAP_PROP_READ_TIMEOUT_MSEC] == 5000


def test_a_late_burst_is_timed_true_counted_and_never_dropped_or_mis_timed(rig: Callable[..., Rig]) -> None:
    """Third round: frames 1.8 s late flushed at once. With the stream clock known their capture times are their own;
    frames while it is not known are dropped, never timed from their arrival."""
    cap = FakeCapture()
    cfg = replace(camera_config(latency_ms=90, latency_sigma_ms=25, stream_clock_sigma_ms=6), fps=25)
    r = rig(cap, cfg=cfg)
    r.source.open()
    start = r.clock()
    for i in range(60):
        r.feed(cap, Image(i, pts_ms=40.0 * i))
        r.source.read(0.5)
        r.clock.advance(0.040)
    r.clock.advance(1.8)  # a stall: nothing arrives, then the backlog at once
    seen = []
    for i in range(60, 105):
        r.feed(cap, Image(i, pts_ms=40.0 * i))
        frame = r.source.read(0.5)
        if frame is not None:
            seen.append((i, frame))
    assert seen and all(abs(f.capture_mono_ns - (start + (40 * i - 90) * 1_000_000)) < 3_000_000 for i, f in seen)
    assert r.source.stats["stream_clock_late"] >= 40 and r.source.stats["stream_clock_steps"] == 0
    assert r.source.stats["stream_clock_fallbacks"] == 0


def test_a_restarted_camera_drops_its_first_frames_instead_of_timing_them_from_arrival(rig: Callable[..., Rig]) -> None:
    cap, cap2 = FakeCapture(), FakeCapture()
    cfg = replace(camera_config(latency_ms=90, latency_sigma_ms=25, stream_clock_sigma_ms=6), fps=25)
    r = rig(cap, cap2, cfg=cfg)
    r.source.open()
    for i in range(40):
        r.feed(cap, Image(i, pts_ms=40.0 * i))
        r.source.read(0.5)
        r.clock.advance(0.040)
    r.source.close()
    r.source.open()  # the camera restarted: its timestamps start again, and the clock with them
    dropped = r.source.stats["stream_clock_dropped"]
    got = []
    for i in range(40):
        r.feed(cap2, Image(i, pts_ms=40.0 * i))
        got.append(r.source.read(0.5))
        r.clock.advance(0.040)
    assert got[:24] == [None] * 24 and all(f is not None for f in got[24:])
    assert r.source.stats["stream_clock_dropped"] == dropped + 24


def test_a_clock_that_stays_unknown_falls_back_to_arrival_times_and_says_so(rig: Callable[..., Rig]) -> None:
    cap = FakeCapture()
    cfg = replace(camera_config(latency_ms=90, latency_sigma_ms=25, stream_clock_sigma_ms=6), fps=25)
    r = rig(cap, cfg=cfg)
    r.source.open()
    frames = []
    for i in range(80):  # timestamps that do not tick evenly (7 ms jitter on a 40 ms grid): no clock is ever known
        r.feed(cap, Image(i, pts_ms=40.0 * i + (7.0 if i % 2 else 0.0)))
        frames.append(r.source.read(0.5))
        r.clock.advance(0.040)
    assert frames[0] is None and any(f is not None for f in frames)
    assert r.source.stats["stream_clock_unusable"] == 1 and r.source.stats["stream_clock_fallbacks"] > 0
