"""Camera and detector stages: faults degrade readiness and are recovered, never raised."""

from __future__ import annotations

import itertools
import threading

from conftest import FakeClock, make_config

from swarm_payload.detectors import MockDetector
from swarm_payload.framequeue import FrameQueue
from swarm_payload.health import Health
from swarm_payload.model import Detection, Frame, Sighting
from swarm_payload.pipeline import CameraStage, DetectorStage


class RecordingPublisher:
    def __init__(self) -> None:
        self.offers: list[Sighting] = []

    def offer(self, s: Sighting) -> None:
        self.offers.append(s)


def stage(clock: FakeClock, detector: MockDetector, **reports: object) -> tuple[DetectorStage, FrameQueue,
                                                                                RecordingPublisher, Health]:
    cfg = make_config(detector={"failure_streak": 3}, reports=dict(reports) if reports else {})
    queue, pub, health = FrameQueue(4), RecordingPublisher(), Health(clock.seconds)
    return DetectorStage(detector, cfg, queue, pub, health, threading.Event(), clock), queue, pub, health  # type: ignore[arg-type]


def frame(clock: FakeClock, seq: int = 1) -> Frame:
    return Frame(seq, clock() - 5_000_000, clock(), "frame_start", 640, 480, None)


def test_a_failure_streak_degrades_reopens_and_recovers() -> None:
    clock = FakeClock()
    failing = [True]

    def script(f: Frame) -> list[Detection]:
        if failing[0]:
            raise RuntimeError("hailo: HAILO_TIMEOUT")
        return []

    det = MockDetector(make_config().detector, script)
    st, queue, _, health = stage(clock, det)
    st.stop.wait = lambda t=None: clock.advance(t or 0) or False  # type: ignore[method-assign, func-returns-value]
    for i in range(3):
        queue.put(frame(clock, i))
        st.step()  # never raises
    assert health.counters["detector-errors"] == 3 and health.has("detector")
    assert health.counters["detector-reopened"] == 1 and det.closed == 1
    st.step()  # within the backoff: no reopen yet
    assert det.opened == 1
    clock.advance(1.0)
    failing[0] = False
    queue.put(frame(clock))
    st.step()
    assert det.opened == 2 and not health.has("detector") and st.streak == 0 and st.retry.wait_s == 0.0


def test_a_single_failure_does_not_degrade() -> None:
    clock = FakeClock()
    calls = iter([RuntimeError("one bad frame"), [], []])

    def script(f: Frame) -> list[Detection]:
        item = next(calls)
        if isinstance(item, Exception):
            raise item
        return item

    st, queue, _, health = stage(clock, MockDetector(make_config().detector, script))
    for _ in range(3):
        queue.put(frame(clock))
        st.step()
    assert health.counters["detector-errors"] == 1 and not health.has("detector")


def test_detections_are_mapped_filtered_and_carry_the_capture_time() -> None:
    clock = FakeClock()
    dets = [Detection("target", 0.9, 10, 10, 50, 50), Detection("target", 0.2, 10, 10, 50, 50),
            Detection("cat", 0.9, 10, 10, 50, 50), Detection("target", 0.9, 10, 10, 900, 50)]
    st, queue, pub, health = stage(clock, MockDetector(make_config().detector, lambda f: dets))
    f = frame(clock)
    queue.put(f)
    st.step()
    (s,) = pub.offers
    assert s.subject == "red" and s.capture_mono_ns == f.capture_mono_ns and s.received_mono_ns == f.received_mono_ns
    assert health.counters["ignored:low-confidence"] == 1 and health.counters["ignored:label"] == 1
    assert health.counters["dropped:invalid-detection"] == 1


def test_a_frame_that_waited_too_long_is_dropped() -> None:
    clock = FakeClock()
    st, queue, _, health = stage(clock, MockDetector(make_config().detector))
    queue.put(frame(clock))
    st.step()  # opens the detector, then detects
    queue.put(frame(clock))
    clock.advance(1.0)  # max_frame_age_s 0.5 on receipt time
    st.step()
    assert health.counters["dropped:stale-frame"] == 1 and health.counters["frames-detected"] == 1


class FlakySource:
    name = "flaky"

    def __init__(self, clock: FakeClock, script: list[str] | None = None, period_s: float = 0.05) -> None:
        self.clock, self.opens, self.closes, self.reads = clock, 0, 0, 0
        self.script = list(script or [])  # per read: "frame", "none" (a timeout), "raise"
        self.period_s = period_s
        self.timeouts: list[float] = []

    def open(self) -> None:
        self.opens += 1

    def read(self, timeout_s: float) -> Frame | None:
        self.reads += 1
        what = self.script.pop(0) if self.script else "frame"
        if what == "raise":
            raise OSError("camera unplugged")
        if what == "none":
            self.timeouts.append(timeout_s)
            self.clock.advance(timeout_s)  # a read that times out took its whole timeout
            return None
        self.clock.advance(self.period_s)
        return frame(self.clock, self.reads)

    def close(self) -> None:
        self.closes += 1


def camera_stage(clock: FakeClock, src: FlakySource, fps: float = 20.0) -> tuple[CameraStage, FrameQueue, Health]:
    queue, health = FrameQueue(8), Health(clock.seconds)
    stop = threading.Event()
    stop.wait = lambda t=None: clock.advance(t or 0) or False  # type: ignore[method-assign, func-returns-value]
    return CameraStage(src, queue, health, stop, clock, fps), queue, health


def test_a_camera_fault_closes_backs_off_and_reopens() -> None:
    clock = FakeClock()
    src = FlakySource(clock, ["frame", "raise"])
    cam, queue, health = camera_stage(clock, src)
    cam.step()
    cam.step()  # the read fails: closed, degraded, a retry scheduled 1 s later
    assert src.closes == 1 and health.has("camera") and cam.retry.wait_s == 1.0
    cam.step()  # still inside the backoff: waits (at most one read timeout) without opening
    assert src.opens == 1
    clock.advance(1.0)
    cam.step()
    assert src.opens == 2 and not health.has("camera") and queue.depth() == 2


def test_a_stalled_camera_is_degraded_then_reopened_with_backoff_then_recovers() -> None:
    """The review's second HIGH bug: a camera that stops delivering was only degraded, never reopened, and
    the worker kept beating, so nothing ever recovered it."""
    clock = FakeClock()
    src = FlakySource(clock, ["frame"] * 3 + ["none"] * 1000)
    cam, _, health = camera_stage(clock, src)
    t0 = clock.seconds()
    degraded_at = reopened_at = None
    while clock.seconds() - t0 < 60 and src.opens < 4:
        cam.step()
        if degraded_at is None and health.has("camera-stalled"):
            degraded_at = clock.seconds() - t0
        if reopened_at is None and src.opens == 2:
            reopened_at = clock.seconds() - t0
    assert degraded_at is not None and degraded_at <= 3.0  # T6: degrade within 3 s
    assert reopened_at is not None and reopened_at <= 10.0  # T6: recover within 10 s needs a reopen before
    assert src.closes >= 3 and health.counters["camera-stall-reopen"] >= 3
    assert cam.retry.wait_s >= 4.0  # 1, 2, 4 s: a dead camera is reopened ever less often
    src.script = []  # frames again
    for _ in range(int(cam.retry.wait_s / 0.5) + 8):
        cam.step()
    assert not health.has("camera-stalled") and not health.has("camera") and cam.retry.wait_s == 0.0
    assert health.counters["frames"] > 3


def test_a_slow_camera_is_neither_stalled_nor_polled_with_routine_timeouts() -> None:
    clock = FakeClock()
    src = FlakySource(clock, period_s=2.0)  # 0.5 fps, the slowest the config allows
    cam, _, health = camera_stage(clock, src, fps=0.5)
    assert cam.read_timeout_s >= 2.0 and cam.stall_s >= 6.0
    for _ in range(30):
        cam.step()
    assert health.counters["frames"] == 30 and not health.has("camera-stalled") and src.opens == 1


def test_a_deterministic_detector_error_backs_off_exponentially_not_a_reopen_storm() -> None:
    clock = FakeClock()

    def boom(f: Frame) -> list[Detection]:
        raise RuntimeError("HAILO_INVALID_OPERATION")

    det = MockDetector(make_config().detector, boom)
    st, queue, _, health = stage(clock, det)
    st.stop.wait = lambda t=None: clock.advance(t or 0) or False  # type: ignore[method-assign, func-returns-value]
    opens_at: list[float] = []
    t0 = clock.seconds()
    while clock.seconds() - t0 < 300:
        queue.put(frame(clock))
        before = det.opened
        st.step()
        if det.opened > before:
            opens_at.append(clock.seconds() - t0)
        clock.advance(0.01)
    gaps = [b - a for a, b in itertools.pairwise(opens_at)]
    assert len(opens_at) <= 14  # 1+2+4+8+16 then every 30 s over 300 s, not one per 3 frames (~10 000)
    assert all(b >= a - 0.1 for a, b in itertools.pairwise(gaps)) and max(gaps) <= 31.0
    assert health.has("detector")


def test_a_sighting_is_stamped_at_its_own_row() -> None:
    clock = FakeClock()
    det = MockDetector(make_config().detector, lambda f: [Detection("target", 0.9, 10, 200, 50, 280)])
    st, queue, pub, _ = stage(clock, det)
    f = Frame(1, clock() - 50_000_000, clock(), "mid_exposure_row", 640, 480, None, 24_000_000, None)
    queue.put(f)
    st.step()
    (s,) = pub.offers
    assert s.capture_mono_ns == f.capture_mono_ns + 12_000_000  # row 240 of 480: half the 24 ms readout
    assert s.basis == "mid_exposure_row" and s.sigma_us is None


def test_a_detection_in_the_airframe_mask_is_counted_and_never_offered() -> None:
    """Flights of 2026-12-18: drone 1's landing leg (a red band at the picture's left border) was published as
    `red` at up to 93 %."""
    clock = FakeClock()
    leg = Detection("target", 0.93, 0, 352, 13, 379)  # the leg's box of the recording, in this 640 x 480 picture
    sheet = Detection("target", 0.84, 122, 260, 143, 271)
    det = MockDetector(make_config().detector, lambda f: [leg, sheet])
    st, queue, pub, health = stage(clock, det, airframe_mask=[{"rect": [0.0, 0.55, 0.08, 1.0]}])
    queue.put(frame(clock))
    st.step()
    assert [s.detection for s in pub.offers] == [sheet]
    assert health.counters["ignored:airframe"] == 1 and health.counters["sightings"] == 1
    # Without a mask (the default) both are offered, as before.
    st, queue, pub, health = stage(clock, det)
    queue.put(frame(clock))
    st.step()
    assert [s.detection for s in pub.offers] == [leg, sheet] and health.counters["ignored:airframe"] == 0
