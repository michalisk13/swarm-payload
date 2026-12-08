"""Camera and detector stages: faults degrade readiness and are recovered, never raised."""

from __future__ import annotations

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
    for i in range(7):
        queue.put(frame(clock, i))
        st.step()  # never raises
    assert health.counters["detector-errors"] == 7 and health.has("detector")
    assert health.counters["detector-reopened"] == 2 and det.closed == 2 and det.opened == 3
    failing[0] = False
    queue.put(frame(clock))
    st.step()
    assert not health.has("detector") and st.streak == 0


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

    def __init__(self, clock: FakeClock) -> None:
        self.clock, self.opens, self.closes, self.reads = clock, 0, 0, 0

    def open(self) -> None:
        self.opens += 1

    def read(self, timeout_s: float) -> Frame | None:
        self.reads += 1
        if self.reads == 2:
            raise OSError("camera unplugged")
        return frame(self.clock, self.reads)

    def close(self) -> None:
        self.closes += 1


def test_a_camera_fault_closes_backs_off_and_reopens() -> None:
    clock = FakeClock()
    src, queue, health = FlakySource(clock), FrameQueue(8), Health(clock.seconds)
    stop = threading.Event()
    waits: list[float] = []
    stop.wait = lambda t=None: waits.append(t) or False  # type: ignore[method-assign, func-returns-value]
    cam = CameraStage(src, queue, health, stop, clock)
    cam.step()
    cam.step()  # the read fails: closed, degraded, backed off
    assert src.closes == 1 and health.has("camera") and waits == [1.0]
    cam.step()
    assert src.opens == 2 and not health.has("camera") and queue.depth() == 2
