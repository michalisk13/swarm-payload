"""The stream clock: jittered arrivals in, capture-grade times out. Times in ms; the truth is known."""

from __future__ import annotations

import random

import pytest

from swarm_payload.streamclock import MIN_FRAMES, STEP_FRAMES, StreamClock

START = 5_000_000.0  # the Pi's clock when the stream's timestamps are 0


def run(clock: StreamClock, frames: list[tuple[float, float]]) -> list[float | None]:
    """Feed (pts, arrival) and return the typical arrivals."""
    out = [clock.typical_arrival(pts, round(arrival * 1e6)) for pts, arrival in frames]
    return [None if t is None else t / 1e6 for t in out]


def jittered(n: int, first: int = 0, shift: float = 0.0, ppm: float = 7.0, seed: int = 1) -> list[tuple[float, float]]:
    """Frames every 40 ms with the A8's measured kind of jitter: some ms, and now and then 30 ms late."""
    rng = random.Random(seed)
    return [(40.0 * i + shift,
             START + 40.0 * i * (1 + ppm * 1e-6) + rng.gauss(0, 3) + (30 if rng.random() < 0.03 else 0))
            for i in range(first, first + n)]


def test_the_jitter_is_removed_and_the_mean_is_kept() -> None:
    frames = jittered(1000)
    out = run(StreamClock(25), frames)
    assert out[: MIN_FRAMES - 1] == [None] * (MIN_FRAMES - 1)  # not trusted until enough frames were seen
    errors = [t - (START + pts) for t, (pts, _) in zip(out, frames, strict=True) if t is not None]
    assert len(errors) == 1000 - MIN_FRAMES + 1
    assert max(abs(e) for e in errors) < 2.0
    assert max(abs(a - START - p) for p, a in frames) > 25.0  # what each arrival alone would have claimed


def test_dropped_frames_do_not_disturb_it() -> None:
    frames = [f for i, f in enumerate(jittered(600)) if i % 7 and not 300 <= i < 320]
    clock = StreamClock(25)
    out = run(clock, frames)
    assert clock.steps == 0 and all(abs(t - START - p) < 2.0 for t, (p, _) in zip(out, frames, strict=True) if t)


@pytest.mark.parametrize("shift", [-21.2, 18.8, 35.9])
def test_a_timestamp_shift_is_never_stamped_with_the_old_offset(shift: float) -> None:
    clock = StreamClock(25)
    frames = jittered(60) + jittered(200, first=60, shift=shift)
    out = run(clock, frames)
    assert clock.steps == 1 and out[60 : 60 + MIN_FRAMES - 1] == [None] * (MIN_FRAMES - 1)
    later = [t - (START + pts - shift) for t, (pts, _) in zip(out[60:], frames[60:], strict=True) if t is not None]
    assert later and max(abs(e) for e in later) < 2.0


def test_a_step_of_whole_frames_is_found_from_the_arrivals() -> None:
    clock = StreamClock(25)
    out = run(clock, jittered(300) + jittered(200, first=300, shift=80.0))
    assert clock.steps == 1 and out[300 + STEP_FRAMES] is None
    assert out[-1] is not None and abs(out[-1] - (START + 40.0 * 499)) < 2.0


def test_a_late_burst_is_not_a_step() -> None:
    frames = jittered(400)
    frames[200:200 + STEP_FRAMES - 2] = [(p, a + 60) for p, a in frames[200:200 + STEP_FRAMES - 2]]
    clock = StreamClock(25)
    out = run(clock, frames)
    assert clock.steps == 0 and all(abs(t - START - p) < 2.5 for t, (p, _) in zip(out, frames, strict=True) if t)


@pytest.mark.parametrize("pts", [float("nan"), float("inf"), -1.0])
def test_an_unusable_timestamp_is_counted_and_the_next_frame_is_fine(pts: float) -> None:
    clock = StreamClock(25)
    run(clock, jittered(100))
    assert run(clock, [(pts, START + 4000)]) == [None] and clock.bad_timestamps == 1
    assert run(clock, [(4040.0, START + 4040)])[0] is not None


def test_a_backend_without_timestamps_never_claims_a_time() -> None:
    clock = StreamClock(25)
    assert run(clock, [(0.0, START + 40 * i) for i in range(100)]) == [None] * 100 and clock.bad_timestamps == 99


def test_a_camera_that_restarts_its_clock_starts_again() -> None:
    clock = StreamClock(25)
    run(clock, jittered(100))
    out = run(clock, [(40.0 * i, START + 9000 + 40 * i) for i in range(40)])
    assert clock.steps == 1 and out[0] is None and out[-1] == pytest.approx(START + 9000 + 40 * 39)
