"""The stream clock: jittered arrivals in, capture-grade times out. Times in ms; the truth is known."""

from __future__ import annotations

import random

import pytest

from swarm_payload.streamclock import StreamClock

MIN_FRAMES = StreamClock(25).min_frames  # 25: the spans are in seconds, these are their frames at 25 fps
STEP_FRAMES = StreamClock(25).step_frames  # 12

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


Run = tuple[StreamClock, list[tuple[float, float]], list[float | None]]


def late_run(lag_ms: float, frames: int, at: int = 300, n: int = 420) -> Run:
    """Regular frames; `frames` of them from index `at` arrive `lag_ms` late (a stall or a decoder's backlog)."""
    series = [(40.0 * i, START + 40.0 * i + (lag_ms if at <= i < at + frames else 0.0)) for i in range(n)]
    clock = StreamClock(25)
    return clock, series, run(clock, series)


def test_frames_that_arrive_seconds_late_keep_their_true_capture_time_and_are_not_a_clock_step() -> None:
    """Third round: ~1 % of the A8's frames arrive more than 1.8 s after capture; timed from their arrival minus the
    latency, in a turn the ray is off by tens of degrees. Late frames are on one side of the offset for as long as the
    lag lasts, which looked like a step (12 frames in a row) and was adopted as the new offset."""
    clock, series, out = late_run(1800.0, 45)
    assert clock.steps == 0
    for (pts, _), t in zip(series[300:345], out[300:345], strict=True):
        assert t is not None and abs(t - (START + pts)) < 2.0  # the true time, not the arrival's
    assert clock.late_ms == 0.0  # recovered: the last frames were on time
    clock, series, _ = late_run(1800.0, 1, at=300)
    assert clock.steps == 0


def test_a_backlog_flushed_at_once_is_timed_by_its_stream_timestamps() -> None:
    """A stall of 1.8 s, then the 45 frames it held arrive within a few ms."""
    frames = [(40.0 * i, START + 40.0 * i) for i in range(300)]
    frames += [(40.0 * i, START + 40.0 * 344 + 0.1 * (i - 300)) for i in range(300, 345)]  # all arrive at ~344 * 40
    frames += [(40.0 * i, START + 40.0 * i) for i in range(345, 420)]
    clock = StreamClock(25)
    out = run(clock, frames)
    assert clock.steps == 0
    pairs = zip(frames[300:420], out[300:], strict=True)
    assert all(t is not None and abs(t - (START + pts)) < 2.0 for (pts, _), t in pairs)


def test_a_lag_that_does_not_end_is_in_the_end_a_new_offset_and_the_frames_in_between_are_not_mis_timed() -> None:
    clock, series, out = late_run(500.0, 400)  # 0.5 s later for ever (a changed path): after LAG_FRAMES, a step
    assert clock.steps == 1
    # The first LAG_FRAMES are timed true; then the lag is taken for the new offset (it cannot be told from one) and
    # the frames after it are timed by it, 500 ms behind, after the 24 that are not timed at all.
    pairs = zip(series[300:399], out[300:399], strict=True)
    assert all(t is not None and abs(t - (START + pts)) < 2.0 for (pts, _), t in pairs)
    assert out[400:400 + MIN_FRAMES - 1].count(None) >= MIN_FRAMES - 1 - STEP_FRAMES


def test_a_timestamp_wrap_or_reset_is_not_stamped_from_the_old_offset() -> None:
    clock = StreamClock(25)
    # the timestamps start again at 0
    frames = jittered(100) + [(40.0 * i, START + 40.0 * (100 + i)) for i in range(60)]
    out = run(clock, frames)
    assert clock.bad_timestamps >= 1 and clock.steps >= 1
    assert out[100:100 + MIN_FRAMES - 1] == [None] * (MIN_FRAMES - 1)


@pytest.mark.parametrize("before", [30, 60, 120])
def test_a_lag_soon_after_an_open_does_not_drag_the_offset_onto_itself(before: int) -> None:
    """Round 4: with a short window the median moved onto the lagged frames (60 frames, then 99 of 1.8 s late: 40
    frames mis-timed by up to 1800 ms). The offset is held over the frames that were not late."""
    clock, series, out = late_run(1800.0, 99, at=before, n=before + 99 + 50)
    lagged = [(p, t) for (p, _), t in zip(series[before:before + 99], out[before:before + 99], strict=True)]
    assert clock.steps == 0
    assert all(t is not None and abs(t - (START + p)) < 2.0 for p, t in lagged)


@pytest.mark.parametrize("fps", [25, 50])
def test_a_lag_in_the_first_half_second_after_an_open_is_never_timed_by_the_lag(fps: int) -> None:
    """Round 5: a lag that began 12 frames after an open (87 frames of 1.8 s) was still taken into the offset, as only
    25 frames were needed and fewer than that were on time: 87 frames came out 1.8 s wrong. A frame is now given a time
    only when the offset rests on a second of on-time frames; spans are in seconds, so 50 fps gets the same ones."""
    period = 1000.0 / fps
    series = [(period * i, START + period * i + (1800.0 if fps // 2 <= i < fps // 2 + 87 else 0.0)) for i in range(600)]
    out = run(StreamClock(fps), series)
    pairs = enumerate(zip(series, out, strict=True))
    wrong = [i for i, ((p, _), t) in pairs if t is not None and abs(t - START - p) > 2.0]
    assert wrong == []
    assert out[-1] is not None  # and it recovers once a second of on-time frames is known
