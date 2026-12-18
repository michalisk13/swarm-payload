"""When was this picture taken, on the Pi's monotonic clock: from the camera's own frame timestamps.

A decoded frame's arrival time carries the jitter of the network, the decoder and the scheduler. The
stream's timestamp (PTS) does not: the SIYI A8 mini's tick at 40.000 ms, 7 ppm from the Pi's clock (drone 1,
2026-12-15, 1501 frames). Only the offset between the two clocks is unknown, and it is the same for every
frame, so it is estimated over many of them: the median of `arrival - PTS`. A frame's typical arrival is
then its PTS plus that offset, and its capture time is that minus the measured latency, as before.

The median, because `latency_ms` is measured as a median: the same statistic on both sides, so the mean
error is zero. What this cannot see is a constant: exposure to timestamp inside the camera is part of
`latency_ms`, and its uncertainty belongs in the declared sigma.
"""

from __future__ import annotations

import math
from collections import deque
from statistics import median

NS_PER_MS = 1_000_000
# Every span is in SECONDS and turned into frames by the camera's rate (a 30 or 50 fps camera must not get a window
# a third or a fifth as long, nor a lag a third as long to be told from a step).
WINDOW_S = 10.0  # the offset is taken over this long (250 frames at 25 fps): 7 ppm of drift moves it 0.04 ms in half
MIN_S = 1.0  # less on-time stream than this and the offset is not trusted yet (25 frames at 25 fps)
# The timestamps tick evenly, so one that is not a whole number of frames after the last is a clock being
# re-set, not a frame: GStreamer does it once, 19 to 36 ms, 1 to 3 s after it opens the A8 (2026-12-16). The
# offset is void from that frame on. A camera whose timestamps do not tick evenly never gets past this, and
# its frames keep their arrival times: counted, and no worse than without this clock.
GRID_MS = 2.0
# A step of whole frames shows only against the arrivals: a run of frames that all miss the offset on one
# side. Ordinary late frames come alone or in short bursts.
STEP_MS = 8.0
STEP_S = 0.48  # a run of frames this long all missing the offset on one side (12 frames at 25 fps)
# Frames that arrive late (a stall, a backlog; defensive: recorder bursts) lie one side of the
# offset for as long as the lag lasts, which looks just like a step. A step toward EARLIER arrivals is a clock
# re-set (frames cannot arrive before they are captured, the offset is a floor's median); a step toward later ones
# is taken as one only after this long (100 frames at 25 fps), and until then those frames keep their true capture
# time (PTS plus the offset of the frames before them) and are counted as late.
LAG_S = 4.0
LATE_MS = 100.0  # a frame this much behind the typical arrival is late (the A8's own spread is a few ms)


class StreamClock:
    """One per open of the stream, fed by its reader thread only (no lock)."""

    def __init__(self, fps: float) -> None:
        self._period_ms = 1000.0 / fps
        self.window, self.min_frames = round(WINDOW_S * fps), round(MIN_S * fps)
        self.step_frames, self.lag_frames = round(STEP_S * fps), round(LAG_S * fps)
        # The offsets of the frames that were not late: the median is taken over these only, so a lag cannot drag the
        # offset onto itself while the window is still short (the first seconds after an open).
        self._good: deque[float] = deque(maxlen=self.window)
        self._offsets: deque[float] = deque(maxlen=self.window)  # arrival - PTS, ms, relative to the first frame's
        self._base_ns = 0  # the first frame's arrival - PTS: keeps the floats small and exact
        self._last_pts: float | None = None
        self.steps = 0  # times the offset was started again
        self.bad_timestamps = 0  # missing, not finite or not increasing
        # Frames in a row whose timestamps were whole frames apart: a camera whose timestamps are usable has many.
        # While it has fewer than `min_frames` the timestamps themselves are in doubt, not just the offset.
        self.grid_run = 0
        self.late_ms = 0.0  # how far behind its typical arrival the frame last given arrived

    def typical_arrival(self, pts_ms: float, arrival_ns: int) -> int | None:
        """When a frame with this timestamp typically arrives, or None while that is not known well enough
        (the caller then uses the arrival itself, with its wider sigma)."""
        last = self._last_pts
        if not math.isfinite(pts_ms) or pts_ms < 0 or (last is not None and pts_ms == last):
            self.bad_timestamps += 1
            self.grid_run = 0
            return None
        self.grid_run += 1
        if last is not None:
            frames = (pts_ms - last) / self._period_ms
            if pts_ms < last:
                self.bad_timestamps += 1
                self.grid_run = 0
                self._restart()
            elif abs(frames - round(frames)) * self._period_ms > GRID_MS:
                self.grid_run = 0
                self._restart()
        self._last_pts = pts_ms
        raw_ns = arrival_ns - round(pts_ms * NS_PER_MS)
        if not self._offsets:
            self._base_ns = raw_ns
        now = (raw_ns - self._base_ns) / NS_PER_MS
        self._offsets.append(now)
        # The first frame is the baseline, every later one is on time when it is not LATE_MS behind the median of those
        # (a frame EARLIER than it is on time: arrivals are never before the capture). A lag that starts in the
        # first second therefore never enters the offset: until `min_frames` on-time frames are known, no time is given.
        if not self._good or now - median(self._good) <= LATE_MS:
            self._good.append(now)
        if len(self._good) < self.min_frames:
            return None
        offset = median(self._good)
        recent = [o - offset for o in list(self._offsets)[-self.step_frames:]]
        self.late_ms = max(0.0, self._offsets[-1] - offset)
        tail = list(self._offsets)[-self.lag_frames:]
        lagged = len(tail) == self.lag_frames and all(o - offset > LATE_MS for o in tail)
        # A step toward earlier arrivals, or a small one toward later, is a clock re-set at once; a large one toward
        # later (over LATE_MS) is a lag until it has lasted LAG_S.
        level = max(recent) - min(recent) <= 3 * STEP_MS  # a step is a level; a backlog flushing is a ramp down
        if max(recent) < -STEP_MS or (min(recent) > STEP_MS and level and (min(recent) <= LATE_MS or lagged)):
            kept = list(self._offsets)[-self.step_frames:]
            self._restart()
            self._offsets.extend(kept)
            self._good.extend(kept)
            return None
        return raw_ns - round((self._offsets[-1] - offset) * NS_PER_MS) + round(pts_ms * NS_PER_MS)

    def _restart(self) -> None:
        self._offsets.clear()
        self._good.clear()
        self.steps += 1
