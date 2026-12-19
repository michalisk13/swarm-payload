"""How the camera moved between two frames, measured from the picture itself.

The target pad's place in the next frame depends on where it was and on how the camera turned; the
first needs the track, the second needs nothing but the background. Sparse background features (good
features to track) are followed from the previous frame to this one with pyramidal Lucas-Kanade, each
checked by following it back (forward-backward error), and a homography is fitted to the survivors with
RANSAC. A homography is exact for a pure rotation of the camera and a good model of a flat ground seen from
a height, which is what a drone over a field is.

The target's own box (plus a margin) is masked out so that its motion does not count as the camera's, and
so are the picture's borders (lens vignetting, the airframe). Everything runs at a reduced scale (`scale`,
default 0.25 with 100 features): the transfer error stays at the pixel level of the full frame. Measured on 696 real
frames of drone 1's flights of 2026-12-18 against a full-size reference: error 0.07 px median, 2.0 px p95 at 0.25 /
100 (0.04 and 1.7 px at 0.4 / 200).
**Cost, laptop core:** 4.3 to 5.3 ms median at 0.25 / 100, 8 to 11 ms (p95 10 to 17) at 0.4 / 200.
**Cost, Pi 5 (measured on drone 1 on the bench, other services running, 2026-12-18, the other session's pi-
bench/ego_results.jsonl):** 0.25 / 100 median 6.25 ms, p95 7.26, p99 7.96, max 41.0 with OpenCV's default 4 threads,
8.18 ms median single-threaded; 0.4 / 200 median 9.84 ms (4 threads), 16.0 single-threaded.
The service sets OpenCV's thread count (`guidance.opencv_threads`, default 1: the app shares the Pi with the VIO and
the node), and a call that passes `budget_ms` (`guidance.ego_budget_ms`, 25) between its stages gives no result
(`overrun`) instead of finishing late. The link skips it while nothing is tracked, and masks the airframe
(`guidance.ego_mask`) from its features.
It is one source of the camera's motion, behind `GuidanceLink._measure_ego`, which returns an `EgoResult` (a matrix
or none): a source that predicts it from the camera's attitude at the capture instant can replace it behind the same
result, with this one kept as the fallback. When too few features survive (a blind or blank frame, a featureless
scene, a gap of seconds between the two frames) there is no result, never a guess: `__call__` returns a result with
`h=None`, and the track widens its uncertainty instead of moving.

Written for this app. The method is the one the owner's reference lock of Marios (v4 yolo_lock.py) uses; none
of its code is copied (docs/camera-integration-2026-12-16.md: reference, not a dependency).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

MIN_FEATURES = 15  # fewer found in the previous frame: no result
MIN_TRACKED = 12  # fewer that survive the forward-backward check
MIN_INLIERS = 10
FB_MAX_PX = 1.0  # forward-backward error at the reduced scale
RANSAC_PX = 2.0  # inlier distance at the reduced scale

Box = tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class EgoResult:
    """`h`: the 3x3 matrix, row-major, taking a pixel of the previous frame to the same background point in
    this one (full-frame pixels); None when it could not be measured. `inliers` / `tracked`: the evidence."""

    h: tuple[float, ...] | None
    tracked: int = 0
    inliers: int = 0
    overrun: bool = False  # abandoned between two stages: it had used more than its budget


class EgoMotion:
    """Feeds on consecutive frames; `__call__` is on one thread (the link's worker)."""

    def __init__(self, scale: float = 0.25, max_features: int = 100, margin: float = 0.05,
                 box_margin: float = 0.2, masks: tuple[Box, ...] = (), budget_ms: float = 0.0,
                 clock: Callable[[], float] = time.perf_counter) -> None:
        import cv2  # noqa: PLC0415  (only the part that measures needs it: EgoResult and the maths are plain)
        import numpy as np  # noqa: PLC0415

        self._cv2, self._np = cv2, np
        self.scale, self.max_features, self.margin, self.box_margin = scale, max_features, margin, box_margin
        # Regions of the picture (fractions x0, y0, x1, y1) that are the airframe: fixed to the camera, they would
        # vote for "no motion" wherever the background has little texture.
        self.masks = masks
        self.budget_s, self._clock = budget_ms / 1e3, clock  # budget_ms 0: unbounded
        self.overruns = 0
        self._prev: Any = None
        self.frames = self.ok = 0  # calls that had a previous frame, and those that gave a matrix

    def reset(self) -> None:
        """Forget the previous frame (a gap or a blind spell: the next call has nothing to compare with)."""
        self._prev = None

    def __call__(self, image: Any, exclude: Box | None = None) -> EgoResult | None:
        """The camera's motion from the previous frame to `image` (BGR or grey), or None for the first frame.
        `exclude` is a box in full-frame pixels (x0, y0, x1, y1) whose content must not count."""
        cv2, s = self._cv2, self.scale
        small = cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        grey = small if small.ndim == 2 else cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        prev, self._prev = self._prev, grey
        if prev is None or prev.shape != grey.shape:
            return None
        self.frames += 1
        result = self._measure(prev, grey, exclude)
        self.ok += result.h is not None
        return result

    def _over(self, started: float) -> bool:
        """Has this measure used its budget? Checked between the stages (a stage cannot be cut short), so one slow
        stage costs its own time, and the stages after it are not spent: a 41 ms outlier on the Pi becomes at most
        the stage that was slow."""
        if self.budget_s > 0 and self._clock() - started > self.budget_s:
            self.overruns += 1
            return True
        return False

    def _measure(self, prev: Any, grey: Any, exclude: Box | None) -> EgoResult:
        cv2, np, s = self._cv2, self._np, self.scale
        h, w = grey.shape
        mask = np.zeros_like(grey)
        mx, my = int(self.margin * w), int(self.margin * h)
        mask[my:h - my, mx:w - mx] = 255
        for fx0, fy0, fx1, fy1 in self.masks:
            mask[int(fy0 * h):int(fy1 * h) + 1, int(fx0 * w):int(fx1 * w) + 1] = 0
        if exclude is not None:
            x1, y1, x2, y2 = (v * s for v in exclude)
            pw, ph = self.box_margin * (x2 - x1), self.box_margin * (y2 - y1)
            mask[max(0, int(y1 - ph)):max(0, int(y2 + ph) + 1), max(0, int(x1 - pw)):max(0, int(x2 + pw) + 1)] = 0
        started = self._clock()
        p0 = cv2.goodFeaturesToTrack(prev, self.max_features, 0.01, 8, mask=mask, blockSize=7)
        if p0 is None or len(p0) < MIN_FEATURES:
            return EgoResult(None)
        if self._over(started):
            return EgoResult(None, overrun=True)
        lk = {"winSize": (21, 21), "maxLevel": 3,
              "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03)}
        p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, grey, p0, None, **lk)
        if self._over(started):
            return EgoResult(None, overrun=True)
        back, st2, _ = cv2.calcOpticalFlowPyrLK(grey, prev, p1, None, **lk)
        if self._over(started):
            return EgoResult(None, overrun=True)
        good = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm(p0 - back, axis=2).ravel() < FB_MAX_PX)
        n = int(good.sum())
        if n < MIN_TRACKED:
            return EgoResult(None, n)
        hs, inliers = cv2.findHomography(p0[good], p1[good], cv2.RANSAC, RANSAC_PX)
        if hs is None or inliers is None or int(inliers.sum()) < MIN_INLIERS:
            return EgoResult(None, n, 0 if inliers is None else int(inliers.sum()))
        scale = np.diag([s, s, 1.0])
        full = np.linalg.inv(scale) @ hs @ scale
        if not np.all(np.isfinite(full)) or abs(full[2, 2]) < 1e-9:
            return EgoResult(None, n, int(inliers.sum()))
        full = full / full[2, 2]
        return EgoResult(tuple(float(v) for v in full.ravel()), n, int(inliers.sum()))


def apply_h(h: tuple[float, ...], x: float, y: float) -> tuple[float, float]:
    """The point (x, y) moved by the matrix."""
    w = h[6] * x + h[7] * y + h[8]
    return (h[0] * x + h[1] * y + h[2]) / w, (h[3] * x + h[4] * y + h[5]) / w


def jacobian(h: tuple[float, ...], x: float, y: float) -> tuple[float, float, float, float]:
    """d(x', y') / d(x, y) of `apply_h` at (x, y): (dxx, dxy, dyx, dyy)."""
    w = h[6] * x + h[7] * y + h[8]
    xp, yp = apply_h(h, x, y)
    return ((h[0] - xp * h[6]) / w, (h[1] - xp * h[7]) / w, (h[3] - yp * h[6]) / w, (h[4] - yp * h[7]) / w)
