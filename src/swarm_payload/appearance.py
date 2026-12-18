"""What the target looks like, kept as a small grey template, for three things the detector's boxes cannot say:
whether a box is the same object (identity), whether a newly seen object is the one that was lost (re-acquisition)
and where the target is in a frame the detector missed (a bridge of bounded length).

A box's content is scaled to a template of `size` pixels on its longer side (area interpolation) and compared by
normalised cross-correlation (TM_CCOEFF_NORMED, -1..1): insensitive to brightness and contrast, so the same
coloured sheet in sun and in shade matches, and a different object of the same colour (another red thing, a
person's jacket) does not. The template follows the target slowly (`alpha`, an exponential average of the
accepted boxes) so that its look may change with distance and light, but one wrong box cannot take it over.

Written for this app; the idea is the one of the owner's reference lock (Marios, v4), none of its code is used.
Needs OpenCV and numpy; imported only by the guidance link, on its worker's thread.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

MIN_SIDE_PX = 4  # a box smaller than this has no content to compare
Box = tuple[float, float, float, float]


def to_grey(image: Any) -> Any:
    """The grey picture the templates are taken from (once per frame)."""
    return image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


ROTATIONS_DEG = (10.0, 20.0, 30.0, 45.0, 60.0)  # tried both ways besides 0; a yaw of the drone turns the target pad
MIN_VISIBLE_AREA = 0.3  # a border-cut box is compared only when it shows this share of the target's full box
ROTATED_SHIFT = 0.05  # the turned template is searched this close around the box only (a wider search finds strangers)
# What a try pays. Trying the template turned and at five sizes (50 tries) lets the best of them match ground, and the
# smaller the box the more: on 2,217 random ground boxes of 0.7 to 1.4 times a lock's size (drone 1, 2026-12-18, four
# recordings, round 5) the best of the tries beat the single direct one by this much at the MEDIAN, by native box
# pixels: 0.47 under 1,200 px (n 767), 0.39 for 1,200..2,500 (n 327), 0.29 above that (n 1,123; 0.285, 0.289, 0.314 in
# its three classes). A try is made to pay that median, so that on average a stranger gains nothing from searching,
# whatever the box size; the target pad's own turned score is then lower (README gives it per lock). The old flat 0.2
# was below the median at every size. Not fitted to make any test pass: the classes were measured on strangers only.
TRY_PENALTY = ((1200.0, 0.47), (2500.0, 0.39), (float("inf"), 0.29))


def try_penalty(native_px: float) -> float:
    """What a turned or resized try pays, by the box's native pixel count (TRY_PENALTY)."""
    return next(p for limit, p in TRY_PENALTY if native_px < limit)


# The size of the target pad against `expected` (the track's box, an average of boxes): a turned square's box is up to
# 1.41 times its side, the range changes, and the average lags. Tried in this order, the likeliest first.
SCALES = (1.0, 0.85, 0.7, 1.2, 1.4)
GOOD_ENOUGH = 0.75  # a turned match this good ends the search (the target pad found; strangers do not get here)
ROTATION_SPAN_DEG = 8.0  # with a known rotation: that and this much either side


# --- colour: what a flat coloured sheet has that a grey template lacks
# ----------------------------------------------- Measured on drone 1's recordings of 2026-12-18 (README, round 5):
# the box-level hue of the coloured pixels (circular mean, OpenCV units 0..179 = 2 degrees each) of the real target
# pad stays within 1.4 / 0.5 / 11.5 units of its value at the lock over the later frames of three locks (near, mid,
# far), while ground boxes land within 15 units of red in 0.6 to 0.9 % of cases and green blobs in none. So the hue is
# compared as ONE number per box, not as a histogram (the histogram of a 27 x 40 px pad was too noisy: its
# intersection with the lock's fell to 0.70).
CHROMA = 0.35  # a pixel is coloured when (max - min) / max of its channels is this much (as streamhealth.py)
MIN_VALUE = 30  # darker pixels are noise
MIN_COLOURED_PX = 8  # fewer coloured pixels than this and the box has no colour to compare
HUE_TOLERANCE = 15.0  # units: the largest measured drift of a real target pad (11.5, far lock) rounded up to a 5
HUE_SPAN = 90.0  # a hue is circular: 180 units round, so the largest difference is 90


def colour_features(bgr: Any, clipped: tuple[int, int, int, int]) -> tuple[float, float] | None:
    """(the circular mean hue of the box's coloured pixels, the coloured share of the box), None when the box has fewer
    than MIN_COLOURED_PX coloured pixels."""
    x0, y0, x1, y1 = clipped
    crop = bgr[y0:y1, x0:x1]
    high = crop.max(axis=2).astype(np.int16)
    coloured = (high >= MIN_VALUE) & ((high - crop.min(axis=2)) >= CHROMA * high)
    n = int(coloured.sum())
    if n < MIN_COLOURED_PX:
        return None
    angle = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[..., 0][coloured].astype(np.float64) * (2.0 * math.pi / 180.0)
    hue = (math.atan2(float(np.sin(angle).mean()), float(np.cos(angle).mean())) % (2.0 * math.pi)) * 90.0 / math.pi
    return hue, n / coloured.size


def colour_match(own: tuple[float, float] | None, box: tuple[float, float] | None) -> float:
    """0..1: the box's coloured pixels are the target's colour (the hue within HUE_TOLERANCE of it, falling to 0 at
    twice that) AND there is enough of it (a coloured sheet turned by a yaw still fills at least half of its box, the
    square's corners being all that is lost: less than half of the target's share is not it)."""
    if own is None or box is None or own[1] <= 0:
        return 0.0
    away = abs((box[0] - own[0] + HUE_SPAN) % (2 * HUE_SPAN) - HUE_SPAN)
    hue = 1.0 if away <= HUE_TOLERANCE else max(0.0, 1.0 - (away - HUE_TOLERANCE) / HUE_TOLERANCE)
    return hue * min(1.0, box[1] / (0.5 * own[1]))


class Appearance:
    """One target's template, and the `anchor` it started from (a template that follows the target slowly must not
    be walked away from it by boxes that slide: an update must also look like the anchor)."""

    def __init__(self, grey: Any, box: Box, size: int = 48, bgr: Any = None) -> None:
        self.size = size
        self.template: Any = None
        self.anchor: Any = None
        self.colour: tuple[float, float] | None = None  # colour_features of the box at the lock, kept with the anchor
        self._rotated: dict[float, Any] = {}  # rotated copies of the template, centre crops (cleared with it)
        self._scaled: dict[tuple[float, float], Any] = {}  # and those made larger or smaller
        self.update(grey, box, 1.0, bgr=bgr)

    def copy(self) -> Appearance:
        other = Appearance.__new__(Appearance)
        other.size = self.size
        other.template = None if self.template is None else self.template.copy()
        other.anchor = None if self.anchor is None else self.anchor.copy()
        other.colour = self.colour
        other._rotated = {}
        other._scaled = {}
        return other

    @staticmethod
    def _clip(grey: Any, box: Box) -> tuple[int, int, int, int] | None:
        h, w = grey.shape[:2]
        x0, y0 = max(0, round(box[0])), max(0, round(box[1]))
        x1, y1 = min(w, round(box[2])), min(h, round(box[3]))
        return (x0, y0, x1, y1) if x1 - x0 >= MIN_SIDE_PX and y1 - y0 >= MIN_SIDE_PX else None

    def _around(self, grey: Any, clipped: tuple[int, int, int, int], shift: float) -> Any:
        """The box and `shift` of its size around it, at the template's scale (never smaller than the template)."""
        x0, y0, x1, y1 = clipped
        h, w = grey.shape[:2]
        th, tw = self.template.shape
        bw, bh = x1 - x0, y1 - y0
        px, py = round(shift * bw), round(shift * bh)
        ax0, ay0, ax1, ay1 = max(0, x0 - px), max(0, y0 - py), min(w, x1 + px), min(h, y1 + py)
        size = (max(tw, round((ax1 - ax0) * tw / bw)), max(th, round((ay1 - ay0) * th / bh)))
        return cv2.resize(grey[ay0:ay1, ax0:ax1], size, interpolation=cv2.INTER_AREA).astype(np.float32)

    @staticmethod
    def _score(image: Any, template: Any) -> tuple[float, tuple[int, int]]:
        _, best, _, at = cv2.minMaxLoc(cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED))
        return (float(best) if np.isfinite(best) else 0.0), (int(at[0]), int(at[1]))

    def update(self, grey: Any, box: Box, alpha: float, min_similarity: float | None = None,
               shift: float = 0.15, bgr: Any = None) -> bool:
        """Blend the box's content into the template with weight `alpha` (1: replace); True when it was.

        A box whose content is a different shape is resized to the template's own, never swapped in for it: one
        wrong box must move the template by `alpha` only, whatever its aspect. With `min_similarity` a box that
        does not look like the ANCHOR (the template at the start; normalised correlation below it, the best match
        within `shift` of the box's size, so a detector's few pixels of jitter do not refuse it) is left out
        altogether, and the content that is blended in is the one aligned to the anchor: a detector whose boxes
        slide off the target pad by a pixel a frame cannot walk the template with them."""
        clipped = self._clip(grey, box)
        if clipped is None:
            return False
        x0, y0, x1, y1 = clipped
        if self.template is None or alpha >= 1.0:
            k = self.size / max(x1 - x0, y1 - y0)
            self.template = cv2.resize(grey[y0:y1, x0:x1], (max(8, round((x1 - x0) * k)), max(8, round((y1 - y0) * k))),
                                       interpolation=cv2.INTER_AREA).astype(np.float32)
            self.anchor = self.template.copy()
            self.colour = None if bgr is None else colour_features(bgr, clipped)
            self._rotated, self._scaled = {}, {}
            return True
        th, tw = self.template.shape
        if min_similarity is None:
            new = cv2.resize(grey[y0:y1, x0:x1], (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32)
        else:
            around = self._around(grey, clipped, shift)
            value, (ax, ay) = self._score(around, self.anchor)
            if value < min_similarity:
                return False
            new = around[ay:ay + th, ax:ax + tw]
        self.template = (1.0 - alpha) * self.template + alpha * new
        self._rotated, self._scaled = {}, {}
        return True

    def _turned(self, angle: float, scale: float) -> Any:
        """The template turned by `angle` and made `scale` times its size (cached with the template)."""
        key = (angle, scale)
        if key not in self._scaled:
            tpl = self._rotation(angle)
            self._scaled[key] = tpl if scale == 1.0 else cv2.resize(
                tpl, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        return self._scaled[key]

    def _rotation(self, angle: float) -> Any:
        """The template turned by `angle` degrees, cut to the part that is still all target (no corners)."""
        if angle not in self._rotated:
            th, tw = self.template.shape
            turned = cv2.warpAffine(self.template, cv2.getRotationMatrix2D((tw / 2, th / 2), angle, 1.0), (tw, th),
                                    borderMode=cv2.BORDER_REFLECT)
            rad = math.radians(abs(angle))
            f = 1.0 / (abs(math.cos(rad)) + abs(math.sin(rad)))
            cw, ch = max(8, round(tw * f)), max(8, round(th * f))
            x, y = (tw - cw) // 2, (th - ch) // 2
            self._rotated[angle] = turned[y:y + ch, x:x + cw]
        return self._rotated[angle]

    def similarity(self, grey: Any, box: Box, expected: tuple[float, float] | None = None,
                   shift: float = 0.15, rotation_deg: float | None = None, bgr: Any = None) -> float | None:
        """The grey structure's similarity (`_grey_similarity`) times, when the colour picture is given and the
        target's colour was kept, how much the box has of the target's colour (`colour_match`): a flat coloured sheet is
        told from ground of the same texture by its colour, which grey correlation of a small box cannot (round 5)."""
        best = self._grey_similarity(grey, box, expected, shift, rotation_deg)
        if best is None or bgr is None or self.colour is None:
            return best
        clipped = self._clip(grey, box)
        return best * colour_match(self.colour, None if clipped is None else colour_features(bgr, clipped))

    def _grey_similarity(self, grey: Any, box: Box, expected: tuple[float, float] | None = None,
                         shift: float = 0.15, rotation_deg: float | None = None) -> float | None:
        """Normalised correlation of the box's content with the template, None when either has no content or the
        box says too little to compare.

        Robust to what a detector's box does to the same object: it is a few pixels off (the best match is searched
        within `shift` of the box's size around it); where the picture's border cuts it, the visible part is
        compared with the same part of the template (`expected`: the target's full box in pixels, which sets the
        scale), and a sliver under `MIN_VISIBLE_AREA` of it is not compared at all (it matches strangers); and the
        target pad may be turned (the drone yawed): with `expected` the template is also tried turned by
        `ROTATIONS_DEG` either way, or, when the rotation is known (`rotation_deg`, from the pose stream), by that
        and `ROTATION_SPAN_DEG` either side."""
        clipped = self._clip(grey, box)
        if clipped is None or self.template is None:
            return None
        x0, y0, x1, y1 = clipped
        h, w = grey.shape[:2]
        th, tw = self.template.shape
        bw, bh = x1 - x0, y1 - y0
        touches = x0 <= 0 or y0 <= 0 or x1 >= w or y1 >= h
        if touches and expected is not None and (bw < 0.9 * expected[0] or bh < 0.9 * expected[1]):
            if bw * bh < MIN_VISIBLE_AREA * expected[0] * expected[1]:
                return None
            k = max(tw, th) / max(1.0, *expected)
            cw, ch = max(8, round(bw * k)), max(8, round(bh * k))
            if cw <= tw and ch <= th:
                part = cv2.resize(grey[y0:y1, x0:x1], (cw, ch), interpolation=cv2.INTER_AREA).astype(np.float32)
                return self._score(self.template, part)[0]
        best = self._score(self._around(grey, clipped, shift), self.template)[0]
        if expected is None or best >= GOOD_ENOUGH:
            return best  # (a match as good as that needs no turned search)
        # The target pad turned: look for the template turned, near the box, at the scales of SCALES times `expected`
        # (the box of a turned square is larger than the square, the track's size is an average, the range changes).
        k = max(tw, th) / max(1.0, *expected)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        half = max(bw, bh, *expected) * (0.5 + ROTATED_SHIFT) + 2
        rx0, ry0 = max(0, int(cx - half)), max(0, int(cy - half))
        rx1, ry1 = min(w, int(cx + half)), min(h, int(cy + half))
        if rx1 - rx0 < MIN_SIDE_PX or ry1 - ry0 < MIN_SIDE_PX:
            return best
        region = cv2.resize(grey[ry0:ry1, rx0:rx1], None, fx=k, fy=k, interpolation=cv2.INTER_AREA).astype(np.float32)
        if rotation_deg is None:
            angles = [s * a for a in ROTATIONS_DEG for s in (1.0, -1.0)]
        else:
            angles = [rotation_deg + d for d in (-ROTATION_SPAN_DEG, 0.0, ROTATION_SPAN_DEG)]
        angles.sort(key=abs)  # the likeliest first, so that a good match ends the search early
        pay = try_penalty(bw * bh)
        for angle in angles:
            for scale in SCALES:
                tpl = self._turned(angle, scale)
                if region.shape[0] >= tpl.shape[0] and region.shape[1] >= tpl.shape[1]:
                    best = max(best, self._score(region, tpl)[0] - pay)
            if best >= GOOD_ENOUGH:
                break
        return best

    def search(self, grey: Any, centre: tuple[float, float], size: tuple[float, float],
               radius: float) -> tuple[float, float, float] | None:
        """The best match of the template around `centre` for an object of `size` pixels, within `radius`
        pixels: (x, y, score) of its centre, or None."""
        if self.template is None:
            return None
        th, tw = self.template.shape
        k = tw / max(1.0, size[0])  # frame pixels to template pixels
        h, w = grey.shape[:2]
        x0, y0 = int(max(0, centre[0] - size[0] / 2 - radius)), int(max(0, centre[1] - size[1] / 2 - radius))
        x1, y1 = int(min(w, centre[0] + size[0] / 2 + radius)), int(min(h, centre[1] + size[1] / 2 + radius))
        if x1 - x0 < MIN_SIDE_PX or y1 - y0 < MIN_SIDE_PX:
            return None
        region = cv2.resize(grey[y0:y1, x0:x1], None, fx=k, fy=k, interpolation=cv2.INTER_AREA).astype(np.float32)
        if region.shape[0] < th or region.shape[1] < tw:
            return None
        _, best, _, at = cv2.minMaxLoc(cv2.matchTemplate(region, self.template, cv2.TM_CCOEFF_NORMED))
        if not np.isfinite(best):
            return None
        return x0 + (at[0] + tw / 2.0) / k, y0 + (at[1] + th / 2.0) / k, float(best)
