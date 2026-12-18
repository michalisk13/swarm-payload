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

from typing import Any

import cv2
import numpy as np

MIN_SIDE_PX = 4  # a box smaller than this has no content to compare
Box = tuple[float, float, float, float]


def to_grey(image: Any) -> Any:
    """The grey picture the templates are taken from (once per frame)."""
    return image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


class Appearance:
    """One target's template."""

    def __init__(self, grey: Any, box: Box, size: int = 48) -> None:
        self.size = size
        self.template: Any = None
        self.update(grey, box, 1.0)

    def copy(self) -> Appearance:
        other = Appearance.__new__(Appearance)
        other.size, other.template = self.size, None if self.template is None else self.template.copy()
        return other

    @staticmethod
    def _clip(grey: Any, box: Box) -> tuple[int, int, int, int] | None:
        h, w = grey.shape[:2]
        x0, y0 = max(0, round(box[0])), max(0, round(box[1]))
        x1, y1 = min(w, round(box[2])), min(h, round(box[3]))
        return (x0, y0, x1, y1) if x1 - x0 >= MIN_SIDE_PX and y1 - y0 >= MIN_SIDE_PX else None

    def update(self, grey: Any, box: Box, alpha: float, min_similarity: float | None = None) -> bool:
        """Blend the box's content into the template with weight `alpha` (1: replace); True when it was.

        A box whose content is a different shape is resized to the template's own, never swapped in for it: one
        wrong box must move the template by `alpha` only, whatever its aspect. With `min_similarity` a box that
        does not look like the template (normalised correlation below it) is left out altogether: a detection
        of another object must not teach the target's look."""
        clipped = self._clip(grey, box)
        if clipped is None:
            return False
        x0, y0, x1, y1 = clipped
        crop = grey[y0:y1, x0:x1]
        if self.template is None or alpha >= 1.0:
            k = self.size / max(x1 - x0, y1 - y0)
            self.template = cv2.resize(crop, (max(8, round((x1 - x0) * k)), max(8, round((y1 - y0) * k))),
                                       interpolation=cv2.INTER_AREA).astype(np.float32)
            return True
        h, w = self.template.shape
        new = cv2.resize(crop, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
        if min_similarity is not None:
            value = float(cv2.matchTemplate(new, self.template, cv2.TM_CCOEFF_NORMED)[0, 0])
            if not np.isfinite(value) or value < min_similarity:
                return False
        self.template = (1.0 - alpha) * self.template + alpha * new
        return True

    def similarity(self, grey: Any, box: Box, expected: tuple[float, float] | None = None,
                   shift: float = 0.15) -> float | None:
        """Normalised correlation of the box's content with the template, None when either has no content.

        Robust to what a detector's box does to the same object: it is a few pixels off (the best match is searched
        within `shift` of the box's size around it), and where the picture's border cuts it the part that is
        visible is compared with the same part of the template (`expected`: the target's full box in pixels, which
        sets the scale; a box shorter than it that touches the border is cut). Review 2 measured 0.465 for a
        10 px cut, 0.21 for 25 px and 0.25 for a 10 px offset of the same target pad, against 0.45 to refuse it."""
        clipped = self._clip(grey, box)
        if clipped is None or self.template is None:
            return None
        x0, y0, x1, y1 = clipped
        h, w = grey.shape[:2]
        th, tw = self.template.shape
        bw, bh = x1 - x0, y1 - y0
        touches = x0 <= 0 or y0 <= 0 or x1 >= w or y1 >= h
        if touches and expected is not None and (bw < 0.9 * expected[0] or bh < 0.9 * expected[1]):
            k = max(tw, th) / max(1.0, max(expected))
            cw, ch = max(8, round(bw * k)), max(8, round(bh * k))
            if cw <= tw and ch <= th:
                part = cv2.resize(grey[y0:y1, x0:x1], (cw, ch), interpolation=cv2.INTER_AREA).astype(np.float32)
                value = float(cv2.matchTemplate(self.template, part, cv2.TM_CCOEFF_NORMED).max())
                return value if np.isfinite(value) else 0.0
        px, py = round(shift * bw), round(shift * bh)
        ax0, ay0, ax1, ay1 = max(0, x0 - px), max(0, y0 - py), min(w, x1 + px), min(h, y1 + py)
        kx, ky = tw / bw, th / bh
        around = cv2.resize(grey[ay0:ay1, ax0:ax1], (max(tw, round((ax1 - ax0) * kx)), max(th, round((ay1 - ay0) * ky))),
                            interpolation=cv2.INTER_AREA).astype(np.float32)
        value = float(cv2.matchTemplate(around, self.template, cv2.TM_CCOEFF_NORMED).max())
        return value if np.isfinite(value) else 0.0  # a flat crop has no correlation: it is not a match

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
