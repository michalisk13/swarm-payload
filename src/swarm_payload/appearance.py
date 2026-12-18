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

    def update(self, grey: Any, box: Box, alpha: float) -> None:
        """Blend the box's content into the template with weight `alpha` (1: replace)."""
        clipped = self._clip(grey, box)
        if clipped is None:
            return
        x0, y0, x1, y1 = clipped
        k = self.size / max(x1 - x0, y1 - y0)
        new = cv2.resize(grey[y0:y1, x0:x1], (max(8, round((x1 - x0) * k)), max(8, round((y1 - y0) * k))),
                         interpolation=cv2.INTER_AREA).astype(np.float32)
        if self.template is None or alpha >= 1.0 or self.template.shape != new.shape:
            self.template = new
        else:
            self.template = (1.0 - alpha) * self.template + alpha * new

    def similarity(self, grey: Any, box: Box) -> float | None:
        """Normalised correlation of the box's content with the template, None when either has no content."""
        clipped = self._clip(grey, box)
        if clipped is None or self.template is None:
            return None
        x0, y0, x1, y1 = clipped
        h, w = self.template.shape
        crop = cv2.resize(grey[y0:y1, x0:x1], (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
        value = float(cv2.matchTemplate(crop, self.template, cv2.TM_CCOEFF_NORMED)[0, 0])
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
