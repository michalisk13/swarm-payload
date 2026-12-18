"""Which detections count: the one place that decides whether a detection is reported, and why not.

The detector stage (what is published), video out (what is drawn as counting) and the guidance stream (what
may become a candidate or a measurement) all ask `verdict()`, so the three never disagree about a box.

The checks, in order; the first that fails names the reason:

- `invalid`: a box outside the picture or a score that is not a number (`Detection.valid_for`);
- `label`: a class `reports.subjects` does not map to a mission subject;
- `airframe`: the box centre lies in a region of `reports.airframe_mask`, where this camera sees the drone
  itself (flights of 2026-12-18: drone 1's landing leg carries a red band and scored up to 0.93 as `red`);
- `low-confidence`: under `reports.min_confidence`.

Nothing here keeps state or reads a clock.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from .config import Config, MaskRegion, ReportsConfig
from .model import Detection
from .reports import EDGE_PX

Reason = Literal["invalid", "label", "airframe", "low-confidence"]
# The health counter of each reason (the first two are older than this module: their names are kept).
COUNTERS: dict[Reason, str] = {"invalid": "dropped:invalid-detection", "label": "ignored:label",
                               "airframe": "ignored:airframe", "low-confidence": "ignored:low-confidence"}


def camera_pitch_deg(cfg: Config) -> float:
    """The camera's pitch as configured, negative down: the gimbal's when the service keeps one, else the
    fixed mount's. The pitch bounds of an airframe mask region are judged against it."""
    return cfg.gimbal.pitch_deg if cfg.gimbal is not None else cfg.camera.mount.pitch_deg


def touches_edge(d: Detection, width: int, height: int) -> bool:
    """The box is clipped by the picture's border (the rule of the report's `edge_clipped`)."""
    return d.x_min <= EDGE_PX or d.y_min <= EDGE_PX or d.x_max >= width - EDGE_PX or d.y_max >= height - EDGE_PX


def in_airframe_mask(mask: Sequence[MaskRegion], d: Detection, width: int, height: int, pitch_deg: float) -> bool:
    """True when the box centre lies in a region that applies at this camera pitch."""
    if not mask or width <= 0 or height <= 0:
        return False
    u, v = (d.x_min + d.x_max) / 2 / width, (d.y_min + d.y_max) / 2 / height
    for region in mask:
        if region.pitch_min_deg is not None and pitch_deg < region.pitch_min_deg:
            continue
        if region.pitch_max_deg is not None and pitch_deg > region.pitch_max_deg:
            continue
        x0, y0, x1, y1 = region.rect
        if x0 <= u <= x1 and y0 <= v <= y1 and (not region.touching_edge or touches_edge(d, width, height)):
            return True
    return False


def verdict(rc: ReportsConfig, d: Detection, width: int, height: int, pitch_deg: float) -> Reason | None:
    """None: the detection is reported. Otherwise why it is not."""
    if not d.valid_for(width, height):
        return "invalid"
    if d.label not in rc.subjects:
        return "label"
    if in_airframe_mask(rc.airframe_mask, d, width, height, pitch_deg):
        return "airframe"
    if d.confidence < rc.min_confidence:
        return "low-confidence"
    return None
