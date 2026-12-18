"""Which detections count: the one place that decides whether a detection is reported, and why not.

The detector stage (what is published), video out (what is drawn as counting) and the guidance stream (what
may become a candidate or a measurement) all ask `verdict()`, so the three never disagree about a box.

The checks, in order; the first that fails names the reason:

- `invalid`: a box outside the picture or a score that is not a number (`Detection.valid_for`);
- `label`: a class `reports.subjects` does not map to a mission subject;
- `airframe`: the box centre lies in a region of `reports.airframe_mask`, where this camera sees the drone
  itself (flights of 2026-12-18: drone 1's landing leg carries a red band and scored up to 0.93 as `red`);
- `low-confidence`: under `reports.min_confidence`.

`verdict()` keeps no state and reads no clock. `Confirmation` is the one check over time: it stands between
the detector stage and the publisher (reports only) and passes a sighting on only when the same subject was
seen at about the same place in other pictures just before (`reports.confirm`, off by default).
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from typing import Literal, Protocol

from .config import Config, ConfirmConfig, MaskRegion, ReportsConfig
from .health import Health
from .model import Detection, Sighting
from .reports import EDGE_PX

NS = 1_000_000_000
# Sightings remembered per subject: more than one subject's boxes in the longest window at the highest frame
# rate would need (10 s x 60 fps), so bounded here; the oldest fall out first, which can only make it stricter.
CONFIRM_KEPT = 256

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


class _Sink(Protocol):
    def offer(self, s: Sighting) -> None: ...


class Confirmation:
    """A sighting sink that passes on only confirmed sightings (pipeline.SightingSink on both sides).

    A sighting is confirmed when the same subject was detected in at least `count - 1` **other pictures**
    captured within `window_s` before it, each with its box centre within `gate` frame widths of this one. A
    target in view passes from its `count`-th picture on (at 25 fps and count 3: 80 ms later) and keeps passing
    while it is seen; a stray box in one picture, or boxes that jump about the picture, never pass. Every
    sighting is judged the same way: there is no "confirmed" state to get stuck in, and nothing to reset.

    Unconfirmed sightings are counted `ignored:unconfirmed`. Called on the detector's thread only."""

    def __init__(self, inner: _Sink, cfg: ConfirmConfig, health: Health) -> None:
        self.inner, self.cfg, self.health = inner, cfg, health
        # Per subject: (the picture's receipt time, which names the picture; capture time; centre u, v).
        self._seen: dict[str, deque[tuple[int, int, float, float]]] = {}

    def offer(self, s: Sighting) -> None:
        d = s.detection
        width = max(1, s.frame_width)  # both axes in frame widths, as the guidance association does
        u, v = (d.x_min + d.x_max) / 2 / width, (d.y_min + d.y_max) / 2 / width
        seen = self._seen.setdefault(s.subject, deque(maxlen=CONFIRM_KEPT))
        horizon = s.capture_mono_ns - int(self.cfg.window_s * NS)
        while seen and seen[0][1] < horizon:
            seen.popleft()
        pictures = {picture for picture, capture, pu, pv in seen
                    if picture != s.received_mono_ns and capture <= s.capture_mono_ns
                    and math.hypot(pu - u, pv - v) <= self.cfg.gate}
        seen.append((s.received_mono_ns, s.capture_mono_ns, u, v))
        if len(pictures) + 1 >= self.cfg.count:
            self.inner.offer(s)
        else:
            self.health.count("ignored:unconfirmed")
