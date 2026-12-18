"""Is the camera's picture one the target could be seen in? Corrupt (decoder-concealed) and blank frames, and
gaps in the stream, judged on the camera's thread as each frame arrives.

Why: on drone 1's flight of 2026-12-18 (flight 3, 286.47..288.51 s) the SIYI A8's H.265 stream lost its
references for 2.0 s. The decoder filled 51 frames with its concealment grey (the separate recorder saw the
same frames: it is the stream, not the Pi). The detector ran on them, saw nothing, and the guidance stream
told the node "looked and saw nothing" 25 times a second. A blind camera is not an empty scene.

**The check** (`blind_reason`), on every `stride`-th pixel of every `stride`-th row (160 x 90 samples of a
1280 x 720 frame, copied once; 0.7 ms on the laptop, not measured on a Pi):

- `grey`: the fraction of samples with all three channels within `grey_tolerance` of 128 (the decoder's
  concealment value) is at least `grey_fraction`;
- `flat`: the samples' standard deviation is below `flat_std` (a black, white or one-colour frame).

**Thresholds and the evidence** (README "Camera blind"; tools/blind_scan.py runs this function on any recording).
Every frame of drone 1's four recordings of 2026-12-18 (55,549 frames, 189 files), decoded by FFmpeg at full size:

| feature (tolerance 12, stride 8) | 55,498 good frames | 51 concealed frames |
|---|---|---|
| grey fraction | max 0.120 | 0.769 .. 0.973 |
| standard deviation | min 35.4 | 4.2 .. 15.3 |

`grey_fraction` 0.40 sits 0.28 above the worst good frame and 0.37 below the best concealed one: no good frame
was flagged and every concealed one was. Zero false alarms in 55,498 frames bounds the per-frame false alarm rate
below 5.4e-5 at 95 % confidence (the rule of three, 3/n); consecutive frames are correlated, so the independent
evidence is smaller than n, and nothing is claimed for frames unlike these (fog, a lens cap, another camera,
GStreamer's colour conversion on the Pi). `flat_std` 2.0 is far below any real picture (good minimum 35.4); no
flat frame occurred, so that branch is a guard, not a measurement.

**Gaps.** A frame captured more than `gap_ms` after the previous one ends a gap: counted, logged, and kept as
the longest. The detector's spacing on the same flights was at most 90 ms (51,362 intervals; 40 ms typical at
25 fps), so 250 ms is 2.8 times anything seen. A gap needs no frame flag: during it nothing is sent anyway.

Decoder errors are not used: OpenCV's capture (FFmpeg or GStreamer) does not report them per frame.
"""

from __future__ import annotations

import functools
import logging
import threading
from collections.abc import Callable
from dataclasses import replace
from typing import Any

from .config import BlindConfig
from .health import Health
from .logs import log
from .model import Frame

LOG = logging.getLogger("swarm_payload.streamhealth")
NS = 1_000_000_000
CONCEALMENT_VALUE = 128  # libavcodec's grey for a block it cannot reconstruct (8-bit, mid-scale)


def blind_reason(image: Any, cfg: BlindConfig) -> str | None:
    """`grey`, `flat` or None (a picture). An image that is not a numpy array (the synthetic source) is None."""
    shape = getattr(image, "shape", None)
    if shape is None or len(shape) < 2 or shape[0] == 0 or shape[1] == 0:
        return None
    import numpy as np  # noqa: PLC0415  (numpy is there whenever a real image is)

    # One contiguous copy of the samples (cache-friendly), then a lookup table instead of two comparisons.
    sample = np.ascontiguousarray(image[::cfg.stride, ::cfg.stride])
    if sample.size == 0:
        return None
    near = _near_grey(cfg.grey_tolerance)[sample]
    grey = near if near.ndim == 2 else np.logical_and.reduce(near, axis=2)
    if np.count_nonzero(grey) >= cfg.grey_fraction * grey.size:
        return "grey"
    if float(sample.std(dtype=np.float32)) < cfg.flat_std:
        return "flat"
    return None


@functools.cache
def _near_grey(tolerance: int) -> Any:
    """For each 8-bit value: is it within `tolerance` of the concealment value?"""
    import numpy as np  # noqa: PLC0415

    lut = np.zeros(256, dtype=bool)
    lut[max(0, CONCEALMENT_VALUE - tolerance):min(255, CONCEALMENT_VALUE + tolerance) + 1] = True
    return lut


class StreamHealth:
    """Judges each frame the camera stage takes (`check`), counts and logs the blind spells and the gaps.
    `check` is on the camera's thread; `status` may be called from any thread."""

    def __init__(self, cfg: BlindConfig, health: Health, now_ns: Callable[[], int]) -> None:
        self.cfg, self.health, self.now_ns = cfg, health, now_ns
        self._lock = threading.Lock()
        self._last_capture_ns: int | None = None
        self._blind_since_ns: int | None = None
        self._blind_reason: str | None = None
        self.frames = self.blind_frames = self.gaps = self.spells = 0
        self.longest_gap_ms = 0.0
        self.longest_blind_ms = 0.0

    def check(self, frame: Frame) -> Frame:
        if not self.cfg.enabled:
            return frame
        reason = blind_reason(frame.image, self.cfg)
        with self._lock:
            self.frames += 1
            last, self._last_capture_ns = self._last_capture_ns, frame.capture_mono_ns
            if last is not None and (gap_ms := (frame.capture_mono_ns - last) / 1e6) > self.cfg.gap_ms:
                self.gaps += 1
                self.longest_gap_ms = max(self.longest_gap_ms, gap_ms)
                self.health.count("stream-gaps")
                log(LOG, logging.WARNING, "stream-gap", gap_ms=round(gap_ms, 1), seq=frame.seq)
            if reason is not None:
                self.blind_frames += 1
                self.health.count(f"camera-blind:{reason}")
                if self._blind_since_ns is None:
                    self._blind_since_ns, self._blind_reason = frame.capture_mono_ns, reason
                    self.spells += 1
                    self.health.degrade("camera-blind", f"the picture is {reason} (corrupt or blank)")
                    log(LOG, logging.WARNING, "camera-blind", reason=reason, seq=frame.seq)
            elif self._blind_since_ns is not None:
                lasted_ms = (frame.capture_mono_ns - self._blind_since_ns) / 1e6
                self.longest_blind_ms = max(self.longest_blind_ms, lasted_ms)
                self.health.recover("camera-blind")
                log(LOG, logging.INFO, "camera-sees", blind_ms=round(lasted_ms, 1), reason=self._blind_reason)
                self._blind_since_ns = self._blind_reason = None
        return frame if reason is None else replace(frame, blind=reason)

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {"blind": self._blind_reason, "frames": self.frames, "blind_frames": self.blind_frames,
                    "blind_spells": self.spells, "longest_blind_ms": round(self.longest_blind_ms, 1),
                    "gaps": self.gaps, "longest_gap_ms": round(self.longest_gap_ms, 1)}
