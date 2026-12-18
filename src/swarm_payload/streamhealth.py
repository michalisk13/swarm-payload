"""Is the camera's picture one the target could be seen in? Corrupt (decoder-concealed) and blank frames, and
gaps in the stream, judged on the camera's thread as each frame arrives.

Why: on drone 1's flight of 2026-12-18 (flight 3, 286.47..288.51 s) the SIYI A8's H.265 stream lost its
references for 2.0 s. The decoder filled 51 frames with its concealment (the separate recorder saw the same
frames: it is the stream, not the Pi). The detector ran on them, saw nothing, and the guidance stream told the
node "looked and saw nothing" 25 times a second. A blind camera is not an empty scene.

**The signature** (`blind_reason`, `blind_features`). libavcodec fills what it cannot reconstruct with one value,
mid-scale, colourless and identical in every such block: BGR (130, 130, 130) after the colour conversion. Blocks of
8 x 8 pixels are examined (every third row and column of blocks, all pixels of an examined block), and

- `grey`: the share of examined blocks that are exactly flat at the single most common colourless value within 3 of
  130 is at least `mid_enter_fraction` (0.5) to begin a spell and stays at least `mid_fraction` (0.06) while it lasts
  (the real one began at 0.72 and fell to 0.12; smooth grey ground at the A8's 1.6 Mbit/s reaches 0.33 at most);
- `flat`: the share flat at one single exact value of any colour is at least `solid_fraction` (0.90): a blank frame,
  black, white or one colour such as (0, 135, 0), which a global standard deviation does not catch.

Not the signature: grey in general. Plain grey ground (concrete, asphalt, an overcast sky) is colourless and, after
H.265 at a low rate, has exactly flat blocks as well (the review of 2026-12-18 measured 20 of 20 frames flagged by
a colourless-and-flat rule); but its flat blocks are at the scene's own grey, many different values, none the
decoder's mid-scale. Tests decode four such scenes encoded at 600 kbit/s (tests/fixtures).

**Evidence** (README "Camera blind"; tools/blind_scan.py runs this function on any recording): all of drone 1's
recordings of 2026-12-18, 55,549 frames in 189 files, decoded by FFmpeg at full size: the 51 concealed frames
(segment -11/00004, frames 624..674) have a concealment share of 0.120..0.723, every other frame 0.0 (at most
0.0 over 55,498 frames), and a solid share of at most 0.051. All 51 are flagged, none of the others. The H.265
grey-ground scenes of the tests have at most 0.027 and 0.574. Zero false alarms in 55,498 frames bounds the
per-frame rate below 5.4e-5 at 95 % confidence (the rule of three); consecutive frames are correlated, and nothing
is claimed for scenes unlike these (fog, a lens cap, another camera, GStreamer's colour conversion on the Pi,
a decoder with another concealment value).

**Gaps.** A frame captured more than `gap_ms` after the previous one ends a gap: counted, logged, and kept as
the longest. The detector's spacing on the same flights was at most 90 ms (51,362 intervals; 40 ms typical at
25 fps), so 250 ms is 2.8 times anything seen. A gap needs no frame flag: during it nothing is sent anyway.

Decoder errors are not used here: OpenCV's capture does not report them per frame (README "Camera blind" says what
PyAV gives).
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any

from .config import BlindConfig
from .health import Health
from .logs import log
from .model import Detection, Frame

LOG = logging.getLogger("swarm_payload.streamhealth")
NS = 1_000_000_000


def blind_features(image: Any, cfg: BlindConfig) -> tuple[float, float] | None:
    """(concealment share, solid share) of a picture, or None for one that is not a numpy array with three colour
    channels (the synthetic source, a grey-scale image). Separate from `blind_reason` so that tools/blind_scan.py
    measures exactly the numbers the check compares.

    Every `block_stride`-th row and column of `block` x `block` pixel blocks is examined (a ninth of the picture at
    the default), every pixel of an examined block at full size. A block is *flat* when its pixels are one value in
    all three channels, exactly: the codec's reconstruction of a block with nothing to code, and the decoder's fill
    for one it cannot reconstruct. Both shares are fractions of the examined blocks:

    - concealment share: the flat blocks of the one most common value that is exactly colourless (B = G = R) and
      within `mid_tolerance` of `mid_value`, the decoder's mid-scale (Y = U = V = 128 is 130 in BGR);
    - solid share: the flat blocks of the one most common value, any colour."""
    import numpy as np  # noqa: PLC0415  (numpy is there whenever a real image is)

    shape = getattr(image, "shape", None)
    b, k = cfg.block, cfg.block_stride
    if shape is None or len(shape) != 3 or shape[2] != 3 or shape[0] < b or shape[1] < b:
        return None
    rows, cols = shape[0] // b, shape[1] // b
    # Reduce over each block's rows first, on a view of every k-th strip of rows (8 times faster than reshaping
    # the picture into blocks, which copies it), then over the block's columns at every k-th block.
    strips = image[:rows * b].reshape(rows, b, shape[1], 3)[::k]
    lo = strips.min(axis=1)[:, :cols * b].reshape(-1, cols, b, 3)[:, ::k].min(axis=2)
    hi = strips.max(axis=1)[:, :cols * b].reshape(-1, cols, b, 3)[:, ::k].max(axis=2)
    flat = (lo == hi).all(axis=2)
    total = flat.size
    if not flat.any():
        return 0.0, 0.0
    values = lo[flat].astype(np.int64)  # (n, 3) BGR of each flat block
    codes = values[:, 0] | (values[:, 1] << 8) | (values[:, 2] << 16)
    solid = float(np.bincount(np.unique(codes, return_inverse=True)[1]).max()) / total
    neutral = (values[:, 0] == values[:, 1]) & (values[:, 1] == values[:, 2]) \
        & (np.abs(values[:, 0] - cfg.mid_value) <= cfg.mid_tolerance)
    mid = 0.0
    if neutral.any():
        mid = float(np.bincount(values[neutral, 0]).max()) / total
    return mid, solid


def blind_reason(image: Any, cfg: BlindConfig, in_spell: bool = False) -> str | None:
    """`flat` (the picture is one value, any colour), `grey` (the decoder's concealment) or None (a picture). An
    image that is not a colour numpy array (the synthetic source) is None.

    The concealment's signature is one exact value over a share of the picture's blocks: libavcodec fills what it
    cannot reconstruct with mid-scale, colourless and *identical* in every such block. Plain grey ground (concrete,
    asphalt, an overcast sky) is not that: through an H.265 encoder it also produces exactly flat blocks (the
    residual is zeroed where the texture is faint), but at the scene's own grey, which varies from block to block
    and is not the decoder's mid-scale, so no single mid value reaches the share (README "Camera blind")."""
    features = blind_features(image, cfg)
    return None if features is None else blind_signature(features, cfg, in_spell)


def blind_signature(features: tuple[float, float], cfg: BlindConfig, in_spell: bool) -> str | None:
    """A spell begins at a concealment share of `mid_enter_fraction` and lasts while it stays at `mid_fraction`: the
    real one began at 0.72 and fell to 0.12 over its 51 frames, while smooth grey ground near the decoder's value at
    the A8's 1.6 Mbit/s reached 0.10 to 0.33 (review 2: 11..18 of 20 frames flagged by 0.06 alone). A frame that
    shows the share without a spell in progress is the scene; a blank frame (`flat`) needs no onset."""
    mid, solid = features
    if mid >= (cfg.mid_fraction if in_spell else cfg.mid_enter_fraction):
        return "grey"
    if solid >= cfg.solid_fraction:
        return "flat"
    return None


SEEN_MIN_VALUE = 30  # darker pixels are noise: their saturation says nothing


def blind_unless_seen(frame: Frame, detections: Sequence[Detection], cfg: BlindConfig) -> str | None:
    """`frame.blind`, unless a detection proves the camera sees: a box in which less than `seen_max_mid` of the 8 x 8
    blocks are the concealment's, so the picture there is a picture.

    Why: ground of exactly the decoder's mid grey (the review of 2026-12-18: luma 128, noise sigma 1..2, H.265 at
    600 kbit/s) shows the concealment's blocks over 0.4..0.96 of every frame, which no per-frame number tells from
    the real spell (0.72 falling to 0.12), and a rise in the share does not either (a keyframe moves it by 0.13 on
    such ground). A target found on content is the one fact a concealed picture cannot give: the detector's boxes
    in a concealed region lie on blocks that are all the one value. So the frame stays flagged (it is counted, and
    logged as blind), and a frame with a target found on real content is used. Without a detection the flag stands:
    on such ground the guidance stream is then silent (the node holds, then releases stale-stream) rather than
    claiming `visible: false`."""
    if frame.blind is None or not detections:
        return frame.blind
    import numpy as np  # noqa: PLC0415  (numpy is there whenever a real image is)

    image: Any = frame.image
    shape = getattr(image, "shape", None)
    if shape is None or len(shape) != 3:
        return frame.blind
    b = cfg.block
    exact = replace(cfg, block_stride=1)
    for d in detections:
        x0, y0 = max(0, int(d.x_min) // b * b), max(0, int(d.y_min) // b * b)
        x1, y1 = min(shape[1], -(-int(d.x_max) // b) * b), min(shape[0], -(-int(d.y_max) // b) * b)
        if x1 - x0 < 4 * b or y1 - y0 < 4 * b:
            continue
        crop = image[y0:y1, x0:x1]
        features = blind_features(crop, exact)
        if features is None or features[0] >= cfg.seen_max_mid:
            continue
        # Real colour inside the box: the concealment's noise is colourless, so a share of it that is not is a picture.
        high = crop.max(axis=2).astype(np.int16)
        saturated = (high >= SEEN_MIN_VALUE) & ((high - crop.min(axis=2)) >= cfg.seen_chroma * high)
        if float(saturated.mean()) >= cfg.seen_chroma_share:
            return None
    return frame.blind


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
        with self._lock:
            in_spell = self._blind_since_ns is not None and self._blind_reason == "grey"
        reason = blind_reason(frame.image, self.cfg, in_spell)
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
