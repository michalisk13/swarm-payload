"""Drawing the detections on the frame they were detected in (plan §4, H1): box, class, confidence, and a
header line that says how old the picture is and whether a detector looked at it. Detections that are found
but do not count (not reported: the airframe mask, the confidence floor, a class that is no subject) can be
drawn too, dimmed and with the reason.

Pure functions: a B,G,R uint8 numpy image in, one out. The caller's image is copied unless `in_place` is
set. Nothing here decides anything and nothing drawn is fed back into detection.

The header is what keeps a picture from being taken for live when it is not: it carries the frame's
sequence number and age, and its bar turns red with "NO DETECTOR" (no detector ran on this frame) or
"STALE" (the frame is older than the limit). A picture frozen after it was drawn (a dead encoder or
link) cannot be marked by this code; there the sequence number stops counting, which is the sign. A picture
delayed after it was drawn (a queue in the link) cannot be marked here either: the header therefore also
carries the capture time in UTC ("cap 10:22:33.4Z", the Pi's clock), which the viewer compares with the
ground's own clock. It is the frame's capture time, so a repeated picture keeps its time while its age grows.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from .model import Detection

Colour = tuple[int, int, int]  # B, G, R

# The classes of targets_rgb_640 (models/MODELS.md: 0 red, 1 blue, 2 yellow), each drawn in its own colour.
# The blue is lightened: pure (255, 0, 0) is hard to see on grass and on the blue target pad itself.
CLASS_COLOURS: dict[str, Colour] = {"red": (0, 0, 255), "blue": (255, 128, 0), "yellow": (0, 255, 255)}
OTHER_COLOUR: Colour = (0, 255, 0)  # a class this table does not know
TEXT_COLOUR: Colour = (255, 255, 255)
SHADE_COLOUR: Colour = (0, 0, 0)
HEADER_OK_COLOUR: Colour = (40, 40, 40)
HEADER_ALERT_COLOUR: Colour = (0, 0, 200)
MAX_LABEL_CHARS = 24
MAX_HEADER_CHARS = 96
MAX_BOXES = 100  # drawn per frame, the most confident first; the header counts every detection
# A detection that is found but not reported (filters.Reason) is drawn thin, in its class colour mixed with
# grey, with why: the viewer sees that the model found it and that it does not count.
IGNORED_GREY: Colour = (128, 128, 128)
IGNORED_WHY: dict[str, str] = {"airframe": "airframe", "low-confidence": "low conf", "label": "not a subject"}
DEFAULT_STALE_MS = 500.0

DetectorState = Literal["live", "none"]


@dataclass(frozen=True, slots=True)
class Header:
    """What the header line says about one frame."""

    seq: int
    age_ms: float | None  # capture (or receipt) to drawing; None: unknown
    detector: DetectorState = "live"  # "none": no detector ran on this frame (off, closed, or it failed)
    stale_after_ms: float = DEFAULT_STALE_MS
    note: str = ""  # free text at the end (e.g. the detector's frame rate)
    captured_utc_ns: int | None = None  # the capture time on the Pi's UTC clock; None: not shown

    @property
    def stale(self) -> bool:
        return self.age_ms is None or not math.isfinite(self.age_ms) or self.age_ms > self.stale_after_ms

    @property
    def alert(self) -> bool:
        return self.stale or self.detector == "none"


def ascii_text(text: str, limit: int) -> str:
    """OpenCV's built-in fonts draw ASCII only: anything else becomes "?", and the length is bounded."""
    return "".join(c if " " <= c <= "~" else "?" for c in text[:limit])


def header_text(header: Header, detections: int, ignored: int = 0) -> str:
    age = "age ?" if header.age_ms is None or not math.isfinite(header.age_ms) else f"age {header.age_ms:.0f} ms"
    parts = []
    if header.stale:
        parts.append("STALE")
    found = f"AI {detections} det" + (f" +{ignored} ign" if ignored else "")
    parts.append("NO DETECTOR" if header.detector == "none" else found)
    parts += [f"#{header.seq}", age]
    if header.note:
        parts.append(header.note)
    # Last: the header is cut from its end when it does not fit, and the note (the accelerator's state) must
    # not go first. The realistic longest header fits whole at 640x480 and up (tests/test_overlay.py).
    if header.captured_utc_ns is not None:
        parts.append(capture_text(header.captured_utc_ns))
    return ascii_text("  ".join(parts), MAX_HEADER_CHARS)


def capture_text(utc_ns: int) -> str:
    """'cap HH:MM:SS.dZ': the capture time to a tenth of a second, UTC."""
    tenths = utc_ns // 100_000_000
    return f"cap {time.strftime('%H:%M:%S', time.gmtime(tenths // 10))}.{tenths % 10}Z"


def colour_for(label: str) -> Colour:
    return CLASS_COLOURS.get(label, OTHER_COLOUR)


def dimmed(colour: Colour) -> Colour:
    """The class colour half-way to grey: still told apart by class, never taken for a counting box."""
    return ((colour[0] + IGNORED_GREY[0]) // 2, (colour[1] + IGNORED_GREY[1]) // 2,
            (colour[2] + IGNORED_GREY[2]) // 2)


def ignored_text(d: Detection, why: str) -> str:
    reason = IGNORED_WHY.get(why, ascii_text(why, 16))
    return f"{ascii_text(d.label, MAX_LABEL_CHARS)} {min(max(d.confidence, 0.0), 1.0) * 100:.0f}% ignored: {reason}"


def _drawable(d: Detection, frame_w: int, frame_h: int) -> bool:
    return (all(math.isfinite(v) for v in (d.confidence, d.x_min, d.y_min, d.x_max, d.y_max))
            and not (d.x_max <= 0 or d.y_max <= 0 or d.x_min >= frame_w or d.y_min >= frame_h
                     or d.x_min >= d.x_max or d.y_min >= d.y_max))


def _fit(cv2: Any, text: str, scale: float, thickness: int, max_width: int) -> tuple[str, int, int, int]:
    """`text` cut to fit `max_width` pixels, with its width, height and baseline."""
    while True:
        (width, height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
        if width <= max_width or not text:
            return text, int(width), int(height), int(baseline)
        text = text[:-1]


def _label(cv2: Any, image: Any, text: str, x: int, y_top: int, colour: Colour, scale: float,
           thickness: int) -> None:
    """A filled tag with `text`, its top-left at (x, y_top), moved to stay inside the image."""
    frame_h, frame_w = image.shape[:2]
    text, width, height, baseline = _fit(cv2, text, scale, thickness, frame_w - 4)
    if not text:
        return
    box_h = height + baseline + 4
    x = min(max(0, x), max(0, frame_w - width - 4))
    y_top = min(max(0, y_top), max(0, frame_h - box_h))
    cv2.rectangle(image, (x, y_top), (x + width + 4, y_top + box_h), colour, -1)
    # Dark text on the light tags (yellow), white on the others.
    dark = 0.114 * colour[0] + 0.587 * colour[1] + 0.299 * colour[2] > 150
    cv2.putText(image, text, (x + 2, y_top + height + 2), cv2.FONT_HERSHEY_SIMPLEX, scale,
                SHADE_COLOUR if dark else TEXT_COLOUR, thickness, cv2.LINE_AA)


def header_height(frame_height: int) -> int:
    """The header bar's height in pixels for a frame this tall (box labels are kept below it)."""
    return max(10, round(frame_height * 0.05))


def draw(image: Any, detections: Sequence[Detection], header: Header | None = None, *,
         in_place: bool = False, ignored: Sequence[tuple[Detection, str]] = ()) -> Any:
    """`image` (H x W x 3 uint8, B,G,R) with each detection's box, class and confidence, and the header.

    `ignored` are detections that do not count, each with why (filters.Reason): drawn under the others, thin
    and dimmed, tagged "<class> <score>% ignored: <why>". Together with `detections` at most MAX_BOXES boxes
    are drawn, the counting ones first.

    Boxes are in this image's pixels. A box partly off the frame is drawn where it is visible; one with a
    coordinate that is not a number, or wholly off the frame, is skipped. Raises ValueError for an image
    of another shape or type (the caller owns that fault)."""
    import cv2  # noqa: PLC0415  (Raspberry Pi OS python3-opencv; only drawing needs it)
    import numpy as np  # noqa: PLC0415

    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("overlay: the image must be H x W x 3 uint8 (B, G, R)")
    frame_h, frame_w = int(image.shape[0]), int(image.shape[1])
    if frame_h < 1 or frame_w < 1:
        raise ValueError("overlay: the image is empty")
    # cv2 draws only into a contiguous array it can write: a view or a read-only frame is copied either way.
    out = image if in_place and image.flags.c_contiguous and image.flags.writeable else image.copy(order="C")
    scale = max(0.35, frame_h / 720 * 0.6)
    thickness = max(1, round(frame_h / 360))
    top = header_height(frame_h) if header is not None else 0
    # Beyond the frame by more than the line width an edge is not drawn at all; the clamp only keeps the
    # integers small for OpenCV.
    margin = 4 * thickness

    def corners(d: Detection) -> tuple[int, int, int, int]:
        def clamp(value: float, size: int) -> int:
            return round(min(max(value, -margin), size + margin))

        return clamp(d.x_min, frame_w), clamp(d.y_min, frame_h), clamp(d.x_max, frame_w), clamp(d.y_max, frame_h)

    finite = [d for d in detections
              if all(math.isfinite(v) for v in (d.confidence, d.x_min, d.y_min, d.x_max, d.y_max))]
    counting = sorted(finite, key=lambda d: d.confidence, reverse=True)[:MAX_BOXES]
    others = sorted((pair for pair in ignored if _drawable(pair[0], frame_w, frame_h)),
                    key=lambda pair: pair[0].confidence, reverse=True)[:MAX_BOXES - len(counting)]
    small = max(0.3, scale * 0.75)
    for d, why in others[::-1]:  # first, so that a counting box and its tag are never under one of these
        x0, y0, x1, y1 = corners(d)
        colour = dimmed(colour_for(d.label))
        cv2.rectangle(out, (x0, y0), (x1, y1), colour, 1)
        text = ignored_text(d, why)
        tag_h = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, small, 1)[0][1] + 6
        # Below the box (the counting tags sit above theirs); inside its bottom edge at the frame's bottom.
        y_tag = y1 + 1 if y1 + 1 + tag_h <= frame_h else max(top, y1 - tag_h)
        _label(cv2, out, text, x0, y_tag, colour, small, 1)
    for d in counting[::-1]:  # the surest on top
        if not _drawable(d, frame_w, frame_h):
            continue
        x0, y0, x1, y1 = corners(d)
        colour = colour_for(d.label)
        cv2.rectangle(out, (x0, y0), (x1, y1), SHADE_COLOUR, thickness + 2)  # an outline, for any background
        cv2.rectangle(out, (x0, y0), (x1, y1), colour, thickness)
        text = f"{ascii_text(d.label, MAX_LABEL_CHARS)} {min(max(d.confidence, 0.0), 1.0) * 100:.0f}%"
        tag_h = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0][1] + 6 + thickness
        # Above the box; inside its top edge when there is no room above (the header or the frame's top).
        y_tag = y0 - tag_h if y0 - tag_h >= top else max(y0, top)
        _label(cv2, out, text, x0, y_tag, colour, scale, thickness)
    if header is not None:
        cv2.rectangle(out, (0, 0), (frame_w - 1, top - 1), HEADER_ALERT_COLOUR if header.alert else HEADER_OK_COLOUR,
                      -1)
        head_scale = scale
        text, _width, height, _base = _fit(cv2, header_text(header, len(detections), len(ignored)), head_scale,
                                           thickness, frame_w - 4)
        while text and height > top - 2 and head_scale > 0.2:  # a very small frame: a smaller font
            head_scale *= 0.8
            text, _width, height, _base = _fit(cv2, text, head_scale, 1, frame_w - 4)
        if text:
            # Into the bar's own rows: OpenCV 4.10 lets a letter reach a pixel or two under its baseline.
            cv2.putText(out[:top], text, (2, min(top - 2, (top + height) // 2)), cv2.FONT_HERSHEY_SIMPLEX, head_scale,
                        TEXT_COLOUR, thickness if head_scale == scale else 1, cv2.LINE_AA)
    return out
