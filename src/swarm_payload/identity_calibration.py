"""Calibrating `camera.identity` (config.IdentityConfig) from a camera's own recordings: tools/identity_calibrate.py.

Two steps, so that the numbers can be reproduced from the evidence without the recordings:

1. `collect`: for each lock (a frame where the target pad is seen, its box taken as a detector would) the evidence of
   every box of four kinds is recorded, with the lock's template: the real target pad turned 15 to 60 degrees at 0.7,
   1.0 and 1.4 times its size, the real target pad over its later frames, random ground boxes, boxes of other colours,
   and boxes of the same colour that are not that target pad. Evidence per box: native pixels, direct grey
   correlation, best correlation of the turned and resized tries before any penalty, colour match against the lock,
   hue distance.
2. `derive`: the config and the per-lock table from those records alone (pure, deterministic).

Method and what it assumes (README "A new camera"): strangers are random boxes of 0.7 to 1.4 times the lock's size
away from every coloured blob of the target pad's colour; "other" boxes are compact blobs of a different
colour; the box a detector would give is the blob plus 5 % margin. Everything is a measurement on the recordings
given; nothing is tuned.
"""

from __future__ import annotations

import itertools
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import cv2
import numpy as np

from .appearance import Appearance, identity_score, penalised, to_grey, try_penalty
from .config import IdentityConfig

LIMIT = 0.45  # the similarity a re-acquisition needs (guidance.REACQUIRE_MIN_SIMILARITY)
PENALTY_EDGES = (1200.0, 2500.0)  # native pixels: the classes whose median try-gain is measured
BOUNDARY_EDGES = (1000.0, 2000.0, 3500.0, 5000.0, 8000.0)  # candidate boundaries
# Structure is informative from a size up when, from there on, the real target pad's recall at the limit is at
# least RECALL and
# the strangers' rate at or above it at most FALSE_RATE.
RECALL, FALSE_RATE = 0.95, 0.05
MIN_CLASS = 30  # samples a penalty class needs, else it takes the next larger class's
Record = list[float]  # native px, direct, tries, colour match, hue distance (-1: no colour)
KINDS = ("turned", "real", "ground", "other", "same_colour")
ZERO = IdentityConfig(try_penalties=((None, 0.0),))

# Hue ranges (OpenCV units) of the colours a target pad has, to find compact blobs of it in a recording.
HUES: dict[str, tuple[tuple[int, int], ...]] = {
    "red": ((0, 8), (170, 180)), "yellow": ((20, 35),), "green": ((40, 80),), "blue": ((100, 130),)}


@dataclass
class Recording:
    """One recording: frames (BGR) at some indices, and per index the compact blobs of the target pad's colour
    `pads` (x0, y0, x1, y1, area) and of another colour `others` (x0, y0, x1, y1)."""

    name: str
    frames: dict[int, Any]
    pads: dict[int, list[tuple[float, ...]]] = field(default_factory=dict)
    others: dict[int, list[tuple[float, ...]]] = field(default_factory=dict)


def find_blobs(image: Any, colour: str, other: str) -> tuple[list[tuple[float, ...]], list[tuple[float, ...]]]:
    """Compact saturated blobs of `colour` (pads) and of `other` in a BGR picture."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in HUES[colour]:
        mask |= cv2.inRange(hsv, np.array((lo, 150, 90)), np.array((hi, 255, 255)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    pads: list[tuple[float, ...]] = [
        (float(x), float(y), float(x + w), float(y + h), float(a)) for x, y, w, h, a in stats[1:]
        if 14 <= w <= 260 and 14 <= h <= 260 and a >= 0.45 * w * h]
    omask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in HUES[other]:
        omask |= cv2.inRange(hsv, np.array((lo, 120, 80)), np.array((hi, 255, 255)))
    omask = cv2.morphologyEx(omask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    _, _, stats2, _ = cv2.connectedComponentsWithStats(omask)
    others: list[tuple[float, ...]] = [(float(x), float(y), float(x + w), float(y + h))
                                       for x, y, w, h, a in stats2[1:]
                                       if 20 <= w <= 200 and 20 <= h <= 200 and a >= 0.6 * w * h and 0.5 < w / h < 2]
    return pads, others


def load_video(path: str, name: str, stride: int, colour: str = "red", other: str = "green") -> Recording:
    """Every `stride`-th frame of a recording, with its blobs."""
    cap = cv2.VideoCapture(path)
    seq = Recording(name, {})
    i = 0
    while True:
        ok, image = cap.read()
        if not ok:
            break
        if i % stride == 0:
            seq.frames[i] = image
            seq.pads[i], seq.others[i] = find_blobs(image, colour, other)
        i += 1
    cap.release()
    return seq


def detector_box(blob: Sequence[float]) -> tuple[float, float, float, float]:
    """A blob as a detector's box: 5 % of its longer side looser."""
    m = 0.05 * max(blob[2] - blob[0], blob[3] - blob[1])
    return blob[0] - m, blob[1] - m, blob[2] + m, blob[3] + m


def _turned_box(c: tuple[float, float], w: float, h: float, angle: float,
                scale: float) -> tuple[Any, tuple[float, float]]:
    w, h = w * scale, h * scale
    r = math.radians(angle)
    bw, bh = abs(w * math.cos(r)) + abs(h * math.sin(r)), abs(w * math.sin(r)) + abs(h * math.cos(r))
    return (c[0] - bw / 2, c[1] - bh / 2, c[0] + bw / 2, c[1] + bh / 2), (bw, bh)


class _Perturb:
    """The bad end of the realistic range, labelled in the output: box edges moved by up to `jitter` of the box's size
    and every picture's hue shifted by `hue_drift` units."""

    def __init__(self, seed: int, jitter: float, hue_drift: float) -> None:
        self.jitter, self.hue_drift = jitter, hue_drift
        self._rng = np.random.default_rng(seed + 72)

    def box(self, b: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        if self.jitter == 0:
            return b
        w, h = b[2] - b[0], b[3] - b[1]
        d = self._rng.uniform(-self.jitter, self.jitter, 4)
        return b[0] + d[0] * w, b[1] + d[1] * h, b[2] + d[2] * w, b[3] + d[3] * h

    def image(self, image: Any) -> Any:
        if self.hue_drift == 0:
            return image
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        hsv[..., 0] = ((hsv[..., 0].astype(np.int16) + round(self.hue_drift)) % 180).astype(np.uint8)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


class _Lock:
    """One lock's evidence being recorded."""

    def __init__(self, seq: Recording, first: int, perturb: _Perturb) -> None:
        self.seq, self.first, self.p = seq, first, perturb
        self.box = detector_box(max(seq.pads[first], key=lambda b: b[4]))
        self.size = (self.box[2] - self.box[0], self.box[3] - self.box[1])
        self.centre = ((self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2)
        self.ap = Appearance(to_grey(seq.frames[first]), self.box, bgr=seq.frames[first], identity=ZERO)
        self.rec: dict[str, list[Record]] = {k: [] for k in KINDS}

    def add(self, kind: str, image: Any, box: tuple[float, float, float, float], expected: tuple[float, float]) -> None:
        ev = self.ap.evidence(to_grey(image), box, expected, image)
        if ev is not None:
            self.rec[kind].append([round(float(v), 4) for v in ev])

    def near(self, k: int) -> list[tuple[float, ...]]:
        c, area = self.centre, 3 * self.size[0] * self.size[1]
        return [b for b in self.seq.pads.get(k, []) if abs((b[0] + b[2]) / 2 - c[0]) < 150
                and abs((b[1] + b[3]) / 2 - c[1]) < 150 and b[4] < area]

    def turned(self) -> None:
        keys = sorted(self.seq.frames)
        later = [k for k in keys if k > self.first and self.near(k)][::10][:3]
        for k in [self.first, *later]:
            b0 = detector_box(max(self.near(k), key=lambda b: b[4])) if k != self.first else self.box
            cc = ((b0[0] + b0[2]) / 2, (b0[1] + b0[3]) / 2)
            h, w = self.seq.frames[k].shape[:2]
            for angle, scale in itertools.product((15, 20, 30, 40, 45, 50, 60, -30, -45), (0.7, 1.0, 1.4)):
                image = self.p.image(cv2.warpAffine(self.seq.frames[k], cv2.getRotationMatrix2D(cc, angle, scale),
                                                    (w, h), borderMode=cv2.BORDER_REFLECT))
                tb, own = _turned_box(cc, b0[2] - b0[0], b0[3] - b0[1], angle, scale)
                for expected in (self.size, own):
                    self.add("turned", image, self.p.box(tb), expected)

    def real(self) -> None:
        prev = self.box
        for k in sorted(self.seq.frames):
            if k <= self.first or not self.seq.pads.get(k):
                continue
            blob = min(self.seq.pads[k], key=lambda b: abs((b[0] + b[2]) / 2 - (prev[0] + prev[2]) / 2)
                       + abs((b[1] + b[3]) / 2 - (prev[1] + prev[3]) / 2))
            b = detector_box(blob)
            if abs((b[0] + b[2]) / 2 - (prev[0] + prev[2]) / 2) > 120:
                continue
            prev = b
            image = self.p.image(self.seq.frames[k])
            for expected in (self.size, (b[2] - b[0], b[3] - b[1])):
                self.add("real", image, self.p.box(b), expected)

    def strangers(self, sequences: Sequence[Recording], seed: int, per_frame: int, stride: int) -> None:
        rng = np.random.default_rng(seed)
        for other in sequences:
            for k in sorted(other.pads)[::stride]:
                pads = other.pads[k]
                if not pads:
                    continue
                image = self.p.image(other.frames[k])
                h_, w_ = image.shape[:2]
                for _ in range(per_frame):
                    s, a = rng.uniform(0.7, 1.4), rng.uniform(0.8, 1.25)
                    w, h = self.size[0] * s * a, self.size[1] * s / a
                    if w >= w_ - 80 or h >= h_ - 20:
                        continue
                    x, y = rng.uniform(0, w_ - w), rng.uniform(0, h_ - h)
                    b = (x, y, x + w, y + h)
                    if not any(not (b[2] < r[0] - 20 or b[0] > r[2] + 20 or b[3] < r[1] - 20 or b[1] > r[3] + 20)
                               for r in pads):
                        self.add("ground", image, self.p.box(b), self.size)
                for ob in other.others.get(k, []):
                    self.add("other", image, self.p.box((ob[0], ob[1], ob[2], ob[3])), self.size)
                if other.name != self.seq.name:
                    for r in pads:
                        self.add("same_colour", image, self.p.box((r[0], r[1], r[2], r[3])), self.size)


def collect(sequences: Sequence[Recording], locks: Mapping[str, int] | None = None, seed: int = 5, jitter: float = 0.0,
            hue_drift: float = 0.0, ground_per_frame: int = 12, stranger_stride: int = 6) -> dict[str, Any]:
    """The evidence records of every lock (one per recording that has the target pad), see the module's docstring.
    `jitter` and `hue_drift` are the bad end of the realistic range, labelled in the output."""
    perturb = _Perturb(seed, jitter, hue_drift)
    out: dict[str, Any] = {"locks": {}, "method": {"jitter": jitter, "hue_drift": hue_drift, "seed": seed}}
    for seq in sequences:
        first = (locks or {}).get(seq.name)
        if first is None:
            first = next((k for k in sorted(seq.frames) if seq.pads.get(k)), None)
        if first is None:
            continue
        lock = _Lock(seq, first, perturb)
        lock.turned()
        lock.real()
        lock.strangers(sequences, seed, ground_per_frame, stranger_stride)
        out["locks"][seq.name] = {"lock": [round(lock.size[0], 1), round(lock.size[1], 1)], **lock.rec}
    return out


def _median_gain(records: Sequence[Record]) -> float:
    return float(np.median([r[2] - r[1] for r in records]))


def derive(records: Mapping[str, Any],
           base: IdentityConfig | None = None) -> tuple[IdentityConfig, list[dict[str, Any]]]:
    """(the identity config, the per-lock table) from `collect`'s records alone; `base` has what is not measured."""
    base = base or IdentityConfig()
    locks = records["locks"]
    ground = [r for lock in locks.values() for r in lock["ground"]]
    # 1. what a try pays: the median gain of the best try over the direct one on ground, by native pixels.
    edges = (0.0, *PENALTY_EDGES, math.inf)
    medians: list[float | None] = []
    for lo, hi in itertools.pairwise(edges):
        sel = [r for r in ground if lo <= r[0] < hi]
        medians.append(_median_gain(sel) if len(sel) >= MIN_CLASS else None)
    for i in range(len(medians) - 2, -1, -1):  # a class with too few samples takes the next larger one's
        if medians[i] is None:
            medians[i] = medians[i + 1]
    pays = [round(m if m is not None else base.try_penalties[i][1], 2) for i, m in enumerate(medians)]
    penalties: tuple[tuple[float | None, float], ...] = (*((e, p) for e, p in zip(PENALTY_EDGES, pays, strict=False)),
                                                        (None, pays[-1]))
    cfg = replace(base, try_penalties=penalties)

    def grey(r: Record) -> float:
        return penalised(r[1], r[2], try_penalty(r[0], cfg))

    # 2. where grey structure becomes informative: the lowest candidate size from which the real target pad's
    #    recall at the
    #    limit is at least RECALL and the strangers (every kind, structure alone) pass at most FALSE_RATE of the time.
    true = [r for lock in locks.values() for r in (*lock["turned"], *lock["real"])]
    strangers = [r for lock in locks.values() for kind in ("ground", "other", "same_colour") for r in lock[kind]]
    boundary = 1e7
    for edge in sorted(BOUNDARY_EDGES, reverse=True):
        t, s = [r for r in true if r[0] >= edge], [r for r in strangers if r[0] >= edge]
        if len(t) < MIN_CLASS or len(s) < MIN_CLASS:
            continue
        if np.mean([grey(r) >= LIMIT for r in t]) >= RECALL and np.mean([grey(r) >= LIMIT for r in s]) <= FALSE_RATE:
            boundary = edge
        else:
            break
    # 3. the veto: under what the real target pad's best try ever scored below the boundary (5 % below its minimum).
    small = [r[2] for r in true if r[0] < boundary]
    veto = base.veto if not small else math.floor((min(small) - 0.05) / 0.05) * 0.05
    # 4. the hue tolerance: the largest drift of the real target pad's hue from the lock's, rounded up to 5 units.
    drift = [r[4] for lock in locks.values() for r in lock["real"] if r[4] >= 0]
    hue = base.hue_tolerance if not drift else float(math.ceil(max(drift) / 5.0) * 5.0)
    names = ", ".join(sorted(locks))
    cfg = replace(cfg, size_boundary_px=float(boundary), veto=round(max(-1.0, min(1.0, veto)), 2),
                  hue_tolerance=max(1.0, hue),
                  source=f"tools/identity_calibrate.py on locks {names} ({len(ground)} ground strangers)")
    return cfg, table(records, cfg)


def score(r: Record, cfg: IdentityConfig) -> float:
    return identity_score(r[0], r[1], r[2], r[3], cfg)


def table(records: Mapping[str, Any], cfg: IdentityConfig) -> list[dict[str, Any]]:
    """Per lock: strangers at or above the limit by kind, the turned real target pad's minimum, p05 and how many
    were refused,
    and the later real frames refused, under `cfg`."""
    rows = []
    for name, lock in records["locks"].items():
        def rate(kinds: tuple[str, ...], lock: Mapping[str, Any] = lock) -> tuple[int, int]:
            s = [score(r, cfg) for kind in kinds for r in lock[kind]]
            return sum(v >= LIMIT for v in s), len(s)
        t = np.array([score(r, cfg) for r in lock["turned"]]) if lock["turned"] else np.array([0.0])
        real = [score(r, cfg) for r in lock["real"]]
        rows.append({"lock": name, "lock_px": lock["lock"], "strangers": rate(("ground", "other")),
                     "same_colour": rate(("same_colour",)), "turned_min": round(float(t.min()), 2),
                     "turned_p05": round(float(np.quantile(t, 0.05)), 2),
                     "turned_refused": (int((t < LIMIT).sum()), len(t)),
                     "real_refused": (sum(v < LIMIT for v in real), len(real))})
    return rows


def render(cfg: IdentityConfig, rows: Sequence[Mapping[str, Any]]) -> str:
    """The `camera.identity` block and the table, as text."""
    pen = ", ".join(f"[{'null' if lim is None else int(lim)}, {p}]" for lim, p in cfg.try_penalties)
    lines = ["camera:", "  identity:", f"    size_boundary_px: {cfg.size_boundary_px:g}", f"    try_penalties: [{pen}]",
             f"    veto: {cfg.veto:g}", f"    hue_tolerance: {cfg.hue_tolerance:g}",
             f"    source: \"{cfg.source}\"", "",
             "lock (px) | ground+other strangers >= 0.45 | same-colour boxes >= 0.45 | "
             "turned target pad min / p05 / refused "
             "| later real frames refused"]
    for r in rows:
        w, h = r["lock_px"]
        lines.append(f"{r['lock']} {w:.0f}x{h:.0f} | {r['strangers'][0]}/{r['strangers'][1]} "
                     f"| {r['same_colour'][0]}/{r['same_colour'][1]} | {r['turned_min']} / {r['turned_p05']} / "
                     f"{r['turned_refused'][0]} of {r['turned_refused'][1]} | "
                     f"{r['real_refused'][0]} of {r['real_refused'][1]}")
    return "\n".join(lines)


def dump(records: Mapping[str, Any], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(records, f)
