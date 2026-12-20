#!/usr/bin/env python3
"""A recording through the production camera-motion measure, track and ground-distance gate: is the true target pad
ever refused, and is a blind spell bridged? Standalone, for the laptop.

    python tools/groundgate_replay.py VIDEO [--first 560 --last 700] [--hide 10 --every 50] [--unmeasured-gap]
                                            [--height 35 --depression 35] [--save tests/data/NAME.json.gz]

What is real: the pictures (a recording of the service's own recorder), `streamhealth.blind_reason` with the default
`camera.blind` (a blind frame never reaches the guidance worker), `egomotion.EgoMotion` at the service's defaults
(the track's own box masked out, the chain dropped while nothing is tracked, as `GuidanceLink._measure_ego`), and
`guidance.Session` with `guidance.ground_gate` on at the code's defaults (no spacing stated: no ceiling in metres).

What is NOT real, so what this cannot prove (AGENTS.md rules 1, 4, 5):
- **The detector is a stand-in**: the red blob (HSV threshold) nearest the last one, not the Hailo model. Its boxes
  are not the model's boxes; the airframe's red bands (bottom-left corner) are cut out by a fixed region.
- **Height and depression are ASSUMED** (`--height`, `--depression`; realistic range of the 2026-12-18 flights: 20 to
  40 m, 30 to 47 degrees): the recording does not carry them. Sigmas are the config's (all assumed, README).
- **Frame times are nominal** (index x 1/25 s), the node is played (acquire, grant at the first candidate, a lock
  released `lost` after 3 s unseen and asked again), appearance and the template bridge are off, and nothing here
  flies: a replay proves decisions on recorded inputs only. No Pi timing: `ego_budget_ms` is not applied (0).

`--hide N --every M` withholds the stand-in's box for N frames out of every M (a detector that misses): every return
is a re-acquisition the gate is asked about. `--unmeasured-gap` is the labelled bad end: the first camera-motion
measure after each blind spell is discarded, as a Pi over `ego_budget_ms` on that frame would (assumed, not measured).
`--save` writes what the session was given (per frame: blind or not, the matrix or none, the box or none) for
tests/test_groundgate_replay.py, which replays it without OpenCV.
"""

from __future__ import annotations

import argparse
import gzip
import itertools
import json
import math
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

from swarm_payload.config import BlindConfig, GroundGateConfig
from swarm_payload.egomotion import EgoResult
from swarm_payload.groundgate import make_view
from swarm_payload.guidance import Hello, Session, observe
from swarm_payload.model import Detection, Frame
from swarm_payload.reports import CameraModel

NS = 1_000_000_000
PERIOD_NS = NS // 25
WIDTH, HEIGHT = 1280, 720
# The SIYI A8 mini as the node declared it on 2026-12-18 (the maker's 81 x 50 degrees, no calibration).
CAMERA = {"id": "front", "mount": {"roll_deg": 0.0, "pitch_deg": -35.0, "yaw_deg": 0.0, "offset_m": [0, 0, 0]},
          "intrinsics": {"hfov_deg": 81.0, "vfov_deg": 50.0, "width_px": WIDTH, "height_px": HEIGHT},
          "attitude_sigma_deg": 1.0}
WELCOME = {"type": "welcome", "session_id": "replay", "client_id": "payload", "sysid": 1, "state": "idle",
           "version": "1.1", "api_version": "2.0.0-beta.2",
           "camera": {"id": "front", "mount": {"pitch_deg": -35}, "intrinsics": {"hfov_deg": 81.0, "vfov_deg": 50.0}},
           "limits": {"min_rate_hz": 10, "max_rate_hz": 30, "stale_after_ms": 500, "lost_after_ms": 3000,
                      "max_frame_age_ms": 200, "max_capture_sigma_us": 25000}}
LOST_AFTER_S, ACQUIRE_MS = 3.0, 5000  # the node's: contract lost_after_ms, guidance.target_servo.acquire_expires_ms
# One frame: {"i": index, "blind": reason or None, "h": 9 numbers or None (absent: not measured at all), "box": ...}
Record = dict[str, Any]


class Replay:
    """`guidance.Session` fed one recorded frame at a time, with the node played. No OpenCV here: the tool measures
    the frames and calls `frame`, the test calls `frame` with what the tool saved."""

    def __init__(self, height_m: float, depression_deg: float, ground_gate: bool = True) -> None:
        self.counts: Counter[str] = Counter()
        self.notes: list[tuple[str, dict[str, Any]]] = []
        self.now = 1000 * NS
        self.session = Session(Hello("replay", "front", 25.0, ("red",)), itertools.count(1), self.now, gate=0.15,
                               max_missed=25, count=lambda name: self.counts.update([name]),
                               note=lambda event, fields: self.notes.append((event, fields)), confirm=(3, 5))
        self.cfg = GroundGateConfig(enabled=True)
        if ground_gate:
            self.session.ground_cfg = self.cfg
        self.view, self.view_why = make_view(self.cfg, height_m, 0.5, -depression_deg, False, 0.0, 15.0, 1.0)
        self.model = CameraModel.from_api(CAMERA)
        self.session.start(self.now)
        self.session.on_message(WELCOME, self.now)
        self.requests = self.locks = 0
        self.last_visible_ns = self.now
        self.sent: list[tuple[int, dict[str, Any]]] = []  # (frame index, message)

    def frame(self, index: int, box: tuple[float, float, float, float] | None, ego: EgoResult | None) -> None:
        """One frame the worker would take (never a blind one): the stand-in's box or none, the measured motion or
        none (None: not measured at all, as while nothing is tracked)."""
        s = self.session
        self.now = 1000 * NS + index * PERIOD_NS
        s.last_rx_ns = self.now  # the node's 2 Hz guidance_state, not played
        if s.lock is None and s.acquire is None:
            self.requests += 1
            s.on_message({"type": "acquire", "request_id": f"req-{self.requests}", "task": "target_servo",
                          "labels": ["red"], "subject": {"kind": "landing_pad.v1", "id": "red"},
                          "expires_ms": ACQUIRE_MS}, self.now)
        picture = Frame(index, self.now - 20_000_000, self.now, "arrival", WIDTH, HEIGHT, None, 0, 15000)
        detections = [] if box is None else [Detection("red", 0.9, *box)]
        obs = replace(observe(picture, detections, self.model, {"red": "red"}), ground=self.view,
                      ground_why=self.view_why)
        if ego is not None:
            obs = replace(obs, ego=ego)
        for m in s.on_frame(obs, self.now):
            self.sent.append((index, m))
            if m["type"] == "candidate" and s.lock is None:
                self.locks += 1
                s.on_message({"type": "lock_granted", "lock_id": f"L{self.locks}", "track_id": m["track_id"],
                              "task": "target_servo", "subject": {"kind": "landing_pad.v1", "id": "red"},
                              "params": {}}, self.now)
                self.last_visible_ns = self.now
            if m["type"] == "measurement" and m["visible"]:
                self.last_visible_ns = self.now
        if s.lock is not None and (self.now - self.last_visible_ns) / NS > LOST_AFTER_S:
            s.on_message({"type": "lock_released", "lock_id": s.lock.lock_id, "reason": "lost"}, self.now)
            self.last_visible_ns = self.now
        s.tick(self.now)

    def exclude(self) -> tuple[float, float, float, float] | None:
        return self.session.exclude_box(WIDTH)

    def summary(self) -> dict[str, Any]:
        visible = [(i, m) for i, m in self.sent if m["type"] == "measurement" and m["visible"]]
        keys = ("ground", "relock", "track-", "ego-", "identity", "lock-granted", "acquire-expired")
        return {"locks": self.locks, "acquires": self.requests,
                "tracks_measured": sorted({m["track_id"] for _, m in visible}),
                "visible_measurements": len(visible),
                "not_visible_measurements": sum(1 for _, m in self.sent
                                                if m["type"] == "measurement" and not m["visible"]),
                "counts": {k: v for k, v in sorted(self.counts.items()) if k.startswith(keys)},
                "ground_refusals": [f for e, f in self.notes if e == "guidance-ground-refused"]}


def play(records: list[Record], height_m: float, depression_deg: float, ground_gate: bool = True) -> Replay:
    """The saved frames through a new Replay (what tests/test_groundgate_replay.py runs)."""
    replay = Replay(height_m, depression_deg, ground_gate)
    for r in records:
        if r["blind"] is not None:
            continue  # a blind frame never reaches the worker (GuidanceLink.show)
        ego = None if "h" not in r else EgoResult(None if r["h"] is None else tuple(r["h"]))
        replay.frame(r["i"], None if r["box"] is None else tuple(r["box"]), ego)
    return replay


def load(path: Path) -> list[Record]:
    with gzip.open(path, "rt") as f:
        records: list[Record] = json.load(f)["frames"]
    return records


def _blob(cv2: Any, np: Any, bgr: Any, near: tuple[float, float]) -> tuple[float, float, float, float] | None:
    """The stand-in detector: the red blob nearest `near`, as a box; None when none is within 200 px."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    red = (((hsv[..., 0] <= 10) | (hsv[..., 0] >= 170)) & (hsv[..., 1] >= 110) & (hsv[..., 2] >= 70)).astype(np.uint8)
    red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    n, _, stats, centres = cv2.connectedComponentsWithStats(red, 8)
    best: tuple[float, tuple[float, float, float, float]] | None = None
    for k in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[k])
        cx, cy = float(centres[k][0]), float(centres[k][1])
        if area < 150 or (cx < 240 and cy > 450):  # specks; drone 1's left landing leg with its red band
            continue
        d = math.hypot(cx - near[0], cy - near[1])
        if d < 200 and (best is None or d < best[0]):
            best = (d, (float(x), float(y), float(x + w), float(y + h)))
    return None if best is None else best[1]


def measure(video: str, first: int, last: int, start_at: tuple[float, float], hide: int, every: int,
            unmeasured_gap: bool, height_m: float, depression_deg: float) -> tuple[Replay, list[Record]]:
    import cv2  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    from swarm_payload.egomotion import EgoMotion  # noqa: PLC0415
    from swarm_payload.streamhealth import blind_reason  # noqa: PLC0415

    cv2.setNumThreads(1)
    capture = cv2.VideoCapture(video)
    ego, blind_cfg = EgoMotion(0.25, 100, budget_ms=0.0), BlindConfig()
    replay = Replay(height_m, depression_deg)
    records: list[Record] = []
    index, spell, after_spell, near = -1, False, False, start_at
    while True:
        ok, picture = capture.read()
        index += 1
        if not ok or index > last:
            break
        if index < first:
            continue
        why = blind_reason(picture, blind_cfg, spell)
        spell = why == "grey"
        if why is not None:
            records.append({"i": index, "blind": why, "box": None})
            after_spell = True
            continue
        record: Record = {"i": index, "blind": None}
        result: EgoResult | None = None
        if replay.session.tracking():  # GuidanceLink._measure_ego: not spent while nothing is tracked
            measured = ego(picture, replay.exclude())
            result = EgoResult(None) if measured is None else measured
            if unmeasured_gap and after_spell:
                result = EgoResult(None)  # the bad end: this frame's measure is lost (assumed: over ego_budget_ms)
            record["h"] = None if result.h is None else [round(v, 9) for v in result.h]
            record["tracked"], record["inliers"] = result.tracked, result.inliers
        else:
            ego.reset()
        after_spell = False
        box = _blob(cv2, np, picture, near)
        if box is not None:
            near = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
        hidden = hide > 0 and every > 0 and (index - first) % every >= every - hide
        record["seen"] = box is not None
        record["box"] = None if box is None or hidden else [round(v, 1) for v in box]
        records.append(record)
        replay.frame(index, None if record["box"] is None else tuple(record["box"]), result)
    return replay, records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("video")
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--last", type=int, default=10**9)
    parser.add_argument("--start-at", type=float, nargs=2, default=(640.0, 360.0), metavar=("X", "Y"),
                        help="where the target pad is in the first frame, pixels (the blob nearest it is followed)")
    parser.add_argument("--hide", type=int, default=0, help="frames the stand-in's box is withheld for ...")
    parser.add_argument("--every", type=int, default=0, help="... out of every this many")
    parser.add_argument("--unmeasured-gap", action="store_true",
                        help="bad end (assumed): the first motion measure after a blind spell is lost")
    parser.add_argument("--height", type=float, default=35.0, help="ASSUMED height above ground, m")
    parser.add_argument("--depression", type=float, default=35.0, help="ASSUMED camera depression, degrees")
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    replay, records = measure(args.video, args.first, args.last, tuple(args.start_at), args.hide, args.every,
                              args.unmeasured_gap, args.height, args.depression)
    taken = [r for r in records if r["blind"] is None]
    measured = [r for r in taken if "h" in r]
    out = {"video": Path(args.video).name, "frames": [records[0]["i"], records[-1]["i"]] if records else [],
           "blind_frames": sum(1 for r in records if r["blind"] is not None),
           "frames_with_the_stand_in_box": sum(1 for r in taken if r["box"] is not None),
           "frames_the_box_was_withheld": sum(1 for r in taken if r.get("seen") and r["box"] is None),
           "motion_measured": sum(1 for r in measured if r["h"] is not None),
           "motion_not_measured": sum(1 for r in measured if r["h"] is None),
           "assumed": {"height_m": args.height, "depression_deg": args.depression,
                       "unmeasured_gap": args.unmeasured_gap},
           **replay.summary()}
    json.dump(out, sys.stdout, indent=1)
    print()
    if args.save is not None:
        note = ("recorded by tools/groundgate_replay.py: real pictures, real blind check and EgoMotion; the box is a "
                "red-blob STAND-IN for the detector, frame times are nominal (see the tool's docstring)")
        with gzip.open(args.save, "wt") as f:
            json.dump({"source": Path(args.video).name, "note": note, "frames": records}, f, separators=(",", ":"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
