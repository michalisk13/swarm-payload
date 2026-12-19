"""The replay gate: drone 1's flight 3 of 2026-12-18 (259.4..298.7 s, the red boxes of its detection log, 1011
frames) played through guidance.Session with the production settings. A regression of the lock fails here.

What it pins (README "Lock continuity"): the target pad keeps one track id through the 2.0 s blind spell (the
frames 286.47..288.51 s reach the session as nothing, as the link sends them) and through the turns of the flight;
the reported centre never jumps; after a normal release a new lock is possible at once; after a lost lock the
relock follows the old target pad and its latency in frames is as stated."""

from __future__ import annotations

import gzip
import itertools
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("jsonschema", reason="the contract's schema needs jsonschema (pyproject extra dev)")
from guidance_fakes import LIMITS, acquire, granted, released, valid, welcome

from swarm_payload.guidance import Hello, Observation, Session, Target

DATA = Path(__file__).with_name("data") / "flight3_red_boxes.jsonl.gz"
NS = 1_000_000_000
BLIND = (286.47, 288.51)  # the A8's stream lost its references (51 concealed frames)
HFOV, VFOV = 1.4137, 0.8727  # 81 x 50 degrees, the camera the flight used


def frames() -> list[tuple[int, list[list[float]]]]:
    with gzip.open(DATA, "rt") as f:
        return [(int(c), boxes) for c, boxes in map(json.loads, f)]


class Replay:
    def __init__(self, confirm: tuple[int, int] = (3, 5)) -> None:
        self.counts: Counter[str] = Counter()
        self.frames = [(c, b) for c, b in frames() if c / NS >= 259.0]
        self.now = self.frames[0][0]
        self.s = Session(Hello("0", "front", 25.0, ("red",)), itertools.count(1), self.now, gate=0.15, max_missed=25,
                         count=lambda n: self.counts.update([n]), confirm=confirm)
        self.s.start(self.now)
        self.s.on_message(valid(welcome(limits={**LIMITS, "max_frame_age_ms": 400, "max_capture_sigma_us": 100000},
                                        camera={"id": "front", "mount": {"pitch_deg": -60},
                                                "intrinsics": {"hfov_deg": 81.0, "vfov_deg": 50.0}}), "node"), self.now)
        self.out: list[tuple[float, dict[str, Any]]] = []
        self.lock_n = 0

    def node(self, message: dict[str, Any]) -> None:
        self.s.on_message(valid(message, "node"), self.now)

    def frame(self, capture: int, boxes: list[list[float]]) -> list[dict[str, Any]]:
        self.now = capture + 20_000_000
        targets = tuple(Target("red", round(100 * b[0]), capture, (u := (b[1] + b[3]) / 2 / 1280 - 0.5) * HFOV,
                               ((b[2] + b[4]) / 2 / 1280 - 0.5 * 720 / 1280) * HFOV, 0.01, 0.01,
                               u + 0.5, (b[2] + b[4]) / 2 / 1280, 2.0, 2.0, (b[3] - b[1]) / 1280, (b[4] - b[2]) / 1280)
                        for b in boxes)
        messages = [valid(m, "app") for m in self.s.on_frame(Observation(capture, "arrival", 1000, targets), self.now)]
        for m in messages:
            self.out.append((capture / NS, m))
            if m["type"] == "candidate" and self.s.lock is None:
                self.lock_n += 1
                self.node(granted(m["track_id"], f"L{self.lock_n}"))
        return messages

    def run(self, until: float, blind: tuple[float, float] | None = BLIND) -> None:
        while self.frames and self.frames[0][0] / NS <= until:
            capture, boxes = self.frames.pop(0)
            if blind is not None and blind[0] <= capture / NS <= blind[1]:
                self.counts["blind-skipped"] += 1  # the link sends nothing for a blind frame
                continue
            self.frame(capture, boxes)


def start() -> Replay:
    r = Replay()
    while r.frames and r.frames[0][0] / NS < 259.42:
        r.frames.pop(0)
    r.node(acquire("r1", expires_ms=5000))
    return r


def test_the_same_id_is_held_through_the_blind_spell_and_the_turns_with_no_jump() -> None:
    r = start()
    r.run(298.7)
    measurements = [(t, m) for t, m in r.out if m["type"] == "measurement"]
    assert r.lock_n == 1 and r.counts["blind-skipped"] == 51
    visible = [(t, m) for t, m in measurements if m["visible"]]
    assert len(visible) > 900 and {m["track_id"] for _, m in visible} == {"trk-1"}  # one id, the whole flight
    # No jump: between consecutive visible measurements the angle moves at most 0.25 rad (the largest step the
    # flight had inside the gate), also across the blind spell, and no measurement is in the 2.0 s of silence.
    steps = [abs(b["angle_x_rad"] - a["angle_x_rad"]) for (_, a), (_, b) in itertools.pairwise(visible)]
    assert max(steps) < 0.25
    assert not [t for t, _ in measurements if BLIND[0] <= t <= BLIND[1]]
    assert r.counts["track-lost"] == 0 and r.counts["relock-followed"] == 0
    after = [(t, m) for t, m in visible if t > BLIND[1]]
    assert after[0][0] - BLIND[1] < 0.2 and after[0][1]["track_id"] == "trk-1"  # back under its own id at once


def test_a_normal_release_then_an_immediate_new_lock_works() -> None:
    r = start()
    r.run(275.0)
    assert r.lock_n == 1 and r.s.lock is not None
    r.node(released("L1", "task-ended"))
    r.node(acquire("r2"))
    before = len([1 for _, m in r.out if m["type"] == "candidate"])
    r.run(276.0)
    assert r.lock_n == 2 and r.counts["relock-refused:outside-gate"] == 0  # a new lock, not refused
    assert len([1 for _, m in r.out if m["type"] == "candidate"]) > before


def test_after_a_lost_lock_the_relock_follows_the_old_target_pad_and_its_latency_is_bounded() -> None:
    r = start()
    r.run(270.0)
    old = r.out[-1][1]["track_id"]
    r.node(released("L1", "lost"))
    r.node(acquire("r2"))
    latency = 0
    while r.frames and r.lock_n < 2:
        capture, boxes = r.frames.pop(0)
        r.frame(capture, boxes)
        latency += 1
    assert r.lock_n == 2 and r.counts["relock-followed"] == 1
    assert latency <= 5  # confirm 3 of 5: the third frame; two more allowed for a missed one
    # The relock's track is a new id (the node granted a new lock), at the old target pad's place.
    assert r.s.track is not None and r.s.track.id != old
    print(f"relock latency: {latency} frames ({latency * 0.04:.2f} s at 25 fps)")
