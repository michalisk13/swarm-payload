#!/usr/bin/env python3
"""Per-frame cost of the ground-distance gate (groundgate.py), standalone, for the laptop and the Pi 5.

    python tools/groundgate_bench.py [--n 20000] [--candidates 6]

Times, with time.perf_counter_ns on this machine: `make_view` (once per frame), `HeightSource.height_at` (once per
frame), `evaluate` (once per re-acquisition candidate) and `--candidates` of them together (one frame's worst case).
Prints one JSON object of milliseconds: median, p95, p99 and max for each. Needs only the package."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time

from swarm_payload.config import GroundGateConfig
from swarm_payload.groundgate import HeightSource, evaluate, make_view
from swarm_payload.guidance import Target
from swarm_payload.track import Motion, Track

FX, CX, CY, W = 712.55, 640.0, 360.0, 1280.0


def target(x: float, y: float, capture_ns: int) -> Target:
    xn, yn = (x - CX) / FX, (y - CY) / FX
    step = 0.01 * W
    kx = (math.atan((x + step - CX) / FX) - math.atan(xn)) / 0.01
    ky = (math.atan((y + step - CY) / FX) - math.atan(yn)) / 0.01
    return Target("red", 90, capture_ns, math.atan(xn), math.atan(yn), 0.05, 0.05, x / W, y / W, kx, ky, 0.06, 0.06)


def stats(samples: list[float]) -> dict[str, float]:
    ordered = sorted(samples)

    def pick(q: float) -> float:
        return ordered[min(len(ordered) - 1, int(q * len(ordered)))]

    return {"median_ms": round(statistics.median(ordered), 4), "p95_ms": round(pick(0.95), 4),
            "p99_ms": round(pick(0.99), 4), "max_ms": round(ordered[-1], 4)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--candidates", type=int, default=6)
    args = ap.parse_args()
    cfg = GroundGateConfig(enabled=True)
    track = Track("bench", target(640, 360, 0), Motion(1.0, 0.003, 0.2, 0.999, max_gate=0.15))
    for step in range(1, 60):  # carried 2.4 s through a measured camera motion: a realistic carried variance
        track.coast(step * 40_000_000, (1.0, 0, 0, 0, 1.0, 0, 0, 0, 1.0), W)
    candidates = [target(640 + 40 * i, 300 + 25 * i, 2_400_000_000) for i in range(args.candidates)]
    now = [0]
    source = HeightSource(cfg, lambda ns: {"position": {"alt_rel_home_m": 30.0}}, lambda: now[0], 0.5)
    for second in (1, 2):
        now[0] = second * 1_000_000_000
        source.step()
    view, _ = make_view(cfg, 30.0, 0.5, -45.0, False)
    assert view is not None
    out: dict[str, dict[str, float]] = {}
    for name, fn in (("make_view", lambda: make_view(cfg, 30.0, 0.5, -45.0, False, 1.0, 2.0, 2.0)),
                     ("height_at", lambda: source.height_at(2_100_000_000)),
                     ("evaluate_one", lambda: evaluate(track, candidates[0], None, view, cfg)),
                     ("frame_all_candidates", lambda: [evaluate(track, c, None, view, cfg) for c in candidates])):
        samples = []
        for _ in range(args.n):
            t0 = time.perf_counter_ns()
            fn()
            samples.append((time.perf_counter_ns() - t0) / 1e6)
        out[name] = stats(samples)
    print(json.dumps({"n": args.n, "candidates": args.candidates, **out}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
