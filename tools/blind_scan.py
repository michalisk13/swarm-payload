"""Run the camera-blind check (streamhealth.blind_reason) over recorded video, frame by frame, the way the service
judges a live frame: full-size BGR from the decoder, every `stride`-th pixel. The evidence for the thresholds.

    python tools/blind_scan.py /var/lib/swarm-camera/recordings/*/video-*.mkv > scan.jsonl

One JSON line per file: frames, how many each check flagged, the extremes of the two features over the frames
judged good and over those judged grey, and the decoder's error lines. Needs ffmpeg and numpy. Files are decoded
one per process (`--jobs`). The features are computed by the same function the service runs, so a threshold
change is judged on the same numbers.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from swarm_payload.config import BlindConfig
from swarm_payload.streamhealth import CONCEALMENT_VALUE, blind_reason


def features(image: Any, cfg: BlindConfig) -> tuple[float, float]:
    """The grey fraction and the standard deviation the check compares with its thresholds."""
    sample = image[::cfg.stride, ::cfg.stride]
    lo, hi = CONCEALMENT_VALUE - cfg.grey_tolerance, CONCEALMENT_VALUE + cfg.grey_tolerance
    return float(((sample >= lo) & (sample <= hi)).all(axis=2).mean()), float(sample.std())


def scan(path: str, width: int, height: int, cfg: BlindConfig) -> dict[str, Any]:
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-nostdin", "-i", path, "-f", "rawvideo", "-pix_fmt", "bgr24",
                             "-"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None and proc.stderr is not None
    size = width * height * 3
    flagged: dict[str, list[int]] = {"grey": [], "flat": []}
    good: list[tuple[float, float]] = []
    bad: list[tuple[float, float]] = []
    n = 0
    while len(buf := proc.stdout.read(size)) == size:
        image = np.frombuffer(buf, np.uint8).reshape(height, width, 3)
        reason = blind_reason(image, cfg)
        (bad if reason is not None else good).append(features(image, cfg))
        if reason is not None:
            flagged[reason].append(n)
        n += 1
    errors = proc.stderr.read().decode(errors="replace").splitlines()
    proc.wait()

    def extremes(rows: list[tuple[float, float]]) -> dict[str, float] | None:
        if not rows:
            return None
        grey, std = zip(*rows, strict=True)
        return {"grey_max": round(max(grey), 4), "grey_min": round(min(grey), 4),
                "std_min": round(min(std), 2), "std_max": round(max(std), 2)}

    return {"file": path, "frames": n, "grey": len(flagged["grey"]), "flat": len(flagged["flat"]),
            "flagged_frames": flagged["grey"] + flagged["flat"], "good": extremes(good), "blind": extremes(bad),
            "decoder_errors": errors[:20]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="+")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--grey-fraction", type=float, default=BlindConfig.grey_fraction)
    args = parser.parse_args(argv)
    cfg = replace(BlindConfig(), grey_fraction=args.grey_fraction)
    files = [f for f in args.files if Path(f).stat().st_size > 0]
    with ProcessPoolExecutor(args.jobs) as pool:
        for result in pool.map(scan, files, [args.width] * len(files), [args.height] * len(files),
                               [cfg] * len(files)):
            print(json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
