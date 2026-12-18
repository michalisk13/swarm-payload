#!/usr/bin/env python3
"""Calibrate `camera.identity` for a camera from its recordings (README "A new camera").

    python tools/identity_calibrate.py REC1.mp4 REC2.mp4 ... [--colour red] [--other green] [--stride 5]
    python tools/identity_calibrate.py --records records.json     # derive from saved evidence

Every recording shows the target pad (the first frame with a compact blob of --colour is the lock) and, anywhere,
other things. Prints the `camera.identity` block and the per-lock false-acceptance and recall table. The evidence
can be saved with --save and re-derived later without the recordings; --jitter and --hue-drift run the bad end.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from swarm_payload.identity_calibration import collect, derive, dump, load_video, render


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recordings", nargs="*", type=Path)
    ap.add_argument("--records", type=Path, help="evidence saved by --save, instead of recordings")
    ap.add_argument("--save", type=Path, help="write the evidence here")
    ap.add_argument("--colour", default="red", choices=("red", "yellow", "green", "blue"))
    ap.add_argument("--other", default="green", choices=("red", "yellow", "green", "blue"))
    ap.add_argument("--stride", type=int, default=5, help="use every Nth frame")
    ap.add_argument("--jitter", type=float, default=0.0, help="bad end: box edges moved by up to this share")
    ap.add_argument("--hue-drift", type=float, default=0.0, help="bad end: hue shifted by this many units")
    args = ap.parse_args(argv)
    if args.records:
        records = json.loads(args.records.read_text(encoding="utf-8"))
    elif args.recordings:
        seqs = [load_video(str(p), p.stem, args.stride, args.colour, args.other) for p in args.recordings]
        records = collect(seqs, jitter=args.jitter, hue_drift=args.hue_drift)
    else:
        ap.error("give recordings or --records")
    if not records["locks"]:
        print("no lock found: no recording shows a compact blob of the target colour", file=sys.stderr)
        return 1
    if args.save:
        dump(records, str(args.save))
    cfg, rows = derive(records)
    print(render(cfg, rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
