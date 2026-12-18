"""What the report filters would have done with a recorded flight: `python -m swarm_payload.replay`.

Reads detection logs (detectionlog.py: every box of every picture, also the ones that were not reported) and
runs them through the same code the service runs (filters.verdict, filters.Confirmation) with the `reports:`
section of a configuration, so a mask, a confidence floor or a confirmation rule can be tried on a flight
before it flies. It talks to nothing and writes nothing but its answer.

    python -m swarm_payload.replay --config /etc/swarm-payload/config.yaml /var/lib/swarm-payload/detections/*.jsonl

Per log it counts the boxes each check stops, the sightings left, and how many reports those would make at
`reports.min_interval_s` (one per subject per interval, as the publisher paces them; the pose wait, the node's
answers and the radio are not simulated). `--heights FILE` gives the drone's height over the log's monotonic
clock ("<seconds> <metres>" per line, e.g. from the node's flight log) so `reports.min_height_m` is applied
too (the nearest sample within 3 s; none: the height is unknown); without it that check is reported as not
applied.

Without `--config` the defaults apply, with the log's own subjects. The camera pitch a mask region is judged
against is `--pitch`, else the one the log's start line records (the gimbal as it flew), else the config's.
"""

from __future__ import annotations

import argparse
import bisect
import json
import sys
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from .config import Config, ConfigError, ReportsConfig, load
from .filters import COUNTERS, Confirmation, camera_pitch_deg, verdict
from .health import Health
from .model import Detection, Sighting

NS = 1_000_000_000
MAX_HEIGHT_GAP_S = 3.0  # a picture further than this from any height sample has no known height


@dataclass
class Heights:
    """The drone's height above home over the Pi's monotonic clock, from outside the log."""

    t_s: list[float] = field(default_factory=list)
    h_m: list[float] = field(default_factory=list)

    @classmethod
    def read(cls, path: Path) -> Heights:
        rows = sorted((float(a), float(b)) for a, b in (line.split()[:2] for line in path.read_text().splitlines()
                                                         if line.strip() and not line.startswith("#")))
        return cls([t for t, _ in rows], [h for _, h in rows])

    def at(self, t_s: float) -> float | None:
        i = bisect.bisect_right(self.t_s, t_s)
        near = [j for j in (i - 1, i) if 0 <= j < len(self.t_s) and abs(self.t_s[j] - t_s) <= MAX_HEIGHT_GAP_S]
        return None if not near else self.h_m[min(near, key=lambda j: abs(self.t_s[j] - t_s))]


class _Pass:
    """The sink behind the confirmation: what reaches the publisher."""

    def __init__(self) -> None:
        self.sightings: list[Sighting] = []

    def offer(self, s: Sighting) -> None:
        self.sightings.append(s)


def frames(lines: Iterable[str]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """A log's start line and its picture lines. A line that is not JSON (a log cut by a power loss) is skipped."""
    start: dict[str, Any] = {}
    pictures = []
    for line in lines:
        try:
            item = json.loads(line)
        except ValueError:
            continue
        if not isinstance(item, dict):
            continue
        if item.get("t") == "start" and not start:
            start = item
        elif item.get("t") == "f" and item.get("looked"):
            pictures.append(item)
    return start, pictures


def replay(rc: ReportsConfig, pitch_deg: float, pictures: Sequence[dict[str, Any]],
           heights: Heights | None = None) -> dict[str, Any]:
    """The counts for one log. Pure: the same pictures and settings give the same answer."""
    health = Health(lambda: 0.0)
    passed = _Pass()
    sink = Confirmation(passed, rc.confirm, health) if rc.confirm.count > 1 else passed
    boxes = 0
    for picture in pictures:
        width, height = picture["size"]
        for label, confidence, x0, y0, x1, y1 in picture["boxes"]:
            boxes += 1
            d = Detection(label, confidence, x0, y0, x1, y1)
            why = verdict(rc, d, width, height, pitch_deg)
            if why is not None:
                health.count(COUNTERS[why])
                continue
            health.count("sightings")
            sink.offer(Sighting(rc.subjects[label], d, picture["capture_mono_ns"], picture["received_mono_ns"],
                                "arrival", width, height))
    height_applied = rc.min_height_m is not None and heights is not None
    reports: Counter[str] = Counter()
    offered: Counter[str] = Counter()
    last: dict[str, int] = {}
    for s in passed.sightings:
        if height_applied:
            assert heights is not None and rc.min_height_m is not None
            h = heights.at(s.capture_mono_ns / NS)
            if h is None or h < rc.min_height_m:
                health.count("skipped:height-unknown" if h is None else "skipped:below-min-height")
                continue
        offered[s.subject] += 1
        if s.subject not in last or s.capture_mono_ns - last[s.subject] >= rc.min_interval_s * NS:
            last[s.subject] = s.capture_mono_ns
            reports[s.subject] += 1
    return {"pictures": len(pictures), "boxes": boxes, "counters": dict(sorted(health.counters.items())),
            "min_height": "applied" if height_applied else "off" if rc.min_height_m is None else "not applied",
            "sightings_to_publisher": dict(sorted(offered.items())), "reports": dict(sorted(reports.items()))}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m swarm_payload.replay", description=__doc__.split("\n\n")[0])
    parser.add_argument("logs", nargs="+", type=Path, help="detection logs (*.jsonl)")
    parser.add_argument("--config", type=Path, help="the configuration whose reports: section is tried")
    parser.add_argument("--pitch", type=float, help="camera pitch in degrees, negative down (default: the log's)")
    parser.add_argument("--heights", type=Path, help='"<monotonic seconds> <metres above home>" per line')
    args = parser.parse_args(argv)
    cfg: Config | None = None
    try:
        if args.config is not None:
            cfg = load(args.config)
        heights = Heights.read(args.heights) if args.heights is not None else None
    except (ConfigError, OSError, ValueError) as error:
        print(f"replay: {error}", file=sys.stderr)
        return 2
    out = []
    for path in args.logs:
        try:
            with path.open(encoding="utf-8", errors="replace") as lines:
                start, pictures = frames(lines)
        except OSError as error:
            print(f"replay: {path}: {error.strerror}", file=sys.stderr)
            return 2
        logged = start.get("subjects")
        subjects = {str(k): str(v) for k, v in logged.items()} if isinstance(logged, dict) else {}
        rc = cfg.reports if cfg is not None else replace(ReportsConfig(), subjects=subjects)
        flown = start.get("gimbal")
        pitch = (args.pitch if args.pitch is not None
                 else float(flown[1]) if isinstance(flown, list) and len(flown) == 2
                 else camera_pitch_deg(cfg) if cfg is not None else 0.0)
        out.append({"log": str(path), "pitch_deg": pitch, **replay(rc, pitch, pictures, heights)})
    json.dump(out, sys.stdout, indent=1)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
