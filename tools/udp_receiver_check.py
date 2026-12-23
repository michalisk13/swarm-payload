"""The ground side of the UDP video bench (docs/bench-pi.md): listens on `--port` for `--seconds`, writes the
stream to `--out` (check it with ffprobe / `ffmpeg -v error -i OUT -f null -`), and prints JSON: datagrams per
second, gaps, sizes, MPEG-TS alignment, and how late each picture arrived compared with the steady state.

That last measure needs no common clock: for each video PES with a PTS, lag = arrival - PTS; the median lag
of the second half is the steady state, and `max_rel_lag_ms` is the worst picture against it. A backlog
delivered late (old video when the receiver appears) shows as a large positive value at the start."""

from __future__ import annotations

import argparse
import itertools
import json
import socket
import statistics
import time
from typing import Any


def pes_pts(packet: bytes) -> float | None:
    """The PTS in seconds of a video PES that starts in this 188-byte packet, else None."""
    if packet[0] != 0x47 or not packet[1] & 0x40:
        return None
    afc, off = (packet[3] >> 4) & 3, 4
    if afc & 2:
        off += 1 + packet[4]
    pes = packet[off:]
    if not afc & 1 or pes[:3] != b"\0\0\1" or not 0xE0 <= pes[3] <= 0xEF or len(pes) < 14 or not pes[7] & 0x80:
        return None
    b = pes[9:14]
    return (((b[0] >> 1) & 7) << 30 | b[1] << 22 | (b[2] >> 1) << 15 | b[3] << 7 | b[4] >> 1) / 90000


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 << 20)
    sock.bind(("0.0.0.0", a.port))
    sock.settimeout(0.5)
    start = time.monotonic()
    arrivals: list[tuple[float, int]] = []
    pts: list[tuple[float, float]] = []
    with open(a.out, "wb") as f:
        while time.monotonic() - start < a.seconds:
            try:
                data = sock.recv(65536)
            except TimeoutError:
                continue
            now = time.monotonic()
            arrivals.append((now, len(data)))
            f.write(data)
            for i in range(0, len(data) - 187, 188):
                if (value := pes_pts(data[i:i + 188])) is not None:
                    pts.append((now, value))
    out: dict[str, Any] = {"datagrams": len(arrivals)}
    if len(arrivals) > 1:
        span = arrivals[-1][0] - arrivals[0][0]
        gaps = [b[0] - a_[0] for a_, b in itertools.pairwise(arrivals)]
        out.update(first_after_start_s=round(arrivals[0][0] - start, 3), span_s=round(span, 2),
                   datagrams_per_s=round(len(arrivals) / span, 1), max_gap_ms=round(max(gaps) * 1000, 1),
                   mbit_per_s=round(sum(n for _, n in arrivals) * 8 / span / 1e6, 3),
                   gaps_over_100ms=sum(g > 0.1 for g in gaps), not_aligned=sum(n % 188 for _, n in arrivals))
    if len(pts) > 20:
        lag = [t - p for t, p in pts]
        base = statistics.median(lag[len(lag) // 2:])
        rel = [round((v - base) * 1000) for v in lag]
        out.update(pictures=len(pts), first_rel_lag_ms=rel[:10], max_rel_lag_ms=max(rel),
                   rel_lag_p99_ms=sorted(rel)[int(0.99 * len(rel))])
    print(json.dumps(out))


if __name__ == "__main__":
    main()
