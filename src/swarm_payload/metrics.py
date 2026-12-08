"""Per-stage latency histograms: fixed buckets, bounded memory, cheap enough for every frame.

A field run shows its performance afterwards in the status file (`metrics`), and the soak test (T8)
reads the same numbers. Each histogram is a fixed array of bucket counts plus n, sum and max: memory
does not grow with the run, and an observation is one bisect and three additions under a lock.
Percentiles are the upper bound of the bucket that holds them (an overestimate by at most one bucket).
"""

from __future__ import annotations

import bisect
import math
import threading
from typing import Any

# Upper bounds in ms: fine where our own overhead lives (sub-ms), coarse where the node's pose wait and
# the radio live (hundreds of ms). The last bucket catches everything above.
BUCKETS_MS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 300.0, 500.0, 1000.0,
              2000.0, 5000.0, 10000.0, 30000.0, math.inf)
MAX_HISTOGRAMS = 32  # the stage names are fixed in code; this bounds a mistake


class Histogram:
    __slots__ = ("counts", "max", "n", "sum")

    def __init__(self) -> None:
        self.counts = [0] * len(BUCKETS_MS)
        self.n = 0
        self.sum = 0.0
        self.max = 0.0

    def observe(self, value_ms: float) -> None:
        if not math.isfinite(value_ms):
            return
        value_ms = max(0.0, value_ms)
        self.counts[bisect.bisect_left(BUCKETS_MS, value_ms)] += 1
        self.n += 1
        self.sum += value_ms
        self.max = max(self.max, value_ms)

    def quantile(self, q: float) -> float:
        if not self.n:
            return 0.0
        rank = max(1, math.ceil(q * self.n))
        seen = 0
        for bound, count in zip(BUCKETS_MS, self.counts, strict=True):
            seen += count
            if seen >= rank:
                return min(bound, self.max)
        return self.max

    def snapshot(self) -> dict[str, Any]:
        return {"n": self.n, "mean": round(self.sum / self.n, 3) if self.n else 0.0, "max": round(self.max, 3),
                "p50": round(self.quantile(0.5), 3), "p95": round(self.quantile(0.95), 3),
                "p99": round(self.quantile(0.99), 3),
                "buckets_ms": {("inf" if math.isinf(b) else f"{b:g}"): c
                               for b, c in zip(BUCKETS_MS, self.counts, strict=True) if c}}


class Metrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._h: dict[str, Histogram] = {}

    def observe(self, name: str, value_ms: float) -> None:
        with self._lock:
            h = self._h.get(name)
            if h is None:
                if len(self._h) >= MAX_HISTOGRAMS:
                    return
                h = self._h[name] = Histogram()
            h.observe(value_ms)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {name: h.snapshot() for name, h in sorted(self._h.items())}
