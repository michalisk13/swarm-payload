"""Fault injection for the stress suite: a loopback node, a camera and a detector that misbehave on a
seeded schedule, and the process measurements (memory, threads, fds) the invariants are checked on.

ChaosNode answers API v2's routes over a real socket with a seeded mix of faults (every problem status
the app handles, lost connections, slow answers past the client's timeout, malformed JSON) and checks
every report it receives with the node's own validation code (swarm.apps.reports, from the orchestrator
export on PYTHONPATH): the request's shape, the kind's fields, the capture time. The conformance node
(tests/test_e2e_conformance.py, the stress e2e) runs the whole node.
"""

from __future__ import annotations

import json
import os
import random
import threading
import time
import tracemalloc
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from conftest import CAMERA, POSE

from swarm_payload.config import CameraConfig, DetectorConfig
from swarm_payload.model import Detection, Frame

PROBLEMS = {401: "unauthenticated", 403: "publish-not-granted", 409: "camera-not-declared",
            413: "payload-too-large", 422: "invalid-measurement", 429: "rate-limited", 500: "internal",
            503: "clock-unsynced"}


def node_validation() -> Callable[[dict[str, Any]], None]:
    """The node's own checks of a report's shape (no clock, no pose), from swarm.apps.reports: raises
    Problem for anything the node would answer 400 to."""
    from swarm.apps import reports as r  # noqa: PLC0415  (the orchestrator export: required, never skipped)
    from swarm.communications import facts as fk  # noqa: PLC0415

    def check(payload: dict[str, Any]) -> None:
        extra = set(payload) - r.REPORT_KEYS
        if extra:
            raise AssertionError(f"unknown report fields {extra}")
        kind = fk.APP_KINDS[payload["kind"]]
        body = payload["body"]
        unknown = set(body) - r.BEARING_ENVELOPE - {f.name for f in kind.body if f.source == "app"}
        if unknown:
            raise AssertionError(f"unknown body fields {unknown}")
        assert isinstance(payload["ttl_s"], int) and r.MIN_TTL_S <= payload["ttl_s"] <= kind.max_ttl_s
        r._percent(body)
        r._measured(kind, body, True)
        r._check_kind_fields(kind, body, True)
        r._capture_shape(payload)

    return check


@dataclass
class NodeFaults:
    """Probabilities per request (the rest is a normal answer)."""

    problem: float = 0.0  # one of PROBLEMS
    drop: float = 0.0  # the connection closed without an answer
    slow: float = 0.0  # answered after the client's timeout
    garbage: float = 0.0  # 200 with a body that is not JSON
    pose_unavailable: float = 0.0  # 422 pose-unavailable on /pose


@dataclass
class Received:
    report: dict[str, Any]
    mono_ns: int


@dataclass
class ChaosNode:
    seed: int
    faults: NodeFaults = field(default_factory=NodeFaults)
    tokens: set[str] = field(default_factory=lambda: {"t"})
    slow_s: float = 0.8
    subjects: tuple[str, ...] = ("red", "blue")

    def __post_init__(self) -> None:
        self.rng = random.Random(self.seed)
        self.lock = threading.Lock()
        self.outcomes: Counter[str] = Counter()
        self.reports: list[Received] = []
        self.invalid: list[str] = []
        self.chaos = True
        self.validate = node_validation()
        node = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                return None

            def _send(self, status: int, payload: Any, raw: bytes | None = None,
                      headers: dict[str, str] | None = None) -> None:
                data = raw if raw is not None else json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json" if status < 400 else "application/problem+json")
                self.send_header("Content-Length", str(len(data)))
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(data)

            def _answer(self, method: str) -> None:
                path = urlsplit(self.path).path
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                received = time.monotonic_ns()
                if path == "/api/v2/stream":
                    self._send(200, None, b"")
                    return
                token = (self.headers.get("Authorization") or "").removeprefix("Bearer ")
                outcome = node.pick(path)
                with node.lock:
                    node.outcomes[f"{method} {path} {outcome}"] += 1
                if token not in node.tokens:
                    self._send(401, {"status": 401, "code": "unauthenticated", "title": "x", "detail": "x"})
                    return
                if outcome == "drop":
                    self.close_connection = True
                    self.connection.close()
                    return
                if outcome == "slow":
                    time.sleep(node.slow_s)
                if outcome == "garbage":
                    self._send(200, None, b"{not json")
                    return
                if outcome.startswith("problem:"):
                    status = int(outcome.split(":")[1])
                    code = "pose-unavailable" if outcome.endswith("pose") else PROBLEMS[status]
                    self._send(status, {"status": status, "code": code, "title": "x", "detail": "x",
                                        "transient": status in (429, 503), "retry_after_ms": 200,
                                        "reason": "gap"})
                    return
                if path == "/api/v2/reports" and method == "POST":
                    body = json.loads(raw)
                    try:
                        node.validate(body)
                    except Exception as error:  # the node would answer 400: a bug in the app
                        with node.lock:
                            node.invalid.append(f"{type(error).__name__}: {error}")
                    with node.lock:
                        node.reports.append(Received(body, received))
                    self._send(201, {"report_id": "x", "state": "pending"})
                elif path == "/api/v2/pose":
                    self._send(200, POSE)
                elif path == "/api/v2/self/cameras":
                    self._send(200, {"cameras": [CAMERA], "convention": {}})
                elif path == "/api/v2/picture":
                    self._send(200, {"mission": {"subjects": {"landing_pad.v1": [{"id": x} for x in node.subjects]}}},
                               headers={"X-Swarm-API-Version": "2.0.0-beta.2"})
                else:
                    self._send(404, {"status": 404, "code": "not-found", "title": "x", "detail": "x"})

            def do_GET(self) -> None:
                self._answer("GET")

            def do_POST(self) -> None:
                self._answer("POST")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, name="chaos-node", daemon=True)
        self.thread.start()

    def pick(self, path: str) -> str:
        with self.lock:
            if not self.chaos:
                return "ok"
            f, x = self.faults, self.rng.random()
            if path == "/api/v2/pose" and x < f.pose_unavailable:
                return "problem:422:pose"
            x = self.rng.random()
            for name, p in (("drop", f.drop), ("slow", f.slow), ("garbage", f.garbage), ("problem", f.problem)):
                if x < p:
                    return f"problem:{self.rng.choice(sorted(PROBLEMS))}" if name == "problem" else name
                x -= p
            return "ok"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@dataclass
class CameraFaults:
    none: float = 0.0  # a read that times out
    error: float = 0.0  # a read that raises
    stall: float = 0.0  # the camera stops for `stall_s`
    open_error: float = 0.0
    future: float = 0.0  # a frame stamped seconds after its arrival (a bad sensor clock)
    old: float = 0.0  # a frame stamped long before its arrival


class ChaosSource:
    """The synthetic camera with seeded faults. `fps=0` delivers as fast as it is read (the soak)."""

    name = "chaos"

    def __init__(self, cfg: CameraConfig, seed: int, faults: CameraFaults, fps: float = 0.0,
                 stall_s: float = 2.5) -> None:
        self.cfg, self.faults, self.fps, self.stall_s = cfg, faults, fps, stall_s
        self.rng = random.Random(seed)
        self.seq = 0
        self.opened = 0
        self.closed = 0
        self.is_open = False
        self.stalled_until = 0.0
        self.chaos = True
        self._next = 0.0

    def open(self) -> None:
        if self.chaos and self.rng.random() < self.faults.open_error:
            raise OSError("camera open failed (injected)")
        self.opened += 1
        self.is_open = True

    def read(self, timeout_s: float) -> Frame | None:
        if not self.is_open:
            raise RuntimeError("closed")
        now = time.monotonic()
        if now < self.stalled_until:
            time.sleep(min(timeout_s, self.stalled_until - now))
            return None
        if self.fps:
            delay = self._next - now
            if delay > timeout_s:
                time.sleep(timeout_s)
                return None
            if delay > 0:
                time.sleep(delay)
            self._next = max(self._next + 1 / self.fps, time.monotonic() - 1 / self.fps)
        if self.chaos:
            f, x = self.faults, self.rng.random()
            for name, p in (("none", f.none), ("error", f.error), ("stall", f.stall)):
                if x < p:
                    if name == "error":
                        raise OSError("camera read failed (injected)")
                    if name == "stall":
                        self.stalled_until = time.monotonic() + self.stall_s
                    return None
                x -= p
        self.seq += 1
        t = time.monotonic_ns()
        capture = t
        if self.chaos and self.rng.random() < self.faults.future:
            capture = t + 5_000_000_000
        elif self.chaos and self.rng.random() < self.faults.old:
            capture = t - 60_000_000_000
        return Frame(self.seq, capture, t, "frame_start", self.cfg.width, self.cfg.height, None)

    def close(self) -> None:
        self.closed += 1
        self.is_open = False


@dataclass
class DetectorFaults:
    error: float = 0.0
    slow: float = 0.0  # a detect that takes `slow_s`
    junk: float = 0.0  # NaN, inverted, out-of-frame, negative boxes; scores outside 0..1; unknown labels
    many: float = 0.0  # `many_n` detections in one frame
    open_error: float = 0.0


class ChaosDetector:
    name = "chaos"

    def __init__(self, cfg: DetectorConfig, seed: int, faults: DetectorFaults, labels: tuple[str, ...] = ("target",),
                 slow_s: float = 0.2, many_n: int = 1000) -> None:
        self.faults, self.labels, self.slow_s, self.many_n = faults, labels, slow_s, many_n
        self.rng = random.Random(seed)
        self.opened = 0
        self.closed = 0
        self.is_open = False
        self.chaos = True

    def open(self) -> None:
        if self.chaos and self.rng.random() < self.faults.open_error:
            raise RuntimeError("HAILO_OUT_OF_PHYSICAL_DEVICES (injected)")
        self.opened += 1
        self.is_open = True

    def _junk(self, w: int, h: int) -> Detection:
        r = self.rng
        x0, y0 = r.choice([float("nan"), -50.0, w + 10.0, float("inf"), 0.3 * w]), r.choice([-1.0, 0.4 * h, h * 2.0])
        x1, y1 = r.choice([x0 - 5, float("nan"), 0.31 * w, 1e12]), r.choice([y0 - 1, 0.5 * h])
        label = r.choice([*self.labels, "unknown", "", "x" * 300])
        score = r.choice([-0.5, 1.5, float("nan"), 0.9, float("inf")])
        return Detection(label, score, x0, y0, x1, y1)

    def detect(self, frame: Frame) -> list[Detection]:
        if not self.is_open:
            raise RuntimeError("closed")
        w, h = frame.width, frame.height
        if self.chaos:
            f, x = self.faults, self.rng.random()
            if x < f.error:
                raise RuntimeError("HAILO_TIMEOUT (injected)")
            x -= f.error
            if x < f.slow:
                time.sleep(self.slow_s)
            x -= f.slow
            if x < f.junk:
                return [self._junk(w, h) for _ in range(self.rng.randint(1, 5))]
            x -= f.junk
            if x < f.many:
                return [Detection(self.labels[i % len(self.labels)], 0.5 + 0.4 * self.rng.random(),
                                  0.4 * w, 0.4 * h, 0.6 * w, 0.6 * h) for i in range(self.many_n)]
        return [Detection(self.labels[frame.seq % len(self.labels)], 0.9, 0.45 * w, 0.45 * h, 0.55 * w, 0.55 * h)]

    def close(self) -> None:
        self.closed += 1
        self.is_open = False


def fds() -> int:
    return len(os.listdir("/proc/self/fd"))


def rss_kb() -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1])
    return 0


def sample(label: str) -> dict[str, Any]:
    traced = tracemalloc.get_traced_memory()[0] if tracemalloc.is_tracing() else None
    return {"at": label, "rss_kb": rss_kb(), "threads": threading.active_count(), "fds": fds(),
            "traced_kb": None if traced is None else round(traced / 1024, 1)}


def results_dir() -> Path | None:
    """Where the stress and hardware suites write their JSON (docs/bench-pi.md): $SWARM_PAYLOAD_RESULTS."""
    value = os.environ.get("SWARM_PAYLOAD_RESULTS")
    return Path(value) if value else None


def write_result(name: str, data: dict[str, Any]) -> None:
    out = results_dir()
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{name}.json").write_text(json.dumps(data, indent=1, sort_keys=True, default=str) + "\n")
    print(f"RESULT {name} {json.dumps(data, sort_keys=True, default=str)}")
