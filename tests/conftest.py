"""Shared fixtures: a controlled clock, configs, and a scripted API v2 node on an ephemeral loopback port.

`ScriptedNode` is not API v2: it answers each route from a script of (status, body, headers), in the
node's problem+json shape, so the app's real HTTP client and error handling run over a real socket.
Everything the real node does is tested against the swarm repo's conformance node (test_e2e_conformance).
"""

from __future__ import annotations

import json
import threading
from collections import deque
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest

from swarm_payload.config import Config, parse

SUBJECT = "red"
CAMERA = {"id": "front", "mount": {"roll_deg": 0.0, "pitch_deg": 0.0, "yaw_deg": 0.0, "offset_m": [0, 0, 0]},
          "intrinsics": {"hfov_deg": 90.0, "vfov_deg": 60.0, "width_px": 1280, "height_px": 720},
          "attitude_sigma_deg": 1.0}
POSE = {"position": {"valid": True, "lat": -35.0, "lon": 149.0}, "attitude": {"valid": True}}


class FakeClock:
    """Monotonic nanoseconds under the test's control."""

    def __init__(self, start_s: float = 1000.0) -> None:
        self.ns = int(start_s * 1e9)

    def __call__(self) -> int:
        return self.ns

    def advance(self, seconds: float) -> None:
        self.ns += int(seconds * 1e9)

    def seconds(self) -> float:
        return self.ns / 1e9


def problem(status: int, code: str, **extra: Any) -> tuple[int, dict[str, Any], dict[str, str]]:
    body = {"type": f"https://swarm.local/problems/{code}", "title": "x", "status": status, "code": code,
            "detail": code, "transient": status in (429, 503), **extra}
    return status, body, {}


class ScriptedNode:
    def __init__(self) -> None:
        self.scripts: dict[tuple[str, str], deque[Any]] = {}
        self.defaults: dict[tuple[str, str], Any] = {
            ("GET", "/api/v2/pose"): (200, POSE, {}),
            ("POST", "/api/v2/reports"): (201, {"report_id": "x", "state": "pending"}, {}),
            ("GET", "/api/v2/self/cameras"): (200, {"cameras": [CAMERA], "convention": {}}, {}),
            ("GET", "/api/v2/picture"): (200, {"mission": {"subjects": {"landing_pad.v1": [{"id": SUBJECT}]}}},
                                         {"X-Swarm-API-Version": "2.0.0-beta.2"}),
        }
        self.requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        node = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                return None

            def _answer(self, method: str) -> None:
                url = urlsplit(self.path)
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length)) if length else None
                with node._lock:
                    node.requests.append({"method": method, "path": url.path, "query": parse_qs(url.query),
                                          "headers": dict(self.headers), "body": body})
                    queue = node.scripts.get((method, url.path))
                    default = node.defaults.get((method, url.path), problem(404, "not-found"))
                    answer = queue.popleft() if queue else default
                if answer == "drop":  # a lost response: close the connection without answering
                    self.close_connection = True
                    self.connection.close()
                    return
                status, payload, headers = answer
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json" if status < 400 else "application/problem+json")
                self.send_header("Content-Length", str(len(data)))
                for k, v in headers.items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:
                self._answer("GET")

            def do_POST(self) -> None:
                self._answer("POST")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def script(self, method: str, path: str, *answers: Any) -> None:
        self.scripts.setdefault((method, path), deque()).extend(answers)

    def calls(self, method: str, path: str) -> list[dict[str, Any]]:
        with self._lock:
            return [r for r in self.requests if r["method"] == method and r["path"] == path]

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def node() -> Iterator[ScriptedNode]:
    n = ScriptedNode()
    yield n
    n.close()


def make_config(**sections: dict[str, Any]) -> Config:
    data: dict[str, Any] = {
        "node": {"url": "http://127.0.0.1:5000", "token_file": "/nonexistent/token"},
        "camera": {"backend": "synthetic", "camera_id": "front", "width": 640, "height": 480, "fps": 20},
        "detector": {"backend": "mock", "mock": {"label": "target"}},
        "reports": {"subjects": {"target": SUBJECT}},
        "status": {"path": None},
    }
    for name, values in sections.items():
        data[name] = {**data.get(name, {}), **values}
    return parse(data)
