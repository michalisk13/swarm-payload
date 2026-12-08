"""The API v2 boundary: the vendored generated client, its errors as one typed Problem, and a rate budget.

Every answer that is not a 2xx becomes a `Problem` with the node's stable `code` (RFC 9457
problem+json, API v2 §3). Transient means "the same request may succeed later": 429 and 503, or the
body's `transient`, or no answer at all (a timeout or a closed connection, after which the node may or
may not have stored the request: the caller retries with the same Idempotency-Key and body).
"""

from __future__ import annotations

import logging
import math
import os
import stat
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

from ._vendor import swarm_apps_v2 as v2
from .logs import log

LOG = logging.getLogger("swarm_payload.node")
PINNED_API_VERSION = "2.0.0-beta.2"
T = TypeVar("T")

# The node's problem codes (API v2 at 2.0.0-beta.2: swarm/api/v2.py and swarm/apps/*.py) and our own for
# "no usable answer". Counter keys and readiness reasons embed a code, and the node is outside this
# process: any code not listed becomes "other", so a misbehaving or newer node cannot grow the counters,
# the status file or the log without bound (the raw code still goes to the log line).
KNOWN_CODES = frozenset({
    "below-min-confidence", "captured-in-future", "clock-epoch-changed", "clock-unsynced", "cursor-expired",
    "expired", "idempotency-key-reused", "invalid-field", "invalid-idempotency-key", "invalid-json",
    "invalid-last-event-id", "invalid-measurement", "invalid-page-token", "invalid-parameter", "kind-share",
    "label-not-tasked", "no-camera", "no-pose-source", "no-pose-yet", "not-carried", "not-queued", "outbox-full",
    "pose-unavailable", "publish-not-granted", "rate-limited", "read-not-granted", "record-too-large",
    "tasking-off", "too-large", "too-many-apps", "too-many-open", "too-many-streams", "unknown-camera",
    "unknown-field", "unknown-kind", "unknown-report", "unknown-subject", "unauthenticated", "scope-missing",
    "not-found", "method-not-allowed", "no-lease", "kind-not-publishable",
    "no-answer", "bad-answer", "api-version",
})
# GET /pose 422 reasons (swarm/observations/pose.py REFUSAL_REASONS) and report.done states (swarm/apps/book.py).
POSE_REASONS = frozenset({"no-history", "not-ready", "before-history", "after-history", "gap"})
REPORT_STATES = frozenset({"pending", "delivered", "done", "expired", "failed", "rejected", "superseded"})


def code_key(code: str, known: frozenset[str] = KNOWN_CODES) -> str:
    """A code safe to embed in a counter key or a readiness reason: itself when known, else "other"."""
    return code if code in known else "other"


@dataclass(frozen=True)
class Problem:
    status: int  # 0: no answer from the node
    code: str
    transient: bool
    retry_after_s: float | None
    detail: str = ""
    reason: str = ""  # pose-unavailable's `reason`


class NodeError(Exception):
    def __init__(self, problem: Problem) -> None:
        super().__init__(f"{problem.status} {problem.code}: {problem.detail}")
        self.problem = problem


def _retry_after(problem: dict[str, Any], headers: dict[str, str]) -> float | None:
    ms = problem.get("retry_after_ms")
    if isinstance(ms, int | float) and not isinstance(ms, bool) and ms >= 0:
        return float(ms) / 1000.0
    header = {k.lower(): v for k, v in headers.items()}.get("retry-after")
    try:
        return float(header) if header is not None else None
    except ValueError:
        return None


def to_problem(error: BaseException, headers: dict[str, str] | None = None) -> Problem:
    if isinstance(error, v2.ApiError):
        body = error.problem
        status = error.status
        transient = body.get("transient")
        return Problem(
            status=status,
            code=str(error.code or f"http-{status}"),
            transient=bool(transient) if isinstance(transient, bool) else status in (429, 503),
            retry_after_s=_retry_after(body, headers or {}),
            detail=str(body.get("detail") or "")[:200],
            reason=str(body.get("reason") or ""),
        )
    # A timeout, a refused or reset connection, a truncated or non-JSON body: no usable answer.
    return Problem(0, "no-answer", True, None, f"{type(error).__name__}: {error}"[:200])


class TokenBucket:
    """`rate` requests per second with a burst of `burst`, on an injected monotonic clock."""

    def __init__(self, rate: float, burst: float, now: Callable[[], float]) -> None:
        self.rate, self.burst, self._now = rate, burst, now
        self.tokens, self._at = burst, now()

    def take(self) -> bool:
        now = self._now()
        self.tokens = min(self.burst, self.tokens + (now - self._at) * self.rate)
        self._at = now
        if self.tokens >= 1.0:
            self.tokens -= 1.0
            return True
        return False


def load_token(path: Path) -> str:
    """The bearer token from a file nobody but the owner and its group can read."""
    try:
        mode = stat.S_IMODE(os.stat(path).st_mode)
        token = path.read_text().strip()
    except OSError as error:
        raise ValueError(f"token file {path}: {error.strerror}") from None
    if mode & 0o007:
        raise ValueError(f"token file {path} is readable by others (mode {mode:o}): chmod 640 it")
    if not token or len(token) > 512 or any(c.isspace() for c in token):
        raise ValueError(f"token file {path} does not hold one token")
    return token


class TokenSource:
    """The token, and its file to re-read when the node stops accepting it (a 401: the operator may have
    revoked it and put a new one in the file). Shared by the threads' clients; re-reads are rate-limited
    so a node that keeps answering 401 never turns into a file-read loop. A file that cannot be read or
    holds no valid token keeps the current token (logged)."""

    MIN_INTERVAL_S = 1.0

    def __init__(self, token: str, path: Path | None = None, now: Callable[[], float] = time.monotonic) -> None:
        self._token, self.path, self._now = token, path, now
        self._lock = threading.Lock()
        self._read_at = -math.inf
        self.reloads = 0

    def current(self) -> str:
        with self._lock:
            return self._token

    def reload(self) -> bool:
        """Re-read the file; True when it now holds a different valid token."""
        with self._lock:
            now = self._now()
            if self.path is None or now - self._read_at < self.MIN_INTERVAL_S:
                return False
            self._read_at = now
            try:
                token = load_token(self.path)
            except ValueError as error:
                log(LOG, logging.WARNING, "token-reload-failed", error=str(error))
                return False
            if token == self._token:
                return False
            self._token = token
            self.reloads += 1
        log(LOG, logging.INFO, "token-reloaded", path=str(self.path))
        return True


class NodeApi:
    """One client per thread (the generated client keeps the last response's headers)."""

    def __init__(self, client: v2.Client, bucket: TokenBucket, tokens: TokenSource | None = None) -> None:
        self.client, self.bucket, self.tokens = client, bucket, tokens

    @classmethod
    def connect(cls, url: str, token: str | TokenSource, timeout_s: float, rate: float,
                now: Callable[[], float] = time.monotonic) -> NodeApi:
        tokens = token if isinstance(token, TokenSource) else TokenSource(token)
        return cls(v2.Client(url, tokens.current(), timeout_s), TokenBucket(rate, max(2.0, rate), now), tokens)

    def refresh_token(self) -> bool:
        """After a 401: take the file's token if it changed (here or in another thread's client)."""
        if self.tokens is None:
            return False
        self.tokens.reload()
        token = self.tokens.current()
        if token == self.client.token:
            return False
        self.client.token = token
        return True

    def call(self, fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        try:
            return fn(*args, **kwargs)
        except (v2.ApiError, OSError, ValueError) as error:  # ValueError: a body that is not JSON
            raise NodeError(to_problem(error, self.client.last_headers)) from None

    def pose_at(self, mono_ns: int) -> dict[str, Any]:
        """The node's pose at a capture time (interpolated, never extrapolated: API v2 §4.3)."""
        pose = self.call(self.client.get_pose, at_mono_ns=mono_ns)
        if not isinstance(pose, dict):
            raise NodeError(Problem(0, "bad-answer", True, None, "pose is not an object"))
        return pose

    def publish(self, report: dict[str, Any], key: str) -> dict[str, Any]:
        answer = self.call(self.client.publish_report, report, idempotency_key=key)
        if not isinstance(answer, dict):
            raise NodeError(Problem(0, "bad-answer", True, None, "report answer is not an object"))
        return answer

    def cameras(self) -> list[dict[str, Any]]:
        answer = self.call(self.client.get_cameras)
        cams = answer.get("cameras") if isinstance(answer, dict) else None
        if not isinstance(cams, list):
            raise NodeError(Problem(0, "bad-answer", True, None, "cameras is not a list"))
        return [c for c in cams if isinstance(c, dict)]

    def picture(self) -> dict[str, Any]:
        answer = self.call(self.client.get_picture)
        if not isinstance(answer, dict):
            raise NodeError(Problem(0, "bad-answer", True, None, "picture is not an object"))
        version = {k.lower(): v for k, v in self.client.last_headers.items()}.get("x-swarm-api-version", "")
        if version.split(".")[0] != PINNED_API_VERSION.split(".", maxsplit=1)[0]:
            raise NodeError(Problem(0, "api-version", False, None, f"node speaks {version!r}"))
        return answer


def mission_subjects(picture: dict[str, Any], kind: str = "landing_pad.v1") -> frozenset[str] | None:
    """The signed mission's subjects of a kind; None when the picture names no mission."""
    mission = picture.get("mission")
    if not isinstance(mission, dict):
        return None
    subjects = (mission.get("subjects") or {}).get(kind) or []
    return frozenset(s["id"] for s in subjects if isinstance(s, dict) and isinstance(s.get("id"), str))


def backoff(previous_s: float, floor_s: float, cap_s: float = 30.0) -> float:
    """Doubling backoff that never waits less than the node asked (floor) nor more than the cap."""
    return min(cap_s, max(floor_s, previous_s * 2 if math.isfinite(previous_s) else floor_s))
