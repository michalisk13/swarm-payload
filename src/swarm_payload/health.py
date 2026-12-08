"""Readiness, counters and worker heartbeats; the status file and systemd notifications.

The app opens no listener, so readiness leaves the process two ways: a small JSON status file on the
service's RuntimeDirectory (tmpfs), and sd_notify (READY, STATUS, WATCHDOG) to systemd.
"""

from __future__ import annotations

import json
import logging
import os
import socket
import threading
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .logs import log

LOG = logging.getLogger("swarm_payload.health")
MAX_STATUS_BYTES = 64 * 1024


class Health:
    def __init__(self, now: Callable[[], float]) -> None:
        self._now = now
        self._lock = threading.Lock()
        self._reasons: dict[str, str] = {}  # reason code -> detail
        self._beats: dict[str, float] = {}
        self.counters: Counter[str] = Counter()

    def count(self, name: str, n: int = 1) -> None:
        with self._lock:
            self.counters[name] += n

    def degrade(self, reason: str, detail: str = "") -> None:
        with self._lock:
            new = reason not in self._reasons
            self._reasons[reason] = detail
        if new:
            log(LOG, logging.WARNING, "degraded", reason=reason, detail=detail)

    def recover(self, reason: str) -> None:
        with self._lock:
            gone = self._reasons.pop(reason, None) is not None
        if gone:
            log(LOG, logging.INFO, "recovered", reason=reason)

    def has(self, reason: str) -> bool:
        with self._lock:
            return reason in self._reasons

    def beat(self, worker: str) -> None:
        with self._lock:
            self._beats[worker] = self._now()

    def stale_workers(self, timeout_s: float) -> list[str]:
        now = self._now()
        with self._lock:
            return sorted(w for w, t in self._beats.items() if now - t > timeout_s)

    def snapshot(self, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        now = self._now()
        with self._lock:
            out: dict[str, Any] = {
                "ready": not self._reasons,
                "reasons": dict(sorted(self._reasons.items())),
                "counters": dict(sorted(self.counters.items())),
                "workers_last_beat_s": {w: round(now - t, 3) for w, t in sorted(self._beats.items())},
            }
        out.update(extra or {})
        return out


def write_status(path: Path, snapshot: dict[str, Any], min_free_mb: int) -> bool:
    """Atomically replace the status file, unless its filesystem is below the free-space floor."""
    data = json.dumps(snapshot, sort_keys=True, default=str).encode()
    if len(data) > MAX_STATUS_BYTES:
        data = json.dumps({"ready": snapshot.get("ready"), "reasons": snapshot.get("reasons"),
                           "truncated": True}).encode()
    try:
        st = os.statvfs(path.parent)
        if st.f_bavail * st.f_frsize < min_free_mb * 1024 * 1024:
            return False
        tmp = path.with_name(path.name + ".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o640)
        try:
            os.write(fd, data)
        finally:
            os.close(fd)
        os.replace(tmp, path)
        return True
    except OSError as error:
        log(LOG, logging.WARNING, "status-write-failed", path=str(path), error=str(error))
        return False


def sd_notify(message: str) -> bool:
    """systemd's notify protocol (a datagram to $NOTIFY_SOCKET); a no-op outside systemd."""
    address = os.environ.get("NOTIFY_SOCKET")
    if not address:
        return False
    if address.startswith("@"):
        address = "\0" + address[1:]  # abstract namespace
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM | socket.SOCK_CLOEXEC) as sock:
            sock.sendto(message.encode(), address)
        return True
    except OSError:
        return False
