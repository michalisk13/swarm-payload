"""What the detector saw, kept for the analysis after a flight: one JSON line per detected picture.

Files: `$STATE_DIRECTORY/detections/<UTC start>-<n>.jsonl` (systemd's StateDirectory: /var/lib/swarm-payload). Without
that variable (tests, benches, the preview) nothing is written. Lines:

- `start`: boot id, the configuration that decides what a detection means (labels, floor, picture size, gimbal);
- `f` (one per picture, also when nothing was found): `seq`, capture / receipt / done on the Pi's monotonic clock (ns,
  the same clock as the node's run record), `looked` (false: the detector failed), `blind` when the picture was
  corrupt or blank (streamhealth.py: "grey" or "flat"; absent otherwise) and every box, also the ones below the
  report floor; with the gimbal's attitude stream running (gimbal_stream.py) also `g`: the gimbal's [yaw, pitch, roll]
  at the capture time in degrees as the camera's SDK reports them (no sign or frame applied), the distance in ms to
  the nearest gimbal sample used, and "i" (the capture lay between two samples) or "e" (past the newest); `g` is
  absent when no sample was near the capture;
- `gs` (about once a second with the stream running and `record_raw`): the raw samples, `mono_ns` the receipt of the
  first, `latency_ms` as configured (not applied here), `s` one [0.1 ms since the first, yaw, pitch, roll, yaw rate]
  per sample in the SDK's integer tenths. Measured through this writer (tests/test_gimbal_stream.py, 50 Hz and
  25 pictures a second): 1.1 kB/s for `gs` and 0.75 kB/s for `g`, 1.85 kB/s together (6.6 MB an hour);
- `r` (one per report sent to the node): the ray's audit trail, what the node was given and from what: the
  subject, the capture time, the box and its centre in pixels, `angle_x_rad`/`angle_y_rad` (right and down from
  the optical axis, undistorted), the camera pitch stated with it (null: the node's declared tilt applies) and
  the gimbal's last read-back attitude with the configured pitch;
- `gh` (guidance hand-off, guidance_link.py; one per picture while the target stream has a lock or an acquire in
  force): `seq` and `c` (capture, ns) of the picture; `sent` (measurement | candidate), `sent_mono_ns` and `age_ms`
  (capture to send, against the node's max_frame_age) when it was sent; `drop`, the reasons it was not (or a part was
  not): `gimbal-unconfirmed`, `camera-blind:<why>` and `superseded` (a newer picture took its place before the worker
  got to it) come from the detector's thread with no timings, each on its own picture's line (never on the line of the
  picture the worker has in hand: fixed 2026-12-22, before that a sent picture could carry `superseded`); `stale`,
  `rate-limited`, `out-of-order`, `out-of-view`, `socket-busy`, `gimbal-pitch-unknown`, `unmappable`, `frame-error`,
  `no-camera-model` from the worker. `wait_ms` (detected to taken by the worker), `handoff_ms` (taken to sent) and
  `ms`, each stage's time (`grey`, `motion` = the camera-motion measure, `bridge`, `observe`, `prepare` = gimbal stamp
  and ground view, `compare` only when it ran, `session`, `send`, `learn` after the send). About 250 bytes, 6 kB/s at
  25 pictures a second, only under a lock or an acquire. TRACE_LINE: it goes through this writer's bounded queue like
  every line;
- `status` (every 10 s): the service's status, with wall and monotonic time together to line the clocks up (the wall
  clock is wrong until GPS time arrives).

**It can never slow or stop detection.** The detector's thread only puts a tuple in a bounded queue; a full queue drops
the line and counts it. A worker thread formats and writes; any fault ends the log (counted, logged once), not the app.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, TextIO

from .logs import log
from .model import Detection, Frame

LOG = logging.getLogger("swarm_payload.detectionlog")
QUEUE = 500  # lines: 20 s of pictures at 25 fps while the card is busy
FILE_BYTES = 20_000_000
TOTAL_BYTES = 1_000_000_000  # of our own files; the oldest go first
MIN_FREE_BYTES = 1_000_000_000  # below the video recorder's own floor: this small log outlives the video
FLUSH_S = 1.0  # on the card every second: a power cut loses about that much
STATUS_S = 10.0


def default_directory() -> Path | None:
    state = os.environ.get("STATE_DIRECTORY", "").split(":")[0]
    return Path(state) / "detections" if state else None


def _boot_id() -> str | None:
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        return None


class DetectionLog:
    def __init__(self, directory: Path, about: dict[str, Any], now_ns: Callable[[], int] = time.monotonic_ns,
                 file_bytes: int = FILE_BYTES, total_bytes: int = TOTAL_BYTES,
                 min_free_bytes: int = MIN_FREE_BYTES) -> None:
        self.directory, self.about, self.now_ns = directory, about, now_ns
        self.file_bytes, self.total_bytes, self.min_free_bytes = file_bytes, total_bytes, min_free_bytes
        self.written = self.dropped = 0
        self.error: str | None = None
        self.path: Path | None = None
        self._queue: queue.Queue[dict[str, Any] | tuple[Any, ...]] = queue.Queue(QUEUE)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="detection-log", daemon=True)
        self._file: TextIO | None = None
        self._bytes = 0
        self._status_ns: int | None = None
        # Set by the app with the gimbal's attitude stream (gimbal_stream.AttitudeStream.log_fields): the `g` of a
        # picture's line. A lock and a bisection on the detector's thread; it never waits for the gimbal.
        self.gimbal_at: Callable[[int], list[Any] | None] | None = None

    def start(self) -> None:
        self._thread.start()

    def show(self, frame: Frame, detections: list[Detection], looked: bool, start_ns: int, done_ns: int) -> None:
        """On the detector's thread (videofeed.DetectorTap). Keeps no reference to the picture itself."""
        self._put((frame.seq, frame.capture_mono_ns, frame.received_mono_ns, start_ns, done_ns, frame.width,
                   frame.height, looked, tuple(detections), frame.blind,
                   None if self.gimbal_at is None else self.gimbal_at(frame.capture_mono_ns)))

    def record(self, fields: dict[str, Any]) -> None:
        """Any thread: one report's audit line (`t: r`). Never blocks; a full queue drops and counts it."""
        self._put({"t": "r", "mono_ns": self.now_ns(), **fields})

    def raw(self, line: dict[str, Any]) -> None:
        """Any thread: a line as given (it carries its own `t` and `mono_ns`). Never blocks; a full queue drops it."""
        self._put(line)

    def status(self, snapshot: dict[str, Any]) -> None:
        now = self.now_ns()
        if self._status_ns is None or now - self._status_ns >= STATUS_S * 1e9:
            self._status_ns = now
            self._put({"t": "status", "mono_ns": now, "wall_s": time.time(), "status": snapshot})

    def stats(self) -> dict[str, Any]:
        return {"file": str(self.path) if self.path else None, "written": self.written, "dropped": self.dropped,
                "error": self.error}

    def close(self, timeout_s: float = 3.0) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout_s)

    def _put(self, item: dict[str, Any] | tuple[Any, ...]) -> None:
        if self.error is not None:
            return
        try:
            self._queue.put_nowait(item)
        except queue.Full:
            self.dropped += 1

    def _run(self) -> None:
        try:
            self._open()
            flushed = time.monotonic()
            while True:
                try:
                    self._write(self._line(self._queue.get(timeout=0.2)))
                    self.written += 1
                except queue.Empty:
                    if self._stop.is_set():
                        break
                if time.monotonic() - flushed >= FLUSH_S:
                    self._sync()
                    flushed = time.monotonic()
                if self._bytes >= self.file_bytes:
                    self._open()
        except Exception as error:  # a full or read-only card, or a bug here: never the app's problem
            self.error = f"{type(error).__name__}: {error}"
            log(LOG, logging.WARNING, "detection-log-ended", error=self.error)
        finally:
            try:
                self._close_file()
            except OSError as error:
                self.error = self.error or f"{type(error).__name__}: {error}"

    @staticmethod
    def _line(item: dict[str, Any] | tuple[Any, ...]) -> dict[str, Any]:
        if isinstance(item, dict):
            return item
        seq, capture, received, start, done, width, height, looked, found, blind, gimbal = item
        line = {"t": "f", "seq": seq, "capture_mono_ns": capture, "received_mono_ns": received,
                "start_mono_ns": start, "done_mono_ns": done, "size": [width, height], "looked": looked,
                "boxes": [[d.label, round(float(d.confidence), 3), *(round(float(v), 1) for v in
                          (d.x_min, d.y_min, d.x_max, d.y_max))] for d in found]}
        if blind is not None:
            line["blind"] = blind
        if gimbal is not None:
            line["g"] = gimbal
        return line

    def _write(self, line: dict[str, Any]) -> None:
        assert self._file is not None
        self._bytes += self._file.write(json.dumps(line, separators=(",", ":"), default=str) + "\n")

    def _sync(self) -> None:
        assert self._file is not None
        self._file.flush()
        os.fdatasync(self._file.fileno())

    def _close_file(self) -> None:
        if self._file is not None:
            file, self._file = self._file, None
            file.close()

    def _open(self) -> None:
        """The next file, after making room among our own files only."""
        self._close_file()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.directory.chmod(0o755)  # the service's umask hides files from the user who copies them; no secret here
        # By modification time, not by name: a name can carry the wrong date of a Pi without GPS time.
        old = sorted(self.directory.glob("*.jsonl"), key=lambda p: p.stat().st_mtime_ns)
        sizes = {p: p.stat().st_size for p in old}
        while old and sum(sizes[p] for p in old) + self.file_bytes > self.total_bytes:
            old.pop(0).unlink()
        free = os.statvfs(self.directory)
        if free.f_bavail * free.f_frsize < self.min_free_bytes:
            raise OSError(f"less than {self.min_free_bytes // 1_000_000} MB free")
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        n = 0
        while (path := self.directory / f"{stamp}-{n}.jsonl").exists():
            n += 1
        self._file, self.path, self._bytes = path.open("x", encoding="utf-8"), path, 0
        path.chmod(0o644)
        self._write({"t": "start", "mono_ns": self.now_ns(), "wall_s": time.time(), "boot_id": _boot_id(),
                     **self.about})
