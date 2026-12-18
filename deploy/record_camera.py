#!/usr/bin/env python3
"""Record the front camera's own stream on the drone, as it comes: no boxes, nothing re-encoded. Run by
swarm-camera-recorder.service (deploy/install-recorder.sh); the AI app and the flight software do not know of it.
Standard library only: the system's python3 runs it.

  OUT/<UTC start>-<n>/video-<k>-00000.mkv ...  one file a minute: a power cut costs the last seconds only
  OUT/<UTC start>-<n>/pictures-<k>.txt        one line per picture: its arrival on the Pi (third column / 90000 is unix
                                              seconds). Capture is earlier by the camera's delay (camera.latency_ms)
  OUT/<UTC start>-<n>/clock.log               clock time, seconds since boot, free MB, armed (1, 0, ?=not known), every
                                              5 s: a Pi has no clock battery, so the wall clock may jump when the GPS
                                              time arrives
<k> counts the times the stream was opened.

Space. Under CLEAN_FREE_MB it deletes, oldest first and only until there is room again: bench recordings (the
newest KEEP stay), then flights that have the file COPIED (deploy/pull-recordings.sh writes it after comparing every
file). A flight without a checked copy is never deleted, and whatever is not surely a bench recording counts as a
flight. Under MIN_FREE_MB it stops writing and waits: the flight software needs the disk.

From the environment: URL, OUT, MIN_FREE_MB, CLEAN_FREE_MB, KEEP, SEGMENT_S, TICK_S, NODE (the node's health page).
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import select
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

NAME = re.compile(r"\d{8}T\d{6}Z-\d+")
STOP_S = 5.0  # for ffmpeg to close its file
BENCH_GAP_S = 20.0  # too short to arm, fly, land and disarm without one reading
BENCH_START_S = 180.0  # the node may still be starting when the recorder already runs


def say(text: str) -> None:
    print(f"record-camera: {text}", flush=True)


class Stop:
    """Set by the signal handler. Not a threading.Event: its set() takes a lock that the interrupted wait() may hold,
    and the program then hangs for good (reproduced 2026-12-16). Writing to a pipe takes none."""

    def __init__(self) -> None:
        self._read, self._write = os.pipe()
        os.set_blocking(self._write, False)

    def set(self) -> None:
        with contextlib.suppress(BlockingIOError):  # full: it is set many times over
            os.write(self._write, b"x")

    def wait(self, seconds: float) -> bool:
        return bool(select.select([self._read], [], [], seconds)[0])  # never read out: once set, always set

    def is_set(self) -> bool:
        return self.wait(0)


@dataclass(frozen=True)
class Settings:
    out: Path
    url: str = "rtsp://192.168.144.25:8554/main.264"
    node: str = "http://127.0.0.1:5001/healthz"
    min_free_mb: int = 2000
    clean_free_mb: int = 3000
    keep: int = 3
    segment_s: int = 60
    tick_s: float = 5.0

    @staticmethod
    def from_environment() -> Settings:
        get = os.environ.get
        return Settings(Path(get("OUT", "/var/lib/swarm-camera")), get("URL", Settings.url), get("NODE", Settings.node),
                        int(get("MIN_FREE_MB", "2000")), int(get("CLEAN_FREE_MB", "3000")), int(get("KEEP", "3")),
                        int(get("SEGMENT_S", "60")), float(get("TICK_S", "5")))


def is_bench(clock_log: Path) -> bool:
    """Surely a bench recording: disarmed was read, armed never, and no gap in which it may have flown."""
    try:
        rows = [line.split() for line in clock_log.read_text(encoding="utf-8").splitlines()]
        readings = [(float(row[1]), row[3]) for row in rows if len(row) == 4 and row[3] in ("0", "1", "?")]
    except (OSError, ValueError):
        return False
    if not readings or len(readings) != len(rows) or any(armed == "1" for _, armed in readings):
        return False
    seen: float | None = None
    for at, armed in readings:
        if armed == "0":
            since, limit = (readings[0][0], BENCH_START_S) if seen is None else (seen, BENCH_GAP_S)
            if not 0 <= at - since <= limit:
                return False
            seen = at
    return seen is not None and readings[-1][0] - seen <= BENCH_GAP_S


@dataclass
class Recorder:
    settings: Settings
    stopping: Stop = field(default_factory=Stop)
    directory: Path = Path()
    ffmpeg: subprocess.Popen[bytes] | None = None
    syncing: subprocess.Popen[bytes] | None = None
    opened: int = 0
    full: bool = False
    last_problem: str | None = None

    def free_mb(self) -> int | None:
        try:
            return shutil.disk_usage(self.settings.out).free // 2**20
        except OSError:
            return None

    def armed(self) -> str:
        """1 or 0 only when the node answers and hears the flight controller now; otherwise ?, and why in the log."""
        problem = ""
        for attempt in range(3):
            if attempt and self.stopping.wait(0.3):
                break
            try:
                try:
                    with urllib.request.urlopen(self.settings.node, timeout=1) as answer:
                        page = json.loads(answer.read(1_000_000))
                except urllib.error.HTTPError as error:  # a node that is not ready: 503, with the same page
                    with error:
                        page = json.loads(error.read(1_000_000))
            except (OSError, ValueError) as error:
                problem = f"no answer: {error}"
                continue
            if not isinstance(page, dict) or page.get("flight_link") != "ONLINE":
                problem = "the node does not hear the flight controller"
            elif isinstance(page.get("armed"), bool):
                self.last_problem = None
                return "1" if page["armed"] else "0"
            else:
                problem = "no armed state in the answer"
        if problem != self.last_problem:  # once, not every tick: on a bench without a flight controller it lasts
            say(f"armed not known ({problem})")
            self.last_problem = problem
        return "?"

    def clean(self) -> None:
        def room() -> bool:
            free = self.free_mb()
            return free is None or free >= self.settings.clean_free_mb  # not readable: delete nothing

        if room():
            return
        # Only our own directories, never a link, never the one in use.
        old = [d for d in sorted(self.settings.out.iterdir())
               if NAME.fullmatch(d.name) and not d.is_symlink() and d.is_dir() and d != self.directory]
        bench = [d for d in old if is_bench(d / "clock.log")]
        copied = [d for d in old if d not in bench and (d / "COPIED").is_file()]
        spare = bench[:max(0, len(bench) - self.settings.keep)]
        for what, candidates in (("bench recording", spare), ("copied flight", copied)):
            for directory in candidates:
                if room():
                    return
                shutil.rmtree(directory)
                say(f"deleted the {what} {directory.name}")

    def start(self) -> None:
        names = self.directory / f"video-{self.opened:03d}-%05d.mkv", self.directory / f"pictures-{self.opened:03d}.txt"
        self.opened += 1
        # -copyts with the wall clock: the picture list carries each picture's arrival, not a time from zero.
        self.ffmpeg = subprocess.Popen(
            ["ffmpeg", "-hide_banner", "-nostdin", "-nostats", "-loglevel", "error", "-rtsp_transport", "tcp",
             "-timeout", "5000000", "-use_wallclock_as_timestamps", "1", "-i", self.settings.url,
             "-map", "0:v:0", "-c", "copy", "-copyts", "-f", "segment", "-segment_time", str(self.settings.segment_s),
             "-segment_format", "matroska", "-reset_timestamps", "1", str(names[0]),
             "-map", "0:v:0", "-c", "copy", "-copyts", "-f", "framecrc", "-flush_packets", "1", str(names[1])],
            stdin=subprocess.DEVNULL, start_new_session=True)

    def stop(self) -> None:
        """ffmpeg closes its file on SIGTERM; one that does not in STOP_S is killed."""
        if self.ffmpeg is None:
            return
        self.ffmpeg.terminate()
        try:
            self.ffmpeg.wait(STOP_S)
        except subprocess.TimeoutExpired:
            say("ffmpeg did not stop: killed")
            self.ffmpeg.kill()
            self.ffmpeg.wait()
        self.ffmpeg = None

    def note(self, armed: str) -> None:
        with open("/proc/uptime", encoding="ascii") as uptime, (self.directory / "clock.log").open("a") as log:
            log.write(f"{time.time():.3f} {uptime.read().split()[0]} {self.free_mb()} {armed}\n")
        # To the disk, beside the loop and one at a time: on a busy disk it takes many seconds, and a stop or a full
        # disk cannot wait for it.
        # This recording's own files only (sync -d: fdatasync), never the whole disk. `sync -f` flushed everything
        # on the card every tick, and the downward camera's recorder (6 MB/s of frames the VIO estimator reads
        # back) stood still for about 1 s every 5 s: a quarter of each flight without frames (drone 1, 2026-12-17).
        if self.syncing is None or self.syncing.poll() is not None:
            newest = sorted((p for p in self.directory.iterdir() if p.is_file()), key=lambda p: p.stat().st_mtime)[-3:]
            self.syncing = subprocess.Popen(["sync", "-d", *map(str, newest)], stdin=subprocess.DEVNULL,
                                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def tick(self) -> None:
        self.clean()
        free = self.free_mb()
        if free is None or free < self.settings.min_free_mb:
            self.stop()
            if not self.full:
                say(f"STOPPED: less than {self.settings.min_free_mb} MB free: copy the flights "
                    "(deploy/pull-recordings.sh)")
            self.full = True
        else:
            self.full = False
            if self.ffmpeg is not None and (code := self.ffmpeg.poll()) is not None:
                say(f"the stream ended (ffmpeg exit {code}): trying again")
                self.ffmpeg = None
            if self.ffmpeg is None:
                self.start()
        self.note(self.armed())

    def run(self) -> None:
        # A new directory for every start, also when the clock stands at the same second as before a power cut.
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        for number in range(1000):
            self.directory = self.settings.out / f"{stamp}-{number}"
            try:
                self.directory.mkdir()
                break
            except FileExistsError:
                continue
        else:
            raise SystemExit("record-camera: no free directory name")
        say(f"{self.settings.url} into {self.directory}")
        try:
            while not self.stopping.is_set():
                try:
                    self.tick()
                except OSError as error:  # a full or failing disk: said, and tried again
                    say(f"{type(error).__name__}: {error}")
                self.stopping.wait(self.settings.tick_s)
        finally:
            self.stop()


def main(recorder: Recorder | None = None) -> int:
    recorder = recorder or Recorder(Settings.from_environment())
    for number in (signal.SIGTERM, signal.SIGINT):
        signal.signal(number, lambda *_: recorder.stopping.set())
    recorder.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
