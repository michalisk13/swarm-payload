#!/usr/bin/env python3
"""Record the front camera's own stream on the drone, as it comes: no boxes, nothing re-encoded. Run by
swarm-camera-recorder.service (deploy/install-recorder.sh); the AI app and the flight software do not know of it.
Standard library only: the system's python3 runs it.

Only around flights (owner, 2026-12-18; before, every minute the Pi was on went to the SD card): from arming until
POST_S seconds after disarming, read from the node's health page every TICK_S. A disarm and a new arm within POST_S
continue the same recording.

One ffmpeg, never restarted for an arm: it writes the stream all the time into a ring in memory (RING, a tmpfs: never
the SD card), in pieces of RING_SEGMENT_S, the picture list in pieces too. While the drone waits, the ring keeps the
last PRE_S (and at most RING_MB). From the arm, each finished piece is moved to the recording on the SD card, a few
per tick (the unit runs at the idle I/O class). So the seconds before the arm are simply the ring's last pieces, and
the pictures go on without a gap across the arm. The price: a power cut loses the piece in memory (up to
RING_SEGMENT_S) and the tick's wait (TICK_S), where writing straight to the card lost a few seconds.
RING not in memory: no ring; ffmpeg writes straight to the recording while armed (and the stream is opened at the
arm: a gap there), nothing before the arm.
Armed not known (the node does not answer or does not hear the flight controller): it records, for at most UNKNOWN_S
from the moment it stopped knowing (longer than one battery: a flight that began or went on while the node was down
is kept whole), and says so when it gives up; at start-up, before the node answers, the same.

  OUT/<UTC start>-<n>/video-<k>-00000.mkv ...  one file per piece (RING_SEGMENT_S; one a minute, SEGMENT_S, without
                                              the ring)
  OUT/<UTC start>-<n>/pictures-<k>.txt        one line per picture: its arrival on the Pi (third column / 90000 is unix
                                              seconds). Capture is earlier by the camera's delay (camera.latency_ms)
  OUT/<UTC start>-<n>/clock.log               clock time, seconds since boot, free MB, armed (1, 0, ?=not known), every
                                              5 s: a Pi has no clock battery, so the wall clock may jump when the GPS
                                              time arrives
<k> counts the times the stream was opened within the recording; the seconds before the arm are in the first.
  OUT/recorder-clock.log                       every tick, also while waiting: the clock.log columns and the state
                                              (waiting, recording, full); over 1 MB it becomes recorder-clock.log.1

Space. Under CLEAN_FREE_MB it deletes, oldest first and only until there is room again: bench recordings (the
newest KEEP stay), then flights that have the file COPIED (deploy/pull-recordings.sh writes it after comparing every
file). A flight without a checked copy is never deleted, and whatever is not surely a bench recording counts as a
flight. Under MIN_FREE_MB it stops writing and waits: the flight software needs the disk.

From the environment: URL, OUT, MIN_FREE_MB, CLEAN_FREE_MB, KEEP, SEGMENT_S, TICK_S, NODE (the node's health page),
PRE_S (30), POST_S (30), UNKNOWN_S (1800), RING (/run/swarm-camera-recorder), RING_MB (64).
"""

from __future__ import annotations

import contextlib
import json
import math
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
RING_SEGMENT_S = 5  # the ring's pieces: what it drops at a time (cut at the camera's keyframes, so at least this)
MOVE_PER_TICK = 2  # twice what the stream brings per tick at the default TICK_S: a backlog drains, never in a burst
RING_NAME = re.compile(r"ring-(\d+)-(\d+)\.(mkv|txt)")
LOG_MAX_BYTES = 1_000_000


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
    pre_s: float = 30.0
    post_s: float = 30.0
    unknown_s: float = 1800.0
    ring: Path = Path("/run/swarm-camera-recorder")
    ring_mb: float = 64.0  # whatever the pieces' length: tmpfs memory counts against the unit's MemoryMax (200M)

    @staticmethod
    def from_environment() -> Settings:
        get = os.environ.get
        return Settings(Path(get("OUT", "/var/lib/swarm-camera")), get("URL", Settings.url), get("NODE", Settings.node),
                        int(get("MIN_FREE_MB", "2000")), int(get("CLEAN_FREE_MB", "3000")), int(get("KEEP", "3")),
                        int(get("SEGMENT_S", "60")), float(get("TICK_S", "5")), float(get("PRE_S", "30")),
                        float(get("POST_S", "30")), float(get("UNKNOWN_S", "1800")),
                        Path(get("RING", str(Settings.ring))), float(get("RING_MB", "64")))


def in_memory(path: Path) -> bool:
    """The file system holding path is a tmpfs or ramfs: what is written there never reaches the SD card."""
    try:
        target, best, kind = path.resolve(strict=True), "", ""
        for line in Path("/proc/self/mountinfo").read_text(encoding="utf-8").splitlines():
            fields = line.split()
            point, fstype = fields[4].replace("\\040", " "), fields[fields.index("-") + 1]
            if (target == Path(point) or Path(point) in target.parents) and len(point) >= len(best):
                best, kind = point, fstype
    except (OSError, ValueError, IndexError):
        return False
    return kind in ("tmpfs", "ramfs")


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
    directory: Path | None = None  # the recording in progress; None: waiting for an arm
    ffmpeg: subprocess.Popen[bytes] | None = None  # into the ring (or, without one, into the directory)
    syncing: subprocess.Popen[bytes] | None = None
    opened: int = 0  # the next <k> of the recording
    ring_opened: int = 0
    ring_ok: bool = False
    k_of: dict[int, tuple[int, int]] = field(default_factory=dict)  # ring run -> (<k>, pieces moved)
    dropped: int = 0  # pieces dropped from a full ring before they could be moved
    full: bool = False
    last_problem: str | None = None
    until: float = 0.0  # monotonic: the recording ends here unless the drone is armed (or not known) again
    unknown_since: float | None = None  # monotonic: since when armed has not been known; None: known now
    gave_up: bool = False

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
        """Without a ring: straight into the recording (as before 2026-12-18)."""
        assert self.directory is not None
        names = self.directory / f"video-{self.opened:03d}-%05d.mkv", self.directory / f"pictures-{self.opened:03d}.txt"
        self.opened += 1
        self.launch(["-segment_time", str(self.settings.segment_s), "-segment_format", "matroska",
                     "-reset_timestamps", "1", str(names[0]),
                     "-map", "0:v:0", "-c", "copy", "-copyts", "-f", "framecrc", "-flush_packets", "1", str(names[1])])

    def start_ring(self) -> None:
        """Into memory, in RING_SEGMENT_S pieces: the picture list in pieces too, so that each video piece goes with
        its own pictures (the segment muxer cuts both at the same keyframe)."""
        stem = self.settings.ring / f"ring-{self.ring_opened:03d}-%05d"
        self.ring_opened += 1
        self.launch(["-segment_time", str(RING_SEGMENT_S), "-segment_format", "matroska", "-reset_timestamps", "1",
                     f"{stem}.mkv", "-map", "0:v:0", "-c", "copy", "-copyts", "-f", "segment",
                     "-segment_time", str(RING_SEGMENT_S), "-segment_format", "framecrc", f"{stem}.txt"])

    def launch(self, outputs: list[str]) -> None:
        # -copyts with the wall clock: the picture list carries each picture's arrival, not a time from zero.
        self.ffmpeg = subprocess.Popen(
            ["ffmpeg", "-hide_banner", "-nostdin", "-nostats", "-loglevel", "error", "-rtsp_transport", "tcp",
             "-timeout", "5000000", "-use_wallclock_as_timestamps", "1", "-i", self.settings.url,
             "-map", "0:v:0", "-c", "copy", "-copyts", "-f", "segment", *outputs],
            stdin=subprocess.DEVNULL, start_new_session=True)

    def ring_pieces(self) -> list[tuple[int, int, Path, Path]]:
        """The ring's pieces, oldest first: (run, number, video, pictures); either file may be missing."""
        ring = self.settings.ring
        keys = sorted({(int(m[1]), int(m[2])) for path in ring.iterdir()
                       if (m := RING_NAME.fullmatch(path.name)) and not path.is_symlink()})
        return [(a, b, ring / f"ring-{a:03d}-{b:05d}.mkv", ring / f"ring-{a:03d}-{b:05d}.txt") for a, b in keys]

    def finished(self) -> list[tuple[int, int, Path, Path]]:
        """The pieces ffmpeg has closed: all but the newest of the run it is writing now."""
        pieces = self.ring_pieces()
        if self.ffmpeg is not None and self.ffmpeg.poll() is None and pieces and pieces[-1][0] == self.ring_opened - 1:
            return pieces[:-1]
        return pieces

    def trim_ring(self, keep: int | None) -> None:
        """Drop the oldest pieces beyond keep (None: none, a recording needs them all) and beyond RING_MB; never the
        newest, which ffmpeg may be writing."""
        pieces = self.ring_pieces()
        sizes = [sum(p.stat().st_size for p in (v, t) if p.exists()) for _, _, v, t in pieces]
        for number, (_, _, video, pictures) in enumerate(pieces[:-1]):
            over = sum(sizes[number:]) > self.settings.ring_mb * 2**20
            if over or (keep is not None and len(pieces) - number > keep):
                video.unlink(missing_ok=True)
                pictures.unlink(missing_ok=True)
                if keep is None:
                    self.dropped += 1
                    say(f"the ring is full ({self.settings.ring_mb:g} MB): a piece dropped before it reached the disk "
                        f"({self.dropped} so far)")

    def move(self, limit: int | None) -> None:
        """Move finished pieces, oldest first, into the recording: video-<k>-<n>.mkv, their pictures appended to
        pictures-<k>.txt (the framecrc header once, as in a file written straight)."""
        assert self.directory is not None
        for run, _, video, pictures in self.finished()[:limit]:
            k, count = self.k_of.get(run, (self.opened, 0))
            if run not in self.k_of:
                self.opened += 1
            if video.exists() and video.stat().st_size:  # an empty one: opened just before ffmpeg stopped
                # Copied, not renamed (another file system): a new mtime, so note() syncs it.
                shutil.copyfile(video, self.directory / f"video-{k:03d}-{count:05d}.mkv")
                count += 1
            if pictures.exists():
                target = self.directory / f"pictures-{k:03d}.txt"
                header = not target.exists()
                with pictures.open("rb") as part, target.open("ab") as listing:
                    listing.writelines(line for line in part if header or not line.startswith(b"#"))
            self.k_of[run] = (k, count)
            video.unlink(missing_ok=True)
            pictures.unlink(missing_ok=True)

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
        assert self.directory is not None
        with open("/proc/uptime", encoding="ascii") as uptime, (self.directory / "clock.log").open("a") as log:
            log.write(f"{time.time():.3f} {uptime.read().split()[0]} {self.free_mb()} {armed}\n")
        # To the disk, beside the loop and one at a time: on a busy disk it takes many seconds, and a stop or a full
        # disk cannot wait for it.
        # This recording's own files only (sync -d: fdatasync), never the whole disk. `sync -f` flushed everything
        # on the card every tick, and the downward camera's recorder (6 MB/s of frames the VIO estimator reads
        # back) stood still for about 1 s every 5 s: a quarter of each flight without frames (drone 1, 2026-12-17).
        if self.syncing is None or self.syncing.poll() is not None:
            newest = sorted((p for p in self.directory.iterdir() if p.is_file()), key=lambda p: p.stat().st_mtime)[-5:]
            self.syncing = subprocess.Popen(["sync", "-d", *map(str, newest)], stdin=subprocess.DEVNULL,
                                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def wanted(self, armed: str, now: float) -> bool:
        if armed != "?":
            self.unknown_since, self.gave_up = None, False
            return armed == "1"
        if self.unknown_since is None:
            self.unknown_since = now
        if now - self.unknown_since < self.settings.unknown_s:
            return True
        if not self.gave_up:
            say(f"armed not known for {self.settings.unknown_s:.0f} s: no longer recording for it; an arm still "
                "starts a recording")
            self.gave_up = True
        return False

    def begin(self) -> None:
        """A new recording. With the ring nothing is stopped: the pieces it holds are the seconds before the arm."""
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        for number in range(1000):  # also when the clock stands at the same second as before a power cut
            directory = self.settings.out / f"{stamp}-{number}"
            try:
                directory.mkdir()
                break
            except FileExistsError:
                continue
        else:
            raise OSError("no free directory name")
        self.directory, self.opened, self.k_of = directory, 0, {}
        say(f"recording into {directory}" + (" (with what the ring holds from before)" if self.ring_ok else ""))

    def end(self) -> None:
        """What ffmpeg has closed goes in; the piece it is writing stays in the ring, as the next arm's before."""
        if self.ring_ok:
            if not self.full:
                self.move(None)
        else:
            self.stop()
        say(f"not armed for {self.settings.post_s:.0f} s: {self.directory} closed; waiting for an arm")
        self.directory = None

    def tick(self) -> None:
        self.clean()
        armed = self.armed()
        now = time.monotonic()
        if self.wanted(armed, now):
            self.until = now + self.settings.post_s
            if self.directory is None:
                self.begin()
        elif self.directory is not None and now >= self.until:
            self.note(armed)
            self.end()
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
            if self.ffmpeg is None and self.ring_ok:
                self.start_ring()
            elif self.ffmpeg is None and self.directory is not None:
                self.start()
        if self.ring_ok:
            if self.directory is not None and not self.full:
                self.move(MOVE_PER_TICK)
            self.trim_ring(None if self.directory is not None else math.ceil(self.settings.pre_s / RING_SEGMENT_S) + 1)
        elif self.directory is None:
            self.stop()  # without a ring, nothing runs while waiting
        if self.directory is not None:
            self.note(armed)
        self.log(armed, "full" if self.full else "waiting" if self.directory is None else "recording")

    def log(self, armed: str, state: str) -> None:
        """Every tick, also while waiting: when nothing was recorded, this says why. Small, never synced."""
        path = self.settings.out / "recorder-clock.log"
        with contextlib.suppress(FileNotFoundError):
            if path.stat().st_size > LOG_MAX_BYTES:
                path.replace(path.with_name(path.name + ".1"))
        with open("/proc/uptime", encoding="ascii") as uptime, path.open("a") as log:
            log.write(f"{time.time():.3f} {uptime.read().split()[0]} {self.free_mb()} {armed} {state}\n")

    def run(self) -> None:
        self.ring_ok = in_memory(self.settings.ring)
        if self.ring_ok:
            for _, _, video, pictures in self.ring_pieces():  # left by a recorder that died: too old to be a before
                video.unlink(missing_ok=True)
                pictures.unlink(missing_ok=True)
        say(f"{self.settings.url}: waiting for an arm (node {self.settings.node}); into {self.settings.out}; "
            + (f"through {self.settings.ring}, {self.settings.pre_s:.0f} s before an arm kept" if self.ring_ok else
               f"straight to the disk while armed, nothing before an arm kept ({self.settings.ring} is not in memory)"))
        try:
            while not self.stopping.is_set():
                try:
                    self.tick()
                except OSError as error:  # a full or failing disk: said, and tried again
                    say(f"{type(error).__name__}: {error}")
                self.stopping.wait(self.settings.tick_s)
        finally:
            self.stop()
            if self.ring_ok and self.directory is not None and not self.full:
                with contextlib.suppress(OSError):
                    self.move(None)  # ffmpeg stopped: every piece is finished


def main(recorder: Recorder | None = None) -> int:
    recorder = recorder or Recorder(Settings.from_environment())
    for number in (signal.SIGTERM, signal.SIGINT):
        signal.signal(number, lambda *_: recorder.stopping.set())
    recorder.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
