"""deploy/record_camera.py, the raw recorder of the front camera, against a fake ffmpeg and a fake df."""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

DEPLOY = Path(__file__).resolve().parents[1] / "deploy"


def _exe(path: Path, body: str) -> None:
    path.write_text("#!/usr/bin/env bash\n" + body)
    path.chmod(0o755)


def _until(check: Callable[[], bool], seconds: float = 15.0) -> None:
    end = time.monotonic() + seconds
    while not check():
        assert time.monotonic() < end, "not reached in time"
        time.sleep(0.05)


class Recorder:
    def __init__(self, tmp: Path) -> None:
        self.out, self.calls, self.free, self.life = tmp / "out", tmp / "calls", tmp / "free", tmp / "life"
        self.out.mkdir()
        self.free.write_text("7000")
        self.life.write_text("60")
        bin_dir = tmp / "bin"
        bin_dir.mkdir()
        # runs for "life" seconds (a stream that ends), or until SIGTERM, as ffmpeg closes its file; a new piece of
        # every segmented output each 0.3 s; picture lines numbered from 0 at each start
        _exe(bin_dir / "ffmpeg", f'''echo "start $*" >> {self.calls}
trap 'echo closed >> {self.calls}; exit 0' TERM
outs=(); for a in "$@"; do [[ $a == *%05d* ]] && outs+=("$a"); done
end=$((SECONDS + $(cat {self.life}))); i=0
while (( SECONDS < end )); do
  for o in "${{outs[@]}}"; do
    printf -v f "$o" $((i / 6))
    if [[ $f == *.txt ]]; then [[ -e $f ]] || echo "#tb 0: 1/90000" >> "$f"; echo "0, $i, $i, 1, 10, 0x0" >> "$f"
    else echo x >> "$f"; fi
  done
  i=$((i + 1)); sleep 0.05
done; exit 1
''')
        self.node = tmp / "node"  # the node's health page; no file: the node does not answer
        self.launch = tmp / "launch.py"  # the real program; only the free space comes from a file
        self.launch.write_text(f'''import subprocess, sys
sys.path.insert(0, {str(DEPLOY)!r})
import record_camera as r
def free(_self):
    text = open({str(self.free)!r}).read()
    out = subprocess.run(["bash", "-c", "echo " + text], capture_output=True, text=True).stdout.strip()
    return int(out) if out.isdigit() else None
r.Recorder.free_mb = free
sys.exit(r.main())
''')
        # The ring must be in memory (a tmpfs), as /run is on the Pi.
        self.ring = Path(tempfile.mkdtemp(dir="/dev/shm"))
        self.env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "OUT": str(self.out), "TICK_S": "0.1",
                    "MIN_FREE_MB": "2000", "URL": "rtsp://10.0.0.9/s", "NODE": self.node.as_uri(),
                    "RING": str(self.ring), "PRE_S": "1", "POST_S": "0.5"}
        self.procs: list[subprocess.Popen[str]] = []

    def start(self) -> subprocess.Popen[str]:
        proc = subprocess.Popen([sys.executable, str(self.launch)], env=self.env, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.procs.append(proc)
        return proc

    def stop(self, proc: subprocess.Popen[str], seconds: float = 15.0) -> str:
        """One signal, as systemd sends it. Reads to the end: nothing it started may be left holding its output."""
        proc.send_signal(signal.SIGTERM)
        out = proc.communicate(timeout=seconds)[0]
        assert proc.returncode == 0, out
        return out

    def log(self) -> list[str]:
        return self.calls.read_text().splitlines() if self.calls.exists() else []

    def starts(self) -> list[str]:
        return [line for line in self.log() if line.startswith("start")]

    def recordings(self) -> list[Path]:
        return sorted(d for d in self.out.iterdir() if d.is_dir())

    def pieces(self) -> list[Path]:
        return sorted(self.ring.glob("ring-*.mkv"))

    def armed(self, armed: bool | None) -> None:
        """The node's health page; None: the node does not answer."""
        if armed is None:
            self.node.unlink(missing_ok=True)
        else:
            self.node.write_text(json.dumps({"armed": armed, "flight_link": "ONLINE"}))

    def states(self) -> list[list[str]]:
        log = self.out / "recorder-clock.log"
        text = log.read_text() if log.exists() else ""
        return [line.split() for line in text[:text.rfind("\n") + 1].splitlines()]  # a line being written: not yet


@pytest.fixture
def recorder(tmp_path: Path) -> Iterator[Recorder]:
    rec = Recorder(tmp_path)
    yield rec
    for proc in rec.procs:
        if proc.poll() is None:
            rec.stop(proc)
    shutil.rmtree(rec.ring, ignore_errors=True)


def test_the_stream_is_copied_as_it_comes_and_closed_on_stop(recorder: Recorder) -> None:
    proc = recorder.start()
    _until(lambda: bool(recorder.starts()))
    out = recorder.stop(proc)
    assert "rtsp://10.0.0.9/s" in out
    call = recorder.starts()[0]
    assert "-i rtsp://10.0.0.9/s" in call and call.count("-c copy") == 2  # nothing re-encoded, no overlay
    assert "-segment_time 5" in call and "-use_wallclock_as_timestamps 1" in call
    assert recorder.log()[-1] == "closed"  # the last file is finished, not cut
    (directory,) = recorder.recordings()
    assert (directory / "video-000-00000.mkv").exists()  # moved from the ring at the stop
    assert (directory / "pictures-000.txt").read_text().count("#tb") == 1  # one header, as one file written straight
    assert list(recorder.ring.iterdir()) == []
    wall, boot, free, armed = (directory / "clock.log").read_text().splitlines()[0].split()
    assert abs(float(wall) - time.time()) < 60 and float(boot) > 0 and free == "7000" and armed == "?"


def test_a_stream_that_ends_is_opened_again_into_new_files(recorder: Recorder) -> None:
    recorder.life.write_text("1")
    recorder.start()
    _until(lambda: len(recorder.starts()) >= 3)
    names = [m.group(1) for line in recorder.starts() if (m := re.search(r"(ring-\d+)-", line))]
    assert len(set(names)) == len(names) >= 3  # an earlier part is never written over


def test_a_full_disk_stops_the_recording_and_space_starts_it_again(recorder: Recorder) -> None:
    recorder.start()
    _until(lambda: len(recorder.starts()) == 1)
    recorder.free.write_text("1999")
    _until(lambda: recorder.log()[-1] == "closed")
    time.sleep(0.6)
    assert len(recorder.starts()) == 1  # waits, does not try again and again
    recorder.free.write_text("2000")
    _until(lambda: len(recorder.starts()) == 2)


def test_each_start_gets_its_own_directory(recorder: Recorder) -> None:
    """Without a clock battery two power-ups can show the same time: nothing is written over."""
    for count in (1, 2, 3):
        proc = recorder.start()
        _until(lambda: len(recorder.starts()) == count)  # noqa: B023
        recorder.stop(proc)
    assert len(recorder.recordings()) == 3


def test_the_service_reaches_the_camera_only_and_nothing_waits_for_it() -> None:
    unit = (DEPLOY / "swarm-camera-recorder.service").read_text()
    assert re.findall(r"^IPAddressAllow=(.*)$", unit, re.M) == ["localhost", "192.168.144.25"]
    assert "IPAddressDeny=any" in unit
    assert "Restart=always" in unit and "User=swarm-payload" in unit
    assert not re.search(r"^(Requires|Wants|Before|BindsTo)=", unit, re.M)
    for script in ("install-recorder.sh", "pull-recordings.sh"):
        assert subprocess.run(["bash", "-n", str(DEPLOY / script)], check=False).returncode == 0


OLD_DAYS = {f"202612{day:02d}" for day in range(1, 10)} | {"notes"}
# as on drone 1 (2026-12-16): single readings are missing now and then
BENCH = [(0, "?"), (60, "0"), (65, "?"), (70, "0"), (90, "0"), (95, "?")]
FLIGHT = [(0, "?"), (60, "0"), (70, "1"), (80, "0")]


def _old(rec: Recorder, day: int, readings: list[tuple[int, str]], *, copied: bool = False) -> Path:
    directory = rec.out / f"202612{day:02d}T080000Z-0"
    directory.mkdir()
    (directory / "clock.log").write_text("".join(f"1797400000.5 {20 + t}.10 5000 {a}\n" for t, a in readings))
    (directory / "video-000-00000.mkv").write_bytes(b"picture")
    if copied:
        (directory / "COPIED").touch()
    return directory


def _clean(rec: Recorder, free: str) -> str:
    rec.free.write_text(free)
    proc = rec.start()
    _until(lambda: any(d.name[:8] not in OLD_DAYS and (d / "clock.log").exists() for d in rec.out.iterdir()))
    return rec.stop(proc)


def test_low_space_deletes_bench_then_copied_flights_and_never_an_uncopied_flight(recorder: Recorder) -> None:
    bench = [_old(recorder, day, BENCH) for day in (1, 2, 3, 4, 5)]
    copied, flight = _old(recorder, 6, FLIGHT, copied=True), _old(recorder, 7, FLIGHT)
    out = _clean(recorder, "2500")  # never enough room, whatever is deleted
    assert [d.exists() for d in bench] == [False, False, True, True, True]  # the newest three stay
    assert not copied.exists() and flight.exists()
    assert out.count("deleted the bench recording") == 2 and f"deleted the copied flight {copied.name}" in out


def test_it_deletes_the_oldest_only_until_there_is_room(recorder: Recorder) -> None:
    bench = [_old(recorder, day, BENCH) for day in (1, 2, 3, 4, 5)]
    _clean(recorder, f"$((2900 + 200 * (5 - $(ls -d {recorder.out}/2026120* | wc -l))))")
    assert [d.exists() for d in bench] == [False, True, True, True, True]


def test_free_space_that_cannot_be_read_deletes_nothing(recorder: Recorder) -> None:
    kept = [_old(recorder, day, BENCH) for day in range(1, 7)]
    _clean(recorder, "unknown")
    assert all(d.exists() for d in kept)


def test_with_room_nothing_is_deleted(recorder: Recorder) -> None:
    kept = [_old(recorder, day, BENCH) for day in range(1, 7)] + [_old(recorder, 8, FLIGHT, copied=True)]
    _clean(recorder, "3000")
    assert all(d.exists() for d in kept)


@pytest.mark.parametrize("readings", [
    [(0, "?"), (900, "?")],  # the node never answered
    [(0, "0"), (10, "?"), (21, "0")],  # 21 s without a reading: it may have flown
    [(0, "0"), (21, "0")],  # the recorder itself was held up
    [(0, "0"), (10, "?"), (21, "?")],  # it ended without one
    [(0, "?"), (181, "0")],  # too long without a first reading
    [(0, "0"), (5, "1")], [(0, "0"), (5, "broken x")], []])
def test_what_is_not_surely_a_bench_recording_is_kept(recorder: Recorder, readings: list[tuple[int, str]]) -> None:
    doubtful = [_old(recorder, day, readings) for day in (1, 2, 3, 4, 5)]
    _clean(recorder, "2500")
    assert all(d.exists() for d in doubtful)


def test_only_its_own_directories_are_ever_deleted(recorder: Recorder, tmp_path: Path) -> None:
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "clock.log").write_text("1.0 20.0 5000 0\n")
    (recorder.out / "20261201T070000Z-0").symlink_to(elsewhere)
    other = recorder.out / "notes"
    other.mkdir()
    for day in (2, 3, 4):
        _old(recorder, day, BENCH)
    _clean(recorder, "2500")
    assert elsewhere.exists() and other.exists() and (recorder.out / "20261201T070000Z-0").is_symlink()


@pytest.mark.parametrize(("page", "armed"), [
    ('{"armed":false,"flight_link":"ONLINE"}', "0"), ('{"armed": true, "flight_link": "ONLINE"}', "1"),
    ('{"armed":false,"flight_link":"LOST"}', "?"), ("not json", "?")])
def test_armed_is_taken_only_from_a_node_that_hears_the_flight_controller(
        recorder: Recorder, page: str, armed: str) -> None:
    recorder.node.write_text(page)
    recorder.start()
    _until(lambda: bool(recorder.states()))
    assert recorder.states()[0][3] == armed


needs_rsync = pytest.mark.skipif(shutil.which("rsync") is None, reason="rsync is not installed")


def _pull(tmp: Path, rsync_damage: str = "") -> tuple[subprocess.CompletedProcess[str], Path, Path]:
    drone, laptop = tmp / "drone", tmp / "laptop"
    if not drone.exists():
        for name, age in (("20261217T080000Z-0", 600), ("20261217T090000Z-0", 0)):
            (drone / name).mkdir(parents=True)
            (drone / name / "video-000-00000.mkv").write_bytes(b"x" * 5000)
            (drone / name / "clock.log").write_text("1 2 3 1\n")
            os.utime(drone / name / "clock.log", (time.time() - age,) * 2)
    _exe(tmp / "ssh", 'while [[ $1 == -* ]]; do shift; done; shift; PATH=$(dirname "$0"):$PATH bash -c "$*"\n')
    _exe(tmp / "sudo", '"$@"\n')
    _exe(tmp / "rsync2", f'/usr/bin/env rsync "${{@//pi@drone:/}}"; code=$?\n{rsync_damage}\nexit $code\n')
    env = {**os.environ, "SSH": str(tmp / "ssh"), "RSYNC": str(tmp / "rsync2"), "FROM": str(drone)}
    r = subprocess.run(["bash", str(DEPLOY / "pull-recordings.sh"), "pi@drone", str(laptop)], env=env, text=True,
                       check=False, capture_output=True, timeout=30)
    return r, drone, laptop


@needs_rsync
def test_a_copy_is_marked_only_after_it_was_compared(tmp_path: Path) -> None:
    r, drone, laptop = _pull(tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    assert (laptop / "20261217T080000Z-0" / "video-000-00000.mkv").read_bytes() == b"x" * 5000
    assert (drone / "20261217T080000Z-0" / "COPIED").exists()
    assert not (drone / "20261217T090000Z-0" / "COPIED").exists()  # still being recorded
    assert "nothing new" in _pull(tmp_path)[0].stdout


@needs_rsync
def test_a_damaged_copy_is_not_marked(tmp_path: Path) -> None:
    damage = f'[[ $1 == -a ]] && printf y | dd of={tmp_path}/laptop/20261217T080000Z-0/video-000-00000.mkv ' \
             'conv=notrunc 2>/dev/null'
    r, drone, _ = _pull(tmp_path, damage + "\n" + f"touch -r {tmp_path}/drone/20261217T080000Z-0/video-000-00000.mkv "
                        f"{tmp_path}/laptop/20261217T080000Z-0/video-000-00000.mkv")
    assert r.returncode == 1 and "NOT complete" in r.stdout
    assert not (drone / "20261217T080000Z-0" / "COPIED").exists()


def test_a_slow_disk_holds_up_neither_the_stop_nor_the_space_check(recorder: Recorder, tmp_path: Path) -> None:
    """Found by a loaded test run on 2026-12-16: writing the disk's buffers took longer than the stop may take."""
    _exe(tmp_path / "bin" / "sync", f"echo sync >> {tmp_path}/syncs; sleep 20\n")
    proc = recorder.start()
    _until((tmp_path / "syncs").exists)
    recorder.free.write_text("1999")
    _until(lambda: recorder.log()[-1] == "closed", 8)
    recorder.stop(proc, 8)
    assert (tmp_path / "syncs").read_text().count("sync") == 1  # one at a time, they do not pile up


def test_a_stop_signal_at_any_moment_never_hangs_the_recorder(tmp_path: Path) -> None:
    """With a threading.Event it could: set() in the handler waits for the lock that the interrupted wait() holds."""
    program = tmp_path / "signals.py"
    program.write_text(f'''import signal, sys, time
sys.path.insert(0, {str(DEPLOY)!r})
from record_camera import Stop
count = 0
def handler(*_):
    global count
    count += 1
    stop.set()
stop = Stop()
signal.signal(signal.SIGALRM, handler)
signal.setitimer(signal.ITIMER_REAL, 0.002, 0.002)
end = time.monotonic() + 2
while time.monotonic() < end:
    stop.wait(0.00005)
signal.setitimer(signal.ITIMER_REAL, 0)
assert count > 50 and stop.is_set() and stop.wait(5)
''')
    subprocess.run([sys.executable, str(program)], check=True, timeout=60)


def test_the_stop_flag_waits_and_stays_set() -> None:
    sys.path.insert(0, str(DEPLOY))
    try:
        from record_camera import Stop  # noqa: PLC0415  (a script beside the package, not in it)
    finally:
        sys.path.pop(0)
    stop = Stop()
    before = time.monotonic()
    assert not stop.wait(0.2) and time.monotonic() - before >= 0.19 and not stop.is_set()
    stop.set()
    assert stop.is_set() and stop.wait(60) and stop.is_set()


# --- only around flights (owner, 2026-12-18) -----------------------------------------------------------------------


def _armed_column(directory: Path) -> list[str]:
    text = (directory / "clock.log").read_text()
    return [line.split()[3] for line in text[:text.rfind("\n") + 1].splitlines()]


def _last(rec: Recorder) -> list[str]:
    """The newest row of recorder-clock.log; none yet: empty."""
    states = rec.states()
    return states[-1] if states else []


def _pictures(directory: Path, k: int = 0) -> list[int]:
    """The picture numbers in pictures-<k>.txt (the fake ffmpeg counts them)."""
    text = (directory / f"pictures-{k:03d}.txt").read_text()
    return [int(line.split(",")[1]) for line in text.splitlines() if not line.startswith("#")]


def _videos(directory: Path) -> list[str]:
    return sorted(p.name for p in directory.glob("video-*.mkv"))


def test_waiting_on_the_bench_writes_no_video_to_the_disk(recorder: Recorder) -> None:
    recorder.armed(False)
    recorder.start()
    _until(lambda: len(recorder.states()) >= 20)
    assert recorder.recordings() == []
    assert all(row[3:] == ["0", "waiting"] for row in recorder.states())
    assert len(recorder.starts()) == 1 and str(recorder.ring) in recorder.starts()[0]  # one stream, into memory
    assert 1 <= len(recorder.pieces()) <= 4  # PRE_S 1: bounded


def test_an_arm_records_continuously_from_the_seconds_before_it(recorder: Recorder) -> None:
    recorder.armed(False)
    recorder.start()
    _until(lambda: len(recorder.pieces()) >= 2)
    recorder.armed(True)
    _until(lambda: bool(recorder.recordings()))
    (directory,) = recorder.recordings()
    _until(lambda: len(_videos(directory)) >= 6)
    pictures = _pictures(directory)
    assert pictures == list(range(pictures[0], pictures[0] + len(pictures)))  # not one picture missing at the arm
    assert _videos(directory)[:2] == ["video-000-00000.mkv", "video-000-00001.mkv"]
    assert len(recorder.starts()) == 1 and "closed" not in recorder.log()  # the stream was never opened again
    assert not any(row[3] == "1" for row in recorder.states() if row[4] == "waiting")


def test_a_disarm_stops_the_recording_after_the_margin_only(recorder: Recorder) -> None:
    recorder.env["POST_S"] = "2"
    recorder.armed(True)
    recorder.start()
    _until(lambda: bool(recorder.recordings()))
    recorder.armed(False)
    disarmed = time.monotonic()
    _until(lambda: _last(recorder)[4:] == ["waiting"])
    assert time.monotonic() - disarmed >= 1.9
    (directory,) = recorder.recordings()
    videos = _videos(directory)
    time.sleep(1.5)
    assert _videos(directory) == videos and len(recorder.recordings()) == 1  # nothing more goes to the disk
    assert len(recorder.starts()) == 1 and "closed" not in recorder.log()
    armed = _armed_column(directory)
    assert armed[0] == "1" and armed[-1] == "0"


def test_a_disarm_and_arm_within_the_margin_stay_one_recording(recorder: Recorder) -> None:
    recorder.env["POST_S"] = "3"
    recorder.armed(False)
    recorder.start()
    _until(lambda: len(recorder.states()) >= 3)
    recorder.armed(True)
    _until(lambda: bool(recorder.recordings()))
    recorder.armed(False)
    time.sleep(1)
    recorder.armed(True)
    time.sleep(3.5)
    (directory,) = recorder.recordings()
    assert len(recorder.starts()) == 1 and "closed" not in recorder.log()
    pictures = _pictures(directory)
    assert pictures == list(range(pictures[0], pictures[0] + len(pictures)))
    armed = _armed_column(directory)
    assert armed[0] == "1" and "0" in armed and armed[-1] == "1"


def test_armed_not_known_records_for_a_bounded_time_and_says_so(recorder: Recorder) -> None:
    recorder.env["UNKNOWN_S"] = "1"
    recorder.armed(None)  # at start-up, before the node answers
    proc = recorder.start()
    _until(lambda: bool(recorder.recordings()))
    _until(lambda: _last(recorder)[3:] == ["?", "waiting"], 10)
    recorder.armed(True)  # an arm still starts a recording
    _until(lambda: len(recorder.recordings()) == 2)
    out = recorder.stop(proc)
    assert "armed not known for 1 s" in out


def test_the_node_down_and_back_in_flight_continues_the_same_recording(recorder: Recorder) -> None:
    recorder.armed(True)
    recorder.start()
    _until(lambda: bool(recorder.recordings()))
    recorder.armed(None)
    _until(lambda: _last(recorder)[3:4] == ["?"])
    time.sleep(1.5)  # more than POST_S: not known is not disarmed
    recorder.armed(True)
    _until(lambda: _last(recorder)[3:4] == ["1"])
    time.sleep(0.5)
    (directory,) = recorder.recordings()
    assert len(recorder.starts()) == 1
    pictures = _pictures(directory)
    assert pictures == list(range(pictures[0], pictures[0] + len(pictures)))
    armed = _armed_column(directory)
    assert armed[0] == "1" and "?" in armed and armed[-1] == "1"  # the gap is in the log


def test_a_stream_that_drops_in_flight_goes_on_as_the_next_k(recorder: Recorder) -> None:
    recorder.life.write_text("2")
    recorder.armed(True)
    proc = recorder.start()
    _until(lambda: len(recorder.starts()) >= 2)
    _until(lambda: any(p.name.startswith("video-001-") for d in recorder.recordings() for p in d.iterdir()))
    recorder.stop(proc)
    (directory,) = recorder.recordings()
    assert {name[:9] for name in _videos(directory)} >= {"video-000", "video-001"}
    for k in (0, 1):
        pictures = _pictures(directory, k)
        assert pictures == list(range(len(pictures)))  # each opening whole, from its first picture


def test_a_full_ring_drops_its_oldest_and_says_so(recorder: Recorder) -> None:
    recorder.env["PRE_S"] = "60"  # would keep 13 pieces
    recorder.env["RING_MB"] = str(400 / 2**20)  # a piece here: about 150 bytes
    recorder.armed(False)
    recorder.start()
    _until(lambda: len(recorder.states()) >= 30)
    assert 1 <= len(recorder.pieces()) <= 4 and recorder.recordings() == []


def test_a_full_disk_in_flight_keeps_the_ring_bounded_and_goes_on_with_space(recorder: Recorder) -> None:
    recorder.env["RING_MB"] = str(400 / 2**20)
    recorder.armed(True)
    recorder.start()
    _until(lambda: bool(recorder.recordings()) and bool(recorder.starts()))
    recorder.free.write_text("1999")
    _until(lambda: recorder.log()[-1] == "closed")
    _until(lambda: _last(recorder)[3:] == ["1", "full"])
    time.sleep(0.5)
    assert len(recorder.starts()) == 1 and len(recorder.pieces()) <= 4
    recorder.free.write_text("2000")
    _until(lambda: len(recorder.starts()) == 2)
    (directory,) = recorder.recordings()
    _until(lambda: any(name.startswith("video-001-") for name in _videos(directory)))


def test_a_full_disk_while_waiting_stops_the_ring_and_an_arm_waits_for_space(recorder: Recorder) -> None:
    recorder.armed(False)
    recorder.start()
    _until(lambda: len(recorder.starts()) == 1)
    recorder.free.write_text("1999")
    _until(lambda: recorder.log()[-1] == "closed")
    recorder.armed(True)
    _until(lambda: bool(recorder.recordings()))
    time.sleep(0.5)
    assert len(recorder.starts()) == 1 and _last(recorder)[3:] == ["1", "full"]
    (directory,) = recorder.recordings()
    assert _videos(directory) == []  # nothing moved while full
    recorder.free.write_text("2000")
    _until(lambda: len(_videos(directory)) >= 2)


def test_without_a_ring_in_memory_it_writes_straight_to_the_disk_while_armed(
        recorder: Recorder, tmp_path: Path) -> None:
    (tmp_path / "ring").mkdir()
    recorder.env["RING"] = str(tmp_path / "ring")
    if os.statvfs(tmp_path).f_fsid == os.statvfs("/dev/shm").f_fsid:
        pytest.skip("the test directory is itself in memory")
    recorder.armed(False)
    proc = recorder.start()
    _until(lambda: len(recorder.states()) >= 5)
    assert recorder.starts() == [] and list((tmp_path / "ring").iterdir()) == []
    recorder.armed(True)
    _until(lambda: bool(recorder.starts()))
    (directory,) = recorder.recordings()
    assert f"{directory}/video-000-%05d.mkv" in recorder.starts()[0] and "-segment_time 60" in recorder.starts()[0]
    recorder.armed(False)
    _until(lambda: recorder.log()[-1] == "closed")  # POST_S 0.5 later: stopped, nothing runs while waiting
    assert "is not in memory" in recorder.stop(proc)
