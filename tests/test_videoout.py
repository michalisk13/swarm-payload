"""Video out against a fake encoder process and a controlled clock: the hand-off never blocks and keeps
only the newest frame, a dead or hung encoder is replaced with backoff, and close is bounded. No ffmpeg
runs here, except in the last test when SWARM_PAYLOAD_TEST_FFMPEG=1 and ffmpeg is installed."""

from __future__ import annotations

import contextlib
import errno
import os
import shutil
import threading
import time
from pathlib import Path
from typing import Any

import pytest
import yaml
from conftest import FakeClock, make_config

from swarm_payload import videoout
from swarm_payload.config import ConfigError, VideoOutConfig, load
from swarm_payload.videoout import (
    CLOSE_BUDGET_S,
    FREE_FLOOR_MB,
    MAX_FILE_SEGMENTS,
    STALL_S,
    FfmpegProcess,
    VideoOut,
    ffmpeg_argv,
    segment_path,
)

np = pytest.importorskip("numpy")
DEPLOY = Path(__file__).resolve().parent.parent / "deploy"
W, H = 64, 64
FRAME_BYTES = W * H * 3


def video_cfg(**values: Any) -> VideoOutConfig:
    return make_config(video_out={"enabled": True, "width": W, "height": H, "fps": 10, **values}).video_out


def image(tag: int) -> Any:
    return np.full((H, W, 3), tag, dtype=np.uint8)


class FakeProcess:
    """An encoder under the test's control: `accept` is how many bytes each write takes (0: the pipe is
    full); a write that takes nothing costs its timeout on the clock, as a real wait would."""

    def __init__(self, argv: list[str], clock: FakeClock) -> None:
        self.argv, self.clock = argv, clock
        self.accept = FRAME_BYTES
        self.exit: int | None = None
        self.data = bytearray()
        self.calls: list[str] = []
        self.ignores_eof = self.ignores_term = False
        self.broken = False
        self.out: Any = None  # the stdout the udp sender reads (sink udp)

    def write(self, data: memoryview, timeout_s: float) -> int:
        if self.broken:
            raise BrokenPipeError("closed")
        if self.accept == 0:
            self.clock.advance(timeout_s)
            return 0
        taken = bytes(data[:self.accept])
        self.data += taken
        return len(taken)

    def frames(self) -> list[int]:
        """The tag of each whole frame written (every byte of a frame is its tag)."""
        whole = len(self.data) // FRAME_BYTES
        assert all(len(set(self.data[i * FRAME_BYTES:(i + 1) * FRAME_BYTES])) == 1 for i in range(whole))
        return [self.data[i * FRAME_BYTES] for i in range(whole)]

    def output(self) -> Any:
        return self.out

    def poll(self) -> int | None:
        return self.exit

    def stderr_tail(self) -> str:
        return "x264 [error]: something\n"

    def close_stdin(self) -> None:
        self.calls.append("close_stdin")
        if not self.ignores_eof and self.exit is None:
            self.exit = 0

    def terminate(self) -> None:
        self.calls.append("terminate")
        if not self.ignores_term:
            self.exit = -15

    def kill(self) -> None:
        self.calls.append("kill")
        self.exit = -9

    def wait(self, timeout_s: float) -> int | None:
        if self.exit is None:
            self.clock.advance(timeout_s)
        return self.exit


class Rig:
    def __init__(self, clock: FakeClock, **cfg: Any) -> None:
        self.clock = clock
        self.children: list[FakeProcess] = []
        self.fail_start: Exception | None = None
        self.free_mb = 1e6
        self.out = VideoOut(video_cfg(**cfg), W, H, now_ns=clock, factory=self.factory, wait=clock.advance,
                            free_mb=lambda _path: self.free_mb)

    def factory(self, argv: list[str]) -> FakeProcess:
        if self.fail_start is not None:
            raise self.fail_start
        self.children.append(FakeProcess(argv, self.clock))
        return self.children[-1]

    def steps(self, n: int = 1) -> None:
        for _ in range(n):
            self.out.step()

    def run_for(self, seconds: float) -> None:
        end = self.clock.ns + int(seconds * 1e9)
        while self.clock.ns < end:
            before = self.clock.ns
            self.out.step()
            if self.clock.ns == before:
                self.clock.advance(0.01)


# ---- the command line ------------------------------------------------------------------------------

def test_the_rtsp_command_line() -> None:
    cfg = make_config(video_out={"enabled": True}).video_out
    assert ffmpeg_argv(cfg, 1280, 720) == [
        "nice", "-n", "10", "ffmpeg", "-hide_banner", "-loglevel", "warning", "-nostats", "-nostdin",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-video_size", "1280x720",
        "-use_wallclock_as_timestamps", "1", "-i", "pipe:0", "-an",
        "-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency", "-pix_fmt", "yuv420p",
        "-r", "15", "-g", "15", "-keyint_min", "15", "-sc_threshold", "0",
        "-b:v", "2000k", "-maxrate", "2000k", "-bufsize", "1000k",
        "-f", "rtsp", "-rtsp_transport", "tcp", "rtsp://127.0.0.1:8554/ai"]


def test_the_udp_command_line_writes_mpeg_ts_to_its_stdout_never_to_the_network() -> None:
    argv = ffmpeg_argv(video_cfg(sink="udp", udp_target="192.168.144.30:5600"), W, H)
    # The encoder writes a pipe the sender drains (udpsend.py paces and sends): it never waits for the
    # network. Changed 2026-12-22 from ffmpeg's own udp:// output, which blocked while ARP was unresolved.
    # vbv-init=0.5: the first key picture fits the sender's queue (measured, videoout.ffmpeg_argv).
    assert argv[-7:] == ["-x264-params", "repeat-headers=1:vbv-init=0.5", "-f", "mpegts", "-flush_packets", "1",
                         "pipe:1"]
    assert not any("udp://" in a for a in argv) and "192.168.144.30" not in " ".join(argv)
    assert argv[argv.index("-bufsize") + 1] == "500k"  # a quarter second: smaller key pictures
    assert "rtsp" not in argv and "-fs" not in argv
    # The other sinks keep the half-second buffer.
    assert ffmpeg_argv(video_cfg(), W, H)[ffmpeg_argv(video_cfg(), W, H).index("-bufsize") + 1] == "1000k"


def test_the_file_command_lines_and_scaling_when_the_sizes_differ() -> None:
    ts = video_cfg(sink="file", path="/var/tmp/out.ts", width=640, height=360, fps=30, bitrate_kbps=300,
                   max_file_mb=2)
    argv = ffmpeg_argv(ts, 1280, 720)
    assert argv[argv.index("-video_size") + 1] == "1280x720"  # what comes in on the pipe
    assert argv[argv.index("-vf") + 1] == "scale=640:360"
    assert argv[argv.index("-g") + 1] == "30" and argv[argv.index("-b:v") + 1] == "300k"
    assert argv[-6:] == ["-fs", "2097152", "-f", "mpegts", "-y", "file:/var/tmp/out.ts"]
    mp4 = ffmpeg_argv(video_cfg(sink="file", path="/var/tmp/out.mp4"), W, H, Path("/var/tmp/out.1.mp4"))
    assert "-vf" not in mp4  # the same size in and out: no scaler
    assert mp4[-6:] == ["-f", "mp4", "-movflags", "+frag_keyframe+empty_moov+default_base_moof", "-y",
                        "file:/var/tmp/out.1.mp4"]
    assert "rtsp" not in mp4
    assert segment_path(Path("/a/out.ts"), 0) == Path("/a/out.ts")
    assert segment_path(Path("/a/out.ts"), 3) == Path("/a/out.3.ts")


# ---- the configuration -----------------------------------------------------------------------------

def test_video_out_is_off_by_default_and_the_examples_load() -> None:
    assert make_config().video_out == VideoOutConfig() and not VideoOutConfig().enabled
    assert not load(DEPLOY / "config.example.yaml").video_out.enabled


@pytest.mark.parametrize("block, match", [
    ({"colour": "red"}, "unknown key"),
    ({"sink": "http"}, "one of rtsp, file, udp"),
    ({"sink": "udp"}, "udp_target: required"),
    ({"sink": "udp", "udp_target": "ground.local:5600"}, "IPv4 address"),
    ({"sink": "udp", "udp_target": "192.168.144.30"}, "IPv4 address"),
    ({"sink": "udp", "udp_target": "192.168.144.30:80"}, "port 1024..65535"),
    ({"sink": "udp", "udp_target": "192.168.144.255:5600"}, "unicast"),
    ({"sink": "udp", "udp_target": "239.1.1.1:5600"}, "unicast"),
    ({"sink": "udp", "udp_target": "192.168.144.30:5600 -f null"}, "IPv4 address"),
    ({"url": "rtsp://192.168.144.50:8554/ai"}, "127.0.0.1"),  # loopback only
    ({"url": "http://127.0.0.1:8554/ai"}, "127.0.0.1"),
    ({"url": "rtsp://user:secret@127.0.0.1:8554/ai"}, "without credentials"),
    ({"url": "rtsp://127.0.0.1:8554"}, "127.0.0.1"),  # no path
    ({"url": "rtsp://127.0.0.1:99999/ai"}, "not a valid URL"),
    ({"url": "rtsp://127.0.0.1:8554/ai -f null"}, "127.0.0.1"),
    ({"sink": "file"}, "path: required"),
    ({"sink": "file", "path": "out.ts"}, "absolute path"),
    ({"sink": "file", "path": "/var/tmp/out.avi"}, ".ts or .mp4"),
    ({"width": 641}, "even"),
    ({"width": 4000}, "width"),
    ({"height": 32}, "height"),
    ({"fps": 4}, "5..30"),
    ({"fps": 31}, "5..30"),
    ({"fps": 12.5}, "integer"),
    ({"bitrate_kbps": 299}, "300..6000"),
    ({"bitrate_kbps": 6001}, "300..6000"),
    ({"overlay": "yes"}, "true or false"),
    ({"enabled": 1}, "true or false"),
    ({"max_file_mb": 0}, "max_file_mb"),
])
def test_the_video_out_block_is_checked_whole_even_when_disabled(block: dict[str, Any], match: str) -> None:
    with pytest.raises(ConfigError, match=match):
        make_config(video_out=block)


def test_the_error_never_repeats_a_url_with_credentials() -> None:
    with pytest.raises(ConfigError) as caught:
        make_config(video_out={"url": "rtsp://user:secret@127.0.0.1:8554/ai"})
    assert "secret" not in str(caught.value)


def test_the_drone_1_siyi_config_loads_with_the_values_it_documents() -> None:
    cfg = load(DEPLOY / "config.siyi_a8.yaml")
    cam = cfg.camera
    assert cam.backend == "rtsp" and (cam.width, cam.height, cam.fps) == (1280, 720, 25)
    assert cam.rtsp is not None and cam.rtsp.url == "rtsp://192.168.144.25:8554/main.264"
    assert (cam.rtsp.transport, cam.rtsp.codec, cam.rtsp.transport_api) == ("tcp", "h265", "gstreamer")
    targets = (DEPLOY / "config.targets_rgb_640.yaml").read_text()
    assert cfg.detector.backend == "hailo" and str(cfg.detector.hailo.hef) in targets
    assert cfg.detector.hailo.hef_sha256 is not None
    # The checksum is the one models/MODELS.md records for best.hef.
    assert cfg.detector.hailo.hef_sha256 in (DEPLOY.parent / "models" / "MODELS.md").read_text()
    assert cfg.reports.subjects == {"red": "red", "blue": "blue", "yellow": "yellow"}
    out = cfg.video_out
    # Off as shipped: five of the six drones have no video link. `install.sh --video` turns it on (drone 1).
    assert not out.enabled and out.sink == "udp" and out.udp_target == "192.168.144.30:5600" and out.overlay
    assert (out.width, out.height, out.fps, out.bitrate_kbps) == (1280, 720, 15, 2000)
    text = (DEPLOY / "config.siyi_a8.yaml").read_text()
    # The delay is the one measured on drone 1 (2026-12-16), and the file says how it was measured.
    assert (cam.rtsp.latency_ms, cam.rtsp.latency_sigma_ms, cam.rtsp.stream_clock_sigma_ms) == (132, 25, 15)
    assert "112 ms earlier" in text and "300 of 300 switches seen" in text
    assert "swarm_payload.latency --screen" in text and "263 ms" in text
    assert "udp is untested" in text and "reports 30" in text


def test_the_mediamtx_config_serves_rtsp_only_with_publish_from_loopback_and_read_from_the_video_link() -> None:
    text = (DEPLOY / "mediamtx.swarm-payload.yml").read_text()
    data = yaml.safe_load(text)
    assert data["rtsp"] is True and data["rtspEncryption"] == "no"
    for off in ("rtmp", "hls", "webrtc", "srt", "api", "metrics", "pprof", "playback"):
        assert data[off] is False, off
    marked = [i for i, line in enumerate(text.splitlines()) if "THE LISTEN ADDRESS" in line]
    assert len(marked) == 1 and text.splitlines()[marked[0] + 1].startswith("rtspAddress:")
    assert str(data["rtspAddress"]).endswith(":8554") and list(data["paths"]) == ["ai"]
    assert data["authMethod"] == "internal"
    rules = {p["action"]: user["ips"] for user in data["authInternalUsers"] for p in user["permissions"]}
    assert rules == {"publish": ["127.0.0.1", "::1"], "read": ["192.168.144.0/24"]}
    assert all(p["path"] == "ai" for user in data["authInternalUsers"] for p in user["permissions"])
    # The encoder's default URL is this server's port and path.
    assert VideoOutConfig().url == f"rtsp://127.0.0.1:{str(data['rtspAddress']).rpartition(':')[2]}/ai"


def test_the_mediamtx_unit_is_sandboxed_and_reachable_only_from_loopback_and_the_video_link() -> None:
    lines = [line.strip() for line in (DEPLOY / "swarm-payload-mediamtx.service").read_text().splitlines()
             if line.strip() and not line.lstrip().startswith("#")]
    allowed = [x.split("=", 1)[1] for x in lines if x.startswith("IPAddressAllow=")]
    assert "IPAddressDeny=any" in lines and allowed == ["localhost", "192.168.144.0/24"]
    for needed in ("NoNewPrivileges=yes", "CapabilityBoundingSet=", "ProtectSystem=strict", "DevicePolicy=closed",
                   "PrivateDevices=yes", "DynamicUser=yes", "Slice=swarm-apps.slice", "ProtectHome=yes"):
        assert needed in lines, needed
    assert not [x for x in lines if x.startswith(("DeviceAllow=", "SupplementaryGroups=", "User=root"))]
    assert not [x for x in lines if x.startswith(("Requires=", "Wants=", "BindsTo="))]


# ---- the hand-off ----------------------------------------------------------------------------------

def test_nothing_is_started_until_a_frame_is_waiting() -> None:
    rig = Rig(FakeClock())
    rig.steps(5)
    assert not rig.children and rig.out.stats()["starts"] == 0 and not rig.out.stats()["running"]


def test_frames_reach_the_encoder_whole_and_in_order() -> None:
    rig = Rig(FakeClock())
    for tag in (1, 2, 3):
        assert rig.out.submit(image(tag))
        rig.run_for(0.1)  # one output period at 10 fps
    assert rig.children[0].frames() == [1, 2, 3]
    stats = rig.out.stats()
    assert (stats["submitted"], stats["written"], stats["dropped"], stats["starts"]) == (3, 3, 0, 1)


def test_only_the_newest_frame_is_kept_under_a_slow_writer_and_every_overwrite_is_counted() -> None:
    rig = Rig(FakeClock())
    rig.out.submit(image(1))
    rig.steps()
    for tag in range(2, 12):  # ten frames arrive within one output period
        rig.out.submit(image(tag))
    rig.run_for(0.3)
    assert rig.children[0].frames() == [1, 11]  # the newest, never the backlog
    stats = rig.out.stats()
    assert stats["dropped"] == 9 and stats["written"] == 2 and stats["submitted"] == 11
    assert stats["submitted"] == stats["written"] + stats["dropped"]


def test_the_output_rate_caps_what_is_written() -> None:
    clock = FakeClock()
    rig = Rig(clock, fps=5)
    for tag in range(1, 81):  # four frames to each one that may be written
        rig.out.submit(image(tag))
        rig.run_for(0.05)
    elapsed = clock.seconds() - 1000.0
    written = rig.out.stats()["written"]
    assert elapsed * 5 - 2 <= written <= elapsed * 5 + 1, (written, elapsed)  # 5 fps out, whatever comes in
    assert rig.out.stats()["dropped"] >= 80 - written - 1  # the rest were replaced in the slot, and counted


def test_a_frame_of_another_size_or_type_is_refused_and_counted() -> None:
    rig = Rig(FakeClock())
    assert not rig.out.submit(np.zeros((H, W + 2, 3), dtype=np.uint8))
    assert not rig.out.submit(np.zeros((H, W, 3), dtype=np.float32))
    assert not rig.out.submit(None)
    rig.steps(3)
    assert rig.out.stats()["bad_frames"] == 3 and not rig.children


def test_submit_returns_at_once_while_the_writer_is_blocked_on_a_full_pipe() -> None:
    """The real thread, a child that takes nothing: submit must not wait for it."""
    clock = FakeClock()
    blocked, release = threading.Event(), threading.Event()

    class Stuck(FakeProcess):
        def write(self, data: memoryview, timeout_s: float) -> int:
            blocked.set()
            release.wait(timeout_s)
            return 0

    out = VideoOut(video_cfg(), W, H, now_ns=clock, factory=lambda argv: Stuck(argv, clock))
    out.start()
    try:
        out.submit(image(1))
        assert blocked.wait(5.0)
        start = time.monotonic()
        for tag in range(2, 202):
            out.submit(image(tag))
        assert time.monotonic() - start < 0.5
        assert out.stats()["dropped"] >= 199 and out.stats()["written"] == 0
    finally:
        release.set()
        begin = time.monotonic()
        assert out.close()
        assert time.monotonic() - begin < CLOSE_BUDGET_S


# ---- supervision -----------------------------------------------------------------------------------

def test_a_blocked_pipe_drops_frames_then_the_hung_encoder_is_killed_and_replaced() -> None:
    rig = Rig(FakeClock())
    rig.out.submit(image(1))
    rig.steps()
    child = rig.children[0]
    child.accept = 0  # the pipe is full and stays full
    child.ignores_eof = child.ignores_term = True  # hung: only SIGKILL ends it
    rig.out.submit(image(2))
    rig.out.submit(image(3))  # while the writer is stuck, newer frames replace each other
    rig.run_for(0.2)
    assert rig.out.stats()["stalls"] == 1 and "kill" in child.calls  # one step: the write ran into STALL_S
    assert rig.clock.seconds() - 1000.0 >= STALL_S
    assert rig.out.stats()["dropped"] == 1 and rig.out.stats()["restarts"] == 1
    rig.out.submit(image(4))
    rig.run_for(1.5)  # the first restart waits 1 s
    assert len(rig.children) == 2 and rig.children[1].frames() == [4]
    assert "something" in rig.out.stats()["stderr_tail"]


def test_a_frame_written_in_pieces_is_finished_before_the_next_one_starts() -> None:
    rig = Rig(FakeClock())
    rig.out.submit(image(5))
    rig.steps()
    rig.children[0].accept = 100  # a small pipe: many partial writes
    rig.out.submit(image(6))
    rig.run_for(0.2)
    assert rig.children[0].frames() == [5, 6] and len(rig.children[0].data) == 2 * FRAME_BYTES


def test_an_encoder_that_dies_is_restarted_after_1_2_4_up_to_30_s() -> None:
    clock = FakeClock()
    rig = Rig(clock)
    waits = []
    rig.out.submit(image(1))
    rig.steps()
    for _ in range(7):
        rig.children[-1].exit = 1  # it dies
        died, n = clock.seconds(), len(rig.children)
        while len(rig.children) == n:
            rig.out.submit(image(2))  # frames keep coming and are dropped meanwhile
            rig.run_for(0.1)
        waits.append(round(clock.seconds() - died))
    assert waits == [1, 2, 4, 8, 16, 30, 30]
    stats = rig.out.stats()
    assert stats["restarts"] == 7 and stats["starts"] == 8 and stats["last_exit"] == 1 and stats["dropped"] > 100


def test_a_broken_pipe_is_a_death_and_a_child_that_ran_long_resets_the_backoff() -> None:
    clock = FakeClock()
    rig = Rig(clock)
    for _ in range(2):  # two quick deaths: the next wait would be 4 s
        rig.out.submit(image(1))
        rig.run_for(0.2)
        while not rig.children or rig.children[-1].broken:
            rig.out.submit(image(1))
            rig.run_for(0.1)
        rig.children[-1].broken = True
        rig.out.submit(image(1))
        rig.run_for(0.2)
    assert rig.out.stats()["restarts"] == 2
    while rig.children[-1].broken:
        rig.out.submit(image(1))
        rig.run_for(0.1)
    for _ in range(120):  # the third child runs 12 s
        rig.out.submit(image(1))
        rig.run_for(0.1)
    rig.children[-1].exit = 1
    died, n = clock.seconds(), len(rig.children)
    while len(rig.children) == n:
        rig.out.submit(image(1))
        rig.run_for(0.1)
    assert round(clock.seconds() - died) == 1  # back to the first wait, not 8 s


def test_an_encoder_that_cannot_be_started_is_retried_with_backoff_and_never_raises() -> None:
    clock = FakeClock()
    rig = Rig(clock)
    rig.fail_start = FileNotFoundError(2, "No such file or directory: 'nice'")
    for _ in range(80):  # 8 s
        rig.out.submit(image(1))
        rig.run_for(0.1)
    assert rig.out.stats()["start_failures"] == 4 and not rig.children  # at 0, 1, 3 and 7 s
    rig.fail_start = None
    for _ in range(90):
        rig.out.submit(image(2))
        rig.run_for(0.1)
    assert len(rig.children) == 1 and rig.children[0].frames()


def test_the_file_sink_never_overwrites_a_file_and_stops_at_the_file_limit() -> None:
    clock = FakeClock()
    rig = Rig(clock, sink="file", path="/var/tmp/clip.ts")
    for _ in range(MAX_FILE_SEGMENTS + 3):
        n = len(rig.children)
        for _ in range(400):
            rig.out.submit(image(1))
            rig.run_for(0.1)
            if len(rig.children) > n:
                break
        if len(rig.children) > n:
            rig.children[-1].exit = 0  # the file reached its size cap: ffmpeg ended
    targets = [child.argv[-1] for child in rig.children]
    assert targets == ["file:/var/tmp/clip.ts"] + [f"file:/var/tmp/clip.{i}.ts" for i in range(1, MAX_FILE_SEGMENTS)]
    assert rig.out.stats()["file_limit_reached"] and not rig.out.stats()["running"]


def test_no_file_is_started_below_the_free_space_floor() -> None:
    rig = Rig(FakeClock(), sink="file", path="/var/tmp/clip.ts", max_file_mb=100)
    rig.free_mb = 100 + FREE_FLOOR_MB - 1
    rig.out.submit(image(1))
    rig.run_for(0.5)
    assert not rig.children and rig.out.stats()["start_failures"] == 1
    rig.free_mb = 100 + FREE_FLOOR_MB
    rig.out.submit(image(1))
    rig.run_for(2.0)
    assert len(rig.children) == 1


# ---- close -----------------------------------------------------------------------------------------

def test_close_ends_input_and_lets_the_encoder_finish_by_itself() -> None:
    rig = Rig(FakeClock())
    rig.out.submit(image(1))
    rig.steps()
    assert rig.out.close()
    assert rig.children[0].calls == ["close_stdin"]  # no signal was needed
    assert rig.out.stats()["restarts"] == 0 and not rig.out.stats()["running"]
    assert rig.out.close()  # again: nothing to do


def test_close_is_bounded_when_the_encoder_ignores_end_of_input_and_sigterm() -> None:
    clock = FakeClock()
    rig = Rig(clock)
    rig.out.submit(image(1))
    rig.steps()
    child = rig.children[0]
    child.ignores_eof = child.ignores_term = True
    before = clock.seconds()
    rig.out.close()
    assert child.calls == ["close_stdin", "terminate", "kill"]
    assert clock.seconds() - before <= CLOSE_BUDGET_S


def test_close_with_the_real_thread_running_returns_in_time() -> None:
    clock = FakeClock()
    out = VideoOut(video_cfg(), W, H, factory=lambda argv: FakeProcess(argv, clock))
    out.start()
    for tag in range(1, 6):
        out.submit(image(tag))
        time.sleep(0.02)
    begin = time.monotonic()
    assert out.close()
    assert time.monotonic() - begin < CLOSE_BUDGET_S and out.stats()["written"] >= 1


# ---- the real ffmpeg, opt-in -----------------------------------------------------------------------

@pytest.mark.skipif(os.environ.get("SWARM_PAYLOAD_TEST_FFMPEG") != "1" or shutil.which("ffmpeg") is None,
                    reason="set SWARM_PAYLOAD_TEST_FFMPEG=1 with ffmpeg on PATH to run the real encoder")
@pytest.mark.parametrize("suffix", [".ts", ".mp4"])
def test_the_real_ffmpeg_writes_a_playable_file(tmp_path: Path, suffix: str) -> None:
    cv2 = pytest.importorskip("cv2")
    width, height = 320, 240
    target = tmp_path / f"clip{suffix}"
    cfg = make_config(video_out={"enabled": True, "sink": "file", "path": str(target), "width": width,
                                 "height": height, "fps": 15, "bitrate_kbps": 500, "max_file_mb": 8}).video_out
    out = VideoOut(cfg, width, height, factory=FfmpegProcess)
    out.start()
    for i in range(30):  # 10 fps in for 3 s: the encoder makes 15 fps of it
        frame = np.full((height, width, 3), 40, dtype=np.uint8)
        frame[:, (i * 8) % width:(i * 8) % width + 16] = (0, 0, 255)
        out.submit(frame)
        time.sleep(0.1)
    assert out.close()
    stats = out.stats()
    assert stats["written"] >= 25 and stats["restarts"] == 0 and stats["last_exit"] == 0, stats
    assert target.stat().st_size > 1000
    cap = cv2.VideoCapture(str(target))
    try:
        frames = 0
        while cap.read()[0]:
            frames += 1
    finally:
        cap.release()
    assert 30 <= frames <= 60, frames  # about 3 s at 15 fps, whatever the input rate was
    assert videoout.ENCODER_NICE == 10


# ---- sink udp: the encoder and the sender together ------------------------------------------------

class TsOutput:
    """A child's stdout for the udp sender: the bytes `emit` adds; an empty read sleeps its timeout."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.data = bytearray()
        self.ended = False

    def emit(self, n_packets: int) -> None:
        with self.lock:
            self.data += (b"\x47\x01\x00\x10" + b"\0" * 184) * n_packets

    def read(self, max_bytes: int, timeout_s: float) -> bytes | None:
        with self.lock:
            if self.data:
                out = bytes(self.data[:max_bytes])
                del self.data[:max_bytes]
                return out
            if self.ended:
                return None
        time.sleep(min(timeout_s, 0.005))
        return b""


def test_with_send_errors_and_no_station_the_encoder_is_never_restarted() -> None:
    from test_udpsend import FakeNeighbours  # noqa: PLC0415

    from swarm_payload.udpsend import UdpSender  # noqa: PLC0415

    class ErrSocket:
        def __init__(self) -> None:
            self.codes = [errno.EAGAIN, errno.ENOBUFS, errno.EHOSTUNREACH, errno.ECONNREFUSED, None]
            self.i, self.sent = 0, 0

        def setblocking(self, flag: bool) -> None: ...

        def setsockopt(self, level: int, option: int, value: int) -> None: ...

        def getsockopt(self, level: int, option: int) -> int:
            return 425984

        def connect(self, address: tuple[str, int]) -> None: ...

        def send(self, data: bytes) -> int:
            code, self.i = self.codes[self.i % len(self.codes)], self.i + 1
            if code is not None:
                raise OSError(code, "x")
            self.sent += 1
            return len(data)

        def close(self) -> None: ...

    clock = FakeClock()
    cfg = video_cfg(sink="udp", udp_target="192.168.144.30:5600")
    sock, neigh = ErrSocket(), FakeNeighbours("resolved")
    sender = UdpSender(cfg, make_socket=lambda: sock, neighbours=neigh)
    outputs: list[TsOutput] = []

    def factory(argv: list[str]) -> FakeProcess:
        child = FakeProcess(argv, clock)
        child.out = TsOutput()
        outputs.append(child.out)
        return child

    out = VideoOut(cfg, W, H, now_ns=clock, factory=factory, wait=clock.advance, sender=sender)
    try:
        for tag in range(60):
            out.submit(image(tag))
            out.step()
            outputs[-1].emit(30)  # the encoder's output for that frame
            clock.advance(0.1)
            time.sleep(0.005)
            if tag == 30:
                neigh.state = "unresolved"  # the station goes away half-way
        time.sleep(0.3)
        stats = out.stats()
        assert stats["restarts"] == 0 and stats["stalls"] == 0 and stats["starts"] == 1, stats
        assert stats["written"] == 60 and outputs[0].data == bytearray()  # every byte was read
        drops = stats["udp"]["send_drops"]
        assert {"EAGAIN", "ENOBUFS"} <= set(drops) and sock.sent > 0, stats["udp"]
        assert stats["udp"]["receiver"] == "not_resolved"
    finally:
        out.close()


@pytest.mark.skipif(os.environ.get("SWARM_PAYLOAD_TEST_FFMPEG") != "1" or shutil.which("ffmpeg") is None,
                    reason="set SWARM_PAYLOAD_TEST_FFMPEG=1 with ffmpeg on PATH to run the real encoder")
def test_the_real_ffmpeg_sends_mpeg_ts_over_udp_and_is_not_restarted_with_no_receiver() -> None:
    import socket  # noqa: PLC0415

    receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    receiver.bind(("127.0.0.1", 0))
    receiver.settimeout(0.2)
    port = receiver.getsockname()[1]
    width, height = 320, 240
    cfg = make_config(video_out={"enabled": True, "sink": "udp", "udp_target": f"127.0.0.1:{port}", "width": width,
                                 "height": height, "fps": 15, "bitrate_kbps": 500}).video_out
    out = VideoOut(cfg, width, height, factory=FfmpegProcess)
    out.start()
    got: list[bytes] = []
    try:
        for i in range(40):  # 4 s; the receiver goes away after 2 s
            frame = np.full((height, width, 3), 40, dtype=np.uint8)
            frame[:, (i * 8) % width:(i * 8) % width + 16] = (0, 0, 255)
            out.submit(frame)
            end = time.monotonic() + 0.1
            while time.monotonic() < end and i < 20:
                with contextlib.suppress(TimeoutError):
                    got.append(receiver.recv(2048))
            if i == 20:
                receiver.close()
            else:
                time.sleep(max(0.0, end - time.monotonic()))
    finally:
        assert out.close()
        receiver.close()
    stats = out.stats()
    assert stats["restarts"] == 0 and stats["stalls"] == 0 and stats["written"] >= 35, stats
    assert got and all(len(d) % 188 == 0 and d[0] == 0x47 for d in got)
    assert stats["udp"]["send_drops"].get("ECONNREFUSED", 0) >= 1, stats["udp"]


def test_a_sender_that_cannot_start_ends_the_child_and_counts_a_start_failure() -> None:
    """Review of c6e439d: a reader thread that cannot start (RuntimeError) left the ffmpeg child unreaped, one
    per retry."""
    from swarm_payload.udpsend import UdpSender  # noqa: PLC0415

    class NoThread(UdpSender):
        def attach(self, source: Any) -> None:
            raise RuntimeError("can't start new thread")

    clock = FakeClock()
    cfg = video_cfg(sink="udp", udp_target="192.168.144.30:5600")
    children: list[FakeProcess] = []

    def factory(argv: list[str]) -> FakeProcess:
        child = FakeProcess(argv, clock)
        child.ignores_eof = True
        child.out = TsOutput()
        children.append(child)
        return child

    out = VideoOut(cfg, W, H, now_ns=clock, factory=factory, wait=clock.advance, sender=NoThread(cfg))
    out.submit(image(1))
    out.step()
    stats = out.stats()
    assert stats["start_failures"] == 1 and stats["starts"] == 0 and not stats["running"]
    assert children[0].exit is not None and "terminate" in children[0].calls  # ended, not left running


def test_the_childs_stdout_is_closed_only_after_its_reader_ended() -> None:
    """Review of c6e439d: closing the descriptor under a reader that has not ended could let it read a reused
    descriptor."""
    from swarm_payload.udpsend import UdpSender  # noqa: PLC0415

    class Stuck(UdpSender):
        ended = False

        def attach(self, source: Any) -> None:
            return None

        def detach(self, *, drain: bool = False) -> bool:
            return self.ended

    clock = FakeClock()
    cfg = video_cfg(sink="udp", udp_target="192.168.144.30:5600")
    closed: list[int] = []

    def factory(argv: list[str]) -> FakeProcess:
        child = FakeProcess(argv, clock)
        child.out = TsOutput()
        child.close_stdout = lambda: closed.append(1)  # type: ignore[attr-defined]
        return child

    sender = Stuck(cfg)
    out = VideoOut(cfg, W, H, now_ns=clock, factory=factory, wait=clock.advance, sender=sender)
    out.submit(image(1))
    out.step()
    out._end_child("stalled", graceful=False)
    assert closed == []  # the reader is still there: the descriptor is left to it
    sender.ended = True
    clock.advance(60)
    out.submit(image(2))
    out.step()
    out._end_child("stalled", graceful=False)
    assert closed == [1]
