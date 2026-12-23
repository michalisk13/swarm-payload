"""Video out (plan §4, H2-H4): the newest drawn frame handed to an `ffmpeg` child process that encodes
H.264 and publishes it to the RTSP server on this Pi, sends it to one ground station over UDP, or writes a
file on the bench.

    pipeline ── submit(image) ──> one slot (overwrite, counted) ──> writer thread ──> ffmpeg stdin (raw B,G,R)
    sink udp:   ffmpeg stdout (MPEG-TS) ──> udpsend.UdpSender (bounded, paced, non-blocking) ──> ground station

The rule: **video can never slow detection.** `submit` takes a lock for two assignments and returns; it
never waits for the encoder. Everything slow is on the writer thread and in the child process:

- **Latest only.** One slot. A frame not yet taken when the next arrives is overwritten and counted
  (`dropped`). A slow encoder therefore shows fewer frames, never older ones.
- **A blocked pipe drops frames, it does not block.** The writer writes the frame in flight in slices
  with a deadline between them; meanwhile newer frames replace each other in the slot. A raw stream has
  no frame markers, so a frame once started must be finished or the child ended: after `STALL_S` without
  a byte accepted the child is killed and restarted.
- **Supervised.** A child that exits, cannot be started or stalls is restarted after 1, 2, 4 ... 30 s
  (the stages' `Retry`); the wait resets once a child has run `STABLE_S`. Restarts, start failures and
  stalls are counted, and the end of the child's stderr is kept (bounded) for the log.
- **The encoder never waits for the network** (sink `udp`, since 2026-12-22). ffmpeg writes MPEG-TS to its
  stdout, which `udpsend.UdpSender` always drains; the network's state (no ground station, no address, a
  closed port) costs datagrams, counted in `stats()["udp"]`, never the encoder. So a stall, and a restart,
  means the encoder itself is dead or hung. (Before, ffmpeg's own `udp://` output blocked while the kernel
  waited for the station's address and the encoder was restarted every ~29 s with no ground station.)
- **Bounded.** One frame in the slot, one in flight; the stderr tail is `STDERR_TAIL_BYTES`; a file is
  capped by ffmpeg's `-fs` at `max_file_mb`, at most `MAX_FILE_SEGMENTS` files are started per run, and
  none is started with less than the cap plus `FREE_FLOOR_MB` free. `close()` returns within
  `CLOSE_BUDGET_S`.

The child is started only when a frame is waiting: disabled, or with no frames, there is no process.
This module opens no listener; the RTSP sink connects to loopback only (checked in config.py).
"""

from __future__ import annotations

import contextlib
import logging
import os
import select
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from . import udpsend
from .config import VideoOutConfig
from .logs import log
from .pipeline import Retry

LOG = logging.getLogger("swarm_payload.videoout")
NS = 1_000_000_000
ENCODER_NICE = 10  # below the detector (the unit's Nice=5): the encoder gets the CPU that is left
IDLE_S = 0.1  # the writer's longest wait between looks at the stop flag
WRITE_SLICE_S = 0.1  # one wait for the pipe to take bytes
WRITE_CHUNK_BYTES = 1 << 20
PIPE_BYTES = 1 << 20  # asked of the kernel (F_SETPIPE_SZ); the default 64 KiB works too, with more wake-ups
STALL_S = 5.0  # no byte accepted for this long: the child is hung, it is killed and restarted
STABLE_S = 10.0  # a child that has run this long resets the restart backoff
STDERR_TAIL_BYTES = 4096
MAX_FILE_SEGMENTS = 8  # files started per run (a restart never overwrites the previous file)
FREE_FLOOR_MB = 64
JOIN_S = 1.0
EOF_WAIT_S = 2.0  # after stdin is closed, for ffmpeg to finish the file or say TEARDOWN
TERM_WAIT_S = 1.0
KILL_WAIT_S = 1.0
UDP_DATAGRAM_BYTES = udpsend.DATAGRAM_BYTES
PIPE_OUT = "pipe:1"  # the udp sink's output: MPEG-TS on the child's stdout, read by udpsend.UdpSender
CLOSE_BUDGET_S = JOIN_S + EOF_WAIT_S + TERM_WAIT_S + KILL_WAIT_S + 2 * udpsend.JOIN_S + 0.5


def ffmpeg_argv(cfg: VideoOutConfig, in_width: int, in_height: int, path: Path | None = None) -> list[str]:
    """The encoder's command line: raw B,G,R frames of `in_width` x `in_height` on stdin, H.264 out.

    - `-use_wallclock_as_timestamps 1`: a frame's time is when ffmpeg read it, and `-r` makes the output a
      constant `fps` by repeating or dropping frames. The input rate (the detector's, which varies) then
      never stretches or squeezes the video's clock, which would grow the viewer's delay.
    - `ultrafast` + `zerolatency`: no B-frames and no lookahead (the Pi 5 has no hardware H.264 encoder).
    - `-g fps`: a keyframe every second, so a viewer that joins or loses packets recovers within 1 s;
      `-sc_threshold 0` keeps them on that grid.
    - `-maxrate`/`-bufsize`: the bitrate is capped over half a second (the video link is shared).
    - RTSP is published over TCP: it is a loopback connection to the server on this Pi.
    """
    k = cfg.bitrate_kbps
    argv = ["nice", "-n", str(ENCODER_NICE), "ffmpeg", "-hide_banner", "-loglevel", "warning", "-nostats", "-nostdin",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-video_size", f"{in_width}x{in_height}",
            "-use_wallclock_as_timestamps", "1", "-i", "pipe:0", "-an"]
    if (in_width, in_height) != (cfg.width, cfg.height):
        argv += ["-vf", f"scale={cfg.width}:{cfg.height}"]
    argv += ["-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency", "-pix_fmt", "yuv420p",
             "-r", str(cfg.fps), "-g", str(cfg.fps), "-keyint_min", str(cfg.fps), "-sc_threshold", "0",
             "-b:v", f"{k}k", "-maxrate", f"{k}k", "-bufsize", f"{max(1, k // 2)}k"]
    if cfg.sink == "rtsp":
        return [*argv, "-f", "rtsp", "-rtsp_transport", "tcp", cfg.url]
    if cfg.sink == "udp":
        if cfg.udp_target is None:
            raise ValueError("the udp sink needs video_out.udp_target")
        # Measured on the SIYI HM30 (drone 1, 2026-12-15): datagrams sent evenly at 2 and at 4 Mbit/s all
        # arrive; the same 2 Mbit/s sent as 60-datagram bursts (what a key picture is) loses 17.5 %, and a
        # viewer then never decodes a frame. So:
        # - the sender (udpsend.py) paces its datagrams at udp_pace_factor (1.5) x the video bitrate, at most
        #   udp_burst_datagrams (2) back to back, never a burst;
        # - the rate buffer is a quarter of a second, not half: a key picture is smaller and drains at the
        #   paced rate in under 200 ms;
        # - `repeat-headers`: every key picture carries the stream's parameters, so a viewer that starts or
        #   loses packets recovers at the next one (1 s).
        # The encoder writes MPEG-TS to its stdout, not to a udp:// URL: ffmpeg's UDP output blocks while the
        # kernel resolves the station's address (measured 2026-12-22, module docstring), and the encoder
        # must never depend on the network. flush_packets: a frame is written when it is encoded.
        argv[argv.index("-bufsize") + 1] = f"{max(1, k // 4)}k"
        # vbv-init=0.5: x264 starts with the rate buffer half full, so the first key picture fits the sender's
        # queue. Measured (x264 ultrafast, 1280x720, a noisy picture, 2000 kbit/s, 500 kbit buffer): with the
        # default 0.9 the first picture was 70-74 kB, over the whole buffer (62.5 kB), and the frames after it
        # overflowed the queue at every start (drone 1, 2026-12-22: 3 drops, a cut first picture); with 0.5 it
        # was 28 kB, and later key pictures 28-36 kB either way. The first half second is a little softer.
        return [*argv, "-x264-params", "repeat-headers=1:vbv-init=0.5", "-f", "mpegts", "-flush_packets", "1",
                PIPE_OUT]
    target = path if path is not None else cfg.path
    if target is None:
        raise ValueError("the file sink needs video_out.path")
    argv += ["-fs", str(cfg.max_file_mb * 1024 * 1024)]
    if target.suffix == ".mp4":
        # Fragmented: a file whose encoder was killed is still playable up to the last fragment.
        argv += ["-f", "mp4", "-movflags", "+frag_keyframe+empty_moov+default_base_moof"]
    else:
        argv += ["-f", "mpegts"]
    # "file:" keeps ffmpeg from reading a path as a protocol or an option.
    return [*argv, "-y", f"file:{target}"]


def segment_path(path: Path, index: int) -> Path:
    """The file of the `index`-th start: the configured path, then name.1.ext, name.2.ext ..."""
    return path if index == 0 else path.with_name(f"{path.stem}.{index}{path.suffix}")


class EncoderProcess(Protocol):
    """The child process as the writer uses it (tests give a fake)."""

    def output(self) -> udpsend.Source | None:
        """The child's stdout when its command line writes to `pipe:1` (sink udp), else None."""
        ...

    def write(self, data: memoryview, timeout_s: float) -> int:
        """Write some of `data` within `timeout_s`: the bytes taken, 0 when the pipe stayed full. Raises
        OSError when the pipe is closed (the child died)."""
        ...

    def poll(self) -> int | None: ...

    def stderr_tail(self) -> str: ...

    def close_stdin(self) -> None: ...

    def terminate(self) -> None: ...

    def kill(self) -> None: ...

    def wait(self, timeout_s: float) -> int | None: ...


class FfmpegProcess:
    """The real child: stdin a non-blocking pipe, the end of stderr kept; stdout a pipe for the UDP sender
    when the command line ends in `pipe:1`, else discarded."""

    def __init__(self, argv: list[str]) -> None:
        piped = argv[-1] == PIPE_OUT
        self._proc = subprocess.Popen(argv, stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE if piped else subprocess.DEVNULL,
                                      stderr=subprocess.PIPE, close_fds=True)
        assert self._proc.stdin is not None and self._proc.stderr is not None
        self._stdin: int | None = self._proc.stdin.fileno()
        os.set_blocking(self._stdin, False)
        self._output: udpsend.PipeSource | None = None
        if piped:
            assert self._proc.stdout is not None
            self._output = udpsend.PipeSource(self._proc.stdout.fileno())
        for fd in (self._stdin, self._output.fd if self._output is not None else None):
            if fd is None:
                continue
            with contextlib.suppress(OSError, ImportError, AttributeError):
                import fcntl  # noqa: PLC0415

                fcntl.fcntl(fd, fcntl.F_SETPIPE_SZ, PIPE_BYTES)
        self._tail = bytearray()
        self._tail_lock = threading.Lock()
        # Drained always: a child blocked writing its stderr would look like a hung encoder.
        self._reader = threading.Thread(target=self._drain, args=(self._proc.stderr.fileno(),),
                                        name="encoder-stderr", daemon=True)
        self._reader.start()

    def _drain(self, fd: int) -> None:
        while True:
            try:
                chunk = os.read(fd, 4096)
            except OSError:
                return
            if not chunk:
                return
            with self._tail_lock:
                self._tail += chunk
                del self._tail[:-STDERR_TAIL_BYTES]

    def write(self, data: memoryview, timeout_s: float) -> int:
        if self._stdin is None:
            raise BrokenPipeError("the encoder's stdin is closed")
        _, writable, _ = select.select([], [self._stdin], [], timeout_s)
        if not writable:
            return 0
        try:
            return os.write(self._stdin, data[:WRITE_CHUNK_BYTES])
        except BlockingIOError:
            return 0

    def output(self) -> udpsend.Source | None:
        return self._output

    def poll(self) -> int | None:
        return self._proc.poll()

    def stderr_tail(self) -> str:
        with self._tail_lock:
            return bytes(self._tail).decode("utf-8", "replace")

    def close_stdin(self) -> None:
        self._stdin = None
        if self._proc.stdin is not None:
            with contextlib.suppress(OSError):
                self._proc.stdin.close()

    def close_stdout(self) -> None:
        """After the child is reaped and the sender stopped reading: the read end's descriptor."""
        if self._proc.stdout is not None:
            with contextlib.suppress(OSError):
                self._proc.stdout.close()

    def terminate(self) -> None:
        with contextlib.suppress(OSError):
            self._proc.terminate()

    def kill(self) -> None:
        with contextlib.suppress(OSError):
            self._proc.kill()

    def wait(self, timeout_s: float) -> int | None:
        try:
            return self._proc.wait(timeout_s)
        except subprocess.TimeoutExpired:
            return None


def free_megabytes(directory: Path) -> float:
    return shutil.disk_usage(directory).free / (1024 * 1024)


class VideoOut:
    """The hand-off slot, the writer and the child's supervision. `step()` is one writer iteration (the
    thread started by `start()` runs it in a loop; tests call it directly on a controlled clock)."""

    def __init__(self, cfg: VideoOutConfig, in_width: int, in_height: int, *,
                 now_ns: Callable[[], int] = time.monotonic_ns,
                 factory: Callable[[list[str]], EncoderProcess] = FfmpegProcess,
                 wait: Callable[[float], None] | None = None,
                 free_mb: Callable[[Path], float] = free_megabytes,
                 sender: udpsend.UdpSender | None = None) -> None:
        self.cfg, self.in_width, self.in_height = cfg, in_width, in_height
        # sink udp: one sender for the life of video out (its socket and counters); each child is attached.
        if sender is None and cfg.sink == "udp":
            sender = udpsend.UdpSender(cfg, now_ns=now_ns)
        self.sender = sender
        self.now_ns, self._factory, self._free_mb = now_ns, factory, free_mb
        self.stop = threading.Event()
        self._wake = threading.Event()
        self._wait = wait if wait is not None else self._wait_wake
        self._lock = threading.Lock()  # guards the slot and its two counters
        self._slot: Any = None
        self.submitted = 0
        self.dropped = 0  # frames replaced in the slot before the writer took them
        self.bad_frames = 0  # frames of another shape than the encoder was started for
        self.written = 0  # whole frames the child accepted
        self.starts = 0
        self.restarts = 0  # children that ended and had to be replaced (exits, stalls)
        self.start_failures = 0
        self.stalls = 0
        self.last_exit: int | None = None
        self.last_stderr = ""
        self.file_limit_reached = False
        self._child: EncoderProcess | None = None
        self._child_since_ns = 0
        self._segments = 0
        self._period_ns = NS // cfg.fps
        self._next_ns = 0
        self._retry = Retry(1.0, now_ns)
        self._thread: threading.Thread | None = None

    # ---- the pipeline's side: never blocks -------------------------------------------------------

    def submit(self, image: Any) -> bool:
        """Hand over the newest frame (H x W x 3 uint8, B,G,R; not changed by the caller afterwards).
        Returns at once; False when the frame is not the encoder's size (counted, not sent)."""
        if getattr(image, "shape", None) != (self.in_height, self.in_width, 3) or str(
                getattr(image, "dtype", "")) != "uint8":
            with self._lock:
                self.bad_frames += 1
            return False
        with self._lock:
            if self._slot is not None:
                self.dropped += 1
            self._slot = image
            self.submitted += 1
        self._wake.set()
        return True

    def stats(self) -> dict[str, Any]:
        with self._lock:
            out: dict[str, Any] = {"submitted": self.submitted, "dropped": self.dropped,
                                   "bad_frames": self.bad_frames}
        out.update(written=self.written, starts=self.starts, restarts=self.restarts,
                   start_failures=self.start_failures, stalls=self.stalls, running=self._child is not None,
                   last_exit=self.last_exit, file_limit_reached=self.file_limit_reached,
                   stderr_tail=self.last_stderr[-400:])
        if self.sender is not None:
            out["udp"] = self.sender.stats()
        return out

    # ---- the writer's side ----------------------------------------------------------------------

    def _wait_wake(self, seconds: float) -> None:
        self._wake.wait(seconds)
        self._wake.clear()

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="video-out", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self.stop.is_set():
            try:
                self.step()
            except Exception:  # the writer must outlive any fault of its own: video degrades, nothing else
                LOG.exception("video-out-error")
                self._end_child("writer-error", graceful=False)
                self._retry.failed()
                self.stop.wait(1.0)

    def step(self) -> None:
        child = self._child
        if child is not None and (code := child.poll()) is not None:
            self.last_exit = code
            self._end_child("exited", graceful=False)
            return
        with self._lock:
            waiting = self._slot is not None
        now = self.now_ns()
        if not waiting:
            self._wait(IDLE_S)
            return
        if now < self._next_ns:  # the output's frame rate caps what is written; the slot keeps the newest
            self._wait(min((self._next_ns - now) / NS, IDLE_S))
            return
        if self._child is None and not self._start_child():
            return
        with self._lock:
            image, self._slot = self._slot, None
        self._next_ns = now + self._period_ns
        self._write(image)

    def _start_child(self) -> bool:
        if self.file_limit_reached:
            self._wait(IDLE_S)
            return False
        if (left := self._retry.remaining_s()) > 0:
            self._wait(min(left, IDLE_S))
            return False
        path: Path | None = None
        try:
            if self.cfg.sink == "file":
                if self._segments >= MAX_FILE_SEGMENTS:
                    self.file_limit_reached = True
                    log(LOG, logging.ERROR, "encoder-file-limit", files=self._segments,
                        action="no more files in this run; frames are dropped and counted")
                    return False
                assert self.cfg.path is not None  # config.py: required for the file sink
                path = segment_path(self.cfg.path, self._segments)
                free, need = self._free_mb(path.parent), self.cfg.max_file_mb + FREE_FLOOR_MB
                if free < need:
                    raise OSError(f"{free:.0f} MB free in {path.parent}, {need} MB needed (the file cap plus "
                                  f"the {FREE_FLOOR_MB} MB floor)")
            argv = ffmpeg_argv(self.cfg, self.in_width, self.in_height, path)
            child = self._factory(argv)
            if self.sender is not None:
                try:
                    source = child.output()
                    if source is None:
                        raise ValueError("the udp sink's encoder has no output pipe")
                    self.sender.attach(source)  # a thread: RuntimeError when none can be started
                except Exception as error:
                    # Never leave a child nobody reads or reaps: it is ended here, and the start counts failed.
                    self._reap(child, graceful=False)
                    self.sender.detach()
                    close_stdout = getattr(child, "close_stdout", None)
                    if close_stdout is not None:
                        close_stdout()
                    raise OSError(f"the UDP sender could not start: {type(error).__name__}: {error}") from error
            self._child = child
        except (OSError, ValueError) as error:  # ffmpeg not installed, no space, no such directory
            self.start_failures += 1
            wait = self._retry.failed()
            log(LOG, logging.ERROR, "encoder-start-failed", error=f"{type(error).__name__}: {error}", retry_in_s=wait)
            return False
        if path is not None:
            self._segments += 1
        self.starts += 1
        self._child_since_ns = self.now_ns()
        log(LOG, logging.INFO, "encoder-started", sink=self.cfg.sink,
            target=str(path) if path else (self.cfg.udp_target if self.cfg.sink == "udp" else self.cfg.url),
            size=[self.cfg.width, self.cfg.height], fps=self.cfg.fps, bitrate_kbps=self.cfg.bitrate_kbps)
        return True

    def _write(self, image: Any) -> None:
        child = self._child
        if child is None:
            return
        try:
            data = memoryview(image).cast("B")  # no copy for a C-contiguous array
        except (TypeError, ValueError, BufferError):
            data = memoryview(image.tobytes())
        offset, last_progress = 0, self.now_ns()
        while offset < len(data):
            if self.stop.is_set():
                return  # close() ends the child; the half-written frame goes with it
            try:
                n = child.write(data[offset:], WRITE_SLICE_S)
            except OSError:  # the pipe is closed: the child died
                self.last_exit = child.poll()
                self._end_child("pipe-closed", graceful=False)
                return
            now = self.now_ns()
            if n > 0:
                offset, last_progress = offset + n, now
            elif (now - last_progress) / NS > STALL_S:
                self.stalls += 1
                self._end_child("stalled", graceful=False)
                return
        self.written += 1
        if (self.now_ns() - self._child_since_ns) / NS >= STABLE_S:
            self._retry.reset()

    def _end_child(self, why: str, *, graceful: bool) -> None:
        """Stop the child within EOF_WAIT_S + TERM_WAIT_S + KILL_WAIT_S and schedule its replacement."""
        child, self._child = self._child, None
        if child is None:
            return
        code = self._reap(child, graceful)
        if self.sender is not None:
            # After the reap: the child's end closes its stdout, so the reader sees the end and stops.
            ended = self.sender.detach(drain=graceful)  # a finished encoder's last frame still goes out whole
            close_stdout = getattr(child, "close_stdout", None)
            # Only once the reader has ended: closing a descriptor a live reader still selects on could let it
            # read a reused descriptor (the next child's pipe). A reader that has not ended closes nothing and
            # ends at the pipe's end; the descriptor then goes with the child's Popen object.
            if close_stdout is not None and ended:
                close_stdout()
        self.last_exit = code if code is not None else self.last_exit
        self.last_stderr = child.stderr_tail()[-STDERR_TAIL_BYTES:]
        if graceful:
            log(LOG, logging.INFO, "encoder-stopped", exit=self.last_exit, written=self.written)
            return
        self.restarts += 1
        wait = self._retry.failed()
        log(LOG, logging.WARNING, "encoder-ended", why=why, exit=self.last_exit, retry_in_s=wait,
            stderr=self.last_stderr[-400:])

    @staticmethod
    def _reap(child: EncoderProcess, graceful: bool) -> int | None:
        with contextlib.suppress(OSError):
            child.close_stdin()
        code = child.wait(EOF_WAIT_S) if graceful else child.poll()
        if code is None:
            child.terminate()
            code = child.wait(TERM_WAIT_S)
        if code is None:
            child.kill()
            code = child.wait(KILL_WAIT_S)
        return code

    def close(self) -> bool:
        """Stop the writer and the child within CLOSE_BUDGET_S. On end of input ffmpeg finishes the file
        (or leaves the RTSP session) by itself; a child that does not is terminated, then killed. True
        when the writer thread ended in time."""
        self.stop.set()
        self._wake.set()
        thread = self._thread
        if thread is not None:
            thread.join(JOIN_S)
        self._end_child("closed", graceful=True)
        sender_ended = self.sender.close() if self.sender is not None else True
        return (thread is None or not thread.is_alive()) and sender_ended
