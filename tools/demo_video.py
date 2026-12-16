#!/usr/bin/env python3
"""Ground laptop: show the AI-processed video that drone 1 sends over the HM30, and keep showing it.

The Pi sends MPEG-TS over UDP (`sink: udp` in the app's config). This listens on the port itself, passes
every datagram on over loopback to a player window that shows each picture as it arrives, and replaces the
picture with a red NO VIDEO card as soon as the stream has been silent for --stale-seconds: a frozen last
frame must never be taken for live video. When the stream returns, the picture returns.

    python3 tools/demo_video.py                     # 192.168.144.30:5600, a window
    python3 tools/demo_video.py --fullscreen        # for the projector

A window that ends by itself is opened again within a second: the demo must not lose its picture to a player
that crashed. ffmpeg ends the same way when it fails and when its window is closed, so closing the window once
opens it again too: **stop with Ctrl-C, or close the window twice within 5 s**. It stops only the windows it opened,
and refuses to start when another program holds the port. Standard library, ffmpeg and ffplay only.
"""

from __future__ import annotations

import argparse
import contextlib
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path

FONT = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
# One MPEG-TS datagram from the app is 1316 bytes (7 packets); anything larger is not our stream.
MAX_DATAGRAM = 2048
POLL_S = 0.1
REOPEN_S = 1.0  # a window that ended is opened again this long after it was last opened, never faster
CLOSE_AGAIN_S = 5.0  # the reopened window closed within this: the operator means it
TITLE_RE = re.compile(r"[A-Za-z0-9 ._-]{1,60}")

Spawn = Callable[[Sequence[str]], "subprocess.Popen[bytes]"]


def _spawn(argv: Sequence[str]) -> subprocess.Popen[bytes]:
    return subprocess.Popen(argv, stdin=subprocess.DEVNULL)


def free_loopback_port() -> int:
    """A UDP port on loopback that is free now, for the player to listen on."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def window_args(ffplay: str, title: str, fullscreen: bool) -> list[str]:
    # fatal: after every gap the decoder complains until the next key frame; that is expected here.
    argv = [ffplay, "-hide_banner", "-loglevel", "fatal", "-window_title", title]
    return [*argv, "-fs"] if fullscreen else argv


def player_argv(ffmpeg: str, title: str, fullscreen: bool, port: int) -> list[str]:
    # ffmpeg's SDL window, not ffplay: ffplay shows pictures at the stream's own clock and waits for each one's
    # time, so whatever queued up once stays as delay for good. Here every picture is shown as it is decoded.
    # On one live stream, side by side (drone 1 over the HM30, 2026-12-16): 6 to 13 pictures ahead, 0.25-0.5 s.
    # The player reads UDP, not a pipe. A pipe pushes back: ffplay showed pictures at the stream's own
    # clock, the camera's clock runs a little fast, the backlog grows until the pipe is full, and the
    # picture then freezes with the stream still arriving (seen on the HM30 stream after 12 minutes,
    # 2026-12-15). Over UDP the player's receive buffer drops what it cannot take (overrun_nonfatal), as
    # a bare `ffplay udp://...` does, which ran for hours.
    # probesize/analyzeduration: by default the player studies the stream for seconds before it shows anything:
    # the first picture came 7.9 s after the stream, at every reconnect; with these 1.5 s (laptop, 2026-12-16).
    return [ffmpeg, "-hide_banner", "-nostdin", "-loglevel", "fatal", "-fflags", "nobuffer", "-flags", "low_delay",
            "-probesize", "32768", "-analyzeduration", "0", "-i", f"udp://127.0.0.1:{port}?overrun_nonfatal=1",
            "-an", "-vsync", "passthrough", "-pix_fmt", "yuv420p",
            *(("-window_fullscreen", "1") if fullscreen else ()), "-f", "sdl2", title]


def card_argv(ffplay: str, title: str, fullscreen: bool, font: Path = FONT) -> list[str]:
    source = "color=c=0x8b0000:s=1280x720:r=5"
    # Without the font the card is plain red: still unmistakable, so a missing font is not an error.
    if font.is_file():
        source += (f",drawtext=fontfile={font}:text='NO VIDEO':fontcolor=white:fontsize=140"
                   ":x=(w-text_w)/2:y=(h-text_h)/2-40"
                   f",drawtext=fontfile={font}:text='waiting for {title}':fontcolor=white:fontsize=32"
                   ":x=(w-text_w)/2:y=h/2+90")
    return [*window_args(ffplay, title, fullscreen), "-f", "lavfi", source]


class Viewer:
    """Owns the socket and at most one window: the card (no video) or the player (video)."""

    def __init__(self, sock: socket.socket, *, ffplay: str, ffmpeg: str, title: str, fullscreen: bool, stale_s: float,
                 spawn: Spawn = _spawn, clock: Callable[[], float] = time.monotonic,
                 log: Callable[[str], None] = print, player_port: Callable[[], int] = free_loopback_port) -> None:
        self._sock, self._title, self._fullscreen = sock, title, fullscreen
        self._ffplay, self._ffmpeg = ffplay, ffmpeg
        self._stale_s, self._spawn, self._clock, self._log = stale_s, spawn, clock, log
        self._player_port = player_port
        self._forward = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._forward.setblocking(False)  # passing a datagram on must never hold up reading the next
        self._to: tuple[str, int] | None = None
        self._window: subprocess.Popen[bytes] | None = None
        self._playing = False
        self._last_data = 0.0
        self._opened_at = 0.0
        self._reopened_at: float | None = None  # when a window that had ended was opened again
        self.stopping = False
        sock.settimeout(POLL_S)

    def _close_window(self) -> None:
        window, self._window = self._window, None
        if window is None:
            return
        if window.poll() is None:
            window.terminate()
            try:
                window.wait(timeout=2)
            except subprocess.TimeoutExpired:
                window.kill()
                window.wait()

    def _show_card(self) -> None:
        self._close_window()
        self._playing = False
        self._window = self._spawn(card_argv(self._ffplay, self._title, self._fullscreen))
        self._opened_at = self._clock()
        self._log(f"NO VIDEO, waiting ({time.strftime('%H:%M:%S')})")

    def _show_player(self) -> None:
        self._close_window()
        self._playing = True
        self._to = ("127.0.0.1", self._player_port())
        self._window = self._spawn(player_argv(self._ffmpeg, self._title, self._fullscreen, self._to[1]))
        self._opened_at = self._clock()
        self._log(f"video ({time.strftime('%H:%M:%S')})")

    def _ended(self, code: int) -> bool:
        """The window ended without us. True when the operator closed it for good; else it is to be opened again.

        A signal (negative) is always a crash. Anything else may be the window's close button: the second time
        within CLOSE_AGAIN_S it is."""
        now = self._clock()
        if code >= 0 and self._reopened_at is not None and now - self._reopened_at < CLOSE_AGAIN_S:
            return True
        self._log(f"the window ended (code {code}): opening it again; close it again within {CLOSE_AGAIN_S:g} s, "
                  "or press Ctrl-C, to stop")
        self._window = None
        return False

    def step(self) -> bool:
        """One poll. False when the operator closed the window for good: the viewer should stop."""
        if self._window is not None and (code := self._window.poll()) is not None and self._ended(code):
            return False
        if self._window is None and self._clock() - self._opened_at >= REOPEN_S:
            self._reopened_at = self._clock()
            self._show_player() if self._playing else self._show_card()
        try:
            data = self._sock.recv(MAX_DATAGRAM)
        except TimeoutError:
            if self._playing and self._clock() - self._last_data >= self._stale_s:
                self._show_card()
            return True
        self._last_data = self._clock()
        if not self._playing:
            self._show_player()
        assert self._to is not None
        # Lost here (the player not listening yet, a full buffer) is lost as on the radio: the player
        # recovers at the next key picture. Never wait for it.
        with contextlib.suppress(OSError):
            self._forward.sendto(data, self._to)
        return True

    def run(self) -> None:
        self._show_card()
        try:
            while not self.stopping and self.step():
                pass
        finally:
            self._close_window()
            self._forward.close()


def parse(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--bind", default="192.168.144.30", help="this laptop's address on the HM30 network")
    parser.add_argument("--port", type=int, default=5600)
    parser.add_argument("--stale-seconds", type=float, default=2.0,
                        help="silence after which the picture is replaced by NO VIDEO (0.5-30, default 2)")
    parser.add_argument("--title", default="Drone 1 - AI video over HM30")
    parser.add_argument("--fullscreen", action="store_true")
    parser.add_argument("--ffplay", default="ffplay", help=argparse.SUPPRESS)
    parser.add_argument("--ffmpeg", default="ffmpeg", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if not 1024 <= args.port <= 65535:
        parser.error(f"--port must be 1024-65535, got {args.port}")
    if not 0.5 <= args.stale_seconds <= 30:
        parser.error(f"--stale-seconds must be 0.5-30, got {args.stale_seconds}")
    # The title goes into a filter string for the card: only characters that need no escaping.
    if not TITLE_RE.fullmatch(args.title):
        parser.error("--title may hold letters, digits, space, . _ - (at most 60)")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse(argv)
    for program in (args.ffplay, args.ffmpeg):
        if shutil.which(program) is None:
            print(f"demo-video: {program} not found (sudo apt install ffmpeg)", file=sys.stderr)
            return 2
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        # Before any window opens: a second viewer on the same port would silently get nothing.
        sock.bind((args.bind, args.port))
    except OSError as exc:
        print(f"demo-video: cannot listen on {args.bind}:{args.port}: {exc.strerror}. "
              "Close the other viewer first, or check the address is on this laptop.", file=sys.stderr)
        return 2
    viewer = Viewer(sock, ffplay=args.ffplay, ffmpeg=args.ffmpeg, title=args.title, fullscreen=args.fullscreen,
                    stale_s=args.stale_seconds, log=lambda text: print(f"demo-video: {text}", flush=True))

    def stop(_signum: int, _frame: object) -> None:
        viewer.stopping = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    try:
        viewer.run()
    finally:
        sock.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
