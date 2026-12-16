#!/usr/bin/env python3
"""Ground laptop: show the AI-processed video that drone 1 sends over the HM30, and keep showing it.

The Pi sends MPEG-TS over UDP (`sink: udp` in the app's config). This listens on the port itself, passes
every datagram on to a low-delay ffplay window over loopback, and replaces the picture with a red
NO VIDEO card as soon as the stream has been silent for --stale-seconds: a frozen last frame must never
be taken for live video. When the stream returns, the picture returns.

    python3 tools/demo_video.py                     # 192.168.144.30:5600, a window
    python3 tools/demo_video.py --fullscreen        # for the projector

Stop it with Ctrl-C, or by closing the window (q or Esc in it). It stops only the windows it opened,
and refuses to start when another program holds the port. Standard library and ffplay only.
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


def player_argv(ffplay: str, title: str, fullscreen: bool, port: int) -> list[str]:
    # The player reads UDP, not a pipe. A pipe pushes back: the player shows pictures at the stream's own
    # clock, the camera's clock runs a little fast, the backlog grows until the pipe is full, and the
    # picture then freezes with the stream still arriving (seen on the HM30 stream after 12 minutes,
    # 2026-12-15). Over UDP the player's receive buffer drops what it cannot take (overrun_nonfatal), as
    # a bare `ffplay udp://...` does, which ran for hours.
    # probesize/analyzeduration: by default ffplay studies the stream for seconds before it shows anything:
    # the first picture came 7.9 s after the stream, at every reconnect; with these 1.5 s (laptop, 2026-12-16).
    return [*window_args(ffplay, title, fullscreen), "-fflags", "nobuffer", "-flags", "low_delay",
            "-framedrop", "-probesize", "32768", "-analyzeduration", "0", f"udp://127.0.0.1:{port}?overrun_nonfatal=1"]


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

    def __init__(self, sock: socket.socket, *, ffplay: str, title: str, fullscreen: bool, stale_s: float,
                 spawn: Spawn = _spawn, clock: Callable[[], float] = time.monotonic,
                 log: Callable[[str], None] = print, player_port: Callable[[], int] = free_loopback_port) -> None:
        self._sock, self._ffplay, self._title, self._fullscreen = sock, ffplay, title, fullscreen
        self._stale_s, self._spawn, self._clock, self._log = stale_s, spawn, clock, log
        self._player_port = player_port
        self._forward = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._forward.setblocking(False)  # passing a datagram on must never hold up reading the next
        self._to: tuple[str, int] | None = None
        self._window: subprocess.Popen[bytes] | None = None
        self._playing = False
        self._last_data = 0.0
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
        self._log(f"NO VIDEO, waiting ({time.strftime('%H:%M:%S')})")

    def _show_player(self) -> None:
        self._close_window()
        self._playing = True
        self._to = ("127.0.0.1", self._player_port())
        self._window = self._spawn(player_argv(self._ffplay, self._title, self._fullscreen, self._to[1]))
        self._log(f"video ({time.strftime('%H:%M:%S')})")

    def step(self) -> bool:
        """One poll. False when the operator closed the window: the viewer should stop."""
        assert self._window is not None
        if self._window.poll() is not None:
            return False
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
    if shutil.which(args.ffplay) is None:
        print("demo-video: ffplay not found (sudo apt install ffmpeg)", file=sys.stderr)
        return 2
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        # Before any window opens: a second viewer on the same port would silently get nothing.
        sock.bind((args.bind, args.port))
    except OSError as exc:
        print(f"demo-video: cannot listen on {args.bind}:{args.port}: {exc.strerror}. "
              "Close the other viewer first, or check the address is on this laptop.", file=sys.stderr)
        return 2
    viewer = Viewer(sock, ffplay=args.ffplay, title=args.title, fullscreen=args.fullscreen,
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
