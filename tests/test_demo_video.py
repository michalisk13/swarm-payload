"""tools/demo_video.py: the ground viewer shows NO VIDEO instead of a frozen frame, and comes back."""

from __future__ import annotations

import importlib.util
import socket
import subprocess
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parents[1] / "tools" / "demo_video.py"
_spec = importlib.util.spec_from_file_location("demo_video", TOOL)
assert _spec and _spec.loader
demo_video = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(demo_video)


class Window:
    """Stands in for a window's process: records what it was given, can be closed by "the operator"."""

    def __init__(self, argv: Sequence[str]) -> None:
        self.argv, self.kind = list(argv), "card" if "lavfi" in argv else "player"
        self.closed_by_operator = False
        self.terminated = False
        self.crashed: int | None = None

    def poll(self) -> int | None:
        return self.crashed if self.crashed is not None else 0 if self.closed_by_operator or self.terminated else None

    def terminate(self) -> None:
        self.terminated = True

    def wait(self, timeout: float | None = None) -> int:
        return 0

    def kill(self) -> None:
        self.terminated = True


class Bench:
    def __init__(self, stale_s: float = 2.0) -> None:
        self.now = 100.0
        self.windows: list[Window] = []
        self.log: list[str] = []
        self.rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.rx.bind(("127.0.0.1", 0))
        self.tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.player = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)  # where the player would listen
        self.player.bind(("127.0.0.1", 0))
        self.player.settimeout(1.0)
        self.viewer = demo_video.Viewer(self.rx, ffplay="ffplay", ffmpeg="ffmpeg", title="t",
                                        fullscreen=False, stale_s=stale_s,
                                        spawn=self._spawn, clock=lambda: self.now, log=self.log.append,
                                        player_port=lambda: int(self.player.getsockname()[1]))
        self.viewer._show_card()

    def _spawn(self, argv: Sequence[str]) -> Window:
        self.windows.append(Window(argv))
        return self.windows[-1]

    def played(self) -> bytes:
        """The next datagram the player was sent."""
        return self.player.recv(4096)

    def send(self, data: bytes) -> bool:
        self.tx.sendto(data, self.rx.getsockname())
        return self.viewer.step()

    def silence(self, seconds: float) -> bool:
        self.now += seconds
        return self.viewer.step()

    @property
    def open(self) -> list[str]:
        return [w.kind for w in self.windows if w.poll() is None]

    def close(self) -> None:
        self.rx.close()
        self.tx.close()
        self.player.close()


@pytest.fixture
def bench() -> Iterator[Bench]:
    b = Bench()
    yield b
    b.close()


def test_card_first_then_the_player_gets_every_datagram(bench: Bench) -> None:
    assert bench.open == ["card"]
    assert bench.send(b"A" * 1316) and bench.send(b"B" * 1316)
    assert bench.open == ["player"]  # the card is gone: never two windows
    assert (bench.played(), bench.played()) == (b"A" * 1316, b"B" * 1316)
    assert f"udp://127.0.0.1:{bench.player.getsockname()[1]}?overrun_nonfatal=1" in bench.windows[-1].argv


def test_a_player_that_takes_nothing_never_holds_up_the_stream(bench: Bench) -> None:
    """The picture froze on 2026-12-15 with the stream still arriving: the hand-off to the player was a
    pipe, the player fell behind and the viewer blocked on it. Datagrams the player does not read are
    dropped; the viewer keeps reading and still sees the stream stop."""
    for _ in range(3000):  # far more than a socket buffer holds; nobody reads bench.player
        assert bench.send(b"x" * 1316)
    assert bench.open == ["player"]
    assert bench.silence(2.1) and bench.open == ["card"]


def test_a_silent_stream_is_replaced_by_the_card_and_comes_back(bench: Bench) -> None:
    bench.send(b"x")
    assert bench.silence(1.9) and bench.open == ["player"]  # shorter than the limit: still the picture
    assert bench.silence(0.2) and bench.open == ["card"]  # a frozen frame is not left on screen
    assert bench.played() == b"x"
    assert bench.send(b"y") and bench.open == ["player"]
    assert bench.played() == b"y" and len(bench.windows) == 4  # a new player: the old one held the stale picture
    assert [line.split(" (")[0] for line in bench.log] == ["NO VIDEO, waiting", "video", "NO VIDEO, waiting", "video"]


def test_a_window_that_ends_is_opened_again_and_closing_it_twice_stops(bench: Bench) -> None:
    """ffmpeg ends with the same code when it fails and when its window is closed (measured 2026-12-16)."""
    bench.send(b"x")
    bench.played()
    bench.windows[-1].closed_by_operator = True
    assert bench.send(b"y") and bench.open == []  # not at once: a player that fails at start must not spin
    assert bench.silence(1.0) and bench.open == ["player"]  # with the stream silent for a moment too
    assert bench.send(b"z") and bench.played() in (b"y", b"z")
    bench.windows[-1].closed_by_operator = True
    assert bench.silence(1.0) is False  # the second time within 5 s: the operator means it


def test_the_card_comes_back_too_and_a_later_end_is_a_new_one(bench: Bench) -> None:
    for _ in range(3):
        bench.windows[-1].closed_by_operator = True
        assert bench.silence(6.0)
        assert bench.open == ["card"]


def test_a_crashing_player_is_always_opened_again_but_never_faster_than_once_a_second(bench: Bench) -> None:
    bench.send(b"x")
    for _ in range(20):  # 2 s of a stream with a player that dies at once
        if bench.viewer._window is not None:
            bench.windows[-1].crashed = -11
        bench.now += 0.1
        assert bench.send(b"x")
    assert 2 <= [w.kind for w in bench.windows].count("player") <= 4
    bench.now += 1.0
    assert bench.send(b"x") and bench.send(b"x") and bench.open == ["player"]


def test_run_closes_its_window_when_stopped(bench: Bench) -> None:
    bench.send(b"x")
    bench.viewer.stopping = True
    bench.viewer.run()
    assert bench.open == []


@pytest.mark.parametrize("argv", [["--port", "80"], ["--stale-seconds", "0"], ["--stale-seconds", "31"],
                                  ["--title", "a'b"], ["--title", "x:y"]])
def test_bad_options_are_refused(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        demo_video.parse(argv)
    assert exc.value.code == 2


def test_commands() -> None:
    player = demo_video.player_argv("ffmpeg", "T", True, 5700)
    # Without these the player shows its first picture seconds late, at every reconnect (7.9 s measured).
    assert player[player.index("-probesize") + 1] == "32768" and player[player.index("-analyzeduration") + 1] == "0"
    assert player[player.index("-i") + 1] == "udp://127.0.0.1:5700?overrun_nonfatal=1" and "nobuffer" in player
    # A window that shows each picture as it is decoded, never at the stream's own clock (ffplay: 0.25-0.5 s later).
    assert player[0] == "ffmpeg" and player[-3:] == ["-f", "sdl2", "T"] and "-window_fullscreen" in player
    assert player[player.index("-vsync") + 1] == "passthrough"
    assert "-window_fullscreen" not in demo_video.player_argv("ffmpeg", "T", False, 5700)
    card = demo_video.card_argv("ffplay", "T", False, font=Path("/nonexistent.ttf"))
    assert card[-1] == "color=c=0x8b0000:s=1280x720:r=5" and "-fs" not in card


def test_a_busy_port_is_refused_before_any_window(tmp_path: Path) -> None:
    held = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    held.bind(("127.0.0.1", 0))
    marker = tmp_path / "started"
    fake = tmp_path / "ffplay"
    fake.write_text(f"#!/bin/sh\ntouch {marker}\nsleep 5\n")
    fake.chmod(0o755)
    try:
        result = subprocess.run([sys.executable, str(TOOL), "--bind", "127.0.0.1", "--port", str(held.getsockname()[1]),
                                 "--ffplay", str(fake), "--ffmpeg", str(fake)],
                                check=False, capture_output=True, text=True, timeout=10)
    finally:
        held.close()
    assert result.returncode == 2 and "cannot listen" in result.stderr
    assert not marker.exists()
