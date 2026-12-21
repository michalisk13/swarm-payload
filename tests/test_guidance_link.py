"""The guidance worker over a real loopback socket against a scripted node (fake_ws.py): the whole path from a
detected frame to the wire, refusals, reconnects and a node that stops reading. Both sides' messages are
checked against the contract's schema. The node's own session code is exercised by the conformance harness
(tools/guidance_harness_app.py), not here."""

from __future__ import annotations

import itertools
import math
import socket
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("jsonschema", reason="the contract's schema needs jsonschema (pyproject extra dev)")
from conftest import CAMERA, FakeClock, make_config
from fake_ws import FakeWsServer, Refusal, ServerConn
from guidance_fakes import LIMITS, acquire, frame, granted, pad, released, state, valid, welcome

from swarm_payload.app import App
from swarm_payload.config import ConfigError
from swarm_payload.guidance_link import GuidanceLink
from swarm_payload.health import Health
from swarm_payload.metrics import Metrics
from swarm_payload.node import TokenSource
from swarm_payload.publisher import NodeContext
from swarm_payload.reports import CameraModel


def wait_for(predicate: Callable[[], bool], timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not predicate():
        assert time.monotonic() < deadline, "condition not met in time"
        time.sleep(0.005)


@pytest.fixture
def server() -> Iterator[FakeWsServer]:
    s = FakeWsServer()
    yield s
    s.close()
    for conn in s.conns:
        for message in conn.messages():
            valid(message, "app")


class Guard:
    ok = True

    def confirmed_at(self, capture_mono_ns: int) -> bool:
        return self.ok


class Rig:
    def __init__(self, server: FakeWsServer, now_ns: Callable[[], int] = time.monotonic_ns,
                 token_file: Path | None = None, camera: bool = True) -> None:
        guidance = {"enabled": True, "max_missed_frames": 3, "confirm_hits": 1, "confirm_window": 1}
        self.cfg = make_config(node={"url": server.url}, guidance=guidance,
                               camera={"width": 1280, "height": 720, "fps": 25},
                               reports={"subjects": {"red": "red", "blue": "blue"}})
        self.health = Health(lambda: now_ns() / 1e9)
        self.context = NodeContext()
        if camera:
            self.context.set(CameraModel.from_api(CAMERA), None)
        self.metrics, self.guard = Metrics(), Guard()
        self.tokens = TokenSource("tok-1", token_file)
        self.link = GuidanceLink(self.cfg, self.tokens, self.context, self.health, self.metrics, now_ns, self.guard)
        self.stop = threading.Event()
        self.thread: threading.Thread | None = None
        self.seq = 0

    def run(self) -> Rig:
        def work() -> None:
            try:
                while not self.stop.is_set():
                    self.link.step()
            finally:
                self.link.close()
        self.thread = threading.Thread(target=work, daemon=True)
        self.thread.start()
        return self

    def end(self) -> None:
        self.stop.set()
        if self.thread is not None:
            self.thread.join(5)
            assert not self.thread.is_alive()

    def show(self, *detections: Any, age_ms: float = 20.0, image: Any = None) -> None:
        self.seq += 1
        now = time.monotonic_ns()
        self.link.show(replace(frame(self.seq, age_ms), image=image), list(detections), True, now, now)

    def counter(self, name: str) -> int:
        return self.health.counters[f"guidance:{name}"]


@pytest.fixture
def rig(server: FakeWsServer) -> Iterator[Rig]:
    r = Rig(server).run()
    yield r
    r.end()


def play(conn: ServerConn, message: dict[str, Any]) -> None:
    conn.send(valid(message, "node"))


def open_stream(server: FakeWsServer, rig: Rig, n: int = 1, **extra: Any) -> ServerConn:
    conn = server.wait_conn(n)
    assert conn.next(kind="hello")["tasks"] == ["target_servo"]
    play(conn, welcome(**extra))
    wait_for(lambda: rig.link.status()["connected"])
    return conn


def lock(conn: ServerConn, rig: Rig, lock_id: str = "L1", request: str = "req-1") -> str:
    play(conn, acquire(request))
    wait_for(lambda: rig.counter("acquire") > 0 and rig.link.session is not None
             and rig.link.session.last_request_id == request)
    rig.show(pad())
    track = str(conn.next(kind="candidate")["track_id"])
    play(conn, granted(track, lock_id))
    wait_for(lambda: rig.link.session is not None and rig.link.session.lock is not None)
    return track


def test_from_hello_to_tracking(server: FakeWsServer, rig: Rig) -> None:
    assert rig.health.has("starting:guidance")
    conn = open_stream(server, rig)
    assert conn.headers["authorization"] == "Bearer tok-1"
    assert conn.headers["sec-websocket-protocol"] == "swarm-guidance.v1"
    assert rig.health.snapshot()["ready"]
    track = lock(conn, rig)
    for i in range(10):
        rig.show(pad(x=640 + i))
        m = conn.next(kind="measurement")
        assert m["visible"] and m["track_id"] == track and m["seq"] == i + 1
    rig.show()
    assert conn.next(kind="measurement")["visible"] is False
    play(conn, state("L1", "tracking"))
    wait_for(lambda: rig.link.status()["node"]["state"] == "tracking" if "node" in rig.link.status() else False)
    play(conn, released())
    wait_for(lambda: rig.counter("released:task-ended") == 1)
    assert conn.next(timeout_s=3, kind="ping")["type"] == "ping"


def test_unconfirmed_gimbal_and_failed_detection_send_nothing(server: FakeWsServer, rig: Rig) -> None:
    conn = open_stream(server, rig)
    lock(conn, rig)
    rig.guard.ok = False
    rig.show(pad())
    rig.guard.ok = True
    rig.link.show(frame(), [], False, 0, 0)  # the detector raised: it did not look
    rig.show(pad())
    assert conn.next(kind="measurement")["seq"] == 1
    assert rig.counter("dropped:gimbal-unconfirmed") == 1 and conn.messages("measurement")[1:] == []


def test_a_blind_camera_sends_silence_not_visible_false(server: FakeWsServer, rig: Rig) -> None:
    # 2026-12-18, flight 3: 2 s of decoder-concealed grey frames were reported as "looked and saw nothing".
    conn = open_stream(server, rig)
    lock(conn, rig)
    for _ in range(3):
        rig.link.show(replace(frame(), blind="grey"), [], True, 0, 0)
    rig.show(pad())
    assert conn.next(kind="measurement")["visible"] is True
    assert conn.messages("measurement")[1:] == [] and rig.counter("dropped:camera-blind:grey") == 3


def test_a_target_pad_on_the_decoders_own_mid_grey_is_measured_though_the_picture_is_flagged(
        server: FakeWsServer, rig: Rig) -> None:
    """Regression (review 2): ground of exactly the concealment's grey flags every frame; a detection on real content
    (the target pad, red) proves the camera sees and the measurement goes out, while one on grey stays silent."""
    np = pytest.importorskip("numpy")
    conn = open_stream(server, rig)
    lock(conn, rig)
    image = np.full((720, 1280, 3), 130, np.uint8)
    image[300:460, 560:720] = (0, 0, 255)
    box = pad(x=641, y=360)
    rig.link.show(replace(frame(100, 20.0), image=image, blind="grey"), [pad(x=100, y=100)], True, 0, 0)  # on grey
    wait_for(lambda: rig.counter("dropped:camera-blind:grey") == 1)
    rig.link.show(replace(frame(101, 20.0), image=image, blind="grey"), [box], True, 0, 0)
    m = conn.next(kind="measurement")
    assert m["visible"] is True
    assert conn.messages("measurement")[1:] == [] and rig.counter("dropped:camera-blind:grey") == 1


def test_stale_frames_never_reach_the_wire_and_readiness_says_why(server: FakeWsServer, rig: Rig) -> None:
    conn = open_stream(server, rig)
    lock(conn, rig)
    # A frame captured before the last one taken is refused as out of order (round 4), so the first stale frame must
    # be captured after the lock's (shown at an age of 20 ms): 128 ms old, it is later once 110 ms have passed. A load
    # only makes this longer.
    time.sleep(0.11)
    for _ in range(10):
        rig.show(pad(), age_ms=128)
        # The worker takes only the newest frame, so a fixed sleep let a loaded machine supersede frames (it failed
        # once with fewer than 5 judged): show the next one when the worker has taken this one, whatever the load.
        wait_for(lambda: rig.link._slot is None)
    wait_for(lambda: rig.health.has("guidance:frame-age"))
    assert conn.messages("measurement") == [] and rig.counter("dropped:superseded") == 0
    wait_for(lambda: rig.counter("dropped:stale") >= 5)
    assert rig.counter("camera-unfit:frame-age") == 1
    conn.close(1012, "node-restart")
    wait_for(lambda: not rig.health.has("guidance:frame-age"))  # those limits were that session's


def test_after_a_restart_a_new_session_starts_without_the_old_lock(server: FakeWsServer, rig: Rig) -> None:
    conn = open_stream(server, rig)
    track = lock(conn, rig)
    conn.close(1012, "node-restart")
    wait_for(lambda: rig.health.has("guidance:node-restarting"))
    rig.show(pad())  # nobody to send it to
    again = open_stream(server, rig, 2)
    assert not rig.health.has("guidance:node-restarting")
    rig.show(pad())
    time.sleep(0.1)
    assert [m["type"] for m in again.messages()] == ["hello"]
    assert lock(again, rig, "L2") != track
    rig.show(pad())
    m = again.next(kind="measurement")
    assert (m["lock_id"], m["seq"]) == ("L2", 1)


def test_a_version_mismatch_is_a_reason_and_is_retried(server: FakeWsServer, rig: Rig) -> None:
    conn = server.wait_conn()
    conn.next(kind="hello")
    play(conn, welcome(version="2.0"))
    wait_for(lambda: rig.health.has("guidance:unsupported-version"))
    assert conn.closed.wait(2) and conn.close_code == 1000
    open_stream(server, rig, 2)
    assert rig.health.snapshot()["ready"]


def test_a_refused_hello_names_the_nodes_code(server: FakeWsServer, rig: Rig) -> None:
    conn = server.wait_conn()
    conn.next(kind="hello")
    play(conn, {"type": "error", "code": "unknown-camera", "detail": "not declared"})
    conn.close(1008, "unknown-camera")
    wait_for(lambda: rig.health.has("guidance:unknown-camera"))


def drive(rig: Rig, clock: FakeClock, server: FakeWsServer, until: int, step_s: float = 0.1) -> list[float]:
    """Step the worker on the controlled clock; the times (s) at which each attempt reached the server."""
    times: list[float] = []
    while len(times) < until:
        before = len(server.attempts)
        rig.link.step()
        if len(server.attempts) > before:
            times.append(clock.seconds())
        clock.advance(step_s)
    return times


def test_backoff_doubles_to_five_seconds_and_honours_retry_after() -> None:
    refusals = [Refusal(503, "node-restarting")] * 5 + [Refusal(429, "too-many-streams", retry_after_s=9)] * 2
    server = FakeWsServer(decide=lambda headers: refusals[min(len(server.attempts), 6)])
    clock = FakeClock()
    rig = Rig(server, clock)
    times = drive(rig, clock, server, 7)
    gaps = [b - a for a, b in itertools.pairwise(times)]
    assert gaps == pytest.approx([0.5, 1.0, 2.0, 4.0, 5.0, 9.0], abs=0.11)
    assert rig.health.has("guidance:too-many-streams") and not rig.health.has("guidance:node-restarting")
    rig.link.close()
    server.close()


def test_a_401_reads_the_token_file_again(tmp_path: Path) -> None:
    refused = Refusal(401, "unauthenticated")
    server = FakeWsServer(decide=lambda h: None if h["authorization"] == "Bearer tok-2" else refused)
    token = tmp_path / "token"
    token.write_text("tok-2")
    token.chmod(0o600)
    rig = Rig(server, token_file=token).run()
    server.wait_conn().next(kind="hello")
    assert [status for _, _, status in server.attempts] == [401, 101]
    rig.end()
    server.close()


def test_nothing_is_opened_without_the_declared_camera(server: FakeWsServer) -> None:
    rig = Rig(server, camera=False).run()
    wait_for(lambda: rig.health.has("guidance:no-camera-model"))
    assert server.attempts == []
    rig.context.set(CameraModel.from_api(CAMERA), None)
    open_stream(server, rig)
    rig.end()


def test_a_node_that_stops_reading_never_holds_up_the_detector(server: FakeWsServer, rig: Rig) -> None:
    conn = open_stream(server, rig)
    lock(conn, rig)
    blocked = threading.Event()

    def stuck(text: str) -> int:
        blocked.set()
        time.sleep(1.0)  # the send a full socket would be
        return len(text)

    assert rig.link.conn is not None
    rig.link.conn.send_text = stuck  # type: ignore[method-assign]
    rig.show(pad())
    assert blocked.wait(2)
    started = time.monotonic()
    for _ in range(200):
        rig.show(pad())
    assert time.monotonic() - started < 0.5
    assert rig.counter("dropped:superseded") >= 199  # one slot: only the newest waits


def test_a_full_socket_drops_measurements_instead_of_queueing_them(server: FakeWsServer) -> None:
    server.listener.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
    rig = Rig(server).run()
    conn = open_stream(server, rig, limits={**LIMITS, "max_rate_hz": 100_000})
    lock(conn, rig)
    over = threading.Event()

    def not_reading(n: int) -> bytes:
        over.wait(10)
        raise ConnectionError

    conn._recv_exact = not_reading  # type: ignore[method-assign]
    for _ in range(1000):
        rig.show(pad())
        time.sleep(0.001)
    # The two kernel buffers take a few (both are small here); every later frame is dropped, not kept.
    assert rig.counter("sent:measurement") < 150
    assert rig.counter("dropped:socket-busy") > 500
    over.set()
    rig.end()


def test_shutdown_releases_the_lock_and_closes_normally(server: FakeWsServer) -> None:
    rig = Rig(server).run()
    conn = open_stream(server, rig)
    lock(conn, rig)
    rig.end()
    assert conn.messages()[-1] == {"type": "release", "lock_id": "L1", "reason": "app-stopping"}
    assert conn.close_code == 1000


def test_config_is_off_by_default_and_checked_whole() -> None:
    assert make_config().guidance.enabled is False
    for bad, message in (({"enable": True}, "unknown key"), ({"association_gate": 0}, "within"),
                         ({"max_missed_frames": 1.5}, "integer"), ({"enabled": "yes"}, "true or false")):
        with pytest.raises(ConfigError, match=message):
            make_config(guidance=bad)
    many = {f"l{i}": f"s{i}" for i in range(33)}
    with pytest.raises(ConfigError, match="at most 32"):
        make_config(guidance={"enabled": True}, reports={"subjects": many})


def test_the_service_runs_it_only_when_configured() -> None:
    off = App(make_config(), token="tok")
    assert off.guidance is None and off.status()["guidance"] is None


def test_the_service_feeds_it_from_the_detector() -> None:
    # The service's other clients share the address: this node answers only the stream's upgrade.
    server = FakeWsServer(decide=lambda h: None if "sec-websocket-key" in h else Refusal(503, "node-restarting"))
    app = App(make_config(node={"url": server.url}, guidance={"enabled": True}), token="tok")
    app.context.set(CameraModel.from_api(CAMERA), None)
    app.start()
    try:
        conn = server.wait_conn()
        assert conn.next(kind="hello")["labels"] == ["red"]
        play(conn, welcome(limits={**LIMITS, "max_frame_age_ms": 1000}))
        play(conn, acquire())
        track = conn.next(kind="candidate")["track_id"]
        play(conn, granted(track))
        seen = [conn.next(kind="measurement") for _ in range(10)]
        assert all(m["visible"] and m["track_id"] == track for m in seen)
        assert app.status()["guidance"]["connected"]
    finally:
        app.shutdown()
        server.close()
    assert conn.messages()[-1]["type"] == "release"


def _picture(pad_at: tuple[int, int] | None) -> Any:
    """A textured 1280 x 720 picture with a patterned red target pad at `pad_at` (or without it)."""
    np = pytest.importorskip("numpy")
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(11)
    img = cv2.resize(rng.integers(60, 190, (72, 128, 3), dtype=np.uint8), (1280, 720), interpolation=cv2.INTER_CUBIC)
    if pad_at is not None:
        x, y = pad_at
        img[y - 40:y + 40, x - 40:x + 40] = (30, 30, 220)
        img[y - 6:y + 6, x - 40:x + 40] = (20, 20, 90)
        img[y - 40:y + 40, x - 6:x + 6] = (20, 20, 90)
    return img


def test_the_template_carries_the_lock_over_a_frame_the_detector_missed_and_only_while_it_is_there(
        server: FakeWsServer, rig: Rig) -> None:
    conn = open_stream(server, rig)
    play(conn, acquire())
    wait_for(lambda: rig.link.session is not None and rig.link.session.last_request_id == "req-1")
    for _ in range(3):  # confirmed after 3 frames (config of this rig: 1), the template is taken from the box
        rig.show(pad(), image=_picture((640, 360)))
    track = str(conn.next(kind="candidate")["track_id"])
    play(conn, granted(track, "L1"))
    wait_for(lambda: rig.link.session is not None and rig.link.session.lock is not None)
    rig.show(pad(), image=_picture((640, 360)))
    wait_for(lambda: any(m["visible"] for m in conn.messages("measurement")))
    time.sleep(0.2)  # let the worker finish what it was given (it takes only the newest frame)
    before = len(conn.messages("measurement"))
    # The detector gives nothing, the target pad is where it was: the template finds it, a measurement is visible.
    rig.show(image=_picture((640, 360)))
    wait_for(lambda: len(conn.messages("measurement")) == before + 1)
    assert conn.messages("measurement")[-1]["visible"] is True and rig.counter("bridge-found") == 1
    assert conn.messages("measurement")[-2]["confidence_pct"] == 90  # the detector's
    assert conn.messages("measurement")[-1]["confidence_pct"] <= 30  # a template find: below any detection
    time.sleep(0.2)
    # The detector gives nothing and the target pad is gone from the picture: nothing is invented.
    rig.show(image=_picture(None))
    wait_for(lambda: len(conn.messages("measurement")) == before + 2)
    assert conn.messages("measurement")[-1]["visible"] is False and rig.counter("bridge-found") == 1


class _Ref:
    """The session as the appearance code sees it: which tracks are compared with, and what was just taken."""

    def __init__(self, ids: list[str], track_id: str, box: tuple[float, float, float, float],
                 expected: tuple[str, float, float, float, float] | None = None) -> None:
        self.ids, self.track = ids, SimpleNamespace(id=track_id, parent=None)
        self.taken = SimpleNamespace(visual=False, box_px=box)
        self.expected = expected
        self.holds = True

    def tracking(self) -> bool:
        return self.holds

    def reference_ids(self) -> list[str]:
        return self.ids

    def expected_px(self, *_: Any) -> tuple[str, float, float, float, float] | None:
        return self.expected


def test_the_lost_locks_template_outlives_the_newer_ones_while_its_prior_is_alive(server: FakeWsServer,
                                                                               rig: Rig) -> None:
    """Review 2: the bank dropped the oldest template, which was the lost lock's, after six newer tracks."""
    pytest.importorskip("cv2")
    grey = _picture((640, 360))[:, :, 0]
    box = (600.0, 320.0, 680.0, 400.0)
    rig.link._learn(_Ref(["lost-lock"], "lost-lock", box), grey)  # type: ignore[arg-type]
    for i in range(8):
        rig.link._learn(_Ref(["lost-lock"], f"false-{i}", box), grey)  # type: ignore[arg-type]
    assert "lost-lock" in rig.link._bank and len(rig.link._bank) == 6


def test_the_template_is_looked_for_where_the_picture_moved_the_target_not_where_it_was(server: FakeWsServer,
                                                                                    rig: Rig) -> None:
    """Review 2: the bridge searched at the track's place of the last frame; a turn of 100 px put the target outside
    its 0.75 box radius."""
    pytest.importorskip("cv2")
    from swarm_payload.egomotion import EgoResult  # noqa: PLC0415

    rig.link._learn(_Ref(["t"], "t", (600.0, 320.0, 680.0, 400.0)), _picture((640, 360))[:, :, 0])  # type: ignore[arg-type]
    moved = _picture((740, 360))  # the camera turned: the target pad is 100 px to the right
    grey = moved[:, :, 0]
    session = _Ref(["t"], "t", (0, 0, 1, 1), ("red", 640.0, 360.0, 80.0, 80.0))
    frame_now = replace(frame(1), width=1280, height=720)
    shift = EgoResult((1.0, 0.0, 100.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0), 50, 40)
    _, without = rig.link._bridge(session, frame_now, grey, [])  # type: ignore[arg-type]
    _, with_ego = rig.link._bridge(session, frame_now, grey, [], shift)  # type: ignore[arg-type]
    assert without is None and with_ego is not None
    assert abs((with_ego.x_min + with_ego.x_max) / 2 - 740) < 3


def test_the_first_frame_and_a_failed_measure_give_a_result_without_a_matrix_so_tracks_widen(
        server: FakeWsServer, rig: Rig) -> None:
    pytest.importorskip("cv2")

    class NoResult:
        def __call__(self, image: Any, exclude: Any) -> None:
            return None

        def reset(self) -> None:
            pass

    class Raises(NoResult):
        def __call__(self, image: Any, exclude: Any) -> None:
            raise RuntimeError("cv2.error")

    session = Session_stub = _Ref([], "t", (0, 0, 1, 1))
    session.exclude_box = lambda w: None  # type: ignore[attr-defined]
    image = _picture(None)
    for ego in (NoResult(), Raises()):
        rig.link._ego = ego  # type: ignore[assignment]
        result = rig.link._measure_ego(replace(frame(1), image=image), Session_stub)  # type: ignore[arg-type]
        assert result is not None and result.h is None


def test_a_run_of_template_finds_is_logged_at_both_ends(server: FakeWsServer, rig: Rig,
                                                         caplog: pytest.LogCaptureFixture) -> None:
    """Review 2 (e): the measurement carries no mark for a find (backlog C9), so the run is on record."""
    session = _Ref([], "t", (0, 0, 1, 1))
    session.lock = None  # type: ignore[attr-defined]
    with caplog.at_level("INFO"):
        for i, found in enumerate([False, True, True, True, False, False]):
            rig.link._bridge_run_note(session, found, i * 40_000_000)  # type: ignore[arg-type]
    text = " ".join(r.getMessage() + str(getattr(r, "fields", "")) + str(r.__dict__) for r in caplog.records)
    assert text.count("guidance-bridge-start") >= 1 and text.count("guidance-bridge-end") >= 1
    assert "'frames': 3" in text or "frames=3" in text or '"frames": 3' in text


def test_no_track_no_picture_motion_is_measured(server: FakeWsServer, rig: Rig) -> None:
    """Review 2 (c): the 11 to 15 ms of picture motion were spent on every frame, with no track to carry."""
    pytest.importorskip("cv2")
    calls: list[int] = []

    class Counting:
        def __call__(self, image: Any, exclude: Any) -> None:
            calls.append(1)

        def reset(self) -> None:
            calls.append(0)

    rig.link._ego = Counting()  # type: ignore[assignment]
    session = _Ref([], "t", (0, 0, 1, 1))
    session.exclude_box = lambda w: None  # type: ignore[attr-defined]
    session.holds = False
    assert rig.link._measure_ego(replace(frame(1), image=_picture(None)), session) is None  # type: ignore[arg-type]
    assert calls == [0]  # only the chain was dropped
    session.holds = True
    rig.link._measure_ego(replace(frame(2), image=_picture(None)), session)  # type: ignore[arg-type]
    assert calls == [0, 1]


def _world() -> Any:
    """A 2200 x 720 textured ground with two red target pads of different patterns: A (the one locked) at x 900 and a
    second red object B 120 px to its right (inside the association gate)."""
    np = pytest.importorskip("numpy")
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(21)
    world = cv2.resize(rng.integers(60, 190, (72, 220, 3), dtype=np.uint8), (2200, 720), interpolation=cv2.INTER_CUBIC)
    for cx, seed in ((900, 1), (1020, 2)):
        pat = np.random.default_rng(seed).integers(0, 90, (8, 8, 1), dtype=np.uint8)
        pad_img = np.repeat(cv2.resize(pat, (80, 80), interpolation=cv2.INTER_NEAREST)[:, :, None], 3, axis=2)
        pad_img[:, :, 2] = 190 + pad_img[:, :, 2] // 3  # red
        world[320:400, cx - 40:cx + 40] = pad_img
    return world


def test_pixels_through_a_turn_a_missed_stretch_and_a_blind_spell_keep_the_lock_on_its_own_target_pad(
        server: FakeWsServer) -> None:
    """The replay gate with real pixels (review 2): the link's A1 (picture motion) and A2 (appearance) run on a
    synthetic flight: a lock on target pad A with a second red object B 120 px away, a turn of 10 px a frame, 0.8 s
    in which the detector sees only B, and a 1 s blind spell. Every visible measurement is A's, to 0.03 rad;
    the check is able to fail: B is 0.15 rad from A, five times the tolerance."""
    np = pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    from swarm_payload.model import Frame  # noqa: PLC0415

    clock = FakeClock()
    rig = Rig(server, clock).run()
    try:
        conn = open_stream(server, rig)
        world = _world()
        seq = [0]
        results: list[tuple[int, dict[str, Any]]] = []

        def step(cam: int, boxes: list[Any], blind: str | None = None, concealed: bool = False) -> None:
            clock.advance(0.04)
            seq[0] += 1
            image = np.full((720, 1280, 3), 130, np.uint8) if concealed else world[:, cam:cam + 1280].copy()
            f = Frame(seq[0], clock() - 20_000_000, clock(), "arrival", 1280, 720, image, 0, 500, blind)
            before = len(conn.messages("measurement"))
            rig.link.show(f, boxes, True, clock(), clock())
            if blind is not None:
                wait_for(lambda: rig.counter(f"dropped:camera-blind:{blind}") >= 1)
                return
            if rig.link.session is not None and rig.link.session.lock is None:
                time.sleep(0.15)  # the candidate is being answered
                return
            wait_for(lambda: len(conn.messages("measurement")) == before + 1)
            m = conn.messages("measurement")[-1]
            results.append((cam, m))

        def pads(cam: int, a: bool = True) -> list[Any]:
            return ([pad(x=900 - cam, y=360)] if a else []) + [pad(x=1020 - cam, y=360)]

        play(conn, acquire())
        wait_for(lambda: rig.link.session is not None and rig.link.session.last_request_id == "req-1")
        for _ in range(3):
            step(0, [pad(x=900, y=360)])  # only A in view at first: it is the one proposed
        track = str(conn.next(kind="candidate")["track_id"])
        play(conn, granted(track, "L1"))
        wait_for(lambda: rig.link.session is not None and rig.link.session.lock is not None)
        cam = 0
        for _ in range(20):
            step(cam, pads(cam))
        for _ in range(30):  # the turn
            cam += 10
            step(cam, pads(cam))
        for _ in range(20):  # 0.8 s with the detector seeing only B
            cam += 10
            step(cam, pads(cam, a=False))
        for _ in range(25):  # blind: the stream's own concealed frames, nothing is sent
            step(cam, [], blind="grey", concealed=True)
        for _ in range(20):
            cam += 10
            step(cam, pads(cam))
        visible = [(c, m) for c, m in results if m["visible"]]
        assert len(visible) > 60 and {m["track_id"] for _, m in visible} == {track}
        for c, m in visible:
            truth_a = math.atan((900 - c - 640) / 640)
            assert abs(m["angle_x_rad"] - truth_a) < 0.03, (c, m["angle_x_rad"], truth_a)
        assert abs(math.atan((1020 - 640) / 640) - math.atan((900 - 640) / 640)) > 0.14  # B: five times the tolerance
        assert rig.counter("track-lost") == 0
    finally:
        rig.end()


def test_an_overrunning_motion_measure_is_counted_and_gives_a_result_without_a_matrix(server: FakeWsServer,
                                                                                  rig: Rig) -> None:
    pytest.importorskip("cv2")
    from swarm_payload.egomotion import EgoResult  # noqa: PLC0415

    class Slow:
        def __call__(self, image: Any, exclude: Any) -> EgoResult:
            return EgoResult(None, overrun=True)

        def reset(self) -> None:
            pass

    rig.link._ego = Slow()  # type: ignore[assignment]
    session = _Ref([], "t", (0, 0, 1, 1))
    session.exclude_box = lambda w: None  # type: ignore[attr-defined]
    result = rig.link._measure_ego(replace(frame(1), image=_picture(None)), session)  # type: ignore[arg-type]
    assert result is not None and result.h is None and rig.counter("ego-motion-overrun") == 1
    assert rig.cfg.guidance.opencv_threads == 1


def test_the_link_sets_opencv_to_the_configured_thread_count(server: FakeWsServer) -> None:
    cv2 = pytest.importorskip("cv2")
    cv2.setNumThreads(4)
    Rig(server)  # builds the link: default opencv_threads is 1
    assert cv2.getNumThreads() == 1


def test_the_ground_gate_without_a_motion_measure_that_can_run_is_a_readiness_reason(
        server: FakeWsServer, monkeypatch: pytest.MonkeyPatch) -> None:
    """The configuration refuses the gate with `ego_motion: false`; what it cannot see is a measure that is asked for
    and cannot be imported (no OpenCV). The gate then answers `unavailable` every time (tests/test_groundgate.py), and
    readiness says for the whole run that a configured check is not working."""
    import sys  # noqa: PLC0415

    monkeypatch.setitem(sys.modules, "swarm_payload.egomotion", None)  # `from .egomotion import ...` raises ImportError
    cfg = make_config(node={"url": server.url}, guidance={"enabled": True, "ground_gate": {"enabled": True}})
    health = Health(time.monotonic)
    link = GuidanceLink(cfg, TokenSource("tok-1", None), NodeContext(), health, Metrics(), time.monotonic_ns)
    try:
        assert link._ego is None and health.has("guidance:ground-gate-no-motion-measure")
        assert health.counters["guidance:ego-motion-unavailable"] == 1
        plain = Health(time.monotonic)
        off = make_config(node={"url": server.url}, guidance={"enabled": True})
        other = GuidanceLink(off, TokenSource("tok-1", None), NodeContext(), plain, Metrics(), time.monotonic_ns)
        other.close()
        assert not plain.has("guidance:ground-gate-no-motion-measure")  # only with the gate on
    finally:
        link.close()


def _compare_rig(subjects: list[str], sleep_s: float = 0.0,
                 budget_frac: float = 0.3) -> tuple[Any, Any, Any, list[str], list[Any]]:
    """A link's `_compare` over boxes of the given subjects (detector order), the followed one at x 1000, with
    `guidance.compare_budget_frac` at `budget_frac`."""
    import swarm_payload.guidance_link as gl  # noqa: PLC0415

    seen: list[Any] = []
    counts: list[str] = []

    class Ref:
        def similarity(self, grey: Any, box: Any, expected: Any, **_: Any) -> float:
            seen.append(box)
            time.sleep(sleep_s)  # a stranger: 3 to 6 ms median on the laptop (README), more on a Pi
            return 0.2

    boxes = [(100.0 * i, 10.0, 100.0 * i + 50, 60.0) for i in range(len(subjects) - 1)] + [(1000.0, 10.0, 1050.0, 60.0)]
    targets = tuple(SimpleNamespace(box_px=b, subject=sub, similarity=None, visual=False, uncompared=False)
                    for b, sub in zip(boxes, subjects, strict=True))
    obs = SimpleNamespace(targets=targets, frame_width_px=1280)
    session = SimpleNamespace(reference_size_px=lambda w: (50.0, 50.0), reference_subject=lambda: "red",
                              exclude_box=lambda w: (1000.0, 10.0, 1050.0, 60.0))
    me = SimpleNamespace(_reference=lambda s: Ref(), _count=counts.append, _order=gl.GuidanceLink._order,
                         cfg=SimpleNamespace(camera=SimpleNamespace(width=1280, fps=25.0),
                                             guidance=SimpleNamespace(compare_budget_frac=budget_frac)))
    return gl, me, (obs, session), counts, seen


def test_the_followed_colour_is_compared_nearest_first_and_a_box_left_over_is_marked_not_proven(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """Round 5: the budget ran in detector order and boxes of other colours spent it, so the box nearest the target
    went uncompared (and was then taken, as 'no similarity' passed the appearance check)."""
    # Budget 0: spent as soon as one box has been compared (>= 0).
    gl, me, (obs, session), counts, seen = _compare_rig(["blue", "blue", "red", "red", "red", "red"], sleep_s=0.004,
                                                        budget_frac=0.0)
    monkeypatch.setattr(gl, "replace", lambda o, **kw: SimpleNamespace(**{**o.__dict__, **kw}))
    monkeypatch.setattr(gl, "COMPARE_CAP", 6)
    out = gl.GuidanceLink._compare(me, obs, session, None, None)
    nearest = out.targets[-1]
    assert nearest.similarity == 0.2 and not nearest.uncompared  # the nearest red box was compared first
    assert [t.uncompared for t in out.targets] == [False, False, True, True, True, False]  # the other reds: not proven
    assert out.targets[0].similarity is None and not out.targets[0].uncompared  # blue: never compared, nothing owed
    assert counts == ["appearance-skipped"] * 3 and len(seen) == 1


def _raise_once(target: Any, name: str, error: Exception) -> None:
    """The next call of `target.name` raises `error`; the calls after it are the real ones again."""
    real = getattr(target, name)

    def once(*args: Any, **kwargs: Any) -> Any:
        setattr(target, name, real)
        raise error

    setattr(target, name, once)


def _taken_frames(rig: Rig) -> list[int]:
    """Wraps the worker's `_take`: the returned one-item list counts the frames it has finished, sent or not."""
    taken, real_take = [0], rig.link._take

    def counted_take(*args: Any) -> None:
        try:
            real_take(*args)
        finally:
            taken[0] += 1

    rig.link._take = counted_take  # type: ignore[method-assign]
    return taken


def _inject(rig: Rig, session: Any, stage: str, boom: Exception) -> None:
    """The next frame fails in `stage`, once."""
    if stage == "stamp":
        rig.link.stamp = lambda capture_ns: (True, None)
        _raise_once(rig.link, "stamp", boom)
    elif stage == "ground":
        rig.link.cfg = replace(rig.cfg, guidance=replace(rig.cfg.guidance, ground_gate=replace(
            rig.cfg.guidance.ground_gate, enabled=True)))
        _raise_once(rig.link, "_ground", boom)
    elif stage == "session":
        _raise_once(session, "on_frame", boom)
    elif stage == "send":
        real = session.on_frame

        def unencodable(obs: Any, now_ns: int, clock: Any = None) -> list[dict[str, Any]]:
            session.on_frame = real
            return [{**m, "angle_x_rad": float("nan")} for m in real(obs, now_ns, clock)]  # json refuses NaN

        session.on_frame = unencodable
    elif stage == "compare":
        # The comparison itself runs only when the session asks (one pad under a fresh lock: never); its preparation,
        # in the same stage, runs on every frame. The comparison's own failure: test_a_deferred_comparison_...
        _raise_once(rig.link, "_deferred_compare", boom)
    else:
        _raise_once(rig.link, f"_{stage}", boom)


@pytest.mark.parametrize("stage", ["bridge", "compare", "stamp", "ground", "session", "send", "learn"])
def test_a_stage_that_raises_costs_that_one_frame_and_the_lock_goes_on(
        server: FakeWsServer, rig: Rig, stage: str, caplog: pytest.LogCaptureFixture) -> None:
    """Review of 2026-12-20: an exception in a frame's work left the link's `step` and reached the app's worker loop,
    which waits 1 s (doubling to 30 s) before stepping again: seconds of silence under a lock for one bad frame.
    (This rig's loop has no such handler: before the fix its thread died here.) Now the frame is dropped at the link,
    nothing of it is sent, the next frame is measured at once under the same lock and track, the connection is the
    same one, and the fault is counted, logged once with its context, in the status and in readiness."""
    pytest.importorskip("cv2")
    conn = open_stream(server, rig)
    picture = _picture((640, 360))
    play(conn, acquire())
    wait_for(lambda: rig.link.session is not None and rig.link.session.last_request_id == "req-1")
    rig.show(pad(), image=picture)
    track = str(conn.next(kind="candidate")["track_id"])
    play(conn, granted(track, "L1"))
    wait_for(lambda: rig.link.session is not None and rig.link.session.lock is not None)
    session = rig.link.session
    assert session is not None
    taken = _taken_frames(rig)

    def measured() -> dict[str, Any] | None:
        """One frame through the worker: the measurement it sent, or None when it sent none."""
        before, sent, done = len(conn.messages("measurement")), rig.counter("sent:measurement"), taken[0]
        rig.show(pad(), image=picture)
        wait_for(lambda: taken[0] == done + 1)
        if rig.counter("sent:measurement") == sent:  # counted by the worker before `_take` returns
            return None
        wait_for(lambda: len(conn.messages("measurement")) == before + 1)  # ... and it reaches the node
        return conn.messages("measurement")[-1]

    first = measured()
    assert first is not None and first["visible"] and first["seq"] == 1
    _inject(rig, session, stage, RuntimeError("injected"))
    with caplog.at_level("ERROR", logger="swarm_payload.guidance"):
        bad = measured()
        after = measured()
    assert rig.thread is not None and rig.thread.is_alive()
    assert rig.counter(f"frame-error:{stage}") == 1
    if stage == "learn":
        assert bad is not None and bad["visible"]  # the frame was through and sent: only the template missed it
        assert rig.counter("dropped:frame-error") == 0
    else:
        assert bad is None and rig.counter("dropped:frame-error") == 1  # silence for the frame, never a wrong word
    assert after is not None and after["visible"] and after["track_id"] == track and after["lock_id"] == "L1"
    assert rig.link.session is session and session.lock is not None and rig.counter("connect-attempts") == 1
    assert not rig.health.has("worker:guidance")
    assert rig.health.has("guidance:frame-error") and not rig.health.snapshot()["ready"]
    kind = "ValueError" if stage == "send" else "RuntimeError"
    assert rig.link.status()["frame_errors"] == {f"{stage}:{kind}": 1}
    logged = [r for r in caplog.records if r.getMessage() == "guidance-frame-error"]
    assert len(logged) == 1 and logged[0].exc_info is not None
    fields = logged[0].fields  # type: ignore[attr-defined]
    assert fields["stage"] == stage and fields["error"] == kind and fields["lock"] == "L1" and fields["track"] == track


def test_a_repeated_frame_error_is_logged_once_counted_each_time_and_readiness_recovers_after_a_clean_window(
        server: FakeWsServer, rig: Rig, caplog: pytest.LogCaptureFixture) -> None:
    import swarm_payload.guidance_link as gl  # noqa: PLC0415

    conn = open_stream(server, rig)
    lock(conn, rig)
    session = rig.link.session
    assert session is not None
    taken = _taken_frames(rig)

    def one() -> None:
        done = taken[0]
        rig.show(pad())
        wait_for(lambda: taken[0] == done + 1)

    with caplog.at_level("ERROR", logger="swarm_payload.guidance"):
        for _ in range(3):
            _raise_once(session, "on_frame", KeyError("injected"))
            one()
    assert rig.counter("frame-error:session") == 3 and rig.link.status()["frame_errors"] == {"session:KeyError": 3}
    assert sum(1 for r in caplog.records if r.getMessage() == "guidance-frame-error") == 1  # once per kind
    assert rig.health.has("guidance:frame-error")
    for _ in range(gl.FIT_WINDOW - 1):
        one()
    assert rig.health.has("guidance:frame-error")  # not yet: a whole window of frames must go through
    one()
    assert not rig.health.has("guidance:frame-error") and rig.health.snapshot()["ready"]
    assert rig.link.status()["frame_errors"] == {"session:KeyError": 3}  # the record stays


CONFIG_FILE = """
node: {{url: "{url}", token_file: /nonexistent/token}}
camera: {{backend: synthetic, camera_id: front, width: 1280, height: 720, fps: 25}}
detector: {{backend: mock, mock: {{label: red}}}}
reports: {{subjects: {{red: red}}}}
status: {{path: null}}
guidance: {{enabled: true, max_missed_frames: 3, confirm_hits: 1, confirm_window: 1{more}}}
"""


@pytest.mark.parametrize(("more", "similarity", "ratio", "taken"), [
    ("", 0.45, 2.5, False),  # the defaults: a box 2.67 times narrower is not the target found again
    (", reacquire_min_similarity: 0.7, size_ratio_max: 4.0", 0.7, 4.0, True),
])
def test_the_files_identity_settings_reach_the_session_and_decide_a_re_acquisition(
        server: FakeWsServer, tmp_path: Path, more: str, similarity: float, ratio: float, taken: bool) -> None:
    """Review of 2026-12-20: `guidance.reacquire_min_similarity` was read from the file and never given to the
    session (it kept 0.45 whatever the file said), and the size ratio was no setting at all."""
    from swarm_payload.config import load  # noqa: PLC0415

    path = tmp_path / "config.yaml"
    path.write_text(CONFIG_FILE.format(url=server.url, more=more), encoding="utf-8")
    rig = Rig(server)
    rig.cfg = rig.link.cfg = load(path)
    rig.run()
    try:
        conn = open_stream(server, rig)
        assert rig.link.session is not None
        assert rig.link.session.reacquire_min_similarity == similarity and rig.link.session.size_ratio_max == ratio
        track = lock(conn, rig)  # an 80 px box
        rig.show(pad())
        wait_for(lambda: any(m["visible"] for m in conn.messages("measurement")))
        time.sleep(0.45)  # past the velocity horizon: the next box is a re-acquisition
        before = len(conn.messages("measurement"))
        rig.show(pad(size=30))  # the same place, 2.67 times narrower
        wait_for(lambda: len(conn.messages("measurement")) == before + 1)
        m = conn.messages("measurement")[-1]
        assert m["visible"] is taken and rig.counter("identity-refused:size") == (0 if taken else 1)
        assert not taken or m["track_id"] == track
    finally:
        rig.end()


def _two_target_pads(a: tuple[int, int], b: tuple[int, int] | None) -> Any:
    """`_picture` with the target pad at `a` and, when given, a second red one at `b`."""
    img = _picture(a)
    if b is not None:
        x, y = b
        img[y - 40:y + 40, x - 40:x + 40] = (30, 30, 220)
        img[y - 6:y + 6, x - 40:x + 40] = (20, 20, 90)
        img[y - 40:y + 40, x - 6:x + 6] = (20, 20, 90)
    return img


def test_the_observation_carries_the_frames_width_and_the_nearest_box_is_nearest_in_pixels() -> None:
    """Review of 2026-12-20: `Observation.frame_width` was set only together with a motion measure and only AFTER the
    comparison, so `_order` asked for the expected place at a width of 1 (frame widths) and measured the boxes'
    pixels against it: "nearest first" was "nearest the picture's top-left corner"."""
    import swarm_payload.guidance as g  # noqa: PLC0415
    from swarm_payload.guidance import Target, observe  # noqa: PLC0415
    from swarm_payload.track import Motion, Track  # noqa: PLC0415

    model = CameraModel.from_api(CAMERA)
    obs = observe(frame(1), [pad(x=905, y=503, confidence=0.9), pad(x=300, y=200, confidence=0.6)], model,
                  {"red": "red"})
    assert obs.frame_width_px == 1280  # the frame's own, with no motion measure anywhere
    first = Target("red", 90, 0, 0.0, 0.0, 0.05, 0.05, 900 / 1280, 500 / 1280, width=80 / 1280, height=80 / 1280)
    session = SimpleNamespace(reference_subject=lambda: "red", track=Track("trk-1", first, Motion()),
                              _prior=lambda: None)
    session.exclude_box = lambda width_px: g.Session.exclude_box(session, width_px)  # type: ignore[arg-type]
    order = GuidanceLink._order(obs, session)  # type: ignore[arg-type]
    assert [obs.targets[i].box_px for i in order] == [(865.0, 463.0, 945.0, 543.0), (260.0, 160.0, 340.0, 240.0)]
    with pytest.raises(ValueError, match="width in pixels"):
        g.Session.exclude_box(session, 0)  # type: ignore[arg-type]  # a missing width is an error, never a default


def test_with_a_second_box_of_its_colour_in_the_picture_the_target_pad_is_still_the_one_compared_and_taken(
        server: FakeWsServer, rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    """Through the worker's own `_frame`, with real pictures and the real template. The locked target pad is at
    (900, 500); a second red box (drone 1's leg band, a red roof) is at (300, 200), nearer the top-left corner. The
    time budget is spent after the first comparison, as on a loaded Pi, so only "the nearest" box is compared. After
    0.45 s without a frame the target pad's return is a re-acquisition, which needs identity proven.

    Fails before the fix: the far box was compared as "the nearest", the target pad was left `uncompared` and refused
    (`identity-refused:uncompared`), and the lock got `visible: false` with its own target pad in full view."""
    pytest.importorskip("cv2")
    rig.link.cfg = replace(rig.cfg, guidance=replace(rig.cfg.guidance, compare_budget_frac=0.0))
    conn = open_stream(server, rig)
    play(conn, acquire())
    wait_for(lambda: rig.link.session is not None and rig.link.session.last_request_id == "req-1")
    for _ in range(3):
        rig.show(pad(x=900, y=500), image=_two_target_pads((900, 500), None))
    track = str(conn.next(kind="candidate")["track_id"])
    play(conn, granted(track, "L1"))
    wait_for(lambda: rig.link.session is not None and rig.link.session.lock is not None)
    rig.show(pad(x=900, y=500), image=_two_target_pads((900, 500), None))
    wait_for(lambda: any(m["visible"] for m in conn.messages("measurement")))
    time.sleep(0.45)  # past the velocity horizon (0.3 s) without a frame
    before = len(conn.messages("measurement"))
    rig.show(pad(x=300, y=200, confidence=0.95), pad(x=900, y=500, confidence=0.6),
             image=_two_target_pads((900, 500), (300, 200)))
    wait_for(lambda: len(conn.messages("measurement")) == before + 1)
    m = conn.messages("measurement")[-1]
    assert m["visible"] is True and m["track_id"] == track
    assert abs(m["angle_x_rad"] - math.atan((900 - 640) / 640)) < 0.01  # the target pad, not the other box
    assert rig.counter("identity-refused:uncompared") == 0
    assert rig.counter("appearance-skipped") == 1  # the other box: left over, not proven, and not taken


def test_a_cap_marks_the_boxes_beyond_it_not_proven(monkeypatch: pytest.MonkeyPatch) -> None:
    gl, me, (obs, session), _, seen = _compare_rig(["red"] * 12, budget_frac=1.0)  # 40 ms: only the cap binds
    monkeypatch.setattr(gl, "replace", lambda o, **kw: SimpleNamespace(**{**o.__dict__, **kw}))
    out = gl.GuidanceLink._compare(me, obs, session, None, None)
    assert len(seen) == gl.COMPARE_CAP and sum(t.uncompared for t in out.targets) == 12 - gl.COMPARE_CAP
    assert out.targets[-1].similarity == 0.2  # the nearest one is among those compared


def test_a_locked_frame_with_a_far_second_box_sends_without_a_comparison_and_times_every_stage(
        server: FakeWsServer, rig: Rig) -> None:
    """Flight r000275 (2026-12-21): under the lock two red boxes per frame, the hand-off 25..31 ms mean (14 before).
    Now a frame in which nothing is ambiguous (the second box far outside the gate) is sent without the comparison,
    with the same measurement, and the status's metrics say where each frame's time went."""
    pytest.importorskip("cv2")
    conn = open_stream(server, rig)
    play(conn, acquire())
    wait_for(lambda: rig.link.session is not None and rig.link.session.last_request_id == "req-1")
    for _ in range(3):
        rig.show(pad(x=900, y=500), image=_two_target_pads((900, 500), None))
    track = str(conn.next(kind="candidate")["track_id"])
    play(conn, granted(track, "L1"))
    wait_for(lambda: rig.link.session is not None and rig.link.session.lock is not None)
    calls: list[int] = []
    real = rig.link._compare

    def counted(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return real(*args, **kwargs)

    rig.link._compare = counted  # type: ignore[method-assign]
    for i in range(4):
        before = len(conn.messages("measurement"))
        rig.show(pad(x=900 + i, y=500), pad(x=300, y=200, confidence=0.95),
                 image=_two_target_pads((900 + i, 500), (300, 200)))
        wait_for(lambda b=before: len(conn.messages("measurement")) == b + 1)  # type: ignore[misc]
        m = conn.messages("measurement")[-1]
        assert m["visible"] and m["track_id"] == track
        assert abs(m["angle_x_rad"] - math.atan((900 + i - 640) / 640)) < 0.01  # the target pad, not the other box
    assert calls == [] and rig.counter("appearance-unneeded") >= 4
    metrics = rig.metrics.snapshot()
    stages = {f"guidance_stage_{s}_ms" for s in ("grey", "motion", "bridge", "observe", "prepare", "session", "send",
                                                 "learn")}
    assert stages | {"guidance_handoff_ms", "guidance_wait_ms"} <= set(metrics)
    assert "guidance_stage_compare_ms" not in metrics  # never ran
    assert metrics["guidance_handoff_ms"]["n"] >= 4


def test_a_deferred_comparison_runs_once_and_a_failure_in_it_is_the_compare_stages(rig: Rig) -> None:
    """The comparison runs on the session's first question and is kept for the rest of the frame; when it raises
    (inside the session's step) the frame's error is counted against `compare`, as when it ran up front."""
    pytest.importorskip("cv2")
    from swarm_payload.guidance import observe  # noqa: PLC0415

    link = rig.link
    obs = observe(frame(), [pad(x=900, y=500), pad(x=300, y=200)], CameraModel.from_api(CAMERA),
                  rig.cfg.reports.subjects)
    session = SimpleNamespace(reference_ids=lambda: ["trk-1"], reference_subject=lambda: "red",
                              exclude_box=lambda w: (860.0, 460.0, 940.0, 540.0),
                              reference_size_px=lambda w: (80.0, 80.0))

    class Ref:
        def similarity(self, grey: Any, box: Any, expected: Any, **_: Any) -> float:
            return 0.8

    link._bank = {"trk-1": Ref()}
    spent: list[float] = []
    out = link._deferred_compare(obs, session, object(), None, None, spent)  # type: ignore[arg-type]
    assert out.appearance is not None and spent == []  # nothing compared yet
    first = out.appearance()
    assert out.appearance() is first and len(spent) == 1  # once per frame
    assert [t.similarity for t in first] == [0.8, 0.8]
    link._stage = "session"
    out = link._deferred_compare(obs, session, object(), None, None, [])  # type: ignore[arg-type]
    _raise_once(link, "_compare", RuntimeError("injected"))
    link._stage = "session"
    assert out.appearance is not None
    with pytest.raises(RuntimeError):
        out.appearance()
    assert link._stage == "compare"


def test_each_picture_under_a_lock_leaves_a_hand_off_line_for_the_detection_log(server: FakeWsServer) -> None:
    """`gh` lines (detectionlog.py): what became of each picture under a lock and where its time went, so a hold can
    be told apart afterwards (gimbal gate, stale, sent)."""
    lines: list[dict[str, Any]] = []
    rig = Rig(server)
    rig.link.trace = lines.append
    rig.run()
    try:
        conn = open_stream(server, rig)
        rig.show(pad())  # no lock, no acquire: nothing traced
        time.sleep(0.1)
        assert lines == []
        lock(conn, rig)
        rig.show(pad())
        wait_for(lambda: any(line.get("sent") == "measurement" for line in lines))
        sent = next(line for line in lines if line.get("sent") == "measurement")
        assert sent["t"] == "gh" and sent["seq"] == rig.seq and 0 <= sent["age_ms"] < 100
        assert sent["sent_mono_ns"] >= sent["c"] and sent["handoff_ms"] >= 0 and sent["wait_ms"] >= 0
        assert {"grey", "motion", "bridge", "observe", "prepare", "session", "send"} <= set(sent["ms"])
        rig.guard.ok = False
        rig.show(pad())
        wait_for(lambda: lines[-1].get("drop") == ["gimbal-unconfirmed"])
        assert lines[-1]["seq"] == rig.seq and "ms" not in lines[-1]
        rig.guard.ok = True
        time.sleep(0.2)  # so that the older picture is still captured after the last one
        rig.show(pad(), age_ms=150.0)  # the contract fakes' limit is 100 ms
        wait_for(lambda: lines[-1].get("seq") == rig.seq and "drop" in lines[-1])
        assert lines[-1]["drop"] == ["stale"] and "sent" not in lines[-1]
    finally:
        rig.end()


def test_a_picture_superseded_while_another_is_worked_on_never_marks_the_one_being_sent(
        server: FakeWsServer) -> None:
    """Review of release/2026-12-22: `dropped:superseded` is counted on the detector's thread, while the worker
    has another picture's `gh` line open. The drop belongs to the superseded picture's own line; the picture
    being worked on and sent must not carry it, and no line may change after it was handed to the log (its
    writer thread serialises it: a dict growing under it raises and ends the detection log)."""
    import json  # noqa: PLC0415

    handed: list[tuple[dict[str, Any], str]] = []
    rig = Rig(server)
    rig.link.trace = lambda line: handed.append((line, json.dumps(line, sort_keys=True)))
    worked: list[int] = []
    real = rig.link._frame

    def frame_with_a_detector_in_between(conn: Any, session: Any, picture: Any, *rest: Any) -> None:
        if not worked and session.lock is not None:
            worked.append(picture.seq)
            detector = threading.Thread(target=lambda: (rig.show(pad()), rig.show(pad())))  # the 2nd supersedes
            detector.start()
            detector.join(5)
        real(conn, session, picture, *rest)

    rig.link._frame = frame_with_a_detector_in_between  # type: ignore[method-assign]
    rig.run()
    try:
        conn = open_stream(server, rig)
        lock(conn, rig)
        rig.show(pad())
        wait_for(lambda: bool(worked) and any(line.get("seq") == worked[0] and "sent" in line
                                              for line, _ in handed))
        wait_for(lambda: any(line.get("drop") == ["superseded"] for line, _ in handed))
        mine = next(line for line, _ in handed if line.get("seq") == worked[0] and "ms" in line)
        assert mine["sent"] == "measurement" and "drop" not in mine
        superseded = next(line for line, _ in handed if line.get("drop") == ["superseded"])
        assert superseded["seq"] == worked[0] + 1 and "sent" not in superseded
        for line, at_hand_off in handed:
            assert json.dumps(line, sort_keys=True) == at_hand_off  # unchanged after the hand-off
    finally:
        rig.end()


def test_drops_counted_on_the_detector_thread_never_touch_the_workers_picture(server: FakeWsServer) -> None:
    """Concurrent counting from both threads: the worker's lines hold only the worker's own drop reasons, and
    nothing raises in either thread or in a writer serialising the lines as they come."""
    import json  # noqa: PLC0415

    errors: list[BaseException] = []
    lines: list[dict[str, Any]] = []
    rig = Rig(server)

    def writer(line: dict[str, Any]) -> None:
        lines.append(line)
        try:
            json.dumps(line)
        except Exception as error:  # the detection log's writer would end here
            errors.append(error)

    rig.link.trace = writer
    rig.run()
    try:
        conn = open_stream(server, rig)
        lock(conn, rig)
        stop = threading.Event()

        def detector() -> None:
            try:
                while not stop.is_set():
                    rig.show(pad())
            except BaseException as error:
                errors.append(error)

        threads = [threading.Thread(target=detector) for _ in range(2)]
        for t in threads:
            t.start()
        time.sleep(1.0)
        stop.set()
        for t in threads:
            t.join(5)
        wait_for(lambda: any("sent" in line for line in lines))
        assert errors == []
        for line in list(lines):
            if "ms" in line:  # a line the worker opened
                assert "superseded" not in line.get("drop", [])
    finally:
        rig.end()
