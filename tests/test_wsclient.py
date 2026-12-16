"""The stdlib WebSocket client over a real socket: handshake, refusals as problems, frames, ping, close."""

from __future__ import annotations

import socket
import threading
import time
from collections.abc import Iterator

import pytest
from fake_ws import FakeWsServer, Refusal, ServerConn

from swarm_payload.wsclient import WsClosed, WsConnection, WsError, WsRefused, accept_key, encode_frame

PROTO = "swarm-guidance.v1"


def open_conn(server: FakeWsServer, token: str = "tok", max_message_bytes: int = 4096) -> WsConnection:
    return WsConnection.open("127.0.0.1", server.port, "/api/v2/local/target", token=token, subprotocol=PROTO,
                             timeout_s=2.0, max_message_bytes=max_message_bytes)


def receive_until(conn: WsConnection, n: int = 1, timeout_s: float = 2.0) -> list[str]:
    out: list[str] = []
    deadline = time.monotonic() + timeout_s
    while len(out) < n and time.monotonic() < deadline:
        out += conn.receive(0.05)
    return out


@pytest.fixture
def server() -> Iterator[FakeWsServer]:
    s = FakeWsServer()
    yield s
    s.close()


def test_accept_key_is_rfc6455s_example() -> None:
    assert accept_key("dGhlIHNhbXBsZSBub25jZQ==") == "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="


def test_client_frames_are_masked_and_carry_the_text() -> None:
    frame = encode_frame(0x1, b"hello", b"\x00\x00\x00\x00")
    assert frame[0] == 0x81 and frame[1] == 0x80 | 5 and frame[6:] == b"hello"
    masked = encode_frame(0x1, b"hello", b"\x01\x01\x01\x01")
    assert masked[6:] == bytes(b ^ 1 for b in b"hello")
    assert encode_frame(0x1, b"x" * 300)[1] == 0x80 | 126  # 16-bit length


def test_handshake_sends_the_token_and_the_subprotocol_and_text_flows_both_ways(server: FakeWsServer) -> None:
    conn = open_conn(server, token="secret-token")
    peer = server.wait_conn()
    assert peer.headers["authorization"] == "Bearer secret-token"
    assert peer.headers["sec-websocket-protocol"] == PROTO
    conn.send_text('{"type":"ping","id":1}')
    assert peer.next() == {"type": "ping", "id": 1}
    peer.send({"type": "pong", "id": 1})
    assert receive_until(conn) == ['{"type": "pong", "id": 1}']
    conn.close()
    assert peer.closed.wait(2.0) and peer.close_code == 1000


def test_a_refused_upgrade_is_a_problem_with_its_code_and_retry_after() -> None:
    server = FakeWsServer(decide=lambda h: Refusal(429, "too-many-streams", 1.5))
    try:
        with pytest.raises(WsRefused) as caught:
            open_conn(server)
        assert (caught.value.status, caught.value.code, caught.value.retry_after_s) == (429, "too-many-streams", 1.5)
    finally:
        server.close()


def test_retry_after_comes_from_the_header_when_the_body_has_none() -> None:
    server = FakeWsServer(decide=lambda h: Refusal(503, "node-restarting", None, {"Retry-After": "3"}))
    try:
        with pytest.raises(WsRefused) as caught:
            open_conn(server)
        assert caught.value.code == "node-restarting" and caught.value.retry_after_s == 3.0
    finally:
        server.close()


def test_an_upgrade_without_the_subprotocol_is_refused_by_the_client() -> None:
    server = FakeWsServer(subprotocol=None)
    try:
        with pytest.raises(WsError, match="subprotocol"):
            open_conn(server)
    finally:
        server.close()


def test_no_server_is_a_connection_error() -> None:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    with pytest.raises(WsError):
        WsConnection.open("127.0.0.1", port, "/", token="t", subprotocol=PROTO, timeout_s=0.5)


def test_fragmented_messages_are_reassembled_and_pings_answered(server: FakeWsServer) -> None:
    conn = open_conn(server)
    peer = server.wait_conn()
    peer.send_frame(0x1, b'{"type":', fin=False)
    peer.send_frame(0x9, b"p1")  # a ping between fragments is allowed (control frames interleave)
    peer.send_frame(0x0, b'"pong"}', fin=True)
    assert receive_until(conn) == ['{"type":"pong"}']


def test_a_close_from_the_server_is_echoed_and_raised_with_its_code(server: FakeWsServer) -> None:
    conn = open_conn(server)
    peer = server.wait_conn()
    threading.Thread(target=peer.close, args=(1012, "node-restart"), daemon=True).start()
    with pytest.raises(WsClosed) as caught:
        receive_until(conn, timeout_s=3.0)
    assert (caught.value.code, caught.value.reason) == (1012, "node-restart")
    assert peer.closed.wait(2.0) and peer.close_code == 1012  # the echo
    assert conn.closed


def test_a_dropped_connection_is_1006(server: FakeWsServer) -> None:
    conn = open_conn(server)
    server.wait_conn().drop()
    with pytest.raises(WsClosed) as caught:
        receive_until(conn, timeout_s=3.0)
    assert caught.value.code == 1006


def test_an_oversized_message_closes_with_1009(server: FakeWsServer) -> None:
    conn = open_conn(server, max_message_bytes=64)
    peer = server.wait_conn()
    peer.send("x" * 100)
    with pytest.raises(WsClosed) as caught:
        receive_until(conn)
    assert caught.value.code == 1009
    assert peer.closed.wait(2.0) and peer.close_code == 1009


def test_a_masked_server_frame_is_a_protocol_error(server: FakeWsServer) -> None:
    conn = open_conn(server)
    server.wait_conn().send_frame(0x1, b"{}", masked=True)
    with pytest.raises(WsClosed) as caught:
        receive_until(conn)
    assert caught.value.code == 1002


def test_invalid_utf8_is_1007_and_a_binary_frame_is_1003(server: FakeWsServer) -> None:
    conn = open_conn(server)
    server.wait_conn().send_frame(0x1, b"\xff\xfe")
    with pytest.raises(WsClosed) as caught:
        receive_until(conn)
    assert caught.value.code == 1007
    conn2 = open_conn(server)
    server.wait_conn(2).send_frame(0x2, b"\x00")
    with pytest.raises(WsClosed) as caught:
        receive_until(conn2)
    assert caught.value.code == 1003


def test_a_message_over_the_limit_is_never_sent(server: FakeWsServer) -> None:
    conn = open_conn(server, max_message_bytes=16)
    with pytest.raises(ValueError, match="limit"):
        conn.send_text("x" * 17)
    conn.send_text('"' + "x" * 14 + '"')
    assert server.wait_conn().next() == "x" * 14  # type: ignore[comparison-overlap]


def test_receive_never_blocks_longer_than_asked(server: FakeWsServer) -> None:
    conn = open_conn(server)
    server.wait_conn()
    started = time.monotonic()
    assert conn.receive(0.1) == []
    assert time.monotonic() - started < 0.5


def test_a_close_without_status_is_1005(server: FakeWsServer) -> None:
    conn = open_conn(server)
    peer: ServerConn = server.wait_conn()
    peer.send_frame(0x8, b"")
    with pytest.raises(WsClosed) as caught:
        receive_until(conn)
    assert caught.value.code == 1005
