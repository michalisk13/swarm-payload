"""A scripted WebSocket server on an ephemeral loopback port, for the stream client's tests.

It speaks the real wire (RFC 6455 handshake and frames; client frames must be masked, as the node's
`websockets` server requires) so the client's codec runs over a real socket. Each accepted upgrade is a
`ServerConn` handed to the test's `on_connect` in its own thread; an upgrade can instead be refused with a
scripted problem+json answer. Everything the client sent is recorded with its receipt time
(CLOCK_MONOTONIC, the clock the node judges frame ages on).

The node's own code is exercised by test_landing_node_e2e.py; this server only plays what the test says.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import queue
import socket
import struct
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


@dataclass
class Received:
    text: str
    rx_ns: int

    @property
    def message(self) -> dict[str, Any]:
        value: dict[str, Any] = json.loads(self.text)
        return value


class ServerConn:
    def __init__(self, sock: socket.socket, headers: dict[str, str]) -> None:
        self.sock = sock
        self.headers = headers
        self.inbox: queue.Queue[Received | None] = queue.Queue()
        self.received: list[Received] = []
        self.close_code: int | None = None  # the client's close code, when it closed
        self.closed = threading.Event()
        self._lock = threading.Lock()
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    def _recv_exact(self, n: int) -> bytes:
        data = b""
        while len(data) < n:
            chunk = self.sock.recv(n - len(data))
            if not chunk:
                raise ConnectionError("eof")
            data += chunk
        return data

    def _read(self) -> None:
        try:
            while True:
                b0, b1 = self._recv_exact(2)
                opcode, length = b0 & 0x0F, b1 & 0x7F
                assert b1 & 0x80, "client frames must be masked"
                if length == 126:
                    length = struct.unpack("!H", self._recv_exact(2))[0]
                elif length == 127:
                    length = struct.unpack("!Q", self._recv_exact(8))[0]
                key = self._recv_exact(4)
                payload = bytes(b ^ key[i % 4] for i, b in enumerate(self._recv_exact(length)))
                if opcode == 0x1:
                    item = Received(payload.decode(), time.monotonic_ns())
                    with self._lock:
                        self.received.append(item)
                    self.inbox.put(item)
                elif opcode == 0x8:
                    self.close_code = struct.unpack("!H", payload[:2])[0] if len(payload) >= 2 else 1005
                    with contextlib.suppress(OSError):
                        self.send_frame(0x8, payload[:2])
                    break
                elif opcode == 0x9:
                    self.send_frame(0xA, payload)
        except (ConnectionError, OSError, AssertionError):
            pass
        finally:
            self.closed.set()
            self.inbox.put(None)
            with contextlib.suppress(OSError):
                self.sock.close()

    def send_frame(self, opcode: int, payload: bytes, fin: bool = True, masked: bool = False) -> None:
        n = len(payload)
        head = bytes([(0x80 if fin else 0) | opcode])
        mask_bit = 0x80 if masked else 0
        if n < 126:
            head += bytes([mask_bit | n])
        elif n < 65536:
            head += bytes([mask_bit | 126]) + struct.pack("!H", n)
        else:
            head += bytes([mask_bit | 127]) + struct.pack("!Q", n)
        if masked:
            key = b"\x01\x02\x03\x04"
            payload = key + bytes(b ^ key[i % 4] for i, b in enumerate(payload))
        self.sock.sendall(head + payload)

    def send(self, message: dict[str, Any] | str) -> None:
        text = message if isinstance(message, str) else json.dumps(message)
        self.send_frame(0x1, text.encode())

    def close(self, code: int, reason: str = "") -> None:
        with contextlib.suppress(OSError):
            self.send_frame(0x8, struct.pack("!H", code) + reason.encode())
        self.closed.wait(2.0)
        with contextlib.suppress(OSError):
            self.sock.close()

    def drop(self) -> None:
        with contextlib.suppress(OSError):
            self.sock.shutdown(socket.SHUT_RDWR)
        self.sock.close()

    def next(self, timeout_s: float = 3.0, kind: str | None = None) -> dict[str, Any]:
        deadline = time.monotonic() + timeout_s
        while (left := deadline - time.monotonic()) > 0:
            try:
                item = self.inbox.get(timeout=left)
            except queue.Empty:
                break
            if item is None:
                raise AssertionError("connection closed")
            if kind is None or item.message.get("type") == kind:
                return item.message
        raise AssertionError(f"no {kind or 'message'} within {timeout_s} s")

    def messages(self, kind: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self.received)
        return [r.message for r in items if kind is None or r.message.get("type") == kind]

    def welcome(self, **extra: Any) -> dict[str, Any]:
        """Wait for hello and answer the node's welcome (the contract's limits; a 90 x 60 deg camera)."""
        hello = self.next(kind="hello")
        message = {"type": "welcome", "session_id": "s1", "client_id": "payload", "sysid": 1, "state": "idle",
                   "version": "1.0", "api_version": "2.0.0-beta.2",
                   "camera": {"id": hello["camera_id"], "mount": {"pitch_deg": 0, "yaw_deg": 0, "roll_deg": 0,
                                                                  "offset_m": [0, 0, 0]},
                              "intrinsics": {"hfov_deg": 90.0, "vfov_deg": 60.0, "width_px": 1280, "height_px": 720}},
                   "limits": {"min_rate_hz": 10, "max_rate_hz": 30, "stale_after_ms": 500, "lost_after_ms": 3000,
                              "max_frame_age_ms": 100, "max_capture_sigma_us": 2000}, **extra}
        self.send(message)
        return hello


@dataclass
class Refusal:
    status: int
    code: str
    retry_after_s: float | None = None
    headers: dict[str, str] = field(default_factory=dict)


Decide = Callable[[dict[str, str]], Refusal | None]


class FakeWsServer:
    def __init__(self, on_connect: Callable[[ServerConn], None] | None = None, decide: Decide | None = None,
                 subprotocol: str | None = "swarm-guidance.v1") -> None:
        self.on_connect = on_connect
        self.decide = decide
        self.subprotocol = subprotocol
        self.attempts: list[tuple[float, dict[str, str], int]] = []  # (monotonic, headers, status)
        self.conns: list[ServerConn] = []
        self.listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.listener.bind(("127.0.0.1", 0))
        self.listener.listen(8)
        self.port = self.listener.getsockname()[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self._stop = False
        self._thread = threading.Thread(target=self._accept, daemon=True)
        self._thread.start()

    def _accept(self) -> None:
        while not self._stop:
            try:
                sock, _ = self.listener.accept()
            except OSError:
                return
            threading.Thread(target=self._serve, args=(sock,), daemon=True).start()

    def _serve(self, sock: socket.socket) -> None:
        data = b""
        while b"\r\n\r\n" not in data:
            chunk = sock.recv(4096)
            if not chunk:
                sock.close()
                return
            data += chunk
        lines = data.split(b"\r\n\r\n")[0].decode("latin-1").split("\r\n")
        headers = {k.strip().lower(): v.strip() for k, v in (ln.split(":", 1) for ln in lines[1:] if ":" in ln)}
        refusal = self.decide(headers) if self.decide is not None else None
        if refusal is not None:
            body = json.dumps({"type": f"https://swarm.local/problems/{refusal.code}", "title": refusal.code,
                               "status": refusal.status, "code": refusal.code, "detail": refusal.code,
                               "transient": refusal.status in (429, 503),
                               **({"retry_after_ms": int(refusal.retry_after_s * 1000)}
                                  if refusal.retry_after_s is not None else {})}).encode()
            extra = "".join(f"{k}: {v}\r\n" for k, v in refusal.headers.items())
            if refusal.retry_after_s is not None:
                extra += f"Retry-After: {max(1, round(refusal.retry_after_s))}\r\n"
            sock.sendall((f"HTTP/1.1 {refusal.status} X\r\nContent-Type: application/problem+json\r\n"
                          f"X-Swarm-API-Version: 2.0.0-beta.2\r\n{extra}Content-Length: {len(body)}\r\n\r\n"
                          ).encode() + body)
            self.attempts.append((time.monotonic(), headers, refusal.status))
            sock.close()
            return
        accept = base64.b64encode(hashlib.sha1((headers["sec-websocket-key"] + GUID).encode()).digest()).decode()
        proto = f"Sec-WebSocket-Protocol: {self.subprotocol}\r\n" if self.subprotocol else ""
        sock.sendall((f"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                      f"Sec-WebSocket-Accept: {accept}\r\n{proto}X-Swarm-API-Version: 2.0.0-beta.2\r\n\r\n").encode())
        self.attempts.append((time.monotonic(), headers, 101))
        conn = ServerConn(sock, headers)
        self.conns.append(conn)
        if self.on_connect is not None:
            self.on_connect(conn)

    def wait_conn(self, n: int = 1, timeout_s: float = 5.0) -> ServerConn:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if len(self.conns) >= n:
                return self.conns[n - 1]
            time.sleep(0.005)
        raise AssertionError(f"no connection #{n} within {timeout_s} s")

    def close(self) -> None:
        self._stop = True
        with contextlib.suppress(OSError):
            self.listener.close()
        for conn in self.conns:
            conn.drop()
