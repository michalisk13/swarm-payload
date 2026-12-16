"""A minimal RFC 6455 WebSocket client on the standard library, for the node's loopback target stream.

Why not a library: the app's only runtime dependency is PyYAML (pyproject.toml), the Pi's venv is
hash-locked, and the stream needs very little of WebSocket: one client connection on 127.0.0.1, UTF-8
text messages of at most 4096 bytes, ping/pong and the closing handshake. No extensions are offered
(so no compression), no proxies, no TLS (loopback only; the config refuses any other host).

What it does, and nothing else:
- the opening handshake with `Authorization: Bearer`, a required subprotocol and a bounded answer; a
  refusal (any status but 101) is raised as `WsRefused` with the API v2 problem's `code`, `detail` and
  `Retry-After` (header, or the body's `retry_after_ms`), so the caller can back off as the node asks;
- masked client frames (RFC 6455 §5.3: every client frame is masked), unmasked server frames (a masked
  one is a protocol error), fragmented text messages reassembled, a bounded message size (1009);
- pings answered with pongs; a close frame echoed and raised as `WsClosed(code, reason)`; a TCP end
  without a close frame is `WsClosed(1006)`.

Not thread-safe: one thread owns a connection (the landing worker). Every socket call is bounded by a
timeout; `receive` never blocks longer than the timeout it is given.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import os
import select
import socket
import struct
import time
from dataclasses import dataclass
from typing import Any, NoReturn

GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"  # RFC 6455 §1.3
MAX_HANDSHAKE_BYTES = 16 * 1024
MAX_REFUSAL_BODY_BYTES = 8 * 1024
OP_CONT, OP_TEXT, OP_BINARY, OP_CLOSE, OP_PING, OP_PONG = 0x0, 0x1, 0x2, 0x8, 0x9, 0xA
CLOSE_NORMAL, CLOSE_PROTOCOL, CLOSE_UNSUPPORTED, CLOSE_ABNORMAL, CLOSE_INVALID, CLOSE_TOO_BIG = (
    1000, 1002, 1003, 1006, 1007, 1009)
RECV_CHUNK = 65536


class WsError(Exception):
    """The connection failed (socket error, timeout, a broken handshake or frame)."""


@dataclass(frozen=True)
class WsRefused(Exception):
    """The server answered the upgrade with something other than 101 (an API v2 problem, usually)."""

    status: int
    code: str
    detail: str
    retry_after_s: float | None

    def __str__(self) -> str:
        return f"{self.status} {self.code}: {self.detail}"


@dataclass(frozen=True)
class WsClosed(Exception):
    """The connection is closed: by a close frame (its code), or without one (1006)."""

    code: int
    reason: str

    def __str__(self) -> str:
        return f"closed {self.code} {self.reason}".strip()


def accept_key(key: str) -> str:
    return base64.b64encode(hashlib.sha1((key + GUID).encode()).digest()).decode()


def _mask(data: bytes, key: bytes) -> bytes:
    if not data:
        return data
    n = len(data)
    stream = (key * (n // 4 + 1))[:n]
    return (int.from_bytes(data, "big") ^ int.from_bytes(stream, "big")).to_bytes(n, "big")


def encode_frame(opcode: int, payload: bytes, mask_key: bytes | None = None) -> bytes:
    """One final client frame, masked (RFC 6455 §5.2/§5.3)."""
    key = mask_key if mask_key is not None else os.urandom(4)
    n = len(payload)
    head = bytes([0x80 | opcode])
    if n < 126:
        head += bytes([0x80 | n])
    elif n < 65536:
        head += bytes([0x80 | 126]) + struct.pack("!H", n)
    else:
        head += bytes([0x80 | 127]) + struct.pack("!Q", n)
    return head + key + _mask(payload, key)


def _retry_after(body: dict[str, Any], headers: dict[str, str]) -> float | None:
    ms = body.get("retry_after_ms")
    if isinstance(ms, int | float) and not isinstance(ms, bool) and ms >= 0:
        return float(ms) / 1000.0
    try:
        value = float(headers["retry-after"]) if "retry-after" in headers else None
    except ValueError:
        return None
    return value if value is not None and value >= 0 else None


def _split_head(data: bytes) -> tuple[int, dict[str, str]]:
    lines = data.decode("latin-1").split("\r\n")
    parts = lines[0].split(" ", 2)
    if len(parts) < 2 or not parts[0].startswith("HTTP/1.") or not parts[1].isdigit():
        raise WsError(f"not an HTTP answer: {lines[0][:80]!r}")
    headers: dict[str, str] = {}
    for line in lines[1:]:
        if ":" in line:
            name, value = line.split(":", 1)
            key = name.strip().lower()
            # Repeated headers are joined, as HTTP allows for list-valued ones.
            headers[key] = f"{headers[key]}, {value.strip()}" if key in headers else value.strip()
    return int(parts[1]), headers


class WsConnection:
    def __init__(self, sock: socket.socket, buffered: bytes, max_message_bytes: int, headers: dict[str, str]) -> None:
        self.sock = sock
        self.headers = headers  # the 101 answer's headers (lower-case names)
        self.max_message_bytes = max_message_bytes
        self._buf = bytearray(buffered)
        self._parts: list[bytes] = []
        self._parts_size = 0
        self.close_code: int | None = None
        self.close_reason = ""
        self._close_sent = False
        self.closed = False

    # ---- opening ---------------------------------------------------------------------------------

    @classmethod
    def open(cls, host: str, port: int, path: str, *, token: str, subprotocol: str, timeout_s: float,
             max_message_bytes: int = 4096, extra_headers: dict[str, str] | None = None) -> WsConnection:
        try:
            sock = socket.create_connection((host, port), timeout=timeout_s)
        except OSError as error:
            raise WsError(f"connect {host}:{port}: {error}") from None
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)  # small frames go out at once
            return cls._handshake(sock, host, port, path, token, subprotocol, timeout_s, max_message_bytes,
                                  extra_headers or {})
        except BaseException:
            sock.close()
            raise

    @classmethod
    def _handshake(cls, sock: socket.socket, host: str, port: int, path: str, token: str, subprotocol: str,
                   timeout_s: float, max_message_bytes: int, extra: dict[str, str]) -> WsConnection:
        key = base64.b64encode(os.urandom(16)).decode()
        lines = [f"GET {path} HTTP/1.1", f"Host: {host}:{port}", "Upgrade: websocket", "Connection: Upgrade",
                 f"Sec-WebSocket-Key: {key}", "Sec-WebSocket-Version: 13", f"Sec-WebSocket-Protocol: {subprotocol}",
                 f"Authorization: Bearer {token}", *(f"{k}: {v}" for k, v in extra.items())]
        try:
            sock.sendall(("\r\n".join(lines) + "\r\n\r\n").encode("latin-1"))
            data = b""
            while b"\r\n\r\n" not in data:
                if len(data) > MAX_HANDSHAKE_BYTES:
                    raise WsError("handshake answer too large")
                chunk = sock.recv(4096)
                if not chunk:
                    raise WsError("connection closed during the handshake")
                data += chunk
        except TimeoutError:
            raise WsError("handshake timed out") from None
        except OSError as error:
            raise WsError(f"handshake: {error}") from None
        head, _, rest = data.partition(b"\r\n\r\n")
        status, headers = _split_head(head)
        if status != 101:
            raise cls._refusal(sock, status, headers, rest)
        if headers.get("upgrade", "").lower() != "websocket" or "upgrade" not in headers.get("connection", "").lower():
            raise WsError("101 without Upgrade: websocket")
        if headers.get("sec-websocket-accept") != accept_key(key):
            raise WsError("wrong Sec-WebSocket-Accept")
        if headers.get("sec-websocket-protocol") != subprotocol:
            raise WsError(f"server did not select subprotocol {subprotocol}")
        if headers.get("sec-websocket-extensions"):
            raise WsError("server selected an extension we did not offer")
        return cls(sock, rest, max_message_bytes, headers)

    @staticmethod
    def _refusal(sock: socket.socket, status: int, headers: dict[str, str], rest: bytes) -> WsRefused:
        body = rest
        try:
            length = min(int(headers.get("content-length", "0")), MAX_REFUSAL_BODY_BYTES)
        except ValueError:
            length = 0
        with contextlib.suppress(OSError):
            while len(body) < length:
                chunk = sock.recv(length - len(body))
                if not chunk:
                    break
                body += chunk
        problem: dict[str, Any] = {}
        with contextlib.suppress(ValueError, UnicodeDecodeError):
            value = json.loads(body[:MAX_REFUSAL_BODY_BYTES].decode("utf-8") or "{}")
            problem = value if isinstance(value, dict) else {}
        code = problem.get("code")
        return WsRefused(status, str(code) if isinstance(code, str) and code else f"http-{status}",
                         str(problem.get("detail") or "")[:200], _retry_after(problem, headers))

    # ---- sending ---------------------------------------------------------------------------------

    def fileno(self) -> int:
        return self.sock.fileno()

    def _send_frame(self, opcode: int, payload: bytes) -> None:
        if self.closed or (self._close_sent and opcode != OP_CLOSE):
            raise WsClosed(self.close_code or CLOSE_ABNORMAL, self.close_reason or "closed")
        try:
            self.sock.sendall(encode_frame(opcode, payload))
        except OSError as error:  # a timeout too: a peer that stops reading for that long is gone
            self._dead(f"send: {error}")

    def send_text(self, text: str) -> int:
        """Send one text message; returns its size in bytes (refused locally when over the limit)."""
        data = text.encode("utf-8")
        if len(data) > self.max_message_bytes:
            raise ValueError(f"message of {len(data)} bytes over the {self.max_message_bytes}-byte limit")
        self._send_frame(OP_TEXT, data)
        return len(data)

    # ---- receiving -------------------------------------------------------------------------------

    def receive(self, timeout_s: float) -> list[str]:
        """The complete text messages that arrive within `timeout_s` (at most one socket read)."""
        out = self._parse()
        if out or self.closed:
            if not out and self.closed:
                raise WsClosed(self.close_code or CLOSE_ABNORMAL, self.close_reason)
            return out
        try:
            ready, _, _ = select.select([self.sock], [], [], max(0.0, timeout_s))
        except (OSError, ValueError) as error:
            self._dead(f"select: {error}")
        if not ready:
            return []
        try:
            chunk = self.sock.recv(RECV_CHUNK)
        except (BlockingIOError, InterruptedError):
            return []
        except OSError as error:
            self._dead(f"recv: {error}")
        if not chunk:
            self._dead("connection closed without a close frame")
        self._buf += chunk
        return self._parse()

    def _parse(self) -> list[str]:
        out: list[str] = []
        while not self.closed:
            frame = self._next_frame()
            if frame is None:
                break
            fin, opcode, payload = frame
            if opcode == OP_PING:
                self._send_frame(OP_PONG, payload)
            elif opcode == OP_PONG:
                continue
            elif opcode == OP_CLOSE:
                self._on_close(payload)
                if not out:
                    raise WsClosed(self.close_code or CLOSE_ABNORMAL, self.close_reason)
            elif opcode in (OP_TEXT, OP_CONT):
                # A text frame starts a message, a continuation needs one started (no interleaving).
                if (opcode == OP_TEXT) == bool(self._parts):
                    self._fail(CLOSE_PROTOCOL, "unexpected continuation or interleaved message")
                self._parts.append(payload)
                self._parts_size += len(payload)
                if self._parts_size > self.max_message_bytes:
                    self._fail(CLOSE_TOO_BIG, "message too big")
                if fin:
                    data = b"".join(self._parts)
                    self._parts, self._parts_size = [], 0
                    try:
                        out.append(data.decode("utf-8"))
                    except UnicodeDecodeError:
                        self._fail(CLOSE_INVALID, "text message is not UTF-8")
            else:
                self._fail(CLOSE_UNSUPPORTED, f"opcode {opcode} not used on this stream")
        return out

    def _next_frame(self) -> tuple[bool, int, bytes] | None:
        buf = self._buf
        if len(buf) < 2:
            return None
        b0, b1 = buf[0], buf[1]
        fin, opcode, length = bool(b0 & 0x80), b0 & 0x0F, b1 & 0x7F
        if b0 & 0x70:
            self._fail(CLOSE_PROTOCOL, "reserved bits set (no extension was negotiated)")
        if b1 & 0x80:
            self._fail(CLOSE_PROTOCOL, "server frames must not be masked")
        at = 2
        if length == 126:
            if len(buf) < 4:
                return None
            length, at = struct.unpack_from("!H", buf, 2)[0], 4
        elif length == 127:
            if len(buf) < 10:
                return None
            length, at = struct.unpack_from("!Q", buf, 2)[0], 10
        if opcode >= 0x8 and (not fin or length > 125):
            self._fail(CLOSE_PROTOCOL, "control frames are final and at most 125 bytes")
        if length > self.max_message_bytes:
            self._fail(CLOSE_TOO_BIG, "frame too big")
        if len(buf) < at + length:
            return None
        payload = bytes(buf[at:at + length])
        del buf[:at + length]
        return fin, opcode, payload

    def _on_close(self, payload: bytes) -> None:
        code, reason = 1005, ""  # RFC 6455 §7.1.5: no status code in the close frame
        if len(payload) >= 2:
            code = struct.unpack("!H", payload[:2])[0]
            reason = payload[2:].decode("utf-8", "replace")[:123]
        self.close_code, self.close_reason = code, reason
        if not self._close_sent:
            # Echo the close (§5.5.1), then end the TCP connection: the server closes its side as well.
            self._close_sent = True
            with contextlib.suppress(OSError):
                echo = struct.pack("!H", code) if code not in (1005, 1006) else b""
                self.sock.sendall(encode_frame(OP_CLOSE, echo))
        self._finish()

    # ---- closing ---------------------------------------------------------------------------------

    def close(self, code: int = CLOSE_NORMAL, reason: str = "", wait_s: float = 1.0) -> None:
        """Start the closing handshake and wait (bounded) for the peer's close frame; idempotent."""
        if self.closed:
            return
        if not self._close_sent:
            self._close_sent = True
            try:
                self.sock.sendall(encode_frame(OP_CLOSE, struct.pack("!H", code) + reason.encode()[:120]))
            except OSError:
                self.close_code = code
                self._finish()
                return
        self.close_code = code
        deadline = time.monotonic() + max(0.0, wait_s)
        with contextlib.suppress(WsClosed, WsError):
            while not self.closed and (left := deadline - time.monotonic()) > 0:
                self.receive(min(0.1, left))
        self._finish()

    def abort(self) -> None:
        """Drop the TCP connection at once (no closing handshake)."""
        if self.close_code is None:
            self.close_code = CLOSE_ABNORMAL
        self._finish()

    def _finish(self) -> None:
        if not self.closed:
            self.closed = True
            with contextlib.suppress(OSError):
                self.sock.shutdown(socket.SHUT_RDWR)
            self.sock.close()

    def _fail(self, code: int, reason: str) -> NoReturn:
        if not self._close_sent:
            self._close_sent = True
            with contextlib.suppress(OSError):
                self.sock.sendall(encode_frame(OP_CLOSE, struct.pack("!H", code) + reason.encode()[:120]))
        self.close_code, self.close_reason = code, reason
        self._finish()
        raise WsClosed(code, reason)

    def _dead(self, why: str) -> NoReturn:
        self.close_code, self.close_reason = CLOSE_ABNORMAL, why[:120]
        self._finish()
        raise WsClosed(CLOSE_ABNORMAL, why[:120])
