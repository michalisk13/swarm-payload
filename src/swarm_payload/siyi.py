"""A client for the SIYI gimbal camera SDK over UDP (A8 mini), standard library only.

Three layers, kept apart: the wire codec (frames, CRC, a resynchronising parser), the payload codecs
(one encoder or decoder per command, pure functions over bytes), and the socket layer (`UdpTransport`
and `SiyiClient`: one request, a bounded wait, bounded retries).

This is an operator and bench tool (`python -m swarm_payload.siyi_cli`). The detector service does not
import it: the service still talks only to the node's loopback API v2 (tests/test_siyi.py asserts that).

What was measured on a real camera and what is only taken from SIYI's SDK document is marked at each
command (measured 2026-12-15: drone 1, A8 mini, camera firmware 0.3.7, gimbal firmware 0.4.10). A
command this firmware does not implement is answered with nothing at all, so "not supported" and
"unreachable" look the same on the wire: both are `SiyiNoReply`. Bytes that arrive but are not a valid
frame are a `SiyiProtocolError` instead.
"""

from __future__ import annotations

import ipaddress
import math
import select
import socket
import struct
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

DEFAULT_HOST = "192.168.144.25"
DEFAULT_PORT = 37260
DEFAULT_TIMEOUT_S = 1.0
DEFAULT_RETRIES = 2
MAX_TIMEOUT_S = 30.0
MAX_RETRIES = 10

STX = b"\x55\x66"
CTRL_NEED_ACK = 0x01
HEADER_LEN = 8  # STX(2) CTRL(1) length(2) sequence(2) CMD_ID(1)
CRC_LEN = 2
# The longest payload seen is 12 bytes. The length field is 16 bits, so without a bound one corrupted
# header would make a stream parser wait for 64 KiB that never comes.
MAX_PAYLOAD = 512
MAX_FRAME = HEADER_LEN + MAX_PAYLOAD + CRC_LEN
_RECV_BYTES = 2048
_DRAIN_LIMIT = 64

CMD_FIRMWARE_VERSION = 0x01
CMD_HARDWARE_ID = 0x02
CMD_CENTRE = 0x08
CMD_FUNCTION = 0x0C
CMD_ATTITUDE = 0x0D
CMD_SET_ANGLES = 0x0E
CMD_GIMBAL_MODE = 0x19
CMD_GET_CODEC = 0x20
CMD_SET_CODEC = 0x21
CMD_REQUEST_DATA_STREAM = 0x25
CMD_GET_IP = 0x81
CMD_SET_IP = 0x82

STREAM_MAIN = 1
STREAM_SUB = 2
STREAM_NAMES = {STREAM_MAIN: "main", STREAM_SUB: "sub"}
ENCODING_H264 = 1
ENCODING_H265 = 2
ENCODING_NAMES = {ENCODING_H264: "h264", ENCODING_H265: "h265"}
GIMBAL_MODE_NAMES = {0: "lock", 1: "follow", 2: "fpv"}
# 0x0C function codes that select the gimbal mode. Measured on an A8 mini (camera 0.3.7, gimbal 0.4.10,
# 2026-12-15): the camera sends no reply to 0x0C, 0x19 then reports the new mode, and every mode change
# recentres the gimbal (pitch back to 0), so the angle must be commanded again afterwards.
GIMBAL_MODE_FUNCTION = {"lock": 3, "follow": 4, "fpv": 5}
DATA_TYPE_ATTITUDE = 1
# 0x25 frequency codes (per SIYI SDK doc, not verified on hardware).
STREAM_FREQUENCY_HZ = {0: 0, 1: 2, 2: 4, 3: 5, 4: 10, 5: 20, 6: 50, 7: 100}

# A8 mini mechanical limits; a request outside them is refused before anything is sent.
YAW_MIN_DEG, YAW_MAX_DEG = -135.0, 135.0
PITCH_MIN_DEG, PITCH_MAX_DEG = -90.0, 25.0

# Hardware id prefix -> model. Only the prefix measured on a real unit is listed.
MODEL_BY_PREFIX = {"73": "A8 mini"}


class SiyiError(Exception):
    """Base of everything this module raises; no raw socket error leaves it."""


class SiyiNoReply(SiyiError):
    """Nothing valid came back within the bounded wait: unsupported command, or camera unreachable."""


class SiyiProtocolError(SiyiError):
    """Bytes arrived but were not a valid frame or payload (CRC, length, truncation)."""


class SiyiTransportError(SiyiError):
    """The local socket could not be opened, bound or written."""


class SiyiValueError(SiyiError, ValueError):
    """An argument refused before anything was sent (out of range, not finite, unknown code)."""


# ---------------------------------------------------------------------------------------------------
# Wire codec
# ---------------------------------------------------------------------------------------------------


def crc16_xmodem(data: bytes) -> int:
    """CRC16/XMODEM: polynomial 0x1021, initial value 0, no reflection, no final XOR."""
    crc = 0
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


@dataclass(frozen=True)
class Frame:
    ctrl: int
    seq: int
    cmd: int
    payload: bytes


def encode_frame(cmd: int, payload: bytes = b"", *, seq: int = 0, ctrl: int = CTRL_NEED_ACK) -> bytes:
    if not 0 <= cmd <= 0xFF or not 0 <= ctrl <= 0xFF or not 0 <= seq <= 0xFFFF:
        raise SiyiValueError(f"frame field out of range: cmd={cmd} ctrl={ctrl} seq={seq}")
    if len(payload) > MAX_PAYLOAD:
        raise SiyiValueError(f"payload of {len(payload)} bytes exceeds the {MAX_PAYLOAD}-byte bound")
    body = STX + struct.pack("<BHHB", ctrl, len(payload), seq, cmd) + payload
    return body + struct.pack("<H", crc16_xmodem(body))


def decode_frame(data: bytes) -> Frame:
    """Decode exactly one frame (one datagram); anything else is a SiyiProtocolError naming the fault."""
    if len(data) < HEADER_LEN + CRC_LEN:
        raise SiyiProtocolError(f"truncated frame: {len(data)} bytes, at least {HEADER_LEN + CRC_LEN} needed")
    if data[:2] != STX:
        raise SiyiProtocolError(f"bad start bytes {data[:2].hex()}")
    ctrl, length, seq, cmd = struct.unpack_from("<BHHB", data, 2)
    if length > MAX_PAYLOAD:
        raise SiyiProtocolError(f"oversize length {length} (bound {MAX_PAYLOAD})")
    total = HEADER_LEN + length + CRC_LEN
    if len(data) < total:
        raise SiyiProtocolError(f"truncated frame: {len(data)} of {total} bytes")
    if len(data) > total:
        raise SiyiProtocolError(f"{len(data) - total} trailing bytes after the frame")
    (crc,) = struct.unpack_from("<H", data, total - CRC_LEN)
    if crc != crc16_xmodem(data[: total - CRC_LEN]):
        raise SiyiProtocolError(f"bad CRC on a frame for command 0x{cmd:02x}")
    return Frame(ctrl=ctrl, seq=seq, cmd=cmd, payload=bytes(data[HEADER_LEN : total - CRC_LEN]))


class FrameParser:
    """Frames out of a byte stream that may hold garbage, several frames, or a frame split across feeds.

    A candidate that fails (bad CRC, oversize length) is dropped by skipping its start bytes only, so
    a real frame that begins inside the rejected bytes is still found. Every dropped byte and every
    rejection is counted. What is kept between feeds is at most one incomplete frame (< MAX_FRAME bytes).
    """

    def __init__(self) -> None:
        self._buf = bytearray()
        self.crc_errors = 0
        self.oversize = 0
        self.skipped_bytes = 0

    @property
    def pending(self) -> int:
        """Bytes held as the start of a frame not yet complete."""
        return len(self._buf)

    def reset(self) -> None:
        self._buf.clear()

    def feed(self, data: bytes) -> list[Frame]:
        self._buf += data
        frames: list[Frame] = []
        while True:
            start = self._buf.find(STX)
            if start < 0:
                # A lone trailing 0x55 may be the first half of a start marker split across feeds.
                keep = 1 if self._buf.endswith(STX[:1]) else 0
                self._skip(len(self._buf) - keep)
                break
            self._skip(start)
            if len(self._buf) < HEADER_LEN:
                break
            ctrl, length, seq, cmd = struct.unpack_from("<BHHB", self._buf, 2)
            if length > MAX_PAYLOAD:
                self.oversize += 1
                self._skip(len(STX))
                continue
            total = HEADER_LEN + length + CRC_LEN
            if len(self._buf) < total:
                break
            (crc,) = struct.unpack_from("<H", self._buf, total - CRC_LEN)
            if crc != crc16_xmodem(bytes(self._buf[: total - CRC_LEN])):
                self.crc_errors += 1
                self._skip(len(STX))
                continue
            frames.append(Frame(ctrl=ctrl, seq=seq, cmd=cmd, payload=bytes(self._buf[HEADER_LEN : total - CRC_LEN])))
            del self._buf[:total]
        return frames

    def _skip(self, count: int) -> None:
        if count > 0:
            self.skipped_bytes += count
            del self._buf[:count]


# ---------------------------------------------------------------------------------------------------
# Payload codecs
# ---------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Version:
    major: int
    minor: int
    patch: int

    def __str__(self) -> str:
        return f"{self.major}.{self.minor}.{self.patch}"


@dataclass(frozen=True)
class FirmwareVersion:
    camera: Version
    gimbal: Version
    zoom: Version | None  # only firmwares that append a third word
    raw: bytes


@dataclass(frozen=True)
class HardwareId:
    text: str
    raw: bytes

    @property
    def model(self) -> str | None:
        """The model for a hardware id prefix seen on a real unit, else None (never a guess)."""
        return MODEL_BY_PREFIX.get(self.text[:2])


@dataclass(frozen=True)
class Attitude:
    """Degrees and degrees per second, as the camera reports them (resolution 0.1)."""

    yaw_deg: float
    pitch_deg: float
    roll_deg: float
    yaw_rate_dps: float
    pitch_rate_dps: float
    roll_rate_dps: float


@dataclass(frozen=True)
class GimbalAngles:
    yaw_deg: float
    pitch_deg: float
    roll_deg: float


@dataclass(frozen=True)
class GimbalMode:
    code: int

    @property
    def name(self) -> str:
        return GIMBAL_MODE_NAMES.get(self.code, f"unknown({self.code})")


@dataclass(frozen=True)
class StreamConfig:
    stream: int  # STREAM_MAIN or STREAM_SUB
    encoding: int  # ENCODING_H264 or ENCODING_H265
    width: int
    height: int
    bitrate_kbps: int
    # The reply's last byte. It read 30 on the unit measured; that it is the frame rate is inferred.
    fps_inferred: int | None

    @property
    def stream_name(self) -> str:
        return STREAM_NAMES.get(self.stream, f"unknown({self.stream})")

    @property
    def encoding_name(self) -> str:
        return ENCODING_NAMES.get(self.encoding, f"unknown({self.encoding})")


@dataclass(frozen=True)
class IpConfig:
    ip: ipaddress.IPv4Address
    mask: ipaddress.IPv4Address
    gateway: ipaddress.IPv4Address


def _need(payload: bytes, lengths: tuple[int, ...], what: str) -> None:
    if len(payload) not in lengths:
        expected = " or ".join(str(n) for n in lengths)
        raise SiyiProtocolError(f"{what}: payload of {len(payload)} bytes, expected {expected} ({payload.hex()})")


def _version(word: int) -> Version:
    # The top byte is a board marker (0x72, 0x73 on the unit measured), not part of the version.
    return Version(major=(word >> 16) & 0xFF, minor=(word >> 8) & 0xFF, patch=word & 0xFF)


def decode_firmware_version(payload: bytes) -> FirmwareVersion:
    _need(payload, (8, 12), "firmware version")
    words = struct.unpack(f"<{len(payload) // 4}I", payload)
    zoom = _version(words[2]) if len(words) == 3 else None
    return FirmwareVersion(camera=_version(words[0]), gimbal=_version(words[1]), zoom=zoom, raw=bytes(payload))


def decode_hardware_id(payload: bytes) -> HardwareId:
    if not 1 <= len(payload) <= 64:
        raise SiyiProtocolError(f"hardware id: payload of {len(payload)} bytes ({payload[:64].hex()})")
    text = payload.split(b"\x00", 1)[0].decode("ascii", errors="replace")
    if not text or not text.isprintable():
        raise SiyiProtocolError(f"hardware id is not printable ASCII ({payload.hex()})")
    return HardwareId(text=text, raw=bytes(payload))


def decode_attitude(payload: bytes) -> Attitude:
    _need(payload, (12,), "gimbal attitude")
    yaw, pitch, roll, yaw_rate, pitch_rate, roll_rate = struct.unpack("<6h", payload)
    return Attitude(yaw / 10.0, pitch / 10.0, roll / 10.0, yaw_rate / 10.0, pitch_rate / 10.0, roll_rate / 10.0)


def decode_gimbal_mode(payload: bytes) -> GimbalMode:
    _need(payload, (1,), "gimbal mode")
    return GimbalMode(code=payload[0])


def decode_stream_config(payload: bytes) -> StreamConfig:
    # 9 bytes measured; 8 is accepted for a firmware that leaves the last byte out.
    _need(payload, (8, 9), "stream configuration")
    stream, encoding, width, height, bitrate = struct.unpack_from("<BBHHH", payload)
    return StreamConfig(stream=stream, encoding=encoding, width=width, height=height, bitrate_kbps=bitrate,
                        fps_inferred=payload[8] if len(payload) == 9 else None)


def decode_gimbal_angles(payload: bytes) -> GimbalAngles:
    _need(payload, (6,), "set-angles reply")
    yaw, pitch, roll = struct.unpack("<3h", payload)
    return GimbalAngles(yaw / 10.0, pitch / 10.0, roll / 10.0)


def decode_ip_config(payload: bytes) -> IpConfig:
    # per SIYI SDK doc, not verified on hardware (the unit measured never answers 0x81).
    _need(payload, (12,), "IP configuration")
    ip, mask, gateway = struct.unpack("<3I", payload)
    return IpConfig(ipaddress.IPv4Address(ip), ipaddress.IPv4Address(mask), ipaddress.IPv4Address(gateway))


def _first_byte(payload: bytes, what: str) -> int:
    if not payload:
        raise SiyiProtocolError(f"{what}: empty reply payload")
    return payload[0]


def _tenths(value_deg: float, low: float, high: float, name: str) -> int:
    if isinstance(value_deg, bool) or not isinstance(value_deg, int | float) or not math.isfinite(value_deg):
        raise SiyiValueError(f"{name} must be a finite number of degrees, got {value_deg!r}")
    if not low <= value_deg <= high:
        raise SiyiValueError(f"{name} {value_deg:g} deg is outside the A8 mini range {low:g}..{high:g} deg")
    return round(value_deg * 10.0)


def encode_set_angles(yaw_deg: float, pitch_deg: float) -> bytes:
    # per SIYI SDK doc, not verified on hardware
    return struct.pack("<hh", _tenths(yaw_deg, YAW_MIN_DEG, YAW_MAX_DEG, "yaw"),
                       _tenths(pitch_deg, PITCH_MIN_DEG, PITCH_MAX_DEG, "pitch"))


def encode_set_mode(mode: str) -> bytes:
    if mode not in GIMBAL_MODE_FUNCTION:
        raise SiyiValueError(f"gimbal mode {mode!r} is not one of {', '.join(GIMBAL_MODE_FUNCTION)}")
    return bytes((GIMBAL_MODE_FUNCTION[mode],))


def encode_centre() -> bytes:
    # per SIYI SDK doc, not verified on hardware
    return b"\x01"


def encode_request_data_stream(data_type: int, frequency_code: int) -> bytes:
    # per SIYI SDK doc, not verified on hardware
    if data_type != DATA_TYPE_ATTITUDE:
        raise SiyiValueError(f"data type {data_type!r} is not supported (1 = attitude)")
    if frequency_code not in STREAM_FREQUENCY_HZ:
        raise SiyiValueError(f"frequency code {frequency_code!r} is not one of {sorted(STREAM_FREQUENCY_HZ)}")
    return bytes((data_type, frequency_code))


def encode_set_codec(stream: int, encoding: int, width: int, height: int, bitrate_kbps: int) -> bytes:
    # per SIYI SDK doc, not verified on hardware
    if stream not in STREAM_NAMES:
        raise SiyiValueError(f"stream {stream!r} is not 1 (main) or 2 (sub)")
    if encoding not in ENCODING_NAMES:
        raise SiyiValueError(f"encoding {encoding!r} is not 1 (H.264) or 2 (H.265)")
    for name, value in (("width", width), ("height", height), ("bitrate_kbps", bitrate_kbps)):
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 0xFFFF:
            raise SiyiValueError(f"{name} must be an integer in 1..65535, got {value!r}")
    return struct.pack("<BBHHHB", stream, encoding, width, height, bitrate_kbps, 0)


def encode_set_ip(ip: ipaddress.IPv4Address, mask: ipaddress.IPv4Address, gateway: ipaddress.IPv4Address) -> bytes:
    # per SIYI SDK doc, not verified on hardware. The byte order of the three words is an assumption
    # (little-endian like every measured field); the CLI checks it against a 0x81 reply before sending.
    return struct.pack("<3I", int(ip), int(mask), int(gateway))


# ---------------------------------------------------------------------------------------------------
# Socket layer
# ---------------------------------------------------------------------------------------------------


class Transport(Protocol):
    def send(self, data: bytes) -> None: ...

    def recv(self, timeout_s: float) -> bytes | None:
        """One datagram from the camera, or None when none arrived within the timeout."""
        ...

    def close(self) -> None: ...


class UdpTransport:
    """One UDP socket to one camera. `bind` is the local source address (the Pi has several interfaces)."""

    def __init__(self, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, *, bind: str | None = None) -> None:
        if not 1 <= port <= 65535:
            raise SiyiValueError(f"port {port} is not in 1..65535")
        self.foreign_datagrams = 0
        try:
            infos = socket.getaddrinfo(host, port, socket.AF_INET, socket.SOCK_DGRAM)
            self._peer: tuple[str, int] = (str(infos[0][4][0]), port)
        except (OSError, IndexError, UnicodeError) as error:
            raise SiyiTransportError(f"cannot resolve camera address {host!r}: {error}") from error
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            if bind is not None:
                sock.bind((bind, 0))
            sock.setblocking(False)
        except (OSError, UnicodeError) as error:
            sock.close()
            raise SiyiTransportError(f"cannot bind the local address {bind!r}: {error}") from error
        self._sock = sock

    @property
    def peer(self) -> tuple[str, int]:
        return self._peer

    def send(self, data: bytes) -> None:
        try:
            self._sock.sendto(data, self._peer)
        except (OSError, ValueError) as error:
            raise SiyiTransportError(f"cannot send to {self._peer[0]}:{self._peer[1]}: {error}") from error

    def recv(self, timeout_s: float) -> bytes | None:
        try:
            readable, _, _ = select.select([self._sock], [], [], max(0.0, timeout_s))
            if not readable:
                return None
            data, source = self._sock.recvfrom(_RECV_BYTES)
        except (BlockingIOError, InterruptedError):
            return None
        except (OSError, ValueError) as error:
            raise SiyiTransportError(f"cannot receive from {self._peer[0]}:{self._peer[1]}: {error}") from error
        # Only the camera's address is listened to. The source port is not checked: that the camera
        # always answers from its SDK port has not been established. This is a filter against stray
        # traffic, not authentication (UDP source addresses can be forged on the link).
        if source[0] != self._peer[0]:
            self.foreign_datagrams += 1
            return None
        return data

    def close(self) -> None:
        self._sock.close()


@dataclass
class ClientStats:
    requests: int = 0
    sends: int = 0
    replies: int = 0
    unrelated_frames: int = 0
    malformed_datagrams: int = 0
    stale_drained: int = 0


class SiyiClient:
    """Request and reply, one at a time, no threads.

    A reply is matched by command id (and, where a reply names what it answers, by `accept`); whether
    this firmware echoes the request's sequence number has not been measured, so the sequence is not
    used for matching. Every other valid frame, such as an attitude frame the camera pushes after a
    0x25 request, is counted and passed over. Datagrams already queued when a request starts are
    dropped first, so a late duplicate of an earlier reply is not taken for the new answer.

    A retry resends the same frame (same sequence number). Every command here sets an absolute state
    or reads, so a request the camera executed twice leaves it where one execution would.
    """

    def __init__(self, transport: Transport, *, timeout_s: float = DEFAULT_TIMEOUT_S, retries: int = DEFAULT_RETRIES,
                 clock: Callable[[], float] = time.monotonic) -> None:
        if not (isinstance(timeout_s, int | float) and math.isfinite(timeout_s) and 0 < timeout_s <= MAX_TIMEOUT_S):
            raise SiyiValueError(f"timeout must be in (0, {MAX_TIMEOUT_S:g}] seconds, got {timeout_s!r}")
        if isinstance(retries, bool) or not isinstance(retries, int) or not 0 <= retries <= MAX_RETRIES:
            raise SiyiValueError(f"retries must be an integer in 0..{MAX_RETRIES}, got {retries!r}")
        self._transport = transport
        self._timeout_s = float(timeout_s)
        self._retries = retries
        self._clock = clock
        self._seq = 0
        self.stats = ClientStats()
        # The latest attitude frame seen while waiting for something else, with its monotonic receipt time.
        self.last_pushed_attitude: tuple[Attitude, float] | None = None

    @classmethod
    def open(cls, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, *, bind: str | None = None,
             timeout_s: float = DEFAULT_TIMEOUT_S, retries: int = DEFAULT_RETRIES) -> SiyiClient:
        transport = UdpTransport(host, port, bind=bind)
        try:
            return cls(transport, timeout_s=timeout_s, retries=retries)
        except SiyiError:
            transport.close()
            raise

    def close(self) -> None:
        self._transport.close()

    def __enter__(self) -> SiyiClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    # -- request and reply ---------------------------------------------------------------------------

    def request(self, cmd: int, payload: bytes = b"", *, accept: Callable[[bytes], bool] | None = None) -> bytes:
        """Send one command and return its reply payload, or raise a SiyiError after the bounded wait."""
        frame = encode_frame(cmd, payload, seq=self._seq)
        self._seq = (self._seq + 1) & 0xFFFF
        self.stats.requests += 1
        self._drain()
        fault = ""
        for _ in range(self._retries + 1):
            self._transport.send(frame)
            self.stats.sends += 1
            deadline = self._clock() + self._timeout_s
            while (remaining := deadline - self._clock()) > 0:
                data = self._transport.recv(remaining)
                if data is None:
                    continue
                frames, problem = self._parse(data)
                fault = problem or fault
                for reply in frames:
                    if reply.cmd == cmd and (accept is None or accept(reply.payload)):
                        self.stats.replies += 1
                        return reply.payload
                    self._unrelated(reply)
        waited = self._timeout_s * (self._retries + 1)
        if fault:
            raise SiyiProtocolError(
                f"no valid reply to command 0x{cmd:02x} in {self._retries + 1} tries; "
                f"what arrived was malformed: {fault}")
        raise SiyiNoReply(
            f"no reply to command 0x{cmd:02x} in {self._retries + 1} tries over {waited:g} s "
            "(command not supported by this firmware, or camera unreachable)")

    def wait_for_attitude(self, timeout_s: float) -> Attitude | None:
        """The next attitude frame the camera pushes (after `request_attitude_stream`), or None in time."""
        deadline = self._clock() + timeout_s
        while (remaining := deadline - self._clock()) > 0:
            data = self._transport.recv(remaining)
            if data is None:
                continue
            for frame in self._parse(data)[0]:
                self._unrelated(frame)
                if frame.cmd == CMD_ATTITUDE and self.last_pushed_attitude is not None:
                    return self.last_pushed_attitude[0]
        return None

    def _parse(self, data: bytes) -> tuple[list[Frame], str]:
        # A datagram is parsed on its own: a frame never continues in the next datagram, so what is
        # left incomplete at its end is a truncated frame, not something to wait for.
        parser = FrameParser()
        frames = parser.feed(data)
        problem = ""
        if parser.crc_errors:
            problem = "bad CRC"
        elif parser.oversize:
            problem = f"oversize length (bound {MAX_PAYLOAD})"
        elif parser.pending:
            problem = f"truncated frame ({len(data)} bytes)"
        elif parser.skipped_bytes:
            problem = f"{parser.skipped_bytes} bytes that are not a frame"
        if problem:
            self.stats.malformed_datagrams += 1
        return frames, problem

    def _unrelated(self, frame: Frame) -> None:
        self.stats.unrelated_frames += 1
        if frame.cmd == CMD_ATTITUDE and len(frame.payload) == 12:
            self.last_pushed_attitude = (decode_attitude(frame.payload), self._clock())

    def _drain(self) -> None:
        for _ in range(_DRAIN_LIMIT):
            data = self._transport.recv(0.0)
            if data is None:
                return
            self.stats.stale_drained += 1
            for frame in self._parse(data)[0]:
                self._unrelated(frame)

    # -- reads (all measured 2026-12-15 except ip_config) ----------------------------------------------

    def firmware_version(self) -> FirmwareVersion:
        return decode_firmware_version(self.request(CMD_FIRMWARE_VERSION))

    def hardware_id(self) -> HardwareId:
        return decode_hardware_id(self.request(CMD_HARDWARE_ID))

    def attitude(self) -> Attitude:
        return decode_attitude(self.request(CMD_ATTITUDE))

    def gimbal_mode(self) -> GimbalMode:
        return decode_gimbal_mode(self.request(CMD_GIMBAL_MODE))

    def stream_config(self, stream: int = STREAM_MAIN) -> StreamConfig:
        if stream not in STREAM_NAMES:
            raise SiyiValueError(f"stream {stream!r} is not 1 (main) or 2 (sub)")
        # The reply names its stream: a late answer about the other stream is not this one's answer.
        payload = self.request(CMD_GET_CODEC, bytes((stream,)), accept=lambda p: len(p) > 0 and p[0] == stream)
        return decode_stream_config(payload)

    def ip_config(self) -> IpConfig:
        """Read-only. The unit measured gives no reply (SiyiNoReply): its firmware lacks 0x81."""
        return decode_ip_config(self.request(CMD_GET_IP))

    # -- writes (per SIYI SDK doc, not verified on hardware) ---------------------------------------------

    def set_angles(self, yaw_deg: float, pitch_deg: float) -> GimbalAngles:
        """Command absolute yaw and pitch; the reply is the gimbal's angles at that moment, not the target."""
        return decode_gimbal_angles(self.request(CMD_SET_ANGLES, encode_set_angles(yaw_deg, pitch_deg)))

    def set_mode(self, mode: str) -> None:
        """Select lock, follow or fpv. The camera does not reply to this command (measured): the caller
        reads `gimbal_mode()` back. A mode change recentres the gimbal."""
        frame = encode_frame(CMD_FUNCTION, encode_set_mode(mode), seq=self._seq, ctrl=0)
        self._seq = (self._seq + 1) & 0xFFFF
        self.stats.requests += 1
        self._transport.send(frame)
        self.stats.sends += 1

    def centre(self) -> int:
        """Returns the reply's status byte as sent (its meaning is not verified)."""
        return _first_byte(self.request(CMD_CENTRE, encode_centre()), "centre")

    def request_attitude_stream(self, frequency_code: int) -> int:
        """Ask the camera to push attitude frames (code 0 stops them). Returns the reply's first byte."""
        payload = encode_request_data_stream(DATA_TYPE_ATTITUDE, frequency_code)
        return _first_byte(self.request(CMD_REQUEST_DATA_STREAM, payload), "data stream request")

    def set_stream_config(self, stream: int, encoding: int, width: int, height: int, bitrate_kbps: int) -> int:
        """Returns the reply's result byte as sent (its meaning is not verified): read the config back."""
        payload = encode_set_codec(stream, encoding, width, height, bitrate_kbps)
        reply = self.request(CMD_SET_CODEC, payload, accept=lambda p: len(p) > 0 and p[0] == stream)
        _need(reply, (2,), "set-codec reply")
        return reply[1]

    def set_ip(self, ip: ipaddress.IPv4Address, mask: ipaddress.IPv4Address, gateway: ipaddress.IPv4Address) -> int:
        """Returns the reply's first byte. Changing the address can make the camera unreachable."""
        return _first_byte(self.request(CMD_SET_IP, encode_set_ip(ip, mask, gateway)), "set-ip")
