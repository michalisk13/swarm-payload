"""The SIYI SDK client: wire codec, payload codecs, the socket layer against a fake camera, and the CLI.

The reply payloads marked "captured" were read from a real A8 mini on 2026-12-15 (drone 1, camera
firmware 0.3.7, gimbal 0.4.10). `FakeCamera` is not a camera: it is a UDP socket on an ephemeral loopback
port that answers each request from a script, so the client's real socket code and real frame codec run.
Its answers to the write commands follow SIYI's SDK document, which is not verified on hardware.
"""

from __future__ import annotations

import ast
import ipaddress
import json
import socket
import struct
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from swarm_payload import siyi, siyi_cli
from swarm_payload.siyi import (
    Frame,
    FrameParser,
    SiyiClient,
    SiyiNoReply,
    SiyiProtocolError,
    SiyiTransportError,
    SiyiValueError,
    UdpTransport,
    crc16_xmodem,
    decode_frame,
    encode_frame,
)

# Captured reply payloads.
FIRMWARE = bytes.fromhex("070300720a040073")
HARDWARE_ID = bytes.fromhex("373330323235343032300000")
ATTITUDE = bytes.fromhex("04000000000000000000feff")
GIMBAL_MODE = bytes.fromhex("01")
CODEC_MAIN = bytes.fromhex("01020005d00222061e")

Handler = Callable[[Frame, int], list[bytes]]


def reply(cmd: int, payload: bytes, seq: int = 0) -> bytes:
    return encode_frame(cmd, payload, seq=seq, ctrl=0x02)


def corrupt(frame: bytes) -> bytes:
    return frame[:-1] + bytes((frame[-1] ^ 0xFF,))


class FakeCamera:
    """Answers each valid request with the datagrams its handler returns; records what it was sent."""

    def __init__(self, handler: Handler) -> None:
        self._handler = handler
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.settimeout(0.02)
        self.port: int = self._sock.getsockname()[1]
        self.requests: list[Frame] = []
        self._counts: dict[int, int] = {}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="fake-siyi", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                data, source = self._sock.recvfrom(2048)
            except TimeoutError:
                continue
            except OSError:
                return
            frame = decode_frame(data)  # the client's frames go through the real decoder
            index = self._counts.get(frame.cmd, 0)
            self._counts[frame.cmd] = index + 1
            self.requests.append(frame)
            for datagram in self._handler(frame, index):
                self._sock.sendto(datagram, source)

    def sent(self, cmd: int) -> list[Frame]:
        return [frame for frame in self.requests if frame.cmd == cmd]

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        self._sock.close()


class Gimbal:
    """A scripted A8 mini: the captured answers to reads, the SDK document's answers to writes, no 0x81."""

    def __init__(self) -> None:
        self.yaw = 0.4
        self.pitch = 0.0
        self.mode = GIMBAL_MODE[0]
        self.mode_works = True
        self.tilt = 0.0  # added to the pitch the camera reports (an airframe that is not level)
        self.recentring = 0  # attitude reads left during which the gimbal still moves to centre
        self.codec = {1: CODEC_MAIN, 2: bytes.fromhex("02010005d002dc051e")}
        self.ip_reply: bytes | None = None

    def __call__(self, frame: Frame, index: int) -> list[bytes]:
        cmd, payload = frame.cmd, frame.payload
        if cmd == siyi.CMD_FIRMWARE_VERSION:
            return [reply(cmd, FIRMWARE)]
        if cmd == siyi.CMD_HARDWARE_ID:
            return [reply(cmd, HARDWARE_ID)]
        if cmd == siyi.CMD_GIMBAL_MODE:
            return [reply(cmd, bytes((self.mode,)))]
        if cmd == siyi.CMD_FUNCTION:
            # As measured on the A8 mini: no reply, 0x19 reports the new mode, the gimbal recentres.
            if self.mode_works and payload[0] in (3, 4, 5):
                self.mode = payload[0] - 3
                self.yaw = self.pitch = 0.0
                self.recentring = 4
            return []
        if cmd == siyi.CMD_ATTITUDE:
            moving = self.recentring > 0
            self.recentring = max(0, self.recentring - 1)
            return [reply(cmd, struct.pack("<6h", round(self.yaw * 10), round((self.pitch + self.tilt) * 10), 0, 0,
                                           500 if moving else 0, -2))]
        if cmd == siyi.CMD_GET_CODEC:
            return [reply(cmd, self.codec[payload[0]])]
        if cmd == siyi.CMD_SET_ANGLES:
            before = struct.pack("<3h", round(self.yaw * 10), round(self.pitch * 10), 0)
            yaw, pitch = struct.unpack("<hh", payload)
            if not self.recentring:  # as measured: an angle sent while recentring is overridden
                self.yaw, self.pitch = yaw / 10.0, pitch / 10.0
            return [reply(cmd, before)]
        if cmd == siyi.CMD_CENTRE:
            self.yaw = self.pitch = 0.0
            return [reply(cmd, b"\x01")]
        if cmd == siyi.CMD_SET_CODEC:
            self.codec[payload[0]] = payload[:8] + b"\x1e"
            return [reply(cmd, bytes((payload[0], 1)))]
        if cmd == siyi.CMD_GET_IP and self.ip_reply is not None:
            return [reply(cmd, self.ip_reply)]
        if cmd == siyi.CMD_SET_IP and self.ip_reply is not None:
            return [reply(cmd, b"\x01")]
        return []  # like the real unit: an unsupported command gets nothing


@pytest.fixture
def camera_factory() -> Iterator[Callable[[Handler], FakeCamera]]:
    cameras: list[FakeCamera] = []

    def make(handler: Handler) -> FakeCamera:
        cameras.append(FakeCamera(handler))
        return cameras[-1]

    yield make
    for camera in cameras:
        camera.close()


def connect(camera: FakeCamera, *, timeout_s: float = 0.25, retries: int = 2) -> SiyiClient:
    return SiyiClient.open("127.0.0.1", camera.port, bind="127.0.0.1", timeout_s=timeout_s, retries=retries)


class SilentTransport:
    """No camera at all, on a controlled clock: a wait takes exactly its timeout and returns nothing."""

    def __init__(self) -> None:
        self.now = 500.0
        self.sent: list[bytes] = []
        self.inbox: list[bytes] = []

    def clock(self) -> float:
        return self.now

    def send(self, data: bytes) -> None:
        self.sent.append(data)

    def recv(self, timeout_s: float) -> bytes | None:
        if self.inbox:
            self.now += 0.01
            return self.inbox.pop(0)
        self.now += timeout_s
        return None

    def close(self) -> None:
        pass


# -- wire codec --------------------------------------------------------------------------------------


def test_crc16_xmodem_known_answers() -> None:
    assert crc16_xmodem(b"123456789") == 0x31C3  # the CRC catalogue's check value for CRC-16/XMODEM
    assert crc16_xmodem(b"") == 0
    assert crc16_xmodem(b"\x00") == 0
    assert crc16_xmodem(b"A") == 0x58E5


def test_request_frame_layout_is_byte_exact() -> None:
    frame = encode_frame(siyi.CMD_FIRMWARE_VERSION, seq=0)
    assert frame.hex() == "556601000000000164c4"
    frame = encode_frame(siyi.CMD_GET_CODEC, b"\x01", seq=0x1234)
    assert frame[:8].hex() == "5566010100341220"  # STX, ctrl, length LE, sequence LE, command
    assert frame[8:9] == b"\x01"
    assert struct.unpack("<H", frame[-2:])[0] == crc16_xmodem(frame[:-2])


@pytest.mark.parametrize(("cmd", "payload"), [
    (0x01, FIRMWARE), (0x02, HARDWARE_ID), (0x0D, ATTITUDE), (0x19, GIMBAL_MODE), (0x20, CODEC_MAIN), (0x01, b""),
])
def test_captured_payloads_round_trip_through_the_frame_codec(cmd: int, payload: bytes) -> None:
    wire = encode_frame(cmd, payload, seq=7, ctrl=0x02)
    assert wire[7] == cmd
    assert wire[8:-2] == payload
    assert decode_frame(wire) == Frame(ctrl=0x02, seq=7, cmd=cmd, payload=payload)
    assert FrameParser().feed(wire) == [Frame(ctrl=0x02, seq=7, cmd=cmd, payload=payload)]


def test_decode_frame_names_each_fault() -> None:
    good = reply(0x0D, ATTITUDE)
    with pytest.raises(SiyiProtocolError, match="bad CRC"):
        decode_frame(corrupt(good))
    with pytest.raises(SiyiProtocolError, match="truncated"):
        decode_frame(good[:-3])
    with pytest.raises(SiyiProtocolError, match="truncated"):
        decode_frame(good[:5])
    with pytest.raises(SiyiProtocolError, match="start bytes"):
        decode_frame(b"\x00" + good[1:])
    with pytest.raises(SiyiProtocolError, match="trailing"):
        decode_frame(good + b"\x00")
    oversize = siyi.STX + struct.pack("<BHHB", 2, siyi.MAX_PAYLOAD + 1, 0, 0x0D) + bytes(20)
    with pytest.raises(SiyiProtocolError, match="oversize"):
        decode_frame(oversize)


def test_encode_frame_refuses_what_does_not_fit() -> None:
    assert len(encode_frame(0x01, bytes(siyi.MAX_PAYLOAD))) == siyi.MAX_FRAME
    with pytest.raises(SiyiValueError):
        encode_frame(0x01, bytes(siyi.MAX_PAYLOAD + 1))
    with pytest.raises(SiyiValueError):
        encode_frame(0x100)
    with pytest.raises(SiyiValueError):
        encode_frame(0x01, seq=0x10000)


def test_parser_resyncs_on_garbage_and_counts_what_it_drops() -> None:
    first, second = reply(0x0D, ATTITUDE, seq=1), reply(0x19, GIMBAL_MODE, seq=2)
    parser = FrameParser()
    frames = parser.feed(b"\x00\x55\x13" + first + b"\xff\xff" + second)
    assert [(f.cmd, f.seq) for f in frames] == [(0x0D, 1), (0x19, 2)]
    assert parser.skipped_bytes == 5
    assert parser.pending == 0
    assert parser.crc_errors == 0


def test_parser_rejects_bad_crc_and_finds_the_next_frame() -> None:
    parser = FrameParser()
    frames = parser.feed(corrupt(reply(0x0D, ATTITUDE)) + reply(0x19, GIMBAL_MODE))
    assert [f.cmd for f in frames] == [0x19]
    assert parser.crc_errors == 1


def test_parser_bounds_an_oversize_length() -> None:
    parser = FrameParser()
    header = siyi.STX + struct.pack("<BHHB", 2, 0xFFFF, 0, 0x0D)
    assert parser.feed(header) == []
    assert parser.oversize == 1
    # Nothing waits for the 64 KiB the header promised: the real frame right behind it is decoded.
    assert [f.cmd for f in parser.feed(reply(0x19, GIMBAL_MODE))] == [0x19]
    assert parser.pending == 0


def test_parser_joins_a_frame_split_at_every_byte_and_never_holds_more_than_one_frame() -> None:
    wire = reply(0x0D, ATTITUDE)
    for cut in range(1, len(wire)):
        parser = FrameParser()
        assert parser.feed(wire[:cut]) == []
        assert parser.pending == cut
        assert parser.feed(wire[cut:]) == [Frame(ctrl=2, seq=0, cmd=0x0D, payload=ATTITUDE)]
    parser = FrameParser()
    for _ in range(50):
        parser.feed(bytes(1000) + siyi.STX + b"\x02\x00\x02")  # each a frame start that never completes
        assert parser.pending < siyi.MAX_FRAME
    parser.reset()
    assert parser.pending == 0


# -- payload codecs ----------------------------------------------------------------------------------


def test_firmware_version_from_the_captured_reply() -> None:
    firmware = siyi.decode_firmware_version(FIRMWARE)
    assert (str(firmware.camera), str(firmware.gimbal), firmware.zoom) == ("0.3.7", "0.4.10", None)
    with_zoom = siyi.decode_firmware_version(FIRMWARE + bytes.fromhex("02010000"))
    assert str(with_zoom.zoom) == "0.1.2"
    with pytest.raises(SiyiProtocolError):
        siyi.decode_firmware_version(FIRMWARE[:7])


def test_hardware_id_from_the_captured_reply() -> None:
    hardware = siyi.decode_hardware_id(HARDWARE_ID)
    assert hardware.text == "7302254020"
    assert hardware.model == "A8 mini"
    assert siyi.decode_hardware_id(b"9912345678\x00\x00").model is None  # an unseen prefix is not guessed
    with pytest.raises(SiyiProtocolError):
        siyi.decode_hardware_id(bytes(12))
    with pytest.raises(SiyiProtocolError):
        siyi.decode_hardware_id(b"")


def test_attitude_mode_and_stream_from_the_captured_replies() -> None:
    attitude = siyi.decode_attitude(ATTITUDE)
    assert attitude == siyi.Attitude(0.4, 0.0, 0.0, 0.0, 0.0, -0.2)
    assert siyi.decode_gimbal_mode(GIMBAL_MODE).name == "follow"
    assert siyi.decode_gimbal_mode(b"\x09").name == "unknown(9)"
    stream = siyi.decode_stream_config(CODEC_MAIN)
    assert stream == siyi.StreamConfig(stream=1, encoding=2, width=1280, height=720, bitrate_kbps=1570,
                                       fps_inferred=30)
    assert (stream.stream_name, stream.encoding_name) == ("main", "h265")
    assert siyi.decode_stream_config(CODEC_MAIN[:8]).fps_inferred is None
    for decode, bad in ((siyi.decode_attitude, ATTITUDE[:11]), (siyi.decode_gimbal_mode, b""),
                        (siyi.decode_stream_config, CODEC_MAIN[:7])):
        with pytest.raises(SiyiProtocolError):
            decode(bad)


def test_write_encoders_match_the_documented_layouts() -> None:
    assert siyi.encode_set_angles(-10.0, -45.5) == struct.pack("<hh", -100, -455)
    assert siyi.encode_set_angles(135, 25) == struct.pack("<hh", 1350, 250)
    assert siyi.encode_centre() == b"\x01"
    assert siyi.encode_request_data_stream(1, 4) == b"\x01\x04"
    assert siyi.encode_set_codec(1, 2, 1280, 720, 1500) == bytes.fromhex("01020005d002dc0500")
    payload = siyi.encode_set_ip(ipaddress.IPv4Address("192.168.144.25"), ipaddress.IPv4Address("255.255.255.0"),
                                 ipaddress.IPv4Address("192.168.144.1"))
    assert siyi.decode_ip_config(payload).ip == ipaddress.IPv4Address("192.168.144.25")
    assert struct.unpack("<3I", payload)[0] == 0xC0A89019
    assert siyi.decode_gimbal_angles(struct.pack("<3h", 4, -900, 1)) == siyi.GimbalAngles(0.4, -90.0, 0.1)


@pytest.mark.parametrize(("yaw", "pitch"), [
    (135.1, 0.0), (-135.1, 0.0), (0.0, 25.1), (0.0, -90.1), (float("nan"), 0.0), (0.0, float("inf")),
])
def test_out_of_range_angles_are_refused_by_the_encoder(yaw: float, pitch: float) -> None:
    with pytest.raises(SiyiValueError):
        siyi.encode_set_angles(yaw, pitch)


def test_other_encoders_refuse_bad_arguments() -> None:
    for args in ((3, 1, 1280, 720, 1500), (1, 3, 1280, 720, 1500), (1, 1, 0, 720, 1500), (1, 1, 1280, 70000, 1500),
                 (1, 1, 1280, 720, 0)):
        with pytest.raises(SiyiValueError):
            siyi.encode_set_codec(*args)
    with pytest.raises(SiyiValueError):
        siyi.encode_request_data_stream(1, 8)
    with pytest.raises(SiyiValueError):
        siyi.encode_request_data_stream(2, 1)


# -- socket layer against the fake camera ------------------------------------------------------------


def test_reads_decode_the_captured_replies_over_udp(camera_factory: Callable[[Handler], FakeCamera]) -> None:
    table = {0x01: FIRMWARE, 0x02: HARDWARE_ID, 0x0D: ATTITUDE, 0x19: GIMBAL_MODE, 0x20: CODEC_MAIN}
    camera = camera_factory(lambda frame, _: [reply(frame.cmd, table[frame.cmd])])
    with connect(camera) as client:
        assert str(client.firmware_version().camera) == "0.3.7"
        assert client.hardware_id().text == "7302254020"
        assert client.attitude().roll_rate_dps == -0.2
        assert client.gimbal_mode().name == "follow"
        assert client.stream_config(siyi.STREAM_MAIN).width == 1280
        assert (client.stats.requests, client.stats.sends, client.stats.replies) == (5, 5, 5)
    requests = camera.requests
    assert [f.cmd for f in requests] == [0x01, 0x02, 0x0D, 0x19, 0x20]
    assert [f.seq for f in requests] == [0, 1, 2, 3, 4]
    assert all(f.ctrl == siyi.CTRL_NEED_ACK for f in requests)
    assert [f.payload for f in requests] == [b"", b"", b"", b"", b"\x01"]


def test_a_lost_datagram_is_retried_with_the_same_frame(camera_factory: Callable[[Handler], FakeCamera]) -> None:
    camera = camera_factory(lambda frame, index: [] if index == 0 else [reply(frame.cmd, ATTITUDE)])
    with connect(camera, timeout_s=0.15) as client:
        assert client.attitude().yaw_deg == 0.4
        assert client.stats.sends == 2
    assert [f.seq for f in camera.requests] == [0, 0]


def test_duplicate_replies_do_not_answer_the_next_request(camera_factory: Callable[[Handler], FakeCamera]) -> None:
    def handler(frame: Frame, index: int) -> list[bytes]:
        if frame.cmd == siyi.CMD_GET_CODEC:
            return [reply(frame.cmd, CODEC_MAIN)] * 3  # always claims "main", three times over
        return [reply(frame.cmd, GIMBAL_MODE)]

    camera = camera_factory(handler)
    with connect(camera, timeout_s=0.15, retries=0) as client:
        assert client.stream_config(siyi.STREAM_MAIN).bitrate_kbps == 1570
        time.sleep(0.1)  # the two duplicates are now queued on the socket
        assert client.gimbal_mode().name == "follow"
        assert client.stats.stale_drained == 2
        # A reply about the main stream is never taken as the sub stream's answer.
        with pytest.raises(SiyiNoReply):
            client.stream_config(siyi.STREAM_SUB)


def test_unrelated_and_pushed_frames_before_the_reply_are_passed_over(
        camera_factory: Callable[[Handler], FakeCamera]) -> None:
    pushed = struct.pack("<6h", 100, -450, 0, 0, 0, 0)
    camera = camera_factory(lambda frame, _: [
        reply(siyi.CMD_ATTITUDE, pushed), reply(siyi.CMD_GIMBAL_MODE, GIMBAL_MODE),
        reply(siyi.CMD_ATTITUDE, pushed) + reply(frame.cmd, FIRMWARE),  # two frames in one datagram
    ])
    with connect(camera) as client:
        assert str(client.firmware_version().gimbal) == "0.4.10"
        assert client.stats.unrelated_frames == 3
        assert client.stats.sends == 1
        assert client.last_pushed_attitude is not None
        assert client.last_pushed_attitude[0].pitch_deg == -45.0


@pytest.mark.parametrize(("bad", "reason"), [
    (corrupt(reply(0x0D, ATTITUDE)), "bad CRC"),
    (reply(0x0D, ATTITUDE)[:-4], "truncated"),
    (siyi.STX + struct.pack("<BHHB", 2, 0xFFFF, 0, 0x0D) + bytes(30), "oversize"),
    (b"not a frame at all", "not a frame"),
])
def test_malformed_replies_are_a_protocol_error_not_a_timeout(
        camera_factory: Callable[[Handler], FakeCamera], bad: bytes, reason: str) -> None:
    camera = camera_factory(lambda frame, _: [bad])
    with connect(camera, timeout_s=0.1, retries=1) as client:
        with pytest.raises(SiyiProtocolError, match=reason):
            client.attitude()
        assert client.stats.sends == 2
        assert client.stats.malformed_datagrams == 2


def test_a_malformed_reply_then_a_good_one_succeeds(camera_factory: Callable[[Handler], FakeCamera]) -> None:
    camera = camera_factory(lambda frame, index: [corrupt(reply(frame.cmd, ATTITUDE))] if index == 0
                            else [reply(frame.cmd, ATTITUDE)])
    with connect(camera, timeout_s=0.1) as client:
        assert client.attitude().yaw_deg == 0.4
        assert client.stats.malformed_datagrams == 1


def test_a_valid_frame_with_a_wrong_payload_length_is_a_protocol_error(
        camera_factory: Callable[[Handler], FakeCamera]) -> None:
    camera = camera_factory(lambda frame, _: [reply(frame.cmd, ATTITUDE[:10])])
    with connect(camera) as client, pytest.raises(SiyiProtocolError, match="10 bytes, expected 12"):
        client.attitude()


def test_silence_over_a_real_socket_is_bounded_and_reported_as_no_reply(
        camera_factory: Callable[[Handler], FakeCamera]) -> None:
    camera = camera_factory(lambda frame, _: [])
    with connect(camera, timeout_s=0.1, retries=2) as client:
        started = time.monotonic()
        with pytest.raises(SiyiNoReply, match="not supported by this firmware, or camera unreachable"):
            client.firmware_version()
        elapsed = time.monotonic() - started
    assert 0.25 <= elapsed < 2.0
    assert len(camera.sent(siyi.CMD_FIRMWARE_VERSION)) == 3


def test_unsupported_get_ip_gets_no_reply_and_the_client_still_works(
        camera_factory: Callable[[Handler], FakeCamera]) -> None:
    camera = camera_factory(Gimbal())
    with connect(camera, timeout_s=0.1, retries=3) as client:
        with pytest.raises(SiyiNoReply, match="0x81"):
            client.ip_config()
        assert len(camera.sent(siyi.CMD_GET_IP)) == 4
        assert client.hardware_id().model == "A8 mini"


def test_timeout_on_a_controlled_clock_is_exactly_timeout_times_tries() -> None:
    transport = SilentTransport()
    client = SiyiClient(transport, timeout_s=1.5, retries=2, clock=transport.clock)
    with pytest.raises(SiyiNoReply, match=r"3 tries over 4\.5 s"):
        client.attitude()
    assert transport.now == pytest.approx(500.0 + 4.5)
    assert len(transport.sent) == 3
    assert len(set(transport.sent)) == 1  # a retry is the same frame, sequence number included
    with pytest.raises(SiyiNoReply):
        client.gimbal_mode()
    assert decode_frame(transport.sent[-1]).seq == 1


def test_a_flood_of_unrelated_frames_cannot_extend_the_wait() -> None:
    transport = SilentTransport()
    client = SiyiClient(transport, timeout_s=1.0, retries=0, clock=transport.clock)

    class Flood(list[bytes]):
        def __bool__(self) -> bool:
            return True

        def pop(self, _index: object = 0) -> bytes:
            return reply(siyi.CMD_ATTITUDE, ATTITUDE)

    client._drain = lambda: None  # type: ignore[method-assign]  # the flood never drains; the wait is the subject
    transport.inbox = Flood()
    with pytest.raises(SiyiNoReply):
        client.gimbal_mode()
    assert transport.now <= 500.0 + 1.0 + 0.011
    assert client.stats.unrelated_frames >= 99


def test_sequence_numbers_wrap_at_16_bits() -> None:
    transport = SilentTransport()
    client = SiyiClient(transport, timeout_s=0.1, retries=0, clock=transport.clock)
    client._seq = 0xFFFF
    for _ in range(2):
        with pytest.raises(SiyiNoReply):
            client.attitude()
    assert [decode_frame(wire).seq for wire in transport.sent] == [0xFFFF, 0]


def test_out_of_range_angles_send_nothing(camera_factory: Callable[[Handler], FakeCamera]) -> None:
    camera = camera_factory(Gimbal())
    with connect(camera) as client:
        for yaw, pitch in ((0.0, 26.0), (0.0, -91.0), (136.0, 0.0), (-136.0, 0.0)):
            with pytest.raises(SiyiValueError):
                client.set_angles(yaw, pitch)
        assert client.stats.sends == 0
        assert client.set_angles(10.0, -45.0) == siyi.GimbalAngles(0.4, 0.0, 0.0)
        assert client.attitude().pitch_deg == -45.0
    assert [f.payload for f in camera.sent(siyi.CMD_SET_ANGLES)] == [struct.pack("<hh", 100, -450)]


def test_pushed_attitude_frames_are_read_after_a_stream_request(
        camera_factory: Callable[[Handler], FakeCamera]) -> None:
    camera = camera_factory(lambda frame, _: [reply(frame.cmd, b"\x01"), reply(siyi.CMD_ATTITUDE, ATTITUDE)])
    with connect(camera) as client:
        assert client.request_attitude_stream(4) == 1
        pushed = client.wait_for_attitude(0.5)
        assert pushed is not None
        assert pushed.yaw_deg == 0.4
        assert client.wait_for_attitude(0.05) is None
    assert camera.sent(siyi.CMD_REQUEST_DATA_STREAM)[0].payload == b"\x01\x04"


def test_socket_faults_are_typed_errors() -> None:
    with pytest.raises(SiyiTransportError, match="bind"):
        UdpTransport("127.0.0.1", 37260, bind="203.0.113.7")  # TEST-NET-3: not an address of this host
    with pytest.raises(SiyiTransportError, match="resolve"):
        UdpTransport("not an address", 37260)
    with pytest.raises(SiyiValueError):
        UdpTransport("127.0.0.1", 0)
    transport = UdpTransport("127.0.0.1", 9, bind="127.0.0.1")
    transport.close()
    with pytest.raises(SiyiTransportError):
        transport.send(b"x")
    with pytest.raises(SiyiTransportError):
        transport.recv(0.0)
    for kwargs in ({"timeout_s": 0.0}, {"timeout_s": float("nan")}, {"timeout_s": 31.0}, {"retries": -1},
                   {"retries": 11}):
        with pytest.raises(SiyiValueError):
            SiyiClient(SilentTransport(), **kwargs)


def test_datagrams_from_another_address_are_not_the_cameras() -> None:
    # The transport expects 127.0.0.2; a sender on 127.0.0.1 is someone else.
    transport = UdpTransport("127.0.0.2", 37260, bind="127.0.0.1")
    other = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        other.bind(("127.0.0.1", 0))
        other.sendto(reply(0x0D, ATTITUDE), transport._sock.getsockname())
        assert transport.recv(0.5) is None
        assert transport.foreign_datagrams == 1
    finally:
        other.close()
        transport.close()


# -- CLI ---------------------------------------------------------------------------------------------


def cli(camera: FakeCamera, *argv: str) -> int:
    return siyi_cli.main([*argv, "--host", "127.0.0.1", "--port", str(camera.port), "--bind", "127.0.0.1",
                          "--timeout", "0.1", "--retries", "1"], sleep=lambda _: None)


def test_cli_probe_json(camera_factory: Callable[[Handler], FakeCamera], capsys: pytest.CaptureFixture[str]) -> None:
    camera = camera_factory(Gimbal())
    assert cli(camera, "probe", "--json") == 0
    result = json.loads(capsys.readouterr().out)
    assert set(result) == {"host", "port", "ok", "reason", "firmware", "hardware_id", "model", "attitude",
                           "gimbal_mode", "stream_main", "stream_sub", "ip_config_supported", "errors"}
    assert result["ok"] is True
    assert result["firmware"] == {"camera": "0.3.7", "gimbal": "0.4.10", "zoom": None, "raw": FIRMWARE.hex()}
    assert (result["hardware_id"], result["model"], result["gimbal_mode"]) == ("7302254020", "A8 mini", "follow")
    assert result["attitude"]["yaw_deg"] == 0.4
    assert result["stream_main"] == {"stream": "main", "codec": "h265", "width": 1280, "height": 720,
                                     "bitrate_kbps": 1570, "fps_inferred": 30}
    assert result["stream_sub"]["codec"] == "h264"
    assert result["ip_config_supported"] is False
    assert result["errors"] == {}
    # Read-only: nothing that changes the camera was sent.
    assert {f.cmd for f in camera.requests} == {0x01, 0x02, 0x0D, 0x19, 0x20, 0x81}


def test_cli_probe_text(camera_factory: Callable[[Handler], FakeCamera], capsys: pytest.CaptureFixture[str]) -> None:
    camera = camera_factory(Gimbal())
    assert cli(camera, "probe") == 0
    out = capsys.readouterr().out
    assert "camera 0.3.7, gimbal 0.4.10" in out
    assert "7302254020 (A8 mini)" in out
    assert "main: h265 1280x720 1570 kbit/s 30 fps (fps inferred)" in out
    assert "0x81 no reply (not supported by this firmware)" in out


def test_cli_probe_of_a_silent_camera_fails_with_one_line(
        camera_factory: Callable[[Handler], FakeCamera], capsys: pytest.CaptureFixture[str]) -> None:
    camera = camera_factory(lambda frame, _: [])
    assert cli(camera, "probe", "--json") == 1
    captured = capsys.readouterr()
    result = json.loads(captured.out)
    assert result["ok"] is False
    assert "no reply to command 0x01" in result["reason"]
    assert captured.err.count("\n") == 1
    assert captured.err.startswith("siyi: probe failed: no reply to command 0x01")
    assert {f.cmd for f in camera.requests} == {0x01}  # the rest is not asked of a camera that is not there


def test_cli_probe_with_only_the_basics_still_succeeds(
        camera_factory: Callable[[Handler], FakeCamera], capsys: pytest.CaptureFixture[str]) -> None:
    table = {0x01: FIRMWARE, 0x02: HARDWARE_ID}
    camera = camera_factory(lambda frame, _: [reply(frame.cmd, table[frame.cmd])] if frame.cmd in table else [])
    assert cli(camera, "probe", "--json") == 0
    result = json.loads(capsys.readouterr().out)
    assert result["attitude"] is None
    assert set(result["errors"]) == {"attitude", "gimbal_mode", "stream_main", "stream_sub"}
    assert cli(camera, "probe") == 0
    assert "attitude     no answer" in capsys.readouterr().out


def test_cli_attitude_watch(camera_factory: Callable[[Handler], FakeCamera],
                            capsys: pytest.CaptureFixture[str]) -> None:
    camera = camera_factory(Gimbal())
    assert cli(camera, "attitude", "--watch", "3") == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 3
    assert lines[0].startswith("yaw +0.4 pitch +0.0 roll +0.0 deg")
    assert {f.cmd for f in camera.requests} == {0x0D}


def test_cli_set_pitch_prints_before_and_after_and_verifies(
        camera_factory: Callable[[Handler], FakeCamera], capsys: pytest.CaptureFixture[str]) -> None:
    gimbal = Gimbal()
    camera = camera_factory(gimbal)
    assert cli(camera, "set-pitch", "-45", "--yaw", "10") == 0
    out = capsys.readouterr().out
    assert "before  yaw +0.4 pitch +0.0" in out
    assert "after   yaw +10.0 pitch -45.0" in out
    assert (gimbal.yaw, gimbal.pitch) == (10.0, -45.0)


def test_cli_set_pitch_out_of_range_sends_nothing(
        camera_factory: Callable[[Handler], FakeCamera], capsys: pytest.CaptureFixture[str]) -> None:
    camera = camera_factory(Gimbal())
    assert cli(camera, "set-pitch", "40") == 2
    assert cli(camera, "set-pitch", "-10", "--yaw", "170") == 2
    assert "refused, nothing sent" in capsys.readouterr().err
    time.sleep(0.05)
    assert camera.requests == []


def test_cli_set_pitch_fails_when_the_gimbal_does_not_move(
        camera_factory: Callable[[Handler], FakeCamera], capsys: pytest.CaptureFixture[str]) -> None:
    gimbal = Gimbal()

    def stuck(frame: Frame, index: int) -> list[bytes]:
        if frame.cmd == siyi.CMD_SET_ANGLES:
            return [reply(frame.cmd, struct.pack("<3h", 4, 0, 0))]
        return gimbal(frame, index)

    camera = camera_factory(stuck)
    now = [0.0]

    def clock() -> float:
        now[0] += 1.0
        return now[0]

    argv = ["set-pitch", "-45", "--settle", "5", "--host", "127.0.0.1", "--port", str(camera.port),
            "--timeout", "0.2"]
    assert siyi_cli.main(argv, clock=clock, sleep=lambda _: None) == 1
    assert "gimbal not within 2 deg" in capsys.readouterr().err
    assert len(camera.sent(siyi.CMD_SET_ANGLES)) == 1
    assert 2 <= len(camera.sent(siyi.CMD_ATTITUDE)) <= 8  # before, then a bounded number of read-backs


def test_cli_set_mode_reads_the_mode_back_and_restores_the_pitch(
        camera_factory: Callable[[Handler], FakeCamera], capsys: pytest.CaptureFixture[str]) -> None:
    gimbal = Gimbal()
    gimbal.pitch = -40.0
    camera = camera_factory(gimbal)
    assert cli(camera, "set-mode", "fpv", "--pitch", "-30") == 0
    out = capsys.readouterr().out
    assert "before  mode follow" in out and "sent    mode fpv (read back: fpv)" in out
    # The mode change recentred the gimbal; the pitch was commanded again after it.
    assert (gimbal.mode, gimbal.pitch) == (2, -30.0)
    assert "against the airframe (fpv)" in out


def test_cli_set_mode_fpv_does_not_judge_a_reading_taken_against_the_horizon(
        camera_factory: Callable[[Handler], FakeCamera], capsys: pytest.CaptureFixture[str]) -> None:
    gimbal = Gimbal()
    gimbal.mode = 2
    gimbal.tilt = -5.0  # the drone sits 5 degrees nose-down: the camera reports the command plus that
    camera = camera_factory(gimbal)
    assert cli(camera, "set-mode", "fpv", "--pitch", "-40") == 0
    out = capsys.readouterr().out
    assert "after   yaw +0.0 pitch -45.0" in out and "only with the drone level" in out
    # The same reading in follow mode is a failure: there the angle is held against the horizon.
    gimbal.mode = 1
    assert cli(camera, "set-mode", "follow", "--pitch", "-40") != 0


def test_cli_set_mode_already_set_sends_nothing_and_keeps_the_angle(
        camera_factory: Callable[[Handler], FakeCamera], capsys: pytest.CaptureFixture[str]) -> None:
    gimbal = Gimbal()
    gimbal.pitch = -40.0
    camera = camera_factory(gimbal)
    assert cli(camera, "set-mode", "follow") == 0
    assert "kept    mode follow" in capsys.readouterr().out
    assert gimbal.pitch == -40.0
    assert camera.sent(siyi.CMD_FUNCTION) == []


def test_cli_set_mode_fails_when_the_read_back_differs(
        camera_factory: Callable[[Handler], FakeCamera], capsys: pytest.CaptureFixture[str]) -> None:
    gimbal = Gimbal()
    gimbal.mode_works = False
    camera = camera_factory(gimbal)
    clock = iter(range(100))
    status = siyi_cli.main(["set-mode", "lock", "--host", "127.0.0.1", "--port", str(camera.port), "--bind",
                            "127.0.0.1", "--timeout", "0.1", "--retries", "1"],
                           clock=lambda: float(next(clock)), sleep=lambda _: None)
    assert status != 0
    assert "gimbal mode is follow, not lock" in capsys.readouterr().err


def test_set_mode_refuses_an_unknown_mode_and_an_out_of_range_pitch_before_sending(
        camera_factory: Callable[[Handler], FakeCamera], capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(siyi.SiyiValueError):
        siyi.encode_set_mode("spin")
    assert siyi.encode_set_mode("lock") == b"\x03" and siyi.encode_set_mode("fpv") == b"\x05"
    camera = camera_factory(Gimbal())
    assert cli(camera, "set-mode", "fpv", "--pitch", "-120") != 0
    assert camera.requests == []


def test_cli_centre(camera_factory: Callable[[Handler], FakeCamera], capsys: pytest.CaptureFixture[str]) -> None:
    gimbal = Gimbal()
    gimbal.pitch = -60.0
    camera = camera_factory(gimbal)
    assert cli(camera, "centre") == 0
    assert "after   yaw +0.0 pitch +0.0" in capsys.readouterr().out
    assert camera.sent(siyi.CMD_CENTRE)[0].payload == b"\x01"


def test_cli_set_stream_reads_back(camera_factory: Callable[[Handler], FakeCamera],
                                   capsys: pytest.CaptureFixture[str]) -> None:
    camera = camera_factory(Gimbal())
    assert cli(camera, "set-stream", "--width", "1920", "--height", "1080", "--bitrate-kbps", "4000",
               "--codec", "h264") == 0
    out = capsys.readouterr().out
    assert "before  main: h265 1280x720 1570 kbit/s" in out
    assert "after   main: h264 1920x1080 4000 kbit/s" in out
    assert camera.sent(siyi.CMD_SET_CODEC)[0].payload == struct.pack("<BBHHHB", 1, 1, 1920, 1080, 4000, 0)


def test_cli_set_stream_fails_when_the_read_back_differs(
        camera_factory: Callable[[Handler], FakeCamera], capsys: pytest.CaptureFixture[str]) -> None:
    gimbal = Gimbal()

    def ignores(frame: Frame, index: int) -> list[bytes]:
        if frame.cmd == siyi.CMD_SET_CODEC:
            return [reply(frame.cmd, bytes((frame.payload[0], 1)))]  # acknowledges, changes nothing
        return gimbal(frame, index)

    camera = camera_factory(ignores)
    now = [0.0]

    def clock() -> float:
        now[0] += 2.0
        return now[0]

    argv = ["set-stream", "--width", "640", "--height", "360", "--bitrate-kbps", "800", "--codec", "h264",
            "--stream", "sub", "--settle", "4", "--host", "127.0.0.1", "--port", str(camera.port)]
    assert siyi_cli.main(argv, clock=clock, sleep=lambda _: None) == 1
    assert "does not read back as requested" in capsys.readouterr().err


def test_cli_set_ip_is_refused_when_get_ip_gets_no_reply(
        camera_factory: Callable[[Handler], FakeCamera], capsys: pytest.CaptureFixture[str]) -> None:
    camera = camera_factory(Gimbal())
    assert cli(camera, "set-ip", "--ip", "192.168.144.26", "--mask", "255.255.255.0",
               "--gateway", "192.168.144.1") == 2
    err = capsys.readouterr().err
    assert "set-ip refused" in err
    assert "nothing was sent" in err
    assert camera.sent(siyi.CMD_SET_IP) == []


def test_cli_set_ip_is_refused_when_the_reported_address_does_not_decode_to_the_host(
        camera_factory: Callable[[Handler], FakeCamera], capsys: pytest.CaptureFixture[str]) -> None:
    gimbal = Gimbal()
    gimbal.ip_reply = bytes([127, 0, 0, 1, 255, 0, 0, 0, 127, 0, 0, 1])  # network byte order: decodes to 1.0.0.127
    camera = camera_factory(gimbal)
    assert cli(camera, "set-ip", "--ip", "127.0.0.2", "--mask", "255.0.0.0", "--gateway", "127.0.0.1") == 2
    assert "decodes to 1.0.0.127, not 127.0.0.1" in capsys.readouterr().err
    assert camera.sent(siyi.CMD_SET_IP) == []


def test_cli_set_ip_sends_only_when_get_ip_matches_the_host(
        camera_factory: Callable[[Handler], FakeCamera], capsys: pytest.CaptureFixture[str]) -> None:
    gimbal = Gimbal()
    gimbal.ip_reply = struct.pack("<3I", 0x7F000001, 0xFF000000, 0x7F000001)
    camera = camera_factory(gimbal)
    assert cli(camera, "set-ip", "--ip", "127.0.0.2", "--mask", "255.0.0.0", "--gateway", "127.0.0.1") == 0
    assert camera.sent(siyi.CMD_SET_IP)[0].payload == struct.pack("<3I", 0x7F000002, 0xFF000000, 0x7F000001)
    assert "before  ip 127.0.0.1" in capsys.readouterr().out


def test_cli_reports_a_bind_failure_without_a_traceback(capsys: pytest.CaptureFixture[str]) -> None:
    assert siyi_cli.main(["probe", "--host", "127.0.0.1", "--bind", "203.0.113.7"]) == 1
    assert "cannot bind" in capsys.readouterr().err


# -- scope -------------------------------------------------------------------------------------------


def test_only_the_gimbal_keeper_and_the_doctor_reach_the_camera_sdk_from_the_service() -> None:
    """The service publishes only to the node's loopback API v2 (AGENTS.md). The camera's SDK is reached from
    three places and no other: gimbal.py (the keeper, only with a `gimbal:` section), gimbal_stream.py (the
    attitude stream, only with gimbal.attitude_stream.enabled) and doctor.py (read-only checks), all through
    siyi.py. The operator tools (siyi_cli.py, and gimbal_bench.py, the stream's bench test) stay separate entries
    that nothing imports."""
    package = Path(siyi.__file__).parent
    importers: dict[str, set[str]] = {}
    for path in sorted(package.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names: list[str] = []
            if isinstance(node, ast.ImportFrom):
                names = [node.module or "", *(alias.name for alias in node.names)]
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            for name in names:
                if name.split(".")[-1] in {"siyi", "siyi_cli", "siyi_pointing"}:
                    importers.setdefault(name.split(".")[-1], set()).add(path.name)
    assert importers.get("siyi_cli", set()) == set()
    assert importers["siyi_pointing"] == {"siyi_cli.py", "gimbal.py"}
    # app.py names SiyiClient only as the type of the keeper's injected connection.
    # gimbal_stream.py: the attitude stream's worker (only with gimbal.attitude_stream.enabled), its own socket.
    # gimbal_bench.py: the stream's bench test, an operator tool the service never imports (asserted below).
    assert importers["siyi"] == {"siyi_cli.py", "siyi_pointing.py", "gimbal.py", "gimbal_stream.py", "gimbal_bench.py",
                                 "doctor.py", "app.py"}
    assert not any("gimbal_bench" in path.read_text(encoding="utf-8") for path in package.glob("*.py")
                   if path.name != "gimbal_bench.py")
