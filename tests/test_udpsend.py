"""udpsend.py: the encoder's MPEG-TS to the ground station without ever blocking the encoder. A fake socket
and neighbour table on a controlled clock (send errors, the station absent then appearing, a refusing port,
pacing, the bounded queue), the procfs parsers, and the real kernel over loopback."""

from __future__ import annotations

import contextlib
import errno
import ipaddress
import logging
import os
import socket
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from conftest import FakeClock, make_config

from swarm_payload import udpsend
from swarm_payload.config import ConfigError, VideoOutConfig
from swarm_payload.udpsend import (
    ARP_RECHECK_S,
    DATAGRAM_BYTES,
    NEIGH_POLL_S,
    NULL_TS_PACKET,
    REFUSED_HOLD_S,
    TS_PACKET_BYTES,
    PipeSource,
    ProcNeighbours,
    UdpSender,
    arp_resolved,
    route_for,
    wanted_sndbuf,
)

TARGET = "192.168.144.30:5600"
RATE_BPS = 2000 * 1000 / 8  # the default bitrate, bytes per second
PACE_S = DATAGRAM_BYTES / (RATE_BPS * 1.5)  # one datagram's interval at the paced rate (3.5 ms)


def cfg(**values: Any) -> VideoOutConfig:
    return make_config(video_out={"enabled": True, "sink": "udp", "udp_target": TARGET, **values}).video_out


def ts_packet(stamp_ms: int, pid: int = 0x100) -> bytes:
    """One MPEG-TS packet whose payload carries `stamp_ms` (the controlled clock when it was written)."""
    return bytes((0x47, pid >> 8, pid & 0xFF, 0x10)) + stamp_ms.to_bytes(8, "big") + b"\0" * (TS_PACKET_BYTES - 12)


def stamp_of(datagram: bytes) -> int:
    return int.from_bytes(datagram[4:12], "big")


class FakeSource:
    """The encoder's stdout: what `write` put there is returned by the next read; an empty read costs its
    timeout on the clock (a real select would wait that long)."""

    def __init__(self, clock: FakeClock) -> None:
        self.clock, self.chunks, self.ended, self.reads = clock, list[bytes](), False, 0

    def write(self, data: bytes) -> None:
        self.chunks.append(data)

    def read(self, max_bytes: int, timeout_s: float) -> bytes | None:
        self.reads += 1
        if self.chunks:
            data = self.chunks.pop(0)
            if len(data) > max_bytes:
                self.chunks.insert(0, data[max_bytes:])
                data = data[:max_bytes]
            return data
        if self.ended:
            return None
        self.clock.advance(max(timeout_s, 1e-4))
        return b""


class FakeSocket:
    """Each send takes the next scripted outcome (None: sent; an errno: that OSError), then succeeds."""

    def __init__(self, clock: FakeClock) -> None:
        self.clock = clock
        self.script: list[int | None] = []
        self.always: int | None = None
        self.sent: list[tuple[int, bytes]] = []
        self.tried: list[tuple[int, bytes]] = []  # every send, failed ones too
        self.sndbuf = 0
        self.closed = False

    def setblocking(self, flag: bool) -> None:
        assert flag is False

    def setsockopt(self, level: int, option: int, value: int) -> None:
        self.sndbuf = min(value, 212992) * 2  # Linux: capped at wmem_max, then doubled

    def getsockopt(self, level: int, option: int) -> int:
        return self.sndbuf

    def connect(self, address: tuple[str, int]) -> None:
        assert address == ("192.168.144.30", 5600)

    def send(self, data: bytes) -> int:
        self.tried.append((self.clock.ns, data))
        outcome = self.script.pop(0) if self.script else self.always
        if outcome is not None:
            raise OSError(outcome, os.strerror(outcome))
        self.sent.append((self.clock.ns, data))
        return len(data)

    def close(self) -> None:
        self.closed = True

    def video(self) -> list[tuple[int, bytes]]:
        return [(t, d) for t, d in self.sent if d != NULL_TS_PACKET]


class FakeNeighbours:
    def __init__(self, state: udpsend.Lookup = "resolved") -> None:
        self.state = state

    def lookup(self, target: ipaddress.IPv4Address) -> tuple[udpsend.Lookup, str | None]:
        return self.state, "eth0"


class Rig:
    def __init__(self, state: udpsend.Lookup = "resolved", **values: Any) -> None:
        self.clock = FakeClock()
        self.sock = FakeSocket(self.clock)
        self.neigh = FakeNeighbours(state)
        self.source = FakeSource(self.clock)
        self.sender = UdpSender(cfg(**values), now_ns=self.clock, make_socket=lambda: self.sock,
                                neighbours=self.neigh, sysctl_read=lambda _p: "212992\n")
        self.states: list[str] = []
        self._next_frame_ns = self.clock.ns

    def ms(self) -> int:
        return self.clock.ns // 1_000_000

    def run(self, seconds: float, *, fps: int = 15, frame_packets: int = 89) -> None:
        """The encoder writes a frame of `frame_packets` TS packets (89 x 188 B x 15 fps = 2 Mbit/s) every
        1/fps s, in one write as ffmpeg's flush_packets does; the sender pumps in between."""
        end = self.clock.ns + int(seconds * 1e9)
        while self.clock.ns < end:
            if self.clock.ns >= self._next_frame_ns:
                self.source.write(b"".join(ts_packet(self.ms()) for _ in range(frame_packets)))
                self._next_frame_ns += 1_000_000_000 // fps
            assert self.sender.pump(self.source)
            if not self.states or self.states[-1] != self.sender.receiver:
                self.states.append(self.sender.receiver)


# ---- errors, the receiver's state, and the encoder never waiting -----------------------------------

def test_send_errors_are_counted_drops_and_the_state_follows_the_station() -> None:
    rig = Rig("unresolved")
    rig.run(2.0)  # no station: nothing but probes leaves
    assert rig.sender.receiver == "not_resolved" and rig.sock.video() == []
    assert rig.sender.probes >= 4 and all(d == NULL_TS_PACKET for _, d in rig.sock.sent)
    # The station answers ARP, but nothing listens on the port; the kernel is also short of buffers.
    rig.neigh.state = "resolved"
    rig.sock.script = [errno.EAGAIN, errno.ENOBUFS, errno.ECONNREFUSED]
    rig.run(1.0)
    assert rig.sender.receiver == "refused"
    rig.run(REFUSED_HOLD_S + 0.5)  # the viewer opened the port: no refusal any more
    assert rig.sender.receiver == "reachable"
    # A refusal is the answer to a datagram, so the station is "reachable" for the first sends after its
    # address resolves, then "refused" once the port's ICMP answer comes back.
    assert rig.states == ["not_resolved", "reachable", "refused", "reachable"]
    stats = rig.sender.stats()
    assert stats["send_drops"] == {"EAGAIN": 1, "ENOBUFS": 1, "ECONNREFUSED": 1}
    # Frames kept flowing: video sent once the station was there, about the bitrate's worth.
    sent_bytes = sum(len(d) for _, d in rig.sock.video())
    assert sent_bytes > 0.8 * RATE_BPS * (REFUSED_HOLD_S + 1.0)
    # The source was read dry the whole time: the encoder never waited for the network.
    assert rig.source.chunks == []


def test_host_unreachable_holds_video_until_the_address_resolves_again() -> None:
    rig = Rig("resolved")
    rig.run(1.0)
    rig.sock.always = errno.EHOSTUNREACH  # the kernel gave up on the station's address
    rig.neigh.state = "unresolved"
    rig.run(0.1)
    assert rig.sender.receiver == "not_resolved"
    sent_before = len(rig.sock.sent)
    rig.run(3.0)
    # Held: only probes were tried (and failed, counted); no video was handed to the kernel to be queued.
    assert rig.sender.stats()["send_drops"]["EHOSTUNREACH"] <= 3.0 / 0.5 + 3
    assert len(rig.sock.sent) == sent_before
    rig.sock.always = None
    rig.neigh.state = "resolved"
    rig.run(1.0)
    assert rig.sender.receiver == "reachable" and len(rig.sock.video()) > sent_before


@pytest.mark.parametrize("code", [errno.EAGAIN, errno.ENOBUFS, errno.ENETUNREACH, errno.EPERM, errno.ECONNREFUSED,
                                  errno.EHOSTUNREACH])
def test_no_send_error_stops_the_reading(code: int) -> None:
    rig = Rig("resolved")
    rig.sock.always = code
    rig.run(2.0)
    assert rig.source.chunks == [] and rig.sender.stats()["send_drops"][errno.errorcode[code]] > 0


def test_a_duplicate_state_is_logged_once(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="swarm_payload.udpsend")
    rig = Rig("unresolved")
    rig.run(5.0)  # 25 neighbour polls, all "unresolved"
    rig.neigh.state = "resolved"
    rig.run(1.0)
    events = [r for r in caplog.records if r.getMessage() == "video-receiver"]
    assert [r.fields["state"] for r in events] == ["not_resolved", "reachable"]  # type: ignore[attr-defined]
    assert all(r.levelno == logging.INFO for r in events)


# ---- the station appearing: fast, and nothing old -------------------------------------------------

def test_when_the_station_appears_video_leaves_at_once_and_none_is_older_than_the_bound() -> None:
    rig = Rig("unresolved")
    rig.run(20.0)  # twenty seconds without a station, the encoder writing all along
    assert rig.sock.video() == []
    appeared_ns = rig.clock.ns
    rig.neigh.state = "resolved"
    rig.run(2.0)
    video = rig.sock.video()
    first_ns = video[0][0]
    # Seen at the next neighbour poll, then the first datagram within one pacing interval.
    assert (first_ns - appeared_ns) / 1e9 <= NEIGH_POLL_S + PACE_S
    # Nothing older than the queue bound (250 ms) left: written within the bound before it was sent.
    ages_ms = [t // 1_000_000 - stamp_of(d) for t, d in video]
    assert max(ages_ms) <= 250 and rig.sender.stats()["max_send_age_ms"] <= 250
    assert rig.sender.stats()["expired_drops"] > 0  # the twenty seconds were dropped, and counted


# ---- pacing and the bounded queue -------------------------------------------------------------------

def test_a_key_picture_bigger_than_the_encoders_rate_buffer_is_sent_whole() -> None:
    """Drone 1, 2026-12-22: a queue of 250 ms at the video rate (62.5 kB) cut key pictures with their MPEG-TS
    overhead. A 70 kB picture (the 62.5 kB buffer plus 12 % overhead) arriving at once is now sent whole."""
    rig = Rig("resolved")
    rig.source.write(b"".join(ts_packet(i) for i in range(7 * 53)))  # 53 datagrams = 69.7 kB
    for _ in range(3000):
        rig.sender.pump(rig.source)
    assert rig.sender.stats()["queue_drops"] == 0 and len(rig.sock.video()) == 53
    assert rig.sender.stats()["max_send_age_ms"] <= 250


def test_a_key_picture_is_paced_never_more_than_two_back_to_back() -> None:
    rig = Rig("resolved")
    rig.source.write(b"".join(ts_packet(0) for _ in range(7 * 40)))  # a 52 KB key picture in one write
    for _ in range(2000):
        rig.sender.pump(rig.source)
    times = [t for t, _ in rig.sock.video()]
    assert len(times) == 40
    assert max(Counter(times).values()) <= 2
    # Over the whole picture: no faster than the paced rate plus the two-datagram burst.
    span_s = (times[-1] - times[0]) / 1e9
    assert 2 * DATAGRAM_BYTES + RATE_BPS * 1.5 * span_s * 1.01 >= 40 * DATAGRAM_BYTES
    # and not much slower either (the pacing is the rate, not a crawl)
    assert span_s <= 40 * PACE_S * 1.2


def test_a_full_queue_drops_the_oldest_whole_datagrams_and_counts_them() -> None:
    rig = Rig("resolved")
    # 150 datagrams at once, each with its index; the bound is what 1.5 x 2 Mbit/s sends in 250 ms:
    # 93750 B = 71 datagrams.
    rig.source.write(b"".join(ts_packet(i) * 7 for i in range(150)))
    rig.sender.pump(rig.source)
    for _ in range(500):
        rig.sender.pump(rig.source)
    sent = [stamp_of(d) for _, d in rig.sock.video()]
    stats = rig.sender.stats()
    assert stats["queue_drops"] > 0 and stats["queue_drops"] + len(sent) == 150  # every datagram sent or counted
    # The pipe hands over 64 KiB at a time, so the first datagrams leave (the burst) before the rest arrive; then
    # the queue overflows. What waits is the newest 71, sent in order; everything dropped was older than them.
    assert sent == sorted(sent) and sent[-71:] == list(range(79, 150))
    assert max(set(range(150)) - set(sent)) < 79
    assert all(len(d) == DATAGRAM_BYTES for _, d in rig.sock.video())


# ---- MPEG-TS packets into datagrams ------------------------------------------------------------------

def test_datagrams_are_whole_aligned_packets_whatever_the_pipe_hands_over() -> None:
    rig = Rig("resolved")
    data = b"".join(ts_packet(i) for i in range(30))
    for cut in (1, 100, 187, 189, 500, 1316, 2000):  # arbitrary pieces, as a pipe may give them
        rig.source.write(data[:cut])
        data = data[cut:]
        rig.sender.pump(rig.source)
    rig.source.write(data)
    for _ in range(50):
        rig.sender.pump(rig.source)
    sizes = [len(d) for _, d in rig.sock.video()]
    assert sizes == [DATAGRAM_BYTES] * 4 + [2 * TS_PACKET_BYTES]  # the frame's tail as a short datagram
    assert all(d[i] == 0x47 for _, d in rig.sock.video() for i in range(0, len(d), TS_PACKET_BYTES))


def test_bytes_out_of_step_are_skipped_to_the_next_sync_byte_and_counted() -> None:
    rig = Rig("resolved")
    rig.source.write(b"\x00\x01\x02" + ts_packet(1) * 7)
    for _ in range(20):
        rig.sender.pump(rig.source)
    assert rig.sender.stats()["resync_bytes"] == 3 and [len(d) for _, d in rig.sock.video()] == [DATAGRAM_BYTES]


def test_the_end_of_the_output_ends_the_pump_and_the_last_frame_is_sent_whole() -> None:
    """Found on drone 1 (2026-12-22): the last frame's tail was left in the queue when the encoder ended, so a
    viewer decoded a corrupt last picture."""
    rig = Rig("resolved")
    rig.source.write(ts_packet(1) * (7 * 10 + 3))  # ten full datagrams and a 3-packet tail
    rig.source.ended = True
    assert rig.sender.pump(rig.source) is True and rig.sender.pump(rig.source) is False
    while rig.sender.stats()["queued"]:  # what the thread's _send_tail does, on the controlled clock
        rig.clock.advance(PACE_S)
        rig.sender._send_due(rig.clock.ns)
    assert [len(d) for _, d in rig.sock.video()] == [DATAGRAM_BYTES] * 10 + [3 * TS_PACKET_BYTES]


def test_the_reader_thread_sends_the_queued_tail_before_it_ends() -> None:
    receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    receiver.bind(("127.0.0.1", 0))
    receiver.settimeout(1.0)
    port = receiver.getsockname()[1]
    sender = UdpSender(make_config(video_out={"sink": "udp", "udp_target": f"127.0.0.1:{port}"}).video_out)
    read_fd, write_fd = os.pipe()
    try:
        sender.attach(PipeSource(read_fd))
        os.write(write_fd, ts_packet(0) * (7 * 30 + 2))  # 40 KB at once: more than the burst, so it queues
        os.close(write_fd)
        got = []
        with contextlib.suppress(TimeoutError):
            while len(got) < 31:
                got.append(receiver.recv(2048))
        assert sum(len(d) for d in got) == (7 * 30 + 2) * TS_PACKET_BYTES
    finally:
        assert sender.close()
        os.close(read_fd)
        receiver.close()


# ---- the socket ----------------------------------------------------------------------------------

def test_the_send_buffer_is_twice_the_neighbour_queue_and_the_kernel_value_is_reported() -> None:
    rig = Rig("resolved")
    rig.run(0.2)
    assert rig.sender.stats()["sndbuf_bytes"] == 425984  # asked 425984; the kernel caps at 212992 and doubles
    assert wanted_sndbuf(cfg(), "eth0", lambda _p: "212992") == 425984
    assert wanted_sndbuf(cfg(), "eth0", lambda _p: (_ for _ in ()).throw(OSError())) == 1 << 20
    assert wanted_sndbuf(cfg(), None) == 1 << 20
    assert wanted_sndbuf(cfg(udp_sndbuf_bytes=300000), "eth0") == 300000


def test_a_socket_that_cannot_connect_is_retried_and_its_errno_counted() -> None:
    clock = FakeClock()
    sock = FakeSocket(clock)
    tries = []

    def make() -> FakeSocket:
        tries.append(clock.ns)
        if len(tries) < 3:
            bad = FakeSocket(clock)
            bad.connect = lambda _a: (_ for _ in ()).throw(OSError(errno.ENETUNREACH, "no route"))  # type: ignore[method-assign]
            return bad
        return sock

    sender = UdpSender(cfg(), now_ns=clock, make_socket=make, neighbours=FakeNeighbours("unknown"))
    source = FakeSource(clock)
    for i in range(300):
        if i % 10 == 0:
            source.write(ts_packet(0) * 7)
        sender.pump(source)
    assert len(tries) == 3 and sender.stats()["send_drops"].get("ENETUNREACH", 0) > 0 and sock.sent


# ---- procfs ------------------------------------------------------------------------------------------

ROUTE = """Iface\tDestination\tGateway \tFlags\tRefCnt\tUse\tMetric\tMask\t\tMTU\tWindow\tIRTT
wlan0\t00000000\t015B660A\t0003\t0\t0\t600\t00000000\t0\t0\t0
eth0\t0090A8C0\t00000000\t0001\t0\t0\t100\t00FFFFFF\t0\t0\t0
wlan0\t005B660A\t00000000\t0001\t0\t0\t600\t00FFFFFF\t0\t0\t0
"""
ARP = """IP address       HW type     Flags       HW address            Mask     Device
192.168.144.30   0x1         0x2         aa:bb:cc:dd:ee:ff     *        eth0
192.168.144.31   0x1         0x0         00:00:00:00:00:00     *        eth0
10.102.91.1      0x1         0x2         11:22:33:44:55:66     *        wlan0
"""


def test_the_next_hop_is_the_target_on_its_own_network_else_the_gateway() -> None:
    ip = ipaddress.IPv4Address
    assert route_for(ip("192.168.144.30"), ROUTE) == ("eth0", ip("192.168.144.30"))
    assert route_for(ip("8.8.8.8"), ROUTE) == ("wlan0", ip("10.102.91.1"))
    assert route_for(ip("8.8.8.8"), ROUTE.splitlines()[0]) is None
    assert arp_resolved(ip("192.168.144.30"), "eth0", ARP)
    assert not arp_resolved(ip("192.168.144.31"), "eth0", ARP)  # INCOMPLETE or FAILED
    assert not arp_resolved(ip("192.168.144.32"), "eth0", ARP)  # no entry
    assert not arp_resolved(ip("192.168.144.30"), "wlan0", ARP)

    def read(texts: dict[Path, str]) -> Any:
        def inner(path: Path) -> str:
            if path not in texts:
                raise OSError("unreadable")
            return texts[path]
        return inner

    both = read({udpsend.PROC_ROUTE: ROUTE, udpsend.PROC_ARP: ARP})
    assert ProcNeighbours(both).lookup(ip("192.168.144.30")) == ("resolved", "eth0")
    assert ProcNeighbours(both).lookup(ip("192.168.144.31")) == ("unresolved", "eth0")
    assert ProcNeighbours(both).lookup(ip("8.8.8.8")) == ("resolved", "wlan0")
    assert ProcNeighbours(read({})).lookup(ip("192.168.144.30")) == ("unknown", None)
    assert ProcNeighbours(read({})).lookup(ip("127.0.0.1")) == ("resolved", "lo")


# ---- the configuration ---------------------------------------------------------------------------

def test_the_sender_settings_have_their_defaults_and_are_checked() -> None:
    out = cfg()
    assert (out.udp_pace_factor, out.udp_queue_ms, out.udp_burst_datagrams, out.udp_sndbuf_bytes,
            out.udp_probe_ms) == (1.5, 250, 2, 0, 500)
    assert cfg(udp_pace_factor=1.1, udp_queue_ms=300).udp_queue_ms == 300
    assert cfg(udp_pace_factor=3.0, udp_queue_ms=110).udp_queue_ms == 110
    for bad, match in (({"udp_pace_factor": 1.0}, "1.1..4"), ({"udp_queue_ms": 20}, "50..2000"),
                       ({"udp_burst_datagrams": 0}, "1..16"), ({"udp_sndbuf_bytes": 1000}, "at least 65536"),
                       ({"udp_probe_ms": 50}, "100..5000"), ({"udp_queue_ms": 1.5}, "integer"),
                       # a key picture (the quarter-second rate buffer) must drain within the age bound
                       ({"udp_queue_ms": 200}, "at least 217"),
                       ({"udp_pace_factor": 1.1}, "at least 296")):
        with pytest.raises(ConfigError, match=match):
            cfg(**bad)


# ---- the real kernel over loopback ---------------------------------------------------------------

def test_the_real_socket_over_loopback_delivers_aligned_datagrams_and_sees_a_refusal() -> None:
    receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    receiver.bind(("127.0.0.1", 0))
    receiver.settimeout(2.0)
    port = receiver.getsockname()[1]
    sender = UdpSender(make_config(video_out={"sink": "udp", "udp_target": f"127.0.0.1:{port}"}).video_out)
    read_fd, write_fd = os.pipe()
    try:
        sender.attach(PipeSource(read_fd))
        os.write(write_fd, ts_packet(0) * 7 * 20)
        got = [receiver.recv(2048) for _ in range(20)]
        assert all(len(d) == DATAGRAM_BYTES and d[0] == 0x47 for d in got)
        assert sender.stats()["receiver"] == "reachable"  # loopback needs no address
        receiver.close()  # nobody listens now: the kernel answers with port unreachable
        deadline = time.monotonic() + 3.0
        while sender.stats()["receiver"] != "refused" and time.monotonic() < deadline:
            os.write(write_fd, ts_packet(0) * 7)
            time.sleep(0.02)
        stats = sender.stats()
        assert stats["receiver"] == "refused" and stats["send_drops"].get("ECONNREFUSED", 0) >= 1, stats
    finally:
        os.close(write_fd)
        assert sender.close()
        os.close(read_fd)
        receiver.close()


def test_the_reader_thread_ends_at_the_end_of_the_pipe() -> None:
    sender = UdpSender(make_config(video_out={"sink": "udp", "udp_target": "127.0.0.1:5999"}).video_out)
    read_fd, write_fd = os.pipe()
    sender.attach(PipeSource(read_fd))
    thread = sender._thread
    assert thread is not None
    os.close(write_fd)
    thread.join(1.0)
    assert not thread.is_alive()
    assert sender.close()
    os.close(read_fd)
    assert threading.active_count() >= 1


# ---- review of c6e439d (2026-12-22) -------------------------------------------------------------------

def video_of(items: list[tuple[int, bytes]]) -> list[tuple[int, bytes]]:
    return [(t, d) for t, d in items if d != NULL_TS_PACKET]


def test_a_station_that_goes_away_holds_the_video_within_the_recheck_interval() -> None:
    """The kernel queues what is sent to a FAILED or INCOMPLETE entry and delivers it late if the station comes
    back: video stops reaching the kernel within ARP_RECHECK_S of the entry losing its address."""
    rig = Rig("resolved")
    rig.run(1.0)
    gone_ns = rig.clock.ns
    rig.neigh.state = "unresolved"
    rig.run(2.0)
    late = [t for t, _ in video_of(rig.sock.tried) if t > gone_ns]
    assert rig.sender.receiver == "not_resolved"
    assert all(t - gone_ns <= ARP_RECHECK_S * 1e9 for t in late), [(t - gone_ns) / 1e6 for t in late]


def test_the_first_host_unreachable_holds_the_video_at_once() -> None:
    rig = Rig("unknown")  # no neighbour table (the sandbox fallback): only the error can say it
    rig.run(1.0)
    rig.sock.always = errno.EHOSTUNREACH
    before = len(rig.sock.tried)
    rig.run(1.0)
    failed = video_of(rig.sock.tried[before:])
    assert len(failed) == 1 and rig.sender.receiver == "not_resolved"  # one datagram, then held


def test_with_no_neighbour_table_a_hold_never_lasts() -> None:
    """`unknown` (the table cannot be read) holds only REFUSED_HOLD_S after an EHOSTUNREACH, then tries again."""
    rig = Rig("unknown")
    rig.sock.script = [errno.EHOSTUNREACH]
    rig.run(1.0)
    assert rig.sender.receiver == "not_resolved"
    rig.run(REFUSED_HOLD_S + 0.5)
    assert rig.sender.receiver == "unknown" and video_of(rig.sock.sent)


def test_sends_refused_by_this_hosts_firewall_say_blocked() -> None:
    """EPERM (the unit's IPAddressDeny without the station's address allowed) is not a missing station."""
    rig = Rig("unresolved")  # nothing can reach the wire, so ARP never resolves either
    rig.sock.always = errno.EPERM
    rig.run(2.0)
    assert rig.sender.receiver == "blocked" and rig.sender.stats()["send_drops"]["EPERM"] >= 3
    rig.sock.always = None  # the address allowed
    rig.neigh.state = "resolved"
    rig.run(1.0)
    assert rig.sender.receiver == "reachable" and video_of(rig.sock.sent)


def test_a_new_child_starts_with_an_empty_queue() -> None:
    rig = Rig("unresolved")
    rig.run(0.2)
    queued = rig.sender.stats()["queued"]
    assert queued > 0
    drops = rig.sender.stats()["queue_drops"]
    rig.sender.attach(FakeSource(rig.clock))
    rig.sender.detach()
    stats = rig.sender.stats()
    assert stats["queued"] == 0 and stats["queue_drops"] == drops + queued
