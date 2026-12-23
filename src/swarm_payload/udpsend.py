"""The UDP video sender (sink `udp`): the encoder's MPEG-TS from its stdout to the one ground station.

    ffmpeg stdout (pipe) ──> reader ──> 188-byte packets ──> 1316-byte datagrams ──> bounded queue
                                                                        ──> token bucket ──> non-blocking socket

Why it is here and not in ffmpeg (measured on drone 1, 2026-12-22, ffmpeg 7.1.5, kernel 6.18): ffmpeg's own
`udp://` output blocks in its send thread while the kernel is still asking for the station's address (ARP),
because its 64 KiB socket buffer is smaller than the kernel's neighbour queue (unres_qlen_bytes, 212992). With
no ground station its 5.4 MB FIFO filled in ~23 s, the write failed with ENOMEM, the encoder stalled and was
killed and restarted every ~29 s; a station that appeared mid-cycle then got up to ~20 s old video that looked
live. Here the encoder only writes a pipe that is always drained, so it never waits for the network, and:

- **Never blocks the encoder.** One thread reads the pipe whenever it has bytes; sending never waits (the
  socket is non-blocking). A slow or absent network costs datagrams (dropped, counted), never the encoder.
- **Bounded and fresh.** The queue holds at most what the paced rate sends in `udp_queue_ms` (93.75 kB at
  2000 kbit/s x 1.5 and 250 ms); when it is full the OLDEST whole datagram is dropped, and a datagram older than
  `udp_queue_ms` is dropped instead of sent. Video older than the bound never leaves this process.
- **Paced.** A token bucket on the monotonic clock: `udp_pace_factor` x the bitrate, at most
  `udp_burst_datagrams` back to back (the HM30 loses bursts; videoout.ffmpeg_argv has the measurement).
- **Held while the station is not there.** While the kernel has no address for the next hop (/proc/net/arp,
  read again every ARP_RECHECK_S while sending, or the first EHOSTUNREACH) no video is handed to the kernel:
  it would wait in the neighbour queue and arrive late when the station appears. One MPEG-TS null packet
  (PID 0x1FFF, which every demuxer discards) is sent every `udp_probe_ms` instead, so the kernel keeps asking.
  When the address resolves, the queue (no older than the bound) is sent at once at the paced rate.
- **Errors are counts.** EAGAIN, ENOBUFS, EHOSTUNREACH, ENETUNREACH, ECONNREFUSED, EPERM (and any other send
  error) drop that datagram and are counted per errno; none ends the sender or restarts the encoder.
- **Receiver state** (`stats()["receiver"]`): `reachable` (the next hop's address is resolved and the port has
  not refused), `not_resolved` (no ARP answer), `refused` (an ICMP port unreachable came back within
  REFUSED_HOLD_S: the station is there but nothing listens on the port), `blocked` (sends fail with EPERM and
  none succeeded since: a firewall on this host, e.g. the unit's IPAddressDeny without the address allowed),
  `unknown` (the neighbour table cannot be read for this target: video is sent, held only for REFUSED_HOLD_S
  after an EHOSTUNREACH, never for good). One INFO log line per change. `reachable` is not proof that a viewer
  watches: a station that discards datagrams silently looks the same, and a host whose firewall sends no ICMP
  never shows `refused`.

Restart behaviour: the socket and counters live as long as video out; each encoder child gets a fresh reader
(`attach`), and a partial MPEG-TS packet of the old child is discarded. This module opens no listener.
"""

from __future__ import annotations

import collections
import contextlib
import errno
import ipaddress
import logging
import os
import select
import socket
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, Protocol

from .config import VideoOutConfig
from .logs import log

LOG = logging.getLogger("swarm_payload.udpsend")
NS = 1_000_000_000
TS_PACKET_BYTES = 188
TS_SYNC = 0x47
TS_PER_DATAGRAM = 7
DATAGRAM_BYTES = TS_PACKET_BYTES * TS_PER_DATAGRAM  # 1316: under the Ethernet MTU, never fragmented
NULL_TS_PACKET = bytes((TS_SYNC, 0x1F, 0xFF, 0x10)) + b"\xff" * (TS_PACKET_BYTES - 4)
READ_BYTES = 1 << 16
IDLE_S = 0.05  # the longest wait between looks at the stop flag, the neighbour table and the queue
# A tail of fewer than 7 packets is sent as a short datagram when no more bytes come within this time:
# ffmpeg (-flush_packets 1) writes a frame in one go, so the tail is the end of the frame.
LINGER_S = 0.002
NEIGH_POLL_S = 0.2  # /proc/net/arp and /proc/net/route are read this often when nothing is sent
# While video is sent, the entry is read again before a send this long after the last read. When the station
# goes away the kernel's entry ends FAILED, and the next datagram starts a new INCOMPLETE entry that queues
# whatever follows; it is delivered (late) if the station answers. Reading the entry every 20 ms bounds that
# to 20 ms of video (one or two pictures' worth of datagrams), at about 100 small procfs reads a second.
ARP_RECHECK_S = 0.02
# A refusal is an ICMP port unreachable from the station, which rate-limits them (Linux: net.ipv4.icmp_ratelimit).
# Measured on drone 1 to a Linux laptop (2026-12-22): 14 refusals in 20 s, up to 3.2 s apart; with a 3 s hold
# the state flapped refused/reachable. 5 s: no refusal for that long means the port no longer refuses.
REFUSED_HOLD_S = 5.0
RECONNECT_S = 1.0
FALLBACK_SNDBUF = 1 << 20
JOIN_S = 0.5
PROC_ARP = Path("/proc/net/arp")
PROC_ROUTE = Path("/proc/net/route")
NEIGH_SYSCTL = "/proc/sys/net/ipv4/neigh/{dev}/unres_qlen_bytes"
ATF_COM = 0x2  # /proc/net/arp flags: the hardware address is complete (NUD_VALID)
RTF_UP, RTF_GATEWAY = 0x1, 0x2

Receiver = Literal["reachable", "not_resolved", "refused", "blocked", "unknown"]
Lookup = Literal["resolved", "unresolved", "unknown"]


# ---- the next hop's neighbour entry (pure parsers; the reads are injected) ---------------------------

def _hex_ipv4(text: str) -> ipaddress.IPv4Address:
    """/proc/net/route prints addresses as the kernel's u32 in host (little-endian) order."""
    return ipaddress.IPv4Address(int(text, 16).to_bytes(4, "little"))


def route_for(target: ipaddress.IPv4Address, route_text: str) -> tuple[str, ipaddress.IPv4Address] | None:
    """(interface, next hop) for `target` from /proc/net/route's text: the longest matching prefix, then the
    lowest metric. None when no route matches (the kernel would answer ENETUNREACH)."""
    best: tuple[int, int, str, ipaddress.IPv4Address] | None = None
    for line in route_text.splitlines()[1:]:
        f = line.split()
        if len(f) < 8:
            continue
        try:
            dev, dest, gateway, flags, metric, mask = f[0], _hex_ipv4(f[1]), _hex_ipv4(f[2]), int(f[3], 16), \
                int(f[6]), _hex_ipv4(f[7])
        except ValueError:
            continue
        if not flags & RTF_UP or int(target) & int(mask) != int(dest):
            continue
        prefix = bin(int(mask)).count("1")
        hop = gateway if flags & RTF_GATEWAY else target
        if best is None or (prefix, -metric) > (best[0], -best[1]):
            best = (prefix, metric, dev, hop)
    return None if best is None else (best[2], best[3])


def arp_resolved(hop: ipaddress.IPv4Address, dev: str, arp_text: str) -> bool:
    """Whether /proc/net/arp has a complete entry for `hop` on `dev` (states REACHABLE, STALE, DELAY, PROBE
    and PERMANENT are complete; INCOMPLETE and FAILED are not, and a missing entry is not either)."""
    for line in arp_text.splitlines()[1:]:
        f = line.split()
        if len(f) >= 6 and f[0] == str(hop) and f[5] == dev:
            with contextlib.suppress(ValueError):
                if int(f[2], 16) & ATF_COM and f[3] != "00:00:00:00:00:00":
                    return True
    return False


class Neighbours(Protocol):
    """Where the sender learns whether the next hop's address is known (tests give a fake)."""

    def lookup(self, target: ipaddress.IPv4Address) -> tuple[Lookup, str | None]:
        """(resolved | unresolved | unknown, the interface or None)."""
        ...


class ProcNeighbours:
    """The kernel's own tables, read from procfs: no subprocess, no privilege."""

    def __init__(self, read: Callable[[Path], str] = lambda p: p.read_text()) -> None:
        self._read = read

    def lookup(self, target: ipaddress.IPv4Address) -> tuple[Lookup, str | None]:
        if target.is_loopback:
            return "resolved", "lo"
        try:
            route = route_for(target, self._read(PROC_ROUTE))
            if route is None:
                return "unknown", None
            dev, hop = route
            return ("resolved" if arp_resolved(hop, dev, self._read(PROC_ARP)) else "unresolved"), dev
        except OSError:
            return "unknown", None


def wanted_sndbuf(cfg: VideoOutConfig, dev: str | None, read: Callable[[Path], str] = lambda p: p.read_text()) -> int:
    """The send buffer to ask for: the configured bytes, else twice the interface's neighbour queue, so that
    datagrams waiting for an address never fill the buffer; 1 MiB when that cannot be read."""
    if cfg.udp_sndbuf_bytes:
        return cfg.udp_sndbuf_bytes
    if dev:
        with contextlib.suppress(OSError, ValueError):
            return max(65536, 2 * int(read(Path(NEIGH_SYSCTL.format(dev=dev))).strip()))
    return FALLBACK_SNDBUF


# ---- the encoder's output and the socket, as the sender uses them -------------------------------------

class Source(Protocol):
    """The encoder's stdout: `read` returns the bytes there are (b"" when none came within `timeout_s`) or
    None at the end (the child closed it)."""

    def read(self, max_bytes: int, timeout_s: float) -> bytes | None: ...


class PipeSource:
    """A pipe's read end, non-blocking; a wait is a select with a timeout."""

    def __init__(self, fd: int) -> None:
        self.fd = fd
        os.set_blocking(fd, False)

    def read(self, max_bytes: int, timeout_s: float) -> bytes | None:
        try:
            ready, _, _ = select.select([self.fd], [], [], max(0.0, timeout_s))
            if not ready:
                return b""
            data = os.read(self.fd, max_bytes)
        except BlockingIOError:
            return b""
        except (OSError, ValueError):  # closed under us
            return None
        return data if data else None


class DatagramSocket(Protocol):
    def setblocking(self, flag: bool) -> None: ...

    def setsockopt(self, level: int, option: int, value: int, /) -> None: ...

    def getsockopt(self, level: int, option: int, /) -> int: ...

    def connect(self, address: tuple[str, int], /) -> None: ...

    def send(self, data: bytes, /) -> int: ...

    def close(self) -> None: ...


def udp_socket() -> DatagramSocket:
    return socket.socket(socket.AF_INET, socket.SOCK_DGRAM)


def errno_name(error: OSError) -> str:
    code = error.errno
    if code in (errno.EAGAIN, errno.EWOULDBLOCK):
        return "EAGAIN"
    return errno.errorcode.get(code, str(code)) if code is not None else type(error).__name__


class UdpSender:
    """The queue, the pacing, the socket and the receiver state. `pump()` is one iteration (the thread
    started by `attach()` runs it in a loop; tests call it directly on a controlled clock)."""

    def __init__(self, cfg: VideoOutConfig, *, now_ns: Callable[[], int] = time.monotonic_ns,
                 make_socket: Callable[[], DatagramSocket] = udp_socket,
                 neighbours: Neighbours | None = None,
                 sysctl_read: Callable[[Path], str] = lambda p: p.read_text()) -> None:
        if cfg.udp_target is None:
            raise ValueError("the udp sink needs video_out.udp_target")
        host, _, port = cfg.udp_target.rpartition(":")
        self.cfg, self.now_ns = cfg, now_ns
        self.address = (host, int(port))
        self._target = ipaddress.IPv4Address(host)
        self._make_socket, self._sysctl_read = make_socket, sysctl_read
        self._neighbours: Neighbours = neighbours if neighbours is not None else ProcNeighbours()
        rate = cfg.bitrate_kbps * 1000 / 8  # bytes per second of video
        self._pace_bps = rate * cfg.udp_pace_factor
        self._bucket_cap = cfg.udp_burst_datagrams * DATAGRAM_BYTES
        # What the paced link can send within the age bound: more could only expire. At the video rate instead
        # (62.5 kB at 2000 kbit/s, the encoder's whole rate buffer) a key picture with its MPEG-TS overhead did
        # not fit and was cut (drone 1, 2026-12-22: 3 drops in 35 s, a corrupt picture each).
        self._queue_bytes_max = max(DATAGRAM_BYTES, int(self._pace_bps * cfg.udp_queue_ms / 1000))
        self._queue_age_ns = cfg.udp_queue_ms * 1_000_000
        self._probe_ns = cfg.udp_probe_ms * 1_000_000
        self._lock = threading.Lock()  # stats() from another thread
        self._queue: collections.deque[tuple[bytes, int]] = collections.deque()
        self._queued_bytes = 0
        self._raw = bytearray()  # bytes of a TS packet not yet complete
        self._pending = bytearray()  # whole TS packets not yet a full datagram
        self._pending_since_ns = 0
        self._tokens = float(self._bucket_cap)
        self._tokens_ns = now_ns()
        self._sock: DatagramSocket | None = None
        self._next_connect_ns = 0
        self._connect_error = "no-socket"
        self._dev: str | None = None
        self._lookup: Lookup = "unknown"
        self._next_poll_ns = 0
        self._last_poll_ns: int | None = None
        self._hold = False  # no video to the kernel: the next hop has no address
        self._refused_ns: int | None = None
        self._unreachable_ns: int | None = None
        self._blocked_ns: int | None = None  # the last EPERM
        self._sent_ns: int | None = None  # the last send that succeeded
        self._next_probe_ns = 0
        self.receiver: Receiver = "unknown"
        self.receiver_changes = 0
        self.sent = 0
        self.sent_bytes = 0
        self.send_drops: dict[str, int] = {}
        self.queue_drops = 0  # the oldest datagram dropped because the queue was full
        self.expired_drops = 0  # dropped because older than udp_queue_ms when its turn came
        self.probes = 0
        self.resync_bytes = 0  # bytes skipped to find the next MPEG-TS sync byte (should stay 0)
        self.max_send_age_ms = 0.0  # the oldest datagram that was sent: time from the pipe to the socket
        self.sndbuf_bytes: int | None = None
        self.errors = 0
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._update_receiver(self.now_ns())

    # ---- the thread ------------------------------------------------------------------------------

    def attach(self, source: Source) -> None:
        """Start reading a new encoder child's output (the previous reader is stopped first)."""
        self.detach()
        self._raw.clear()
        self._pending.clear()
        # The old child's datagrams would reach the viewer before the new stream's first PAT: dropped, counted.
        with self._lock:
            self.queue_drops += len(self._queue)
            self._queue.clear()
            self._queued_bytes = 0
        self._stop = threading.Event()
        stop = self._stop
        self._thread = threading.Thread(target=self._run, args=(source, stop), name="video-udp", daemon=True)
        self._thread.start()

    def detach(self, *, drain: bool = False) -> bool:
        """Stop the reader within JOIN_S (`drain`: first let it read to the end of the output and send the
        queued tail, for up to another JOIN_S). True when it ended."""
        thread, self._thread = self._thread, None
        if thread is None or thread is threading.current_thread():
            self._stop.set()
            return True
        if drain:
            thread.join(JOIN_S)
        self._stop.set()
        thread.join(JOIN_S)
        return not thread.is_alive()

    def close(self) -> bool:
        ended = self.detach()
        sock, self._sock = self._sock, None
        if sock is not None:
            with contextlib.suppress(OSError):
                sock.close()
        return ended

    def _run(self, source: Source, stop: threading.Event) -> None:
        while not stop.is_set():
            try:
                if not self.pump(source):
                    self._send_tail(stop)
                    return  # the child closed its output: it ended; videoout supervises it
            except Exception:  # never let the reader die: an undrained pipe would hang the encoder
                self.errors += 1
                if self.errors == 1:
                    LOG.exception("video-udp-error")
                stop.wait(0.1)

    # ---- one iteration ----------------------------------------------------------------------------

    def pump(self, source: Source) -> bool:
        """Read what the encoder wrote (waiting at most until something is due), queue it, send what the
        pacing allows. False at the end of the output."""
        now = self.now_ns()
        if now >= self._next_poll_ns:
            self._poll_neighbours(now)
        data = source.read(READ_BYTES, self._wait_s(now))
        if data is None:  # the end: what the encoder wrote last (the end of its last frame) is queued too
            if self._pending:
                self._enqueue(bytes(self._pending), self._pending_since_ns)
                self._pending.clear()
            return False
        now = self.now_ns()
        if data:
            self._take(data, now)
        elif self._pending:  # nothing more came: the frame's tail goes as a short datagram
            self._enqueue(bytes(self._pending), self._pending_since_ns)
            self._pending.clear()
        self._send_due(now)
        return True

    def _send_tail(self, stop: threading.Event) -> None:
        """After the end of the output: send what is queued at the paced rate (at most udp_queue_ms: the age
        bound empties the queue by then), so the viewer gets the encoder's last frame whole."""
        while self._queue and not stop.is_set() and not self._held():
            self._send_due(self.now_ns())
            if self._queue:
                stop.wait(max(self._wait_s(self.now_ns()), 0.001))

    def _wait_s(self, now: int) -> float:
        wait = IDLE_S
        if self._pending:
            wait = min(wait, LINGER_S)
        if self.receiver == "not_resolved":
            wait = min(wait, max(0.0, (self._next_probe_ns - now) / NS))
        elif self._queue:
            need = len(self._queue[0][0]) - self._tokens_at(now)
            wait = min(wait, max(0.0, need / self._pace_bps))
        return min(wait, max(0.0, (self._next_poll_ns - now) / NS))

    def _take(self, data: bytes, now: int) -> None:
        """Cut the bytes into whole 188-byte packets (resynchronising on 0x47 if ever needed) and those into
        datagrams of seven."""
        raw = self._raw
        raw += data
        start = 0
        while len(raw) - start >= TS_PACKET_BYTES:
            if raw[start] != TS_SYNC:
                found = raw.find(TS_SYNC, start + 1)
                skip = (found if found >= 0 else len(raw)) - start
                self.resync_bytes += skip
                start += skip
                continue
            if not self._pending:
                self._pending_since_ns = now
            self._pending += raw[start:start + TS_PACKET_BYTES]
            start += TS_PACKET_BYTES
            if len(self._pending) == DATAGRAM_BYTES:
                self._enqueue(bytes(self._pending), self._pending_since_ns)
                self._pending.clear()
        del raw[:start]

    def _enqueue(self, datagram: bytes, since_ns: int) -> None:
        with self._lock:
            self._queue.append((datagram, since_ns))
            self._queued_bytes += len(datagram)
            while self._queued_bytes > self._queue_bytes_max and len(self._queue) > 1:
                old, _ = self._queue.popleft()
                self._queued_bytes -= len(old)
                self.queue_drops += 1

    def _tokens_at(self, now: int) -> float:
        return min(float(self._bucket_cap), self._tokens + self._pace_bps * (now - self._tokens_ns) / NS)

    def _send_due(self, now: int) -> None:
        self._tokens, self._tokens_ns = self._tokens_at(now), now
        with self._lock:
            while self._queue and now - self._queue[0][1] > self._queue_age_ns:
                old, _ = self._queue.popleft()
                self._queued_bytes -= len(old)
                self.expired_drops += 1
        if self._held():
            # Video waits here, where it ages out, not in the kernel's neighbour queue.
            if now >= self._next_probe_ns:
                self._next_probe_ns = now + self._probe_ns
                self.probes += 1
                self._send(NULL_TS_PACKET, now)
            return
        while self._queue and self._tokens >= len(self._queue[0][0]):
            if self._last_poll_ns is None or now - self._last_poll_ns >= ARP_RECHECK_S * NS:
                self._poll_neighbours(now)  # a FAILED or INCOMPLETE entry holds the video before this send
                if self._held():
                    return
            with self._lock:
                datagram, since = self._queue.popleft()
                self._queued_bytes -= len(datagram)
            self._tokens -= len(datagram)
            if self._send(datagram, now):
                self.max_send_age_ms = max(self.max_send_age_ms, (now - since) / 1e6)
            if self._held():  # EHOSTUNREACH just now: hold the rest
                return

    def _held(self) -> bool:
        return self._hold

    def _connect(self, now: int) -> DatagramSocket | None:
        if self._sock is not None:
            return self._sock
        if now < self._next_connect_ns:
            return None
        self._next_connect_ns = now + int(RECONNECT_S * NS)
        sock = self._make_socket()
        try:
            sock.setblocking(False)
            want = wanted_sndbuf(self.cfg, self._dev, self._sysctl_read)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, want)
            # Linux doubles the value asked and caps the request at net.core.wmem_max.
            self.sndbuf_bytes = sock.getsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF)
            sock.connect(self.address)  # no packet: it fixes the route and lets ICMP errors reach this socket
        except OSError as error:
            with contextlib.suppress(OSError):
                sock.close()
            self._connect_error = errno_name(error)  # each datagram until the next try is counted under it
            return None
        log(LOG, logging.INFO, "video-udp-socket", target=self.cfg.udp_target, sndbuf_bytes=self.sndbuf_bytes,
            sndbuf_asked=want, interface=self._dev)
        self._sock = sock
        return sock

    def _send(self, datagram: bytes, now: int) -> bool:
        sock = self._connect(now)
        if sock is None:
            self._count(self._connect_error)
            return False
        try:
            sock.send(datagram)
        except OSError as error:
            name = errno_name(error)
            self._count(name)
            if error.errno == errno.ECONNREFUSED:
                self._refused_ns = now
            elif error.errno in (errno.EHOSTUNREACH, errno.EHOSTDOWN):
                self._unreachable_ns = now  # held from this datagram on, before the next poll
            elif error.errno == errno.EPERM:
                self._blocked_ns = now
            elif error.errno not in (errno.EAGAIN, errno.EWOULDBLOCK, errno.ENOBUFS, errno.ENETUNREACH,
                                     errno.EPERM, errno.EMSGSIZE):
                # Not one of the expected answers of a working socket: start a new one next time.
                with contextlib.suppress(OSError):
                    sock.close()
                self._sock = None
            self._update_receiver(now)
            return False
        self.sent += 1
        self.sent_bytes += len(datagram)
        self._sent_ns = now
        if self._blocked_ns is not None:
            self._update_receiver(now)
        return True

    def _count(self, name: str) -> None:
        with self._lock:
            self.send_drops[name] = self.send_drops.get(name, 0) + 1

    # ---- receiver state ---------------------------------------------------------------------------

    def _poll_neighbours(self, now: int) -> None:
        self._next_poll_ns = now + int(NEIGH_POLL_S * NS)
        self._last_poll_ns = now
        was, (self._lookup, dev) = self._lookup, self._neighbours.lookup(self._target)
        if dev is not None:
            self._dev = dev
        if self._lookup == "resolved" and was != "resolved":
            # The address has just been learnt: an older EHOSTUNREACH no longer holds the video. (Only on the
            # change: a host that answers ARP but rejects with host-unreachable is retried every REFUSED_HOLD_S,
            # not at every poll.)
            self._unreachable_ns = None
        self._update_receiver(now)

    def _update_receiver(self, now: int) -> None:
        hold = int(REFUSED_HOLD_S * NS)
        refused = self._refused_ns is not None and now - self._refused_ns <= hold
        unreachable = self._unreachable_ns is not None and now - self._unreachable_ns <= hold
        blocked = (self._blocked_ns is not None and now - self._blocked_ns <= hold
                   and (self._sent_ns is None or self._sent_ns < self._blocked_ns))
        held = self._lookup == "unresolved" or unreachable
        if held and not self._hold:
            self._next_probe_ns = now  # ask for the address at once
        self._hold = held
        state: Receiver
        if blocked:  # this host refuses the send: say so, whatever the neighbour table says
            state = "blocked"
        elif held:
            state = "not_resolved"
        elif refused:
            state = "refused"
        elif self._lookup == "resolved":
            state = "reachable"
        else:
            state = "unknown"
        if state != self.receiver:
            was, self.receiver = self.receiver, state
            self.receiver_changes += 1
            log(LOG, logging.INFO, "video-receiver", state=state, was=was, target=self.cfg.udp_target,
                interface=self._dev, sent=self.sent, send_drops=dict(self.send_drops))

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {"receiver": self.receiver, "sent": self.sent, "sent_bytes": self.sent_bytes,
                    "send_drops": dict(self.send_drops), "queue_drops": self.queue_drops,
                    "expired_drops": self.expired_drops, "queued": len(self._queue), "probes": self.probes,
                    "max_send_age_ms": round(self.max_send_age_ms, 1), "sndbuf_bytes": self.sndbuf_bytes,
                    "resync_bytes": self.resync_bytes, "errors": self.errors}
