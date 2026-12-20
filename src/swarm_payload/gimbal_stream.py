"""The gimbal's attitude at each picture's capture time, from the attitude stream the camera pushes (SIYI SDK 0x25).

    camera ── 0x0D frames at rate_hz ──> AttitudeStream (its own thread and socket) ──> AttitudeHistory (bounded)
    detector thread / guidance worker / gate ── at(capture time) ──> yaw, pitch, roll, age, interpolated|extrapolated

OFF by default (`gimbal.attitude_stream.enabled`). Off, nothing here runs and 0x25 is never sent.

**Not verified on hardware.** The request and the pushed frame are encoded from SIYI's SDK document (siyi.py); the
stream had never run on the real A8 mini when this was written. Everything here is exercised against the tests'
scripted camera only. What the bench must confirm is listed in README "Gimbal attitude stream".

- **Time.** A sample is stamped when its datagram is read, on the Pi's monotonic clock (the clock of every capture
  time), less `latency_ms` (the gimbal's reporting delay, NOT MEASURED, 0 by default). The stamp is taken by a Python
  thread, so it is late by however long that thread waited to run (a few ms under load; the bench tool's inter-arrival
  jitter shows it). Kernel receive timestamps would remove that; not built.
- **Never in the frame's way.** A lookup is a lock, a bisection over at most a few hundred samples and a line of
  arithmetic. The socket is only ever touched by the stream's own thread.
- **Supervised.** No sample for `stale_after_s`: the stream is stale; a lookup then finds nothing (it never reaches
  further than `max_extrapolation_ms` past the newest sample), so everything that would have used the per-picture
  angles does what it did before this stream existed (the keeper's read-backs every `recheck_s` are untouched by this
  module). The request is sent again after 1, 2, 4 ... 30 s for as long as the service runs, and at once when the
  camera's video stream had to be reopened (the camera may have been power-cycled). When the angles are in use
  (`record_only: false`) a stale stream is readiness reason `gimbal-stream`; when they are only recorded it is in the
  status and the counters and readiness is left alone (nothing depends on a recording).
- **Units and signs.** The SDK's int16 tenths of a degree (siyi.decode_attitude). Pitch is negative down (measured,
  2026-12-15). Which way yaw grows and what it is measured against are NOT known for this unit: `yaw_positive` and
  `yaw_frame` say, and `contract()` is the only place they are applied. What is recorded is always the SDK's own value.

A second socket, apart from the keeper's: the camera is taken to push the stream to the address the 0x25 request came
from (assumed; the bench shows it). Should it push to the keeper's socket too, the keeper's client passes such frames
over (siyi.SiyiClient).
"""

from __future__ import annotations

import bisect
import contextlib
import logging
import math
import threading
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .config import GimbalAttitudeStreamConfig, GimbalConfig
from .health import Health
from .logs import log
from .model import CameraAttitude
from .pipeline import Retry
from .siyi import (
    CMD_ATTITUDE,
    CMD_REQUEST_DATA_STREAM,
    CTRL_NEED_ACK,
    DATA_TYPE_ATTITUDE,
    STREAM_FREQUENCY_HZ,
    Attitude,
    FrameParser,
    SiyiError,
    Transport,
    UdpTransport,
    decode_attitude,
    encode_frame,
    encode_request_data_stream,
)

LOG = logging.getLogger("swarm_payload.gimbal_stream")
NS = 1_000_000_000
MS = 1_000_000
RECV_WAIT_S = 0.05  # one bounded wait for a datagram; the worker's stop is seen at least this often
MAX_DATAGRAMS_PER_STEP = 64  # read without waiting after the first: a backlog is taken in, the step stays bounded
RATE_WINDOW_S = 2.0  # the achieved rate is counted over this
RAW_BATCH_S = 1.0  # the raw samples go to the log in lines of this much (config: record_raw)
RAW_BATCH_MAX = 128  # ... or this many samples, whichever comes first (100 Hz, one second, with room)
INTERPOLATED, EXTRAPOLATED = "interpolated", "extrapolated"
STALE, STARTING = "gimbal-stream", "starting:gimbal-stream"


def wrap_deg(angle: float) -> float:
    """Into -180 <= a < 180."""
    return (angle + 180.0) % 360.0 - 180.0


def frequency_code(rate_hz: int) -> int:
    """The 0x25 code of a rate (siyi.STREAM_FREQUENCY_HZ: SIYI's SDK document, not verified on hardware)."""
    for code, hz in STREAM_FREQUENCY_HZ.items():
        if hz == rate_hz and hz > 0:
            return code
    raise ValueError(f"{rate_hz} Hz is not one of the SDK's stream rates")


@dataclass(frozen=True, slots=True)
class AttitudeAt:
    """The gimbal's attitude at an instant, in the SDK's own terms (degrees as the camera reports them; yaw wrapped
    to -180..180). `age_ms`: from that instant to the nearest sample used. `quality`: INTERPOLATED or EXTRAPOLATED."""

    yaw_deg: float
    pitch_deg: float
    roll_deg: float
    age_ms: float
    quality: str

    def log_fields(self) -> list[float | str]:
        """For a log line: [yaw, pitch, roll, age_ms, "i" | "e"], the SDK's own values (no sign applied)."""
        return [round(self.yaw_deg, 2), round(self.pitch_deg, 2), round(self.roll_deg, 2), round(self.age_ms, 1),
                self.quality[0]]


def contract(at: AttitudeAt, cfg: GimbalAttitudeStreamConfig) -> CameraAttitude | None:
    """What a measurement or a report states (model.CameraAttitude): the yaw with the configured sign and frame.
    None while either is not configured: nothing is guessed."""
    if cfg.yaw_frame is None or cfg.yaw_positive is None:
        return None
    yaw = at.yaw_deg if cfg.yaw_positive == "right" else -at.yaw_deg
    return CameraAttitude(wrap_deg(yaw), "airframe" if cfg.yaw_frame == "base" else "earth", at.pitch_deg, at.age_ms,
                          at.quality)


class AttitudeHistory:
    """The last `history_s` of samples, by the instant each describes (receipt less latency_ms). Any thread."""

    def __init__(self, cfg: GimbalAttitudeStreamConfig) -> None:
        self.cfg = cfg
        self._latency_ns = round(cfg.latency_ms * MS)
        self._keep_ns = round(cfg.history_s * NS)
        self._max = math.ceil(cfg.history_s * cfg.rate_hz * 1.5) + 16  # bounded even if the camera sends faster
        self._lock = threading.Lock()
        self._t: list[int] = []
        self._v: list[tuple[float, float, float]] = []  # yaw, pitch, roll as reported
        self.lookups = {INTERPOLATED: 0, EXTRAPOLATED: 0, "none": 0}

    def __len__(self) -> int:
        with self._lock:
            return len(self._t)

    def append(self, receipt_ns: int, att: Attitude) -> None:
        t = receipt_ns - self._latency_ns
        with self._lock:
            if self._t and t <= self._t[-1]:
                t = self._t[-1] + 1  # two datagrams read in one instant: kept in order, a nanosecond apart
            self._t.append(t)
            self._v.append((att.yaw_deg, att.pitch_deg, att.roll_deg))
            drop = max(len(self._t) - self._max, bisect.bisect_left(self._t, t - self._keep_ns))
            if drop > 0:
                del self._t[:drop]
                del self._v[:drop]

    def clear(self) -> None:
        with self._lock:
            self._t.clear()
            self._v.clear()

    def at(self, capture_ns: int) -> AttitudeAt | None:
        """The attitude at that instant, or None: no sample near it (before the oldest, across a gap longer than
        max_gap_ms, or more than max_extrapolation_ms past the newest)."""
        with self._lock:
            found = self._at(capture_ns)
            self.lookups["none" if found is None else found.quality] += 1
        return found

    def _at(self, c: int) -> AttitudeAt | None:
        t, v = self._t, self._v
        if not t or c < t[0]:
            return None
        gap_ns = round(self.cfg.max_gap_ms * MS)
        i = bisect.bisect_left(t, c)
        if i < len(t):  # t[i-1] < c <= t[i]
            if t[i] == c:
                return AttitudeAt(wrap_deg(v[i][0]), v[i][1], v[i][2], 0.0, INTERPOLATED)
            span = t[i] - t[i - 1]
            if span > gap_ns:
                return None
            f = (c - t[i - 1]) / span
            a, b = v[i - 1], v[i]
            # Yaw goes the short way round: 179.5 -> -179.5 is one degree, not 359.
            yaw = a[0] + f * wrap_deg(b[0] - a[0])
            return AttitudeAt(wrap_deg(yaw), a[1] + f * (b[1] - a[1]), a[2] + f * (b[2] - a[2]),
                              min(c - t[i - 1], t[i] - c) / MS, INTERPOLATED)
        ahead = c - t[-1]
        if ahead > round(self.cfg.max_extrapolation_ms * MS):
            return None
        last = v[-1]
        yaw, pitch, roll = last
        if len(t) >= 2 and 0 < t[-1] - t[-2] <= gap_ns:
            # The line through the last two samples, for at most max_extrapolation_ms (a held value would lag a
            # turn by the same amount). The camera's own rate fields are not used: their sign is not verified.
            k = ahead / (t[-1] - t[-2])
            before = v[-2]
            yaw += k * wrap_deg(last[0] - before[0])
            pitch += k * (last[1] - before[1])
            roll += k * (last[2] - before[2])
        return AttitudeAt(wrap_deg(yaw), pitch, roll, ahead / MS, EXTRAPOLATED)


class AttitudeStream:
    """The worker: asks for the stream, takes the samples in, and watches that they keep coming. `step()` is one
    bounded turn (the app's worker loop; tests call it on a controlled clock with a scripted transport)."""

    def __init__(self, gimbal: GimbalConfig, health: Health, now_ns: Callable[[], int], *,
                 connect: Callable[[], Transport] | None = None, disturbed: Callable[[], int] = lambda: 0,
                 record: Callable[[dict[str, Any]], None] | None = None) -> None:
        self.gimbal, self.cfg, self.health, self.now_ns = gimbal, gimbal.attitude_stream, health, now_ns
        self.history = AttitudeHistory(self.cfg)
        self._connect = connect if connect is not None else self._open
        self._disturbed, self._generation = disturbed, disturbed()
        self._record = record if self.cfg.record_raw else None
        self._code = frequency_code(self.cfg.rate_hz)
        self._transport: Transport | None = None
        self._parser = FrameParser()
        self._retry = Retry(1.0, now_ns)
        self._request_at_ns = 0
        self._seq = 0
        self._last_ns: int | None = None  # receipt of the newest sample
        self._watch_from_ns = now_ns()  # staleness counts from here until the first sample
        self._recent: deque[int] = deque()  # receipts inside RATE_WINDOW_S
        self._raw: list[tuple[int, Attitude]] = []
        self._streaming = False
        self._stale = False
        self._lock = threading.Lock()
        self._status: dict[str, Any] = {
            "state": "starting", "record_only": self.cfg.record_only, "asked_hz": self.cfg.rate_hz, "rate_hz": 0.0,
            "latency_ms": self.cfg.latency_ms, "yaw_frame": self.cfg.yaw_frame, "yaw_positive": self.cfg.yaw_positive,
            "samples": 0, "gaps": 0, "requests": 0, "acks": 0, "error": None}
        if not self.cfg.record_only:
            health.degrade(STARTING, "no gimbal attitude sample yet")

    # ---- any thread ------------------------------------------------------------------------------------

    def at(self, capture_ns: int) -> AttitudeAt | None:
        return self.history.at(capture_ns)

    def camera_attitude(self, capture_ns: int) -> CameraAttitude | None:
        """For a measurement or a report: None while the angles are only recorded, or none is near that instant."""
        if self.cfg.record_only:
            return None
        found = self.history.at(capture_ns)
        return None if found is None else contract(found, self.cfg)

    def log_fields(self, capture_ns: int) -> list[float | str] | None:
        found = self.history.at(capture_ns)
        return None if found is None else found.log_fields()

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {**self._status, "lookups": dict(self.history.lookups)}

    # ---- the worker --------------------------------------------------------------------------------------

    def _open(self) -> Transport:
        return UdpTransport(self.gimbal.host, self.gimbal.port, bind=self.gimbal.bind)

    def step(self) -> bool:
        now = self.now_ns()
        generation = self._disturbed()
        if generation != self._generation:
            # The camera's video stream was reopened: the camera may have restarted and forgotten the request.
            self._generation = generation
            self._request_at_ns = now
            self.health.count("gimbal-stream:rerequest-after-reopen")
        if self._transport is None and now < self._request_at_ns:
            self._supervise(now)
            return False  # no socket, and not yet time to try again: the worker loop waits
        try:
            if self._transport is None:
                self._transport = self._connect()
                self._parser.reset()
            if now >= self._request_at_ns and not self._streaming:
                self._request(self._transport, now)
            self._receive(self._transport)
        except SiyiError as error:
            self._broken(error)
        self._supervise(self.now_ns())
        return True

    def _request(self, transport: Transport, now: int) -> None:
        frame = encode_frame(CMD_REQUEST_DATA_STREAM, encode_request_data_stream(DATA_TYPE_ATTITUDE, self._code),
                             seq=self._seq, ctrl=CTRL_NEED_ACK)
        self._seq = (self._seq + 1) & 0xFFFF
        transport.send(frame)
        # Sent again after 1, 2, 4 ... 30 s while no sample comes (the request, its answer or the stream was lost,
        # the firmware lacks 0x25, or the camera is off): one datagram each time, never a wait for the answer.
        self._retry.failed()
        self._request_at_ns = self._retry.at_ns
        self.health.count("gimbal-stream:requests")
        with self._lock:
            self._status["requests"] += 1

    def _receive(self, transport: Transport) -> None:
        wait = RECV_WAIT_S
        for _ in range(MAX_DATAGRAMS_PER_STEP):
            data = transport.recv(wait)
            if data is None:
                return
            wait = 0.0
            receipt = self.now_ns()
            # A datagram is parsed on its own (a frame never continues in the next one): what is left over is dropped.
            self._parser.reset()
            frames = self._parser.feed(data)
            if self._parser.pending or not frames:
                self.health.count("gimbal-stream:malformed")
            for frame in frames:
                if frame.cmd == CMD_ATTITUDE and len(frame.payload) == 12:
                    self._sample(receipt, decode_attitude(frame.payload))
                elif frame.cmd == CMD_REQUEST_DATA_STREAM:
                    self.health.count("gimbal-stream:acks")
                    with self._lock:
                        self._status["acks"] += 1
                else:
                    self.health.count("gimbal-stream:other-frames")

    def _sample(self, receipt: int, att: Attitude) -> None:
        self.history.append(receipt, att)
        period_ns = NS / self.cfg.rate_hz
        gap = self._last_ns is not None and receipt - self._last_ns > 2.5 * period_ns
        self._last_ns = receipt
        self._recent.append(receipt)
        if gap:
            self.health.count("gimbal-stream:gaps")
        with self._lock:
            self._status["samples"] += 1
            self._status["gaps"] += int(gap)
        if self._record is not None:
            self._raw.append((receipt, att))
            if len(self._raw) >= RAW_BATCH_MAX or receipt - self._raw[0][0] >= RAW_BATCH_S * NS:
                self._flush_raw()

    def _flush_raw(self) -> None:
        """One log line for the batch: `t: gs`, the first receipt (`mono_ns`), then per sample [0.1 ms since it, yaw,
        pitch, roll, yaw rate] in the SDK's integer tenths (of a degree, of a degree per second), exactly as sent."""
        raw, self._raw = self._raw, []
        if not raw or self._record is None:
            return
        first = raw[0][0]
        self._record({"t": "gs", "mono_ns": first, "latency_ms": self.cfg.latency_ms, "s": [
            [(r - first) // 100_000, round(a.yaw_deg * 10), round(a.pitch_deg * 10), round(a.roll_deg * 10),
             round(a.yaw_rate_dps * 10)] for r, a in raw]})

    def _supervise(self, now: int) -> None:
        while self._recent and self._recent[0] < now - RATE_WINDOW_S * NS:
            self._recent.popleft()
        # Intervals over the time they took, up to now: right from the first second on, and falling when samples stop.
        rate = (len(self._recent) - 1) * NS / (now - self._recent[0]) if len(self._recent) >= 2 else 0.0
        since = self._last_ns if self._last_ns is not None else self._watch_from_ns
        silent_s = (now - since) / NS
        fresh = self._last_ns is not None and silent_s <= self.cfg.stale_after_s
        if fresh and not self._streaming:
            self._streaming = True
            self._retry.reset()
            self.health.count("gimbal-stream:started")
            self.health.recover(STARTING)
            self.health.recover(STALE)
            log(LOG, logging.INFO, "gimbal-stream-started", asked_hz=self.cfg.rate_hz,
                record_only=self.cfg.record_only)
        elif not fresh and silent_s > self.cfg.stale_after_s and not self._stale:
            if self._streaming:
                self._request_at_ns = now  # asked again at once the first time, then after the backoff
            self._streaming = False
            detail = (f"no gimbal attitude for {silent_s:.1f} s: the per-picture angles are off (the read-backs at "
                      "each pointing and re-check carry on); asking again")
            self.health.count("gimbal-stream:stale")
            if not self.cfg.record_only:
                self.health.degrade(STALE, detail)
            self._flush_raw()
            with self._lock:
                self._status.update(error=detail)
            log(LOG, logging.WARNING, "gimbal-stream-stale", detail=detail, record_only=self.cfg.record_only)
        self._stale = not fresh and silent_s > self.cfg.stale_after_s
        with self._lock:
            self._status.update(rate_hz=round(rate, 1),
                                state="streaming" if self._streaming else "stale" if self._stale else "starting")
            if self._streaming:
                self._status.update(error=None, last_age_ms=round((now - (self._last_ns or now)) / MS, 1))

    def _broken(self, error: SiyiError) -> None:
        """The local socket failed (or the address is wrong): a fresh one at the next request, after the backoff."""
        self.health.count("gimbal-stream:socket-failed")
        transport, self._transport = self._transport, None
        if transport is not None:
            transport.close()
        self._retry.failed()
        self._request_at_ns = self._retry.at_ns
        with self._lock:
            self._status["error"] = f"{type(error).__name__}: {error}"
        log(LOG, logging.WARNING, "gimbal-stream-failed", error=str(error), retry_in_s=self._retry.wait_s)

    def close(self) -> None:
        """On the worker's own thread at shutdown: the stream is asked to stop (one datagram, no wait for an answer;
        code 0 per the SDK document) so the camera does not keep sending to a closed port."""
        self._flush_raw()
        transport, self._transport = self._transport, None
        if transport is None:
            return
        with contextlib.suppress(SiyiError):
            transport.send(encode_frame(CMD_REQUEST_DATA_STREAM, encode_request_data_stream(DATA_TYPE_ATTITUDE, 0),
                                        seq=self._seq, ctrl=0))
        transport.close()
