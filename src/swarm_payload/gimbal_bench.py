"""The gimbal attitude stream's bench test: is the stream there, and which way round are its angles.

    python -m swarm_payload.gimbal_bench --config /etc/swarm-payload/config.yaml --out gimbal-bench.json
    python -m swarm_payload.gimbal_bench --host 192.168.144.25 --no-node --seconds 30     # rate and gaps only

Run it on the Pi with the swarm-payload service STOPPED (two requesters of one stream is a case of its own, below)
and the node running (its pose stream gives the flight controller's heading; `--no-node` without it). It asks the
camera for the stream (SDK 0x25) on a socket of its own, records it, says when to turn the drone, asks the camera to
stop, and prints one JSON result (`--out` writes it too) with a verdict and the settings to write. Exit status 0 on
PASS, 1 on FAIL, 2 on INCOMPLETE, 3 when the camera sent nothing.

`analyse` is the whole judgement, a pure function over the recorded samples: the same code judges the bench run and
the tests' simulated gimbal.

The test: the drone on the bench, gimbal powered and in follow mode, the stream running; the drone is turned by hand
about 20 deg/s left and right with pauses, for two minutes. From the gimbal's samples and (when the node's pose
stream is there) the flight controller's attitude it answers what the service's settings need:

- **rate and gaps**: what the camera really sends when asked for `rate_hz`;
- **yaw_frame**: does the reported yaw follow the airframe's heading through the turns (`earth`: the gimbal's own
  inertial zero) or stay near zero and come back to it after each turn (`base`: against the nose);
- **yaw_positive**: which way the reported yaw grows;
- **the follow lag**: how far the camera trails in a turn, as a first-order time constant (|offset| / |yaw rate| in a
  sustained turn) and the largest offset seen;
- **the reporting latency** (`latency_ms`), in the `base` frame only. The A8 mini in follow mode does not follow at
  all until the airframe has turned several degrees away from it (the node's fit of 2026-12-18: a dead zone of about
  8 deg, 6-10; swarm-orchestrator `mount.follow_yaw`), so at the start of each turn the camera stays where it was and
  the reported angle is exactly minus the airframe's rotation since the start. The time shift that best lays the
  reported angle on minus the FC's heading change over the first `onset_deg` of each turn (least squares, all turns
  together) is the gimbal's reporting delay plus the error of the FC's clock map (a stated 2 ms). The slow
  re-centring inside the dead zone (about 2 s) makes the camera move a little in that window: a bias towards a
  longer delay (simulated gimbals: -3 to +5 ms with the fitted model, +20 ms with a re-centring twice as fast). It is
  a coarse estimate that says whether `latency_ms: 0` is tenable; the proper measurement is the same run in LOCK
  mode with `--frame base`, where the camera never follows and every start of a turn is clean. In the `earth` frame
  the reported yaw is the camera's own motion, which at the start of a turn is none: there is nothing to line up,
  and the delay is not estimated.

Every threshold is a field of `Criteria`, with where it comes from. Nothing here was run against the real gimbal.
"""

from __future__ import annotations

import argparse
import bisect
import contextlib
import itertools
import json
import math
import statistics
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from .config import GIMBAL_STREAM_RATES_HZ, Config, ConfigError, load
from .gimbal_stream import frequency_code
from .siyi import (
    CMD_ATTITUDE,
    CMD_REQUEST_DATA_STREAM,
    CTRL_NEED_ACK,
    DATA_TYPE_ATTITUDE,
    DEFAULT_HOST,
    DEFAULT_PORT,
    FrameParser,
    SiyiError,
    Transport,
    UdpTransport,
    decode_attitude,
    encode_frame,
    encode_request_data_stream,
)
from .wsclient import WsClosed, WsConnection, WsError, WsRefused

GRID_S = 0.01  # both series are put on this grid


@dataclass(frozen=True, slots=True)
class Criteria:
    """What a PASS needs. Tunable (the tool's --criteria KEY=VALUE); the defaults and their reasons:

    - min_rate_fraction 0.8: of the rate asked for. The node believes an interpolated heading up to 100 ms from a
      sample (mount.measured_yaw.max_age_ms); at 0.8 x 50 Hz samples are 25 ms apart, four times inside that.
    - max_p99_interval_ms 60: three periods at 50 Hz. Rarer, longer holes are counted (`long_gaps`).
    - max_long_gaps 2 of over long_gap_ms 250 (the service's max_gap_ms: it does not interpolate across one) in the
      whole run: each costs the pictures inside it their measured heading, nothing else.
    - max_still_sigma_deg 0.3: the reported yaw with the drone still; the SDK's resolution is 0.1 deg.
    - min_frame_margin: the regression slope of reported yaw on the FC's heading must be under 0.3 (base) or over 0.7
      in size (earth); in between the frame is not decided and the test fails.
    - max_settled_offset_deg 3 (base): where the camera sits 4 s after a turn; the node's model takes it back to 0.
    - onset_deg 5: the start of a turn that is judged as "the camera has not followed yet": under the dead zone's
      lower bound (6 deg). onset_ratio 0.6-1.3: the reported change over that start, as a share of the airframe's
      (1 for a camera that held still and a correct scale); max_onset_residual_deg 0.5: how well the shifted angle
      must lie on the heading (the SDK's resolution is 0.1 deg).
    - min_latency_share 0.9: under this share the camera moved too much during the start of the turns for the delay
      to be read from them (in simulation a share of 0.92 came with a delay read 20 ms too long, 0.81 with 44 ms).
    - max_latency_ms 150 and min_latency_ms -20: a believable reporting delay; outside it the estimate is not used.
    - max_unset_latency_ms 20: an estimated delay above this must be written to `latency_ms` before use (at
      60 deg/s, 20 ms is 1.2 deg: twice the 0.6 deg the node takes for a ray's own error).
    - quiet_dps 3: under this the drone counts as still (a hand-held drone is never at 0).
    - min_turn_dps 10 and min_turns 4: the hand turns must be real turns, both ways, or nothing above is measured."""

    min_rate_fraction: float = 0.8
    max_p99_interval_ms: float = 60.0
    long_gap_ms: float = 250.0
    max_long_gaps: int = 2
    max_still_sigma_deg: float = 0.3
    base_max_slope: float = 0.3
    earth_min_slope: float = 0.7
    max_settled_offset_deg: float = 3.0
    onset_deg: float = 5.0
    min_onset_ratio: float = 0.6
    max_onset_ratio: float = 1.3
    max_onset_residual_deg: float = 0.5
    min_latency_share: float = 0.9
    quiet_dps: float = 3.0
    min_latency_ms: float = -20.0
    max_latency_ms: float = 150.0
    max_unset_latency_ms: float = 20.0
    min_turn_dps: float = 10.0
    min_turns: int = 4


def wrap_deg(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0


def unwrap_deg(values: Sequence[float]) -> list[float]:
    out: list[float] = []
    for value in values:
        out.append(value if not out else out[-1] + wrap_deg(value - out[-1]))
    return out


def _percentile(ordered: Sequence[float], q: float) -> float:
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def rate_and_gaps(receipts_s: Sequence[float], asked_hz: float, criteria: Criteria) -> dict[str, Any]:
    """The achieved rate and the holes, from the samples' receipt times (seconds, ascending)."""
    if len(receipts_s) < 3:
        return {"samples": len(receipts_s), "rate_hz": 0.0}
    intervals = sorted((b - a) * 1000.0 for a, b in itertools.pairwise(receipts_s))
    span = receipts_s[-1] - receipts_s[0]
    return {"samples": len(receipts_s), "asked_hz": asked_hz, "rate_hz": round((len(receipts_s) - 1) / span, 2),
            "interval_ms": {"median": round(statistics.median(intervals), 2),
                            "p95": round(_percentile(intervals, 0.95), 2),
                            "p99": round(_percentile(intervals, 0.99), 2),
                            "max": round(intervals[-1], 2)},
            "long_gaps": sum(1 for i in intervals if i > criteria.long_gap_ms)}


def _resample(times: Sequence[float], values: Sequence[float], start: float, count: int) -> list[float]:
    out, i = [], 0
    for k in range(count):
        t = start + k * GRID_S
        while i + 1 < len(times) - 1 and times[i + 1] < t:
            i += 1
        span = times[i + 1] - times[i]
        f = 0.0 if span <= 0 else min(1.0, max(0.0, (t - times[i]) / span))
        out.append(values[i] + f * (values[i + 1] - values[i]))
    return out


def _at(times: Sequence[float], values: Sequence[float], t: float) -> float:
    i = min(max(bisect.bisect_right(times, t), 1), len(times) - 1)
    span = times[i] - times[i - 1]
    f = 0.0 if span <= 0 else min(1.0, max(0.0, (t - times[i - 1]) / span))
    return values[i - 1] + f * (values[i] - values[i - 1])


def _turns(rate_dps: Sequence[float], criteria: Criteria) -> tuple[int, int]:
    """(right, left) turns: runs of at least half a second over min_turn_dps."""
    right = left = run = 0
    sign = 0
    for rate in [*rate_dps, 0.0]:
        now = 1 if rate > criteria.min_turn_dps else -1 if rate < -criteria.min_turn_dps else 0
        if now == sign and now != 0:
            run += 1
            continue
        if sign != 0 and run * GRID_S >= 0.5:
            right, left = right + (sign > 0), left + (sign < 0)
        sign, run = now, 1
    return right, left


def _onsets(heading: Sequence[float], rate: Sequence[float], c: Criteria) -> list[tuple[int, int]]:
    """Grid ranges (from, to) of the starts of turns: from 0.2 s before the yaw rate leaves `quiet_dps` after a
    second of quiet, until the heading has changed by `onset_deg`. A start that takes over 2 s is no turn."""
    out: list[tuple[int, int]] = []
    quiet = 0
    i = 0
    while i < len(rate):
        if abs(rate[i]) < c.quiet_dps:
            quiet += 1
            i += 1
            continue
        if quiet >= round(1.0 / GRID_S) and i >= 20:
            start = i - 20
            end = start
            while end < len(heading) and end - start <= 220 and abs(heading[end] - heading[start]) < c.onset_deg:
                end += 1
            if end < len(heading) and end - start <= 220 and end - start >= 10:
                out.append((start, end))
        quiet = 0
        i += 1
    return out


def _onset_fit(times: Sequence[float], yaw: Sequence[float], heading: Sequence[float], start: float,
               onsets: Sequence[tuple[int, int]],
               ) -> tuple[Callable[[float], list[float]], Callable[[float, float], float]]:
    """ratios(shift_s): per onset the reported change as a share of the airframe's (signed), read `shift_s` later;
    cost(shift_s, sign): the mean squared distance between the reported angle, read `shift_s` later, and minus the
    heading change, over all onsets."""
    def reported(k: int, shift: float) -> float:
        return _at(times, yaw, start + k * GRID_S + shift)

    zeros = [statistics.median(reported(k, 0.0) for k in range(max(0, a - 50), a + 1, 5)) for a, _ in onsets]

    def ratios(shift: float) -> list[float]:
        return [(reported(b, shift) - zero) / (heading[b] - heading[a])
                for (a, b), zero in zip(onsets, zeros, strict=True)]

    def cost(shift: float, sign: float) -> float:
        total, n = 0.0, 0
        for (a, b), zero in zip(onsets, zeros, strict=True):
            for k in range(a, b + 1):
                total += (sign * (reported(k, shift) - zero) + heading[k] - heading[a]) ** 2
                n += 1
        return total / max(1, n)

    return ratios, cost


def _latency(cost: Callable[[float, float], float], sign: float) -> tuple[float, float]:
    """(delay ms, RMS residual deg): the shift of least cost on a 5 ms grid, -50 to 250 ms, refined by a parabola."""
    shifts = [k * 0.005 for k in range(-10, 51)]
    costs = [cost(shift, sign) for shift in shifts]
    best = min(range(len(costs)), key=costs.__getitem__)
    shift = shifts[best]
    if 0 < best < len(costs) - 1:
        left, mid, right = costs[best - 1], costs[best], costs[best + 1]
        curve = left - 2 * mid + right
        if curve > 0:
            shift += 0.005 * 0.5 * (left - right) / curve
    return shift * 1000.0, math.sqrt(costs[best])


@dataclass(slots=True)
class _Run:
    """Both records on the common grid."""

    times: list[float]
    yaw: list[float]  # unwrapped, as reported
    start: float
    heading: list[float]
    rate: list[float]
    g: list[float]  # the reported yaw on the grid
    quiet: list[bool]


def _base(run: _Run, c: Criteria, checks: dict[str, bool | None], result: dict[str, Any],
          configured_ms: float) -> tuple[str | None, list[float]]:
    """Against the nose: the airframe turns right (heading grows) under a camera that stays, so the camera's offset
    to the right falls by the same angle. The reported change is minus the heading's when the yaw grows to the right,
    plus it when it grows to the left: the way that fits the starts of the turns is the sign, its shift the delay."""
    onsets = _onsets(run.heading, run.rate, c)
    if not onsets:
        checks["sign_decided"] = checks["latency_usable"] = False
        result["sign"] = {"yaw_positive": None, "onsets": 0}
        result["latency"] = {"estimated_ms": None, "set_latency_ms": None, "why": "no start of a turn was found"}
        return None, list(run.g)
    ratios, cost = _onset_fit(run.times, run.yaw, run.heading, run.start, onsets)
    fits = {name: _latency(cost, way) for name, way in (("right", 1.0), ("left", -1.0))}
    positive = min(fits, key=lambda name: fits[name][1])
    sign = 1.0 if positive == "right" else -1.0
    latency, residual = fits[positive]
    shares = [-sign * r for r in ratios(latency / 1000.0)]  # 1: the camera held still and the scale is right
    share = statistics.median(shares)
    agree = sum(1 for r in shares if c.min_onset_ratio <= r <= c.max_onset_ratio)
    checks["sign_decided"] = len(shares) >= c.min_turns and agree == len(shares)
    result["sign"] = {"yaw_positive": positive, "onsets": len(shares), "agreeing": agree,
                      "reported_per_heading_change": round(share, 3),
                      "residual_deg": {name: round(fit[1], 3) for name, fit in fits.items()}}
    usable = (bool(checks["sign_decided"]) and residual <= c.max_onset_residual_deg
              and share >= c.min_latency_share and c.min_latency_ms <= latency <= c.max_latency_ms)
    remaining = latency - configured_ms
    result["latency"] = {"estimated_ms": round(latency, 1), "residual_deg": round(residual, 3),
                         "onsets": len(shares), "against_configured_ms": round(remaining, 1),
                         "set_latency_ms": round(max(0.0, latency) / 5.0) * 5 if usable else None}
    checks["latency_usable"] = usable and abs(remaining) <= c.max_unset_latency_ms
    return positive, [sign * y for y in run.g]


def _earth(run: _Run, slope: float, checks: dict[str, bool | None], result: dict[str, Any]) -> tuple[str, list[float]]:
    """Against the gimbal's own zero: the reported yaw follows the heading (the slope's sign is the yaw's), and the
    camera's offset from the nose is their difference less its median while still (the zero)."""
    positive = "right" if slope > 0 else "left"
    sign = 1.0 if positive == "right" else -1.0
    checks["sign_decided"] = True
    offset = [wrap_deg(sign * y - h) for y, h in zip(run.g, run.heading, strict=True)]
    zero = statistics.median(o for o, q in zip(offset, run.quiet, strict=True) if q) if any(run.quiet) else 0.0
    result["sign"] = {"yaw_positive": positive, "from": "the slope's sign"}
    result["latency"] = {"estimated_ms": None, "set_latency_ms": None,
                         "why": "earth frame: the camera does not move at the start of a turn, nothing to line up"}
    return positive, [wrap_deg(o - zero) for o in offset]


def _follow(run: _Run, offset: Sequence[float], c: Criteria) -> tuple[dict[str, Any], bool | None]:
    """The follow lag, and where the camera sits once a turn is over (4 s into each still stretch)."""
    turning = [abs(o) / abs(r) for o, r in zip(offset, run.rate, strict=True) if abs(r) >= c.min_turn_dps]
    settled = []
    still = 0
    for o, q in zip(offset, run.quiet, strict=True):
        still = still + 1 if q else 0
        if still * GRID_S >= 4.0:
            settled.append(abs(o))
    right, left = _turns(run.rate, c)
    follow = {"largest_offset_deg": round(max(abs(o) for o in offset), 2),
              "time_constant_s": round(statistics.median(turning), 3) if turning else None,
              "settled_offset_deg": round(statistics.median(settled), 2) if settled else None,
              "turns": {"right": right, "left": left}}
    return follow, None if not settled else statistics.median(settled) <= c.max_settled_offset_deg


def _frame(run: _Run, c: Criteria) -> tuple[str | None, float]:
    """How much of the heading's change the reported yaw shows (least squares slope, both about their means)."""
    count = len(run.g)
    mh, mg = sum(run.heading) / count, sum(run.g) / count
    shh = sum((h - mh) ** 2 for h in run.heading)
    slope = 0.0 if shh <= 0 else sum((h - mh) * (y - mg) for h, y in zip(run.heading, run.g, strict=True)) / shh
    return "earth" if abs(slope) >= c.earth_min_slope else "base" if abs(slope) <= c.base_max_slope else None, slope


def analyse(gimbal: Sequence[tuple[float, float]], fc: Sequence[tuple[float, float, float]] | None, asked_hz: float,
            criteria: Criteria | None = None, configured_latency_ms: float = 0.0,
            frame: str | None = None) -> dict[str, Any]:
    """`gimbal`: (receipt time s, reported yaw deg) as the SDK gives it. `fc`: (time s on the same clock, heading deg
    clockwise from north, yaw rate deg/s clockwise) or None when the node's pose stream was not there. `frame`: base
    or earth when it is already known (the lock-mode latency run, README "Gimbal attitude stream"); None: decided here.

    The result: `stream`, and with the FC `frame`, `sign`, `follow`, `latency`; `checks` (name -> true | false |
    null for not judged) and `verdict`: PASS, FAIL, or INCOMPLETE (no FC attitude: the frame and the sign cannot be
    decided, which the service needs before the angles may be used)."""
    c = criteria or Criteria()
    times = [t for t, _ in gimbal]
    stream = rate_and_gaps(times, asked_hz, c)
    checks: dict[str, bool | None] = {
        "rate": stream.get("rate_hz", 0.0) >= c.min_rate_fraction * asked_hz,
        "intervals": bool(stream.get("interval_ms")) and stream["interval_ms"]["p99"] <= c.max_p99_interval_ms,
        "long_gaps": stream.get("long_gaps", 10**6) <= c.max_long_gaps,
        "still_noise": None, "turned_enough": None, "frame_decided": None, "sign_decided": None,
        "settles": None, "latency_usable": None}
    result: dict[str, Any] = {"stream": stream, "criteria": asdict(c), "checks": checks,
                              "configured_latency_ms": configured_latency_ms}
    if fc is None or len(fc) < 20 or len(times) < 20:
        result["verdict"] = "INCOMPLETE" if all(v is not False for v in checks.values()) else "FAIL"
        result["why"] = "no flight-controller attitude: the yaw's frame and sign were not decided"
        return result
    start, end = max(times[0], fc[0][0]), min(times[-1], fc[-1][0]) - 0.35  # room for the shifted lookups
    count = int((end - start) / GRID_S)
    if count < 500:
        result["verdict"], result["why"] = "FAIL", "the gimbal's and the FC's records overlap by under 5 s"
        return result
    fc_t = [t for t, _, _ in fc]
    yaw = unwrap_deg([y for _, y in gimbal])
    rate = _resample(fc_t, [r for _, _, r in fc], start, count)
    run = _Run(times, yaw, start, _resample(fc_t, unwrap_deg([h for _, h, _ in fc]), start, count), rate,
               _resample(times, yaw, start, count), [abs(r) < c.quiet_dps for r in rate])
    right, left = _turns(rate, c)
    checks["turned_enough"] = right >= c.min_turns // 2 and left >= c.min_turns // 2
    first_move = next((i for i, q in enumerate(run.quiet) if not q), count)
    still = run.g[: max(0, first_move - 50)]
    if len(still) >= 200:
        result["still_sigma_deg"] = round(statistics.pstdev(still), 3)
        checks["still_noise"] = result["still_sigma_deg"] <= c.max_still_sigma_deg
    decided, slope = _frame(run, c)
    checks["frame_decided"] = decided is not None and bool(checks["turned_enough"])
    result["frame"] = {"yaw_frame": frame or decided, "decided_here": frame is None,
                       "slope_yaw_per_heading": round(slope, 3),
                       "heading_span_deg": round(max(run.heading) - min(run.heading), 1),
                       "reported_span_deg": round(max(run.g) - min(run.g), 1)}
    frame = frame or decided
    if frame is None:
        result["verdict"], result["why"] = "FAIL", "the reported yaw is neither against the nose nor against the earth"
        return result
    positive, offset = (_earth(run, slope, checks, result) if frame == "earth"
                        else _base(run, c, checks, result, configured_latency_ms))
    result["follow"], checks["settles"] = _follow(run, offset, c)
    needed = ["rate", "intervals", "long_gaps", "turned_enough", "frame_decided", "sign_decided", "settles"]
    if frame == "base":
        needed.append("latency_usable")
    failed = [name for name in needed if checks[name] is not True]
    if checks["still_noise"] is False:
        failed.append("still_noise")
    result["verdict"] = "PASS" if not failed else "FAIL"
    result["failed"] = failed
    # The settings are also given when only the delay stands in the way: writing it to latency_ms and running the
    # bench again is the way to a PASS.
    result["settings"] = ({"yaw_frame": frame, "yaw_positive": positive,
                           "latency_ms": result["latency"]["set_latency_ms"] if frame == "base" else None}
                          if not failed or failed == ["latency_usable"] else None)
    return result


# --- the run ------------------------------------------------------------------------------------------------------

STILL_S = 15.0  # at the start: the still noise, and the earth frame's zero
TURN_S, HOLD_S = 5.0, 6.0  # about 90 degrees at about 20 deg/s, then still long enough to see it settle (4 s)
POSE_PATH, POSE_PROTOCOL = "/api/v2/local/pose", "swarm-pose.v1"
REQUEST_AGAIN_S = 2.0  # while no sample comes
MAX_SAMPLES = 120 * 600  # ten minutes at the highest rate; a longer run stops recording and says so


def guide(elapsed_s: float, total_s: float) -> str:
    """What the person holding the drone does now."""
    if elapsed_s < STILL_S or total_s - elapsed_s < HOLD_S:
        return "keep the drone STILL"
    phase = (elapsed_s - STILL_S) % (2 * (TURN_S + HOLD_S))
    if phase < TURN_S:
        return "turn RIGHT (clockwise from above), about 90 degrees in 5 s, level"
    if phase < TURN_S + HOLD_S:
        return "hold STILL"
    if phase < 2 * TURN_S + HOLD_S:
        return "turn LEFT, back about 90 degrees in 5 s, level"
    return "hold STILL"


def heading_deg(q_wxyz: Sequence[float]) -> float:
    w, x, y, z = q_wxyz
    return math.degrees(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))) % 360.0


class PoseReader:
    """The node's local pose stream on a thread of its own: (time s on CLOCK_MONOTONIC, heading deg, yaw rate deg/s)
    per attitude sample. The time is the node's own mapping of the FC's time (`mono_ns`) when its clock map is ready,
    else the node's receipt time (`rx_mono_ns`, later by the serial link's delay and jitter); `timing` says which."""

    def __init__(self, host: str, port: int, token: str,
                 connect: Callable[..., WsConnection] = WsConnection.open) -> None:
        self.samples: list[tuple[float, float, float]] = []
        self.timing: dict[str, int] = {"mapped": 0, "receipt": 0}
        self.error: str | None = None
        self._args = (host, port, token, connect)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="bench-pose", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=3.0)

    def _run(self) -> None:
        host, port, token, connect = self._args
        try:
            conn = connect(host, port, POSE_PATH, token=token, subprotocol=POSE_PROTOCOL, timeout_s=3.0,
                           max_message_bytes=65536)
        except (WsError, WsRefused, OSError) as error:
            self.error = f"pose stream: {error}"
            return
        try:
            while not self._stop.is_set() and len(self.samples) < MAX_SAMPLES:
                for text in conn.receive(0.2):
                    self._message(text)
        except (WsError, WsClosed, OSError, ValueError) as error:
            self.error = f"pose stream: {error}"
        finally:
            with contextlib.suppress(Exception):
                conn.close(wait_s=0.2)

    def _message(self, text: str) -> None:
        m = json.loads(text)
        if not isinstance(m, dict) or m.get("type") != "attitude":
            return
        mapped = m.get("mono_ns") if m.get("ready") else None
        at = mapped if mapped is not None else m.get("rx_mono_ns")
        if at is None:
            return
        self.timing["mapped" if mapped is not None else "receipt"] += 1
        self.samples.append((at / 1e9, heading_deg(m["q_wxyz"]), math.degrees(m["rates_rad_s"][2])))


def record(transport: Transport, rate_hz: int, seconds: float, *, now_ns: Callable[[], int] = time.monotonic_ns,
           say: Callable[[str], None] = print) -> dict[str, Any]:
    """Ask for the stream, record `seconds` of it and ask the camera to stop. Returns `samples` [(s, yaw, pitch,
    roll)] as the SDK gives them, with the count of requests, acknowledgements and other frames."""
    parser = FrameParser()
    samples: list[tuple[float, float, float, float]] = []
    counts = {"requests": 0, "acks": 0, "other_frames": 0, "malformed": 0}
    start = now_ns()
    request_at = start
    said_at, said = -1.0, ""
    seq = 0

    def request(code: int) -> None:
        nonlocal seq
        transport.send(encode_frame(CMD_REQUEST_DATA_STREAM, encode_request_data_stream(DATA_TYPE_ATTITUDE, code),
                                    seq=seq, ctrl=CTRL_NEED_ACK))
        seq = (seq + 1) & 0xFFFF
        counts["requests"] += 1

    try:
        while (elapsed := (now_ns() - start) / 1e9) < seconds and len(samples) < MAX_SAMPLES:
            now = now_ns()
            if now >= request_at and (not samples or now / 1e9 - samples[-1][0] > REQUEST_AGAIN_S):
                request(frequency_code(rate_hz))
                request_at = now + int(REQUEST_AGAIN_S * 1e9)
            data = transport.recv(0.05)
            if data is not None:
                receipt = now_ns()
                parser.reset()
                frames = parser.feed(data)
                counts["malformed"] += int(bool(parser.pending) or not frames)
                for frame in frames:
                    if frame.cmd == CMD_ATTITUDE and len(frame.payload) == 12:
                        att = decode_attitude(frame.payload)
                        samples.append((receipt / 1e9, att.yaw_deg, att.pitch_deg, att.roll_deg))
                    elif frame.cmd == CMD_REQUEST_DATA_STREAM:
                        counts["acks"] += 1
                    else:
                        counts["other_frames"] += 1
            do = guide(elapsed, seconds)
            if do != said or elapsed - said_at >= 5.0:
                recent = sum(1 for s in samples[-400:] if s[0] > now_ns() / 1e9 - 1.0)
                yaw = f"{samples[-1][1]:+7.1f}" if samples else "   none"
                say(f"[{elapsed:5.1f} s] {do:<62} | {recent:3d} samples/s, yaw {yaw}")
                said, said_at = do, elapsed
    finally:
        with contextlib.suppress(SiyiError):
            request(0)  # stop the stream: the camera is not left sending to a closed port
    return {"samples": samples, **counts}


def _criteria(pairs: Sequence[str]) -> Criteria:
    known = {f.name: f.type for f in fields(Criteria)}
    values: dict[str, Any] = {}
    for pair in pairs:
        key, _, text = pair.partition("=")
        if key not in known or not text:
            raise ValueError(f"--criteria {pair}: KEY=VALUE with KEY one of {', '.join(known)}")
        values[key] = int(text) if known[key] == "int" else float(text)
    return replace(Criteria(), **values)


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m swarm_payload.gimbal_bench",
                                     description="The gimbal attitude stream's bench test (README).")
    parser.add_argument("--config", type=Path, help="the service's config: camera address, node address and token, "
                                                    "the configured rate_hz and latency_ms")
    parser.add_argument("--host", help=f"the camera (default: the config's, else {DEFAULT_HOST})")
    parser.add_argument("--port", type=int)
    parser.add_argument("--bind", help="local source address")
    parser.add_argument("--rate", type=int, choices=GIMBAL_STREAM_RATES_HZ, help="Hz asked for (default: the config's, "
                                                                                 "else 50)")
    parser.add_argument("--seconds", type=float, default=120.0)
    parser.add_argument("--no-node", action="store_true", help="rate and gaps only: verdict INCOMPLETE at best")
    parser.add_argument("--node-url", help="default: the config's node.url")
    parser.add_argument("--token-file", type=Path, help="default: the config's node.token_file")
    parser.add_argument("--frame", choices=("base", "earth"), help="the yaw's frame when already known (the lock-mode "
                                                                   "latency run); default: decided from the run")
    parser.add_argument("--criteria", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--out", type=Path, help="also write the JSON result here")
    parser.add_argument("--keep-samples", action="store_true", help="put the recorded samples in the result file")
    return parser.parse_args(argv)


def _pose_reader(args: argparse.Namespace, cfg: Config | None, connect: Callable[..., WsConnection]) -> PoseReader:
    url = args.node_url or (cfg.node.url if cfg else None)
    token_file = args.token_file or (cfg.node.token_file if cfg else None)
    if url is None or token_file is None:
        raise ValueError("the node's address and token: --config, or --node-url and --token-file, or --no-node")
    try:
        token = Path(token_file).read_text(encoding="utf-8").strip()
    except OSError as error:
        raise ValueError(f"cannot read the token: {error}") from None
    parts = urlsplit(url)
    return PoseReader(parts.hostname or "127.0.0.1", parts.port or 80, token, connect)


def _result(args: argparse.Namespace, recorded: dict[str, Any], pose: PoseReader | None, rate: int,
            criteria: Criteria, latency_ms: float, where: tuple[str, int]) -> dict[str, Any]:
    samples = recorded.pop("samples")
    recorded["samples_received"] = len(samples)
    fc = pose.samples if pose is not None and len(pose.samples) >= 20 else None
    result = analyse([(t, yaw) for t, yaw, _, _ in samples], fc, rate, criteria, latency_ms, args.frame)
    result["camera"] = {"host": where[0], "port": where[1], **recorded}
    if samples:
        pitches = [p for _, _, p, _ in samples]
        result["pitch_deg"] = {"median": round(statistics.median(pitches), 1), "min": min(pitches), "max": max(pitches)}
    else:
        result["verdict"], result["why"] = "FAIL", ("the camera sent no attitude: no 0x25 in this firmware, the wrong "
                                                    "address, or the camera is off")
    result["node"] = None if pose is None else {"samples": len(pose.samples), "timing": pose.timing,
                                                "error": pose.error}
    if args.out:
        full = dict(result, samples={"gimbal": samples, "fc": fc}) if args.keep_samples else result
        args.out.write_text(json.dumps(full, indent=None if args.keep_samples else 1), encoding="utf-8")
    return result


def main(argv: Sequence[str] | None = None, *, connect: Callable[..., Transport] = UdpTransport,
         pose_connect: Callable[..., WsConnection] = WsConnection.open,
         now_ns: Callable[[], int] = time.monotonic_ns) -> int:
    args = _arguments(argv)
    pose: PoseReader | None = None
    try:
        criteria = _criteria(args.criteria)
        cfg = load(args.config) if args.config else None
        gimbal = cfg.gimbal if cfg else None
        stream = gimbal.attitude_stream if gimbal else None
        host = args.host or (gimbal.host if gimbal else DEFAULT_HOST)
        port = args.port or (gimbal.port if gimbal else DEFAULT_PORT)
        rate = args.rate or (stream.rate_hz if stream else 50)
        if not args.no_node:
            pose = _pose_reader(args, cfg, pose_connect)
        transport = connect(host, port, bind=args.bind or (gimbal.bind if gimbal else None))
    except (ValueError, ConfigError, OSError, SiyiError) as error:
        print(f"gimbal_bench: {error}", file=sys.stderr)
        return 64
    if pose is not None:
        pose.start()
    print(f"Asking {host}:{port} for its attitude at {rate} Hz for {args.seconds:.0f} s. Gimbal in follow mode, the "
          "drone level, the service stopped.", file=sys.stderr)
    try:
        recorded = record(transport, rate, args.seconds, now_ns=now_ns, say=lambda line: print(line, file=sys.stderr))
    except SiyiError as error:
        print(f"gimbal_bench: {error}", file=sys.stderr)
        return 3
    finally:
        transport.close()
        if pose is not None:
            pose.stop()
    result = _result(args, recorded, pose, rate, criteria, stream.latency_ms if stream else 0.0, (host, port))
    print(json.dumps(result, indent=1))
    if not result["camera"]["samples_received"]:
        return 3
    return {"PASS": 0, "FAIL": 1}.get(result["verdict"], 2)


if __name__ == "__main__":
    raise SystemExit(main())
