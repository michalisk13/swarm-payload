"""The gimbal attitude stream's bench test (gimbal_bench.py) against a SIMULATED gimbal.

**Simulated, not proven.** The gimbal here is the node's follow-mode model of drone 1's A8 mini (swarm-orchestrator
`mount.follow_yaw`, fitted 2026-12-18 from the picture: dead zone 8 deg, gain 3 /s, re-centring 2 s) reporting through
the SDK's 0x0D bytes at 0.1 deg, with a reporting delay and a receipt jitter the test chooses. No real A8 mini has
sent an attitude stream (2026-12-20). What these tests show: given a gimbal that behaves like the model, the analysis
names its frame, its sign and its delay; and a gimbal that does not is not passed.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any

import pytest
from test_gimbal_stream import StreamingCamera, payload

from swarm_payload import gimbal_bench as bench
from swarm_payload import siyi
from swarm_payload.gimbal_bench import Criteria, analyse, guide

DT = 0.002


def simulate(seconds: float = 120.0, *, frame: str = "base", positive: str = "right", latency_ms: float = 0.0,
             rate_hz: float = 50.0, turn_dps: float = 20.0, dead_zone: float = 8.0, gain: float = 3.0,
             recentre_s: float = 2.0, follows: bool = True, zero: float = 37.0, jitter_ms: float = 2.0,
             turns: bool = True, seed: int = 1, fc_hz: float = 100.0,
             ) -> tuple[list[tuple[float, float]], list[tuple[float, float, float]]]:
    """The bench run: the drone turned as `guide` says (0.3 s to reach the turn rate), the camera following by the
    node's model, the reported yaw decoded from real 0x0D payload bytes. Returns (gimbal samples, FC samples)."""
    rng = random.Random(seed)
    sign = 1.0 if positive == "right" else -1.0
    heading, camera, rate, t = 100.0, 100.0, 0.0, 0.0
    gimbal: list[tuple[float, float]] = []
    fc: list[tuple[float, float, float]] = []
    next_g = next_fc = 0.0
    while t < seconds:
        said = guide(t, seconds) if turns else "STILL"
        want = turn_dps if "RIGHT" in said else -turn_dps if "LEFT" in said else 0.0
        rate += max(-turn_dps / 0.3 * DT, min(turn_dps / 0.3 * DT, want - rate))
        heading += rate * DT
        error = heading - camera
        if follows:
            camera += (gain * max(0.0, abs(error) - dead_zone) * math.copysign(1.0, error) + error / recentre_s) * DT
        if t >= next_fc:
            next_fc += 1.0 / fc_hz
            fc.append((1000.0 + t, heading % 360.0, rate + rng.gauss(0.0, 0.2)))
        if t >= next_g:
            next_g += 1.0 / rate_hz
            value = sign * (camera - heading) if frame == "base" else sign * camera + zero
            value = (value + 180.0) % 360.0 - 180.0
            decoded = siyi.decode_attitude(payload(round(value, 1), -35.0, 0.0, 0.0)).yaw_deg
            gimbal.append((1000.0 + t + latency_ms / 1000.0 + rng.uniform(0.0, jitter_ms / 1000.0), decoded))
        t += DT
    return gimbal, fc


def test_the_guide_asks_for_still_then_right_and_left_turns_with_holds() -> None:
    said = [guide(t, 120.0) for t in (0.0, 14.9, 15.1, 21.0, 27.0, 33.0, 37.1, 119.0)]
    assert ["STILL" in said[0], "STILL" in said[1], "RIGHT" in said[2], "STILL" in said[3], "LEFT" in said[4],
            "STILL" in said[5], "RIGHT" in said[6], "STILL" in said[7]] == [True] * 8


@pytest.mark.parametrize("positive", ["right", "left"])
def test_a_yaw_against_the_nose_is_named_base_with_its_sign_and_passes(positive: str) -> None:
    gimbal, fc = simulate(positive=positive)
    result = analyse(gimbal, fc, 50.0)
    assert result["verdict"] == "PASS", result
    assert result["frame"]["yaw_frame"] == "base" and abs(result["frame"]["slope_yaw_per_heading"]) < 0.3
    assert result["sign"]["yaw_positive"] == positive and result["sign"]["onsets"] >= 8
    assert result["settings"] == {"yaw_frame": "base", "yaw_positive": positive,
                                  "latency_ms": result["latency"]["set_latency_ms"]}
    assert abs(result["latency"]["estimated_ms"]) <= 10.0  # true delay 0 (+ up to 2 ms of jitter)
    assert 45.0 <= result["stream"]["rate_hz"] <= 51.0 and result["stream"]["long_gaps"] == 0
    # The model's own numbers: at 20 deg/s the camera settles 8 + 20/3 deg behind, less the re-centring's share.
    assert 9.0 <= result["follow"]["largest_offset_deg"] <= 15.0
    assert result["follow"]["settled_offset_deg"] <= 1.5 and result["follow"]["turns"] == {"right": 5, "left": 4}


@pytest.mark.parametrize("delay", [40.0, 80.0, 120.0])
def test_the_reporting_delay_is_estimated_and_must_be_written_before_a_pass(delay: float) -> None:
    gimbal, fc = simulate(latency_ms=delay)
    first = analyse(gimbal, fc, 50.0)
    estimate = first["latency"]["estimated_ms"]
    assert abs(estimate - delay) <= 10.0, first["latency"]  # in simulation; the bias is towards a longer delay
    assert first["verdict"] == "FAIL" and first["failed"] == ["latency_usable"]
    assert first["settings"]["latency_ms"] == first["latency"]["set_latency_ms"]
    assert abs(first["settings"]["latency_ms"] - delay) <= 10.0
    again = analyse(gimbal, fc, 50.0, configured_latency_ms=first["settings"]["latency_ms"])
    assert again["verdict"] == "PASS" and abs(again["latency"]["against_configured_ms"]) <= 10.0


@pytest.mark.parametrize("positive", ["right", "left"])
def test_a_yaw_against_the_earth_is_named_earth_and_its_delay_is_not_estimated(positive: str) -> None:
    gimbal, fc = simulate(frame="earth", positive=positive, latency_ms=60.0)
    result = analyse(gimbal, fc, 50.0)
    assert result["verdict"] == "PASS", result
    assert result["frame"]["yaw_frame"] == "earth" and abs(result["frame"]["slope_yaw_per_heading"]) > 0.9
    assert result["sign"]["yaw_positive"] == positive
    assert result["latency"]["estimated_ms"] is None and result["checks"]["latency_usable"] is None
    assert result["settings"] == {"yaw_frame": "earth", "yaw_positive": positive, "latency_ms": None}
    assert 9.0 <= result["follow"]["largest_offset_deg"] <= 16.0


def test_without_the_flight_controller_only_the_stream_is_judged() -> None:
    gimbal, _ = simulate(seconds=30.0)
    result = analyse(gimbal, None, 50.0)
    assert result["verdict"] == "INCOMPLETE" and "frame" not in result
    assert result["checks"]["rate"] is True and result["checks"]["frame_decided"] is None


def test_a_slow_or_holed_stream_fails() -> None:
    gimbal, fc = simulate(rate_hz=20.0)
    slow = analyse(gimbal, fc, 50.0)
    assert slow["verdict"] == "FAIL" and "rate" in slow["failed"] and slow["stream"]["rate_hz"] < 21.0
    assert analyse(gimbal, fc, 20.0, Criteria(max_p99_interval_ms=150.0))["verdict"] == "PASS"  # asked for 20: fine
    gimbal, fc = simulate()
    holed = [s for s in gimbal if not any(a <= s[0] - 1000.0 < a + 0.4 for a in (20.0, 50.0, 80.0))]
    result = analyse(holed, fc, 50.0)
    assert result["stream"]["long_gaps"] == 3 and result["verdict"] == "FAIL" and "long_gaps" in result["failed"]
    assert analyse(gimbal, None, 50.0, Criteria(min_rate_fraction=1.2))["verdict"] == "FAIL"


def test_a_run_without_real_turns_decides_nothing() -> None:
    gimbal, fc = simulate(seconds=40.0, turns=False)
    result = analyse(gimbal, fc, 50.0)
    assert result["verdict"] == "FAIL" and result["checks"]["turned_enough"] is False
    assert result["settings"] is None and result["still_sigma_deg"] <= 0.1


def test_a_camera_that_follows_at_once_is_not_given_a_delay_it_does_not_have() -> None:
    """No dead zone, a 0.4 s first-order follow: the start of a turn is no longer "the camera stays". The fit would
    read 44 ms where the true delay is 0; the reported change falling short of the heading's (0.81 of it) gives it
    away, and the bench fails rather than name a delay."""
    gimbal, fc = simulate(dead_zone=0.0, gain=0.0, recentre_s=0.4)
    result = analyse(gimbal, fc, 50.0)
    assert result["frame"]["yaw_frame"] == "base"
    assert result["verdict"] == "FAIL" and result["latency"]["set_latency_ms"] is None, result
    assert result["sign"]["reported_per_heading_change"] < 0.9 and result["settings"]["latency_ms"] is None


def test_in_lock_mode_with_the_frame_given_the_delay_is_read_cleanly() -> None:
    """The proper delay measurement (after the frame is known): the camera holds its heading, so the reported angle
    is minus the airframe's rotation all the time. The verdict is not for this run (nothing settles)."""
    gimbal, fc = simulate(follows=False, latency_ms=55.0)
    result = analyse(gimbal, fc, 50.0, frame="base")
    assert result["frame"]["decided_here"] is False and abs(result["latency"]["estimated_ms"] - 55.0) <= 6.0
    assert result["sign"]["yaw_positive"] == "right"
    assert abs(result["sign"]["reported_per_heading_change"] - 1.0) <= 0.1


# --- the run against the scripted camera on real UDP -----------------------------------------------------------------


@pytest.fixture
def streaming() -> Any:
    camera = StreamingCamera()
    yield camera
    camera.close()


def test_the_tool_asks_records_stops_the_stream_and_writes_its_result(
        streaming: StreamingCamera, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "bench.json"
    code = bench.main(["--host", "127.0.0.1", "--port", str(streaming.port), "--no-node", "--seconds", "2",
                       "--rate", "50", "--out", str(out), "--criteria", "min_rate_fraction=0.5"])
    printed = json.loads(capsys.readouterr().out)
    assert code == 2 and printed["verdict"] == "INCOMPLETE" and json.loads(out.read_text()) == printed
    assert printed["camera"]["acks"] >= 1 and printed["stream"]["samples"] >= 50
    assert printed["pitch_deg"]["median"] == streaming.gimbal.pitch and printed["node"] is None
    deadline = time.monotonic() + 2.0
    while streaming.stream_hz and time.monotonic() < deadline:  # the camera's own thread reads the stop request
        time.sleep(0.01)
    asked = [siyi.STREAM_FREQUENCY_HZ[r.payload[1]] for r in streaming.sent(siyi.CMD_REQUEST_DATA_STREAM)]
    assert asked[0] == 50 and asked[-1] == 0  # asked to stop at the end
    assert {r.cmd for r in streaming.requests} == {siyi.CMD_REQUEST_DATA_STREAM}  # it commands nothing


def test_a_camera_that_sends_nothing_is_said_so(streaming: StreamingCamera, capsys: pytest.CaptureFixture[str]) -> None:
    streaming.works = False
    code = bench.main(["--host", "127.0.0.1", "--port", str(streaming.port), "--no-node", "--seconds", "1"])
    printed = json.loads(capsys.readouterr().out)
    assert code == 3 and printed["verdict"] == "FAIL" and "no attitude" in printed["why"]
    assert printed["camera"]["requests"] >= 2  # asked once, and the stop


def test_bad_arguments_are_refused_before_anything_is_sent(streaming: StreamingCamera,
                                                           capsys: pytest.CaptureFixture[str]) -> None:
    assert bench.main(["--host", "127.0.0.1", "--port", str(streaming.port), "--seconds", "1"]) == 64  # no node given
    assert bench.main(["--host", "127.0.0.1", "--port", str(streaming.port), "--no-node", "--criteria", "x=1"]) == 64
    assert "KEY=VALUE" in capsys.readouterr().err and streaming.requests == []


def test_the_pose_reader_takes_the_mapped_time_when_the_clock_is_ready_and_the_receipt_time_otherwise() -> None:
    reader = bench.PoseReader("127.0.0.1", 1, "token")
    half = math.sqrt(0.5)
    reader._message(json.dumps({"type": "attitude", "ready": True, "mono_ns": 5_000_000_000,
                                "rx_mono_ns": 5_004_000_000, "q_wxyz": [half, 0.0, 0.0, half],
                                "rates_rad_s": [0.0, 0.0, math.radians(20.0)]}))
    reader._message(json.dumps({"type": "attitude", "ready": False, "mono_ns": None, "rx_mono_ns": 6_000_000_000,
                                "q_wxyz": [1.0, 0.0, 0.0, 0.0], "rates_rad_s": [0.0, 0.0, 0.0]}))
    reader._message(json.dumps({"type": "clock", "ready": True}))
    assert reader.samples == [(5.0, pytest.approx(90.0), pytest.approx(20.0)), (6.0, 0.0, 0.0)]
    assert reader.timing == {"mapped": 1, "receipt": 1}
