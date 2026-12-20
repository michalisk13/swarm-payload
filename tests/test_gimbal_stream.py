"""The gimbal's attitude stream (gimbal_stream.py): the history and its lookups, the worker's supervision, what is
recorded and what is sent.

**Simulated, not proven.** No real gimbal is involved anywhere here. The pushed frames are built with the repo's own
codec (siyi.encode_frame around a 0x0D payload; `ATTITUDE` is the one payload captured from the real A8 mini on
2026-12-15, as an answer to a 0x0D request, not as a pushed frame). That the A8 answers 0x25 at all, at which rate, to
which socket, and what its yaw means, is for the bench (tools/gimbal_stream_bench.py).
"""

from __future__ import annotations

import hashlib
import json
import socket
import struct
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from conftest import CAMERA, FakeClock, ScriptedNode, make_config
from guidance_fakes import acquire, frame, granted, pad, valid
from test_app import wait_for
from test_gimbal import Sink, sighting
from test_guidance import MODEL, PERIOD_S, SUBJECTS
from test_guidance import Rig as StreamRig
from test_siyi import ATTITUDE, Gimbal, reply

from swarm_payload import config as config_module
from swarm_payload import siyi
from swarm_payload.app import App
from swarm_payload.config import ConfigError, GimbalAttitudeStreamConfig
from swarm_payload.detectionlog import DetectionLog
from swarm_payload.gimbal import SightingGate
from swarm_payload.gimbal_stream import (
    EXTRAPOLATED,
    INTERPOLATED,
    STALE,
    STARTING,
    AttitudeHistory,
    AttitudeStream,
    contract,
    frequency_code,
    wrap_deg,
)
from swarm_payload.guidance import observe
from swarm_payload.health import Health
from swarm_payload.model import CameraAttitude
from swarm_payload.reports import CameraModel, bearing_body
from swarm_payload.siyi import Frame, SiyiTransportError, decode_attitude

MS = 1_000_000
CONTRACT_FILE = Path(__file__).parent / "data" / "camera_attitude_contract.json"
# The same bytes as swarm-orchestrator tests/data/camera_attitude_contract.json (its test pins the same digest).
CONTRACT_SHA256 = "1e41d345048ac0bcee9bbbc1949c9c32d265ae3994ecb4ccf9158f59a2bd79b4"


def payload(yaw: float, pitch: float = -35.0, roll: float = 0.0, yaw_rate: float = 0.0) -> bytes:
    return struct.pack("<6h", round(yaw * 10), round(pitch * 10), round(roll * 10), round(yaw_rate * 10), 0, 0)


def pushed(yaw: float, pitch: float = -35.0, roll: float = 0.0, yaw_rate: float = 0.0) -> bytes:
    """A 0x0D frame as the camera would push it after a 0x25 request (per the SDK document)."""
    return reply(siyi.CMD_ATTITUDE, payload(yaw, pitch, roll, yaw_rate))


def stream_cfg(**values: Any) -> GimbalAttitudeStreamConfig:
    return replace(GimbalAttitudeStreamConfig(enabled=True), **values)


def history(samples: list[tuple[float, float]], **values: Any) -> AttitudeHistory:
    """(receipt ms, yaw) samples at pitch -35."""
    h = AttitudeHistory(stream_cfg(**values))
    for at_ms, yaw in samples:
        h.append(round(at_ms * MS), decode_attitude(payload(yaw)))
    return h


# --- units and signs, on the codec's real bytes ----------------------------------------------------------------


def test_the_captured_attitude_payload_is_tenths_of_a_degree_and_pitch_is_negative_down() -> None:
    """The one payload read from the real camera: yaw +0.4, level, roll rate -0.2 deg/s. A pushed frame carries the
    same 12 bytes (SDK document); pitch negative down was measured on 2026-12-15 (README)."""
    att = decode_attitude(ATTITUDE)
    assert (att.yaw_deg, att.pitch_deg, att.roll_deg, att.roll_rate_dps) == (0.4, 0.0, 0.0, -0.2)
    h = AttitudeHistory(stream_cfg())
    h.append(1000 * MS, att)
    found = h.at(1000 * MS)
    assert found is not None and (found.yaw_deg, found.pitch_deg, found.age_ms, found.quality) == (
        pytest.approx(0.4), 0.0, 0.0, INTERPOLATED)
    down = decode_attitude(bytes.fromhex("0000a2fe0000000000000000"))  # 0xfea2 = -350 tenths
    assert down.pitch_deg == -35.0


def test_the_stream_rates_are_the_sdk_documents_and_nothing_else_is_accepted() -> None:
    assert set(config_module.GIMBAL_STREAM_RATES_HZ) == set(siyi.STREAM_FREQUENCY_HZ.values()) - {0}
    assert [frequency_code(hz) for hz in (2, 4, 5, 10, 20, 50, 100)] == [1, 2, 3, 4, 5, 6, 7]
    with pytest.raises(ValueError):
        frequency_code(25)
    base = {"mode": "follow", "pitch_deg": -35}
    with pytest.raises(ConfigError, match="rate_hz: one of 2, 4, 5, 10, 20, 50, 100"):
        make_config(camera={"mount": {"pitch_deg": -35}}, gimbal={**base, "attitude_stream": {"rate_hz": 25}})


def test_the_yaw_sign_and_frame_are_applied_in_one_place_and_never_guessed() -> None:
    h = history([(0, 12.0), (20, 14.0)])
    raw = h.at(10 * MS)
    assert raw is not None and raw.yaw_deg == pytest.approx(13.0)
    assert raw.log_fields() == [13.0, -35.0, 0.0, 10.0, "i"]  # recorded as the SDK reports it, whatever the setting
    assert contract(raw, stream_cfg()) is None  # neither stated: nothing is sent
    assert contract(raw, stream_cfg(yaw_frame="base")) is None
    left = contract(raw, stream_cfg(yaw_frame="base", yaw_positive="left"))
    right = contract(raw, stream_cfg(yaw_frame="earth", yaw_positive="right"))
    assert left == CameraAttitude(pytest.approx(-13.0), "airframe", -35.0, 10.0, INTERPOLATED)
    assert right == CameraAttitude(pytest.approx(13.0), "earth", -35.0, 10.0, INTERPOLATED)
    edge = replace(raw, yaw_deg=-180.0)
    flipped = contract(edge, stream_cfg(yaw_frame="base", yaw_positive="left"))
    assert flipped is not None and -180.0 <= flipped.yaw_deg <= 180.0


def test_using_the_angles_needs_the_frame_the_sign_and_follow_mode_recording_needs_none() -> None:
    camera = {"mount": {"pitch_deg": -35}}
    follow = {"mode": "follow", "pitch_deg": -35}
    off = make_config(camera=camera, gimbal=follow).gimbal
    assert off is not None and off.attitude_stream == GimbalAttitudeStreamConfig()
    assert not off.attitude_stream.enabled and off.attitude_stream.record_only and off.attitude_stream.latency_ms == 0
    recording = make_config(camera=camera, gimbal={**follow, "attitude_stream": {"enabled": True}}).gimbal
    assert recording is not None and recording.attitude_stream.record_only
    assert recording.attitude_stream.rate_hz == 50 and recording.attitude_stream.yaw_frame is None
    for missing in ("yaw_frame", "yaw_positive"):
        stated = {"yaw_frame": "base", "yaw_positive": "left"}
        del stated[missing]
        with pytest.raises(ConfigError, match=f"{missing}: required with record_only: false"):
            make_config(camera=camera, gimbal={**follow, "attitude_stream": {
                "enabled": True, "record_only": False, **stated}})
    with pytest.raises(ConfigError, match="needs mode follow"):
        make_config(camera={"mount": {"pitch_deg": 0}}, gimbal={"mode": "fpv", "pitch_deg": 0, "attitude_stream": {
            "enabled": True, "record_only": False, "yaw_frame": "base", "yaw_positive": "left"}})
    with pytest.raises(ConfigError, match="stale_after_s: at least three sample periods"):
        make_config(camera=camera, gimbal={**follow, "attitude_stream": {"rate_hz": 2, "stale_after_s": 1.0}})
    with pytest.raises(ConfigError, match="attitude_stream"):
        make_config(camera=camera, gimbal={**follow, "attitude_stream": {"frame": "base"}})  # an unknown key


# --- the history: interpolation, the wrap, the bounds --------------------------------------------------------------


def test_yaw_is_interpolated_the_short_way_round_the_wrap() -> None:
    h = history([(0, 179.0), (20, -179.0), (40, -177.0)])
    mid = h.at(10 * MS)
    assert mid is not None and abs(wrap_deg(mid.yaw_deg - 180.0)) < 1e-9 and mid.quality == INTERPOLATED
    quarter = h.at(5 * MS)
    assert quarter is not None and quarter.yaw_deg == pytest.approx(179.5) and quarter.age_ms == 5.0
    after = h.at(30 * MS)
    assert after is not None and after.yaw_deg == pytest.approx(-178.0)
    back = history([(0, -179.0), (20, 179.0)]).at(15 * MS)  # the other way through the wrap
    assert back is not None and back.yaw_deg == pytest.approx(179.5)


def test_pitch_and_roll_are_interpolated_and_the_age_is_to_the_nearest_sample() -> None:
    h = AttitudeHistory(stream_cfg())
    h.append(0, decode_attitude(payload(0.0, -30.0, 1.0)))
    h.append(20 * MS, decode_attitude(payload(0.0, -40.0, -1.0)))
    found = h.at(15 * MS)
    assert found is not None
    assert (found.pitch_deg, found.roll_deg, found.age_ms) == (pytest.approx(-37.5), pytest.approx(-0.5), 5.0)


def test_extrapolation_is_bounded_and_says_so_and_follows_the_last_two_samples() -> None:
    h = history([(0, 10.0), (20, 12.0)], max_extrapolation_ms=60.0)
    ahead = h.at(50 * MS)
    assert ahead is not None
    assert (ahead.yaw_deg, ahead.age_ms, ahead.quality) == (pytest.approx(15.0), 30.0, EXTRAPOLATED)
    assert h.at(80 * MS) is not None and h.at(81 * MS) is None  # 60 ms past the newest, and no further
    assert h.at(-1) is None  # before the oldest: never backwards
    held = history([(0, 10.0)]).at(30 * MS)  # one sample: held, still marked
    assert held is not None and (held.yaw_deg, held.quality) == (10.0, EXTRAPOLATED)
    across = history([(0, 179.0), (20, -179.0)]).at(30 * MS)
    assert across is not None and across.yaw_deg == pytest.approx(-178.0)
    assert h.lookups == {INTERPOLATED: 0, EXTRAPOLATED: 2, "none": 2}


def test_a_gap_in_the_stream_is_not_interpolated_across() -> None:
    h = history([(0, 10.0), (20, 11.0), (400, 40.0), (420, 41.0)], max_gap_ms=250.0)
    assert h.at(200 * MS) is None  # 380 ms between the two samples around it
    inside = h.at(410 * MS)
    assert inside is not None and inside.yaw_deg == pytest.approx(40.5)
    after_gap = history([(0, 10.0), (400, 40.0)], max_gap_ms=250.0).at(410 * MS)
    assert after_gap is not None and after_gap.yaw_deg == 40.0  # no slope taken across a gap: held


def test_the_latency_setting_moves_every_sample_back_in_time() -> None:
    h = history([(40, 0.0), (60, 10.0)], latency_ms=40.0)
    found = h.at(5 * MS)
    assert found is not None and (found.yaw_deg, found.age_ms) == (pytest.approx(2.5), 5.0)
    assert history([(40, 0.0), (60, 10.0)]).at(5 * MS) is None  # with latency 0 the capture is before the oldest


def test_the_history_is_bounded_in_time_and_in_count() -> None:
    h = AttitudeHistory(stream_cfg(history_s=1.0, rate_hz=50))
    for i in range(1000):  # 20 s at 50 Hz
        h.append(i * 20 * MS, decode_attitude(payload(0.0)))
    assert 50 <= len(h) <= 52 and h.at(18_000 * MS) is None
    flood = AttitudeHistory(stream_cfg(history_s=1.0, rate_hz=50))
    for i in range(5000):  # a camera that sends far faster than asked: the count bounds it
        flood.append(i * 20_000, decode_attitude(payload(0.0)))
    assert len(flood) <= 1.5 * 50 + 16
    same = AttitudeHistory(stream_cfg())
    same.append(5, decode_attitude(payload(1.0)))
    same.append(5, decode_attitude(payload(2.0)))  # two datagrams read in the same instant stay in order
    found = same.at(6)
    assert found is not None and found.yaw_deg == 2.0


# --- the contract with the node: the same bytes on both sides ---------------------------------------------------------


def test_the_contract_vectors_are_the_nodes_and_the_app_produces_them_from_the_codecs_bytes() -> None:
    raw = CONTRACT_FILE.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == CONTRACT_SHA256
    vectors = json.loads(raw)
    for case in vectors["cases"]:
        cfg = stream_cfg(**case["settings"])
        h = AttitudeHistory(cfg)
        for sample in case["samples"]:
            h.append(sample["at_ms"] * MS, decode_attitude(bytes.fromhex(sample["payload"])))
        found = h.at(case["capture_ms"] * MS)
        assert found is not None, case["name"]
        stated = contract(found, cfg)
        assert stated is not None
        assert json.dumps(stated.as_dict(), separators=(",", ":")) == case["wire"], case["name"]
        message = {"type": "measurement", "lock_id": "L1", "seq": 1, "captured_at": {"mono_ns": 1}, "visible": False,
                   "camera_attitude": json.loads(case["wire"])}
        valid(message, "app")
    for wire in vectors["refused"]:
        message = {"type": "measurement", "lock_id": "L1", "seq": 1, "captured_at": {"mono_ns": 1}, "visible": False,
                   "camera_attitude": json.loads(wire)}
        with pytest.raises(AssertionError):
            valid(message, "app")


def test_a_measurement_states_the_attitude_of_its_own_frame_and_is_valid_for_the_contract() -> None:
    r = StreamRig()
    r.node(acquire())
    [candidate] = r.see(pad())
    r.node(granted(candidate["track_id"]))
    r.clock.advance(PERIOD_S)
    stated = CameraAttitude(-3.21, "airframe", -35.14, 4.26, INTERPOLATED)
    obs = replace(observe(frame(age_ms=20.0, now_ns=r.clock(), sigma_us=500), [pad()], MODEL, SUBJECTS),
                  camera_attitude=stated)
    [measurement] = [valid(m, "app") for m in r.s.on_frame(obs, r.clock())]
    assert measurement["camera_attitude"] == {"yaw_deg": -3.21, "yaw_frame": "airframe", "pitch_deg": -35.14,
                                              "age_ms": 4.3, "quality": "interpolated"}
    [plain] = r.see(pad())  # none for the frame: the message is as it always was
    assert "camera_attitude" not in plain


def test_a_bearing_report_states_the_attitude_only_when_the_sighting_has_one() -> None:
    model = CameraModel.from_api(CAMERA)
    assert "camera_attitude" not in bearing_body(sighting(1), model)
    stated = CameraAttitude(7.0, "earth", -35.0, 12.0, EXTRAPOLATED)
    assert bearing_body(replace(sighting(1), camera_attitude=stated), model)["camera_attitude"] == stated.as_dict()


class Confirmed:
    def confirmed_at(self, capture_mono_ns: int) -> bool:
        return True


def test_the_gate_adds_the_attitude_when_there_is_one_and_passes_the_sighting_when_there_is_none() -> None:
    sink, health = Sink(), Health(lambda: 0.0)
    stated = CameraAttitude(1.0, "airframe", -35.0, 2.0, INTERPOLATED)
    answers: dict[int, CameraAttitude | None] = {}
    gate = SightingGate(sink, Confirmed(), health, None, answers.get)
    first, second = sighting(1), sighting(2)
    answers[first.capture_mono_ns] = stated
    gate.offer(first)
    gate.offer(second)  # no sample near its capture: still published, the node falls back by itself
    assert [s.camera_attitude for s in sink.offered] == [stated, None]


# --- the worker, on a controlled clock with a scripted camera -------------------------------------------------------


class Script:
    """A camera on a controlled clock: datagrams arrive at their scripted instants; a wait with nothing due takes
    exactly its timeout."""

    def __init__(self, clock: FakeClock) -> None:
        self.clock = clock
        self.sent: list[Frame] = []
        self.inbox: list[tuple[int, bytes]] = []
        self.closed = False
        self.answer: Callable[[Frame], None] | None = None

    def push(self, start_ns: int, count: int, period_ms: float = 20.0, yaw: Callable[[int], float] = float) -> None:
        self.inbox += [(start_ns + round(i * period_ms * MS), pushed(yaw(i))) for i in range(count)]
        self.inbox.sort(key=lambda item: item[0])

    def send(self, data: bytes) -> None:
        if self.closed:
            raise SiyiTransportError("closed")
        self.sent.append(siyi.decode_frame(data))
        if self.answer is not None:
            self.answer(self.sent[-1])

    def recv(self, timeout_s: float) -> bytes | None:
        if self.inbox and self.inbox[0][0] <= self.clock.ns + round(timeout_s * 1e9):
            at, data = self.inbox.pop(0)
            self.clock.ns = max(self.clock.ns, at)
            return data
        self.clock.ns += round(timeout_s * 1e9)
        return None

    def close(self) -> None:
        self.closed = True

    def requests(self) -> list[bytes]:
        return [f.payload for f in self.sent if f.cmd == siyi.CMD_REQUEST_DATA_STREAM]


class StreamBench:
    def __init__(self, **stream: Any) -> None:
        self.clock = FakeClock()
        self.health = Health(self.clock.seconds)
        self.cfg = make_config(camera={"mount": {"pitch_deg": -35}}, gimbal={
            "mode": "follow", "pitch_deg": -35, "attitude_stream": {"enabled": True, **stream}}).gimbal
        assert self.cfg is not None
        self.script = Script(self.clock)
        self.lines: list[dict[str, Any]] = []
        self.generation = 0
        self.opens = 0
        self.stream = AttitudeStream(self.cfg, self.health, self.clock, connect=self._connect,
                                     disturbed=lambda: self.generation, record=self.lines.append)

    def _connect(self) -> Script:
        self.opens += 1
        self.script.closed = False
        return self.script

    def run(self, seconds: float) -> None:
        end = self.clock.ns + round(seconds * 1e9)
        while self.clock.ns < end:
            if self.stream.step() is False:
                self.clock.advance(0.05)  # the app's worker loop waits when a step had nothing to do

    def reasons(self) -> set[str]:
        return set(self.health.snapshot()["reasons"])


IN_USE = {"record_only": False, "yaw_frame": "base", "yaw_positive": "left"}


def test_the_stream_is_requested_at_the_configured_rate_and_samples_fill_the_history() -> None:
    b = StreamBench(**IN_USE)
    assert STARTING in b.reasons()
    b.script.answer = lambda f: b.script.push(b.clock.ns + 5 * MS, 100, yaw=lambda i: i * 0.1)
    b.run(1.0)
    assert b.script.requests() == [b"\x01\x06"]  # attitude, 50 Hz: asked once, never again while samples come
    status = b.stream.status()
    assert status["state"] == "streaming" and status["rate_hz"] == pytest.approx(50.0, abs=3.0) and status["gaps"] == 0
    assert status["asked_hz"] == 50 and status["latency_ms"] == 0.0 and status["yaw_frame"] == "base"
    assert b.reasons() == set()
    start = 1000 * 10**9 + 5 * MS  # the first sample: 5 ms after the request, which went out at the clock's start
    stated = b.stream.camera_attitude(start + 30 * MS)  # between the 2nd (0.1) and the 3rd (0.2) sample
    assert stated == CameraAttitude(pytest.approx(-0.15), "airframe", -35.0, 10.0, INTERPOLATED)


def test_a_stale_stream_degrades_readiness_gives_no_angles_and_is_asked_for_again_with_backoff() -> None:
    b = StreamBench(**IN_USE)
    b.script.answer = lambda f: None
    b.script.push(b.clock.ns + 5 * MS, 50)
    b.run(1.0)
    assert b.stream.status()["state"] == "streaming" and len(b.script.requests()) == 1
    last = b.clock.ns
    b.run(1.2)  # the camera went quiet (rebooted, unplugged)
    assert b.stream.status()["state"] == "stale" and STALE in b.reasons()
    assert "per-picture angles are off" in b.health.snapshot()["reasons"][STALE]
    # Never far past a sample: nothing is made up for a picture taken after the stream stopped.
    assert b.stream.camera_attitude(b.clock.ns) is None and b.stream.at(last + 200 * MS) is None
    assert b.health.counters["gimbal-stream:stale"] == 1
    b.run(40.0)
    asked = len(b.script.requests())
    assert 6 <= asked <= 9  # at once, then after 1, 2, 4, 8, 16, 30 s: never a flood, never given up
    # The camera is back and answers the next request: the stream recovers by itself.
    b.script.answer = lambda f: b.script.push(b.clock.ns + 5 * MS, 50 * 40)
    b.run(31.0)
    assert b.stream.status()["state"] == "streaming" and b.reasons() == set()
    assert b.health.counters["gimbal-stream:started"] == 2 and len(b.script.requests()) == asked + 1
    assert b.stream.status()["samples"] >= 150


def test_a_camera_that_never_answers_is_stale_not_starting_for_ever_and_recording_never_touches_readiness() -> None:
    silent = StreamBench(**IN_USE)
    silent.run(2.0)
    assert silent.stream.status()["state"] == "stale" and {STARTING, STALE} <= silent.reasons()
    recording = StreamBench()  # record_only (the default)
    assert recording.reasons() == set()
    recording.run(5.0)
    status = recording.stream.status()
    assert status["state"] == "stale" and status["record_only"] and recording.reasons() == set()
    assert recording.health.counters["gimbal-stream:stale"] == 1 and len(recording.script.requests()) >= 3


def test_record_only_gives_the_log_its_angles_and_the_node_nothing() -> None:
    b = StreamBench()
    b.script.answer = lambda f: b.script.push(b.clock.ns + 5 * MS, 100, yaw=lambda i: 5.0)
    b.run(1.0)
    at = b.clock.ns - 500 * MS
    assert b.stream.camera_attitude(at) is None
    assert b.stream.log_fields(at) == [5.0, -35.0, 0.0, pytest.approx(10.0, abs=10.0), "i"]


def test_the_request_is_sent_again_at_once_when_the_cameras_video_was_reopened() -> None:
    b = StreamBench(**IN_USE)
    b.script.answer = lambda f: None
    b.script.push(b.clock.ns + 5 * MS, 500)  # ten seconds of samples: the stream itself never stops here
    b.run(2.0)
    assert len(b.script.requests()) == 1
    b.generation += 1  # the camera stage reopened the video: the camera may have restarted
    b.run(0.2)
    assert len(b.script.requests()) == 1  # still streaming: no need to ask (asking is for a stream that stopped)
    assert b.health.counters["gimbal-stream:rerequest-after-reopen"] == 1


def test_a_socket_fault_gets_a_fresh_socket_after_the_backoff_and_never_spins() -> None:
    b = StreamBench(**IN_USE)
    b.script.closed = True
    original = b._connect

    def failing() -> Script:
        b.opens += 1
        raise SiyiTransportError("cannot bind")

    b.stream._connect = failing  # type: ignore[method-assign]
    b.run(10.0)
    assert 3 <= b.opens <= 6 and b.health.counters["gimbal-stream:socket-failed"] == b.opens  # 1, 2, 4 s apart
    assert b.stream.status()["state"] == "stale" and STALE in b.reasons()
    b.stream._connect = original  # type: ignore[method-assign]
    b.script.answer = lambda f: b.script.push(b.clock.ns + 5 * MS, 100)
    b.run(10.0)
    assert b.stream.status()["state"] == "streaming"


def test_garbage_and_other_frames_are_counted_and_do_no_harm_and_gaps_are_counted() -> None:
    b = StreamBench(**IN_USE)
    t = b.clock.ns
    b.script.inbox = [(t + 1 * MS, b"\x00garbage"), (t + 2 * MS, reply(siyi.CMD_GIMBAL_MODE, b"\x01")),
                      (t + 3 * MS, reply(siyi.CMD_REQUEST_DATA_STREAM, b"\x01")),
                      (t + 4 * MS, pushed(1.0)[:-1] + b"\x00")]  # a bad CRC
    b.script.push(b.clock.ns + 10 * MS, 10)
    b.script.push(b.clock.ns + 400 * MS, 10)  # 200 ms of nothing in between
    b.run(1.0)
    counters = b.health.counters
    assert counters["gimbal-stream:malformed"] == 2 and counters["gimbal-stream:other-frames"] == 1
    assert counters["gimbal-stream:acks"] == 1 and b.stream.status()["acks"] == 1
    assert b.stream.status()["samples"] == 20 and b.stream.status()["gaps"] == 1


def test_closing_asks_the_camera_to_stop_the_stream() -> None:
    b = StreamBench()
    b.script.answer = lambda f: b.script.push(b.clock.ns + 5 * MS, 20)
    b.run(0.5)
    b.stream.close()
    assert b.script.requests() == [b"\x01\x06", b"\x01\x00"] and b.script.closed


# --- what goes to the SD card ----------------------------------------------------------------------------------------


def test_the_log_carries_every_pictures_angles_and_the_raw_samples_within_a_stated_volume(tmp_path: Path) -> None:
    """One minute at 50 Hz and 25 pictures a second, through the real log writer: `g` on every picture's line, the raw
    samples in one `gs` line a second, and the bytes both add per second (the docs state the measured figure)."""
    b = StreamBench()
    log = DetectionLog(tmp_path, {}, b.clock)
    log.gimbal_at = b.stream.log_fields
    b.stream._record = log.raw
    plain = DetectionLog(tmp_path / "plain", {}, b.clock)
    log.start()
    plain.start()
    seconds = 60
    b.script.answer = lambda f: b.script.push(b.clock.ns + 5 * MS, seconds * 50 + 50,
                                               yaw=lambda i: round(-170.0 + (i % 700) * 0.5, 1))
    for shown in range(seconds * 25):
        b.run(0.04)
        f = frame(shown, age_ms=140.0, now_ns=b.clock.ns)
        log.show(f, [pad()], True, b.clock.ns, b.clock.ns)
        plain.show(f, [pad()], True, b.clock.ns, b.clock.ns)
        while log._queue.qsize() > 400 or plain._queue.qsize() > 400:  # the writer's thread is real: let it drain
            time.sleep(0.005)
    b.stream.close()
    log.close(10.0)
    plain.close(10.0)
    assert log.dropped == 0 and log.error is None
    lines = [json.loads(text) for path in sorted(tmp_path.glob("*.jsonl")) for text in path.read_text().splitlines()]
    frames = [line for line in lines if line["t"] == "f"]
    raw = [line for line in lines if line["t"] == "gs"]
    assert len(frames) == seconds * 25
    with_angles = [line for line in frames if "g" in line]
    assert len(with_angles) >= len(frames) - 10  # all but the first pictures, captured before the stream began
    yaw, pitch, roll, age_ms, quality = with_angles[-1]["g"]
    assert -180.0 <= yaw <= 180.0 and pitch == -35.0 and roll == 0.0 and 0.0 <= age_ms <= 10.0 and quality == "i"
    samples = [s for line in raw for s in line["s"]]
    assert len(samples) >= seconds * 50 - 5 and seconds - 2 <= len(raw) <= seconds + 2
    first = raw[1]
    assert first["latency_ms"] == 0.0 and first["s"][0][0] == 0 and first["s"][1][0] == 200  # 0.1 ms units: 20 ms
    assert all(isinstance(v, int) for v in first["s"][3])  # the SDK's own integers, exactly
    size = sum(path.stat().st_size for path in tmp_path.glob("*.jsonl"))
    base = sum(path.stat().st_size for path in (tmp_path / "plain").glob("*.jsonl"))
    extra_per_s = (size - base) / seconds
    raw_per_s = sum(len(json.dumps(line, separators=(",", ":"))) + 1 for line in raw) / seconds
    print(f"gimbal stream log volume: {extra_per_s:.0f} B/s in all, {raw_per_s:.0f} B/s raw, "
          f"{extra_per_s - raw_per_s:.0f} B/s on the pictures' lines")
    assert 1000 < extra_per_s < 3000  # README states the measured 1.85 kB/s at 50 Hz, 25 pictures a second


def test_a_full_log_queue_drops_lines_and_never_blocks_the_stream(tmp_path: Path) -> None:
    b = StreamBench()
    log = DetectionLog(tmp_path, {}, b.clock)  # never started: the queue only fills (an SD card that has stalled)
    b.stream._record = log.raw
    b.script.answer = lambda f: b.script.push(b.clock.ns + 5 * MS, 50 * 700, yaw=lambda i: 0.0)
    started = time.monotonic()
    b.run(700.0)
    assert time.monotonic() - started < 30.0
    assert log.dropped > 100 and b.stream.status()["state"] == "streaming"


# --- the service, in process, against the scripted A8 mini over real UDP ----------------------------------------------


class StreamingCamera:
    """test_siyi's scripted A8 mini (its answers to the keeper's requests) plus the 0x25 stream as the SDK document
    describes it: an acknowledgement, then 0x0D frames to the requester's address at the asked rate until asked to
    stop. Real UDP on loopback, the app's real socket code. NOT the real unit's behaviour: that was never seen."""

    def __init__(self) -> None:
        self.gimbal = Gimbal()
        self.gimbal.mode = 1  # follow
        self.works = True  # False: 0x25 is not answered and nothing is pushed (a camera that rebooted)
        self.turn_dps = 0.0
        self.stream_hz = 0
        self.requests: list[Frame] = []
        self._target: Any = None
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.settimeout(0.005)
        self.port: int = self._sock.getsockname()[1]
        self._counts: dict[int, int] = {}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="fake-streaming-siyi", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        started = next_push = time.monotonic()
        while not self._stop.is_set():
            now = time.monotonic()
            if self.works and self.stream_hz and self._target is not None and now >= next_push:
                next_push = max(next_push + 1.0 / self.stream_hz, now - 0.1)
                self._sock.sendto(pushed(wrap_deg(self.turn_dps * (now - started)), self.gimbal.pitch), self._target)
            try:
                data, source = self._sock.recvfrom(2048)
            except TimeoutError:
                continue
            except OSError:
                return
            request = siyi.decode_frame(data)
            self.requests.append(request)
            if request.cmd == siyi.CMD_REQUEST_DATA_STREAM:
                if self.works:
                    self.stream_hz, self._target = siyi.STREAM_FREQUENCY_HZ[request.payload[1]], source
                    self._sock.sendto(reply(request.cmd, bytes((request.payload[0],))), source)
                continue
            index = self._counts.get(request.cmd, 0)
            self._counts[request.cmd] = index + 1
            for datagram in self.gimbal(request, index):
                self._sock.sendto(datagram, source)

    def sent(self, cmd: int) -> list[Frame]:
        return [request for request in self.requests if request.cmd == cmd]

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        self._sock.close()


@pytest.fixture
def streaming() -> Iterator[StreamingCamera]:
    camera = StreamingCamera()
    yield camera
    camera.close()


def stated(node: ScriptedNode, start: int = 0) -> list[dict[str, Any] | None]:
    """`camera_attitude` of each bearing report the node was sent from index `start` on (None: not stated)."""
    return [call["body"]["body"].get("camera_attitude") for call in node.calls("POST", "/api/v2/reports")[start:]]


def declare(node: ScriptedNode, **mount: Any) -> None:
    """The scripted node declares the front camera as a follow gimbal at 35 degrees down (and what else is given)."""
    declared = {**CAMERA, "mount": {**CAMERA["mount"], "pitch_deg": -35.0, "stabilised": "pitch_roll",  # type: ignore[dict-item]
                                    **mount}}
    node.defaults[("GET", "/api/v2/self/cameras")] = (200, {"cameras": [declared], "convention": {}}, {})


def service_config(node: ScriptedNode, camera: StreamingCamera, **stream: Any) -> Any:
    declare(node)
    return make_config(
        node={"url": node.url}, status={"path": None, "interval_s": 0.5},
        camera={"mount": {"pitch_deg": -35.0}},
        gimbal={"mode": "follow", "pitch_deg": -35, "host": "127.0.0.1", "port": camera.port, "bind": "127.0.0.1",
                "timeout_s": 0.1, "retries": 1, "settle_s": 2,
                "attitude_stream": {"enabled": True, "rate_hz": 50, **stream}})


def test_the_service_with_the_stream_off_never_sends_0x25(
        node: ScriptedNode, streaming: StreamingCamera) -> None:
    camera = streaming
    declare(node)
    cfg = make_config(node={"url": node.url}, camera={"mount": {"pitch_deg": -35.0}},
                      gimbal={"mode": "follow", "pitch_deg": -35, "host": "127.0.0.1", "port": camera.port,
                              "bind": "127.0.0.1", "timeout_s": 0.1, "retries": 1, "settle_s": 2})
    app = App(cfg, token="t")
    app.start()
    try:
        assert wait_for(lambda: app.status()["gimbal"]["state"] == "confirmed")
        time.sleep(0.3)
        assert app.status()["gimbal_stream"] is None and "gimbal-stream" not in app.threads
    finally:
        assert app.shutdown()
    assert camera.sent(siyi.CMD_REQUEST_DATA_STREAM) == [] and camera.stream_hz == 0


def test_the_service_records_the_stream_and_sends_the_node_nothing_while_record_only(
        node: ScriptedNode, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, streaming: StreamingCamera) -> None:
    monkeypatch.setenv("STATE_DIRECTORY", str(tmp_path))
    camera = streaming
    camera.turn_dps = 20.0
    app = App(service_config(node, camera), token="t")
    app.start()
    try:
        assert wait_for(lambda: (app.status()["gimbal_stream"] or {}).get("state") == "streaming")
        assert wait_for(lambda: app.health.counters["accepted"] >= 2, 15.0)
        time.sleep(1.5)
        status = app.supervise_once()
        stream = status["gimbal_stream"]
        # Achieved against the scripted camera on this machine (sleep-paced, so a little under the 50 asked).
        assert stream["record_only"] and 25.0 <= stream["rate_hz"] <= 55.0 and stream["lookups"]["interpolated"] > 0
        assert "gimbal-stream" not in status["reasons"] and STARTING not in status["reasons"]
        # The keeper's own request-and-reply on its socket carried on beside the stream.
        assert status["gimbal"]["state"] == "confirmed"
    finally:
        assert app.shutdown()
    assert camera.sent(siyi.CMD_REQUEST_DATA_STREAM)[0].payload == b"\x01\x06"
    assert camera.sent(siyi.CMD_REQUEST_DATA_STREAM)[-1].payload == b"\x01\x00"  # stopped at shutdown
    assert stated(node) and all(attitude is None for attitude in stated(node))
    lines = [json.loads(text) for path in (tmp_path / "detections").glob("*.jsonl")
             for text in path.read_text().splitlines()]
    assert any(line["t"] == "gs" and len(line["s"]) > 10 for line in lines)
    assert sum(1 for line in lines if line["t"] == "f" and "g" in line) > 5
    reports = [line for line in lines if line["t"] == "r"]
    assert reports and any(line["gimbal_at"] is not None for line in reports)  # the audit line, used by nothing


def test_the_service_states_the_attitude_only_to_a_node_that_declares_measured_yaw(
        node: ScriptedNode, streaming: StreamingCamera) -> None:
    camera = streaming
    app = App(service_config(node, camera, record_only=False, yaw_frame="base", yaw_positive="left"), token="t")
    app.start()
    try:
        assert wait_for(lambda: (app.status()["gimbal_stream"] or {}).get("state") == "streaming")
        assert wait_for(lambda: app.health.counters["accepted"] >= 3, 15.0)
        before = len(node.calls("POST", "/api/v2/reports"))
        # This node (like any node before the field existed) declares no mount.yaw_source: nothing is stated.
        assert before >= 3 and all(attitude is None for attitude in stated(node))
        assert app.supervise_once()["ready"]
        # The node is reconfigured to use measured yaw and says so in its declaration; the watcher reads it again.
        declare(node, yaw_source="measured")
        app.context.refresh.set()
        assert wait_for(lambda: app.context.camera_attitude_ok, 15.0)
        assert wait_for(lambda: any(attitude is not None for attitude in stated(node, before)), 15.0), \
            app.status()["gimbal_stream"]
        first = next(attitude for attitude in stated(node, before) if attitude is not None)
        assert first["yaw_frame"] == "airframe" and first["pitch_deg"] == -35.0
        assert first["quality"] in ("interpolated", "extrapolated") and first["age_ms"] <= 60.0
        # The camera stops streaming (a reboot): readiness says so, reports go on without the field, and the keeper's
        # polling still vouches for the gimbal.
        camera.works = False
        assert wait_for(lambda: "gimbal-stream" in app.supervise_once()["reasons"], 10.0)
        mark = len(node.calls("POST", "/api/v2/reports"))
        assert wait_for(lambda: len(node.calls("POST", "/api/v2/reports")) >= mark + 3, 15.0)
        assert all(attitude is None for attitude in stated(node, mark + 1))
        assert app.status()["gimbal"]["state"] == "confirmed"
        camera.works = True  # it is back: asked again, streaming again, ready again
        assert wait_for(lambda: "gimbal-stream" not in app.supervise_once()["reasons"], 40.0)
    finally:
        assert app.shutdown()
