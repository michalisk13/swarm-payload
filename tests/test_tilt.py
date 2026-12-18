"""The gimbal's pitch follows what the node asks for (`gimbal.tilt.dynamic`): the configuration, the keeper moving
and vouching again, the pitch stated with every sighting and measurement, the follower's holds, the watcher's
agreement check; and nothing changed while the switch is off. The gimbal is test_siyi.py's scripted A8 mini."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import pytest
from conftest import CAMERA, FakeClock, ScriptedNode, make_config
from guidance_fakes import acquire, frame, granted, pad, valid, welcome
from test_gimbal import Rig, Sink, sighting
from test_guidance import MODEL, PERIOD_S, SUBJECTS
from test_guidance import Rig as StreamRig
from test_siyi import FakeCamera, Gimbal, Handler, camera_factory  # noqa: F401  (camera_factory is a fixture)

from swarm_payload import siyi
from swarm_payload.config import ConfigError, GimbalTiltConfig
from swarm_payload.doctor import check_gimbal
from swarm_payload.gimbal import GimbalKeeper, SightingGate
from swarm_payload.guidance import observe
from swarm_payload.health import Health
from swarm_payload.node import NodeApi
from swarm_payload.publisher import NodeContext
from swarm_payload.reports import CameraModel, bearing_body
from swarm_payload.tilt import OUT_OF_RANGE, TiltFollower, wanted_pitch
from swarm_payload.watcher import Watcher

FOLLOW = {"mode": "follow", "pitch_deg": -35}
DYNAMIC = {**FOLLOW, "tilt": {"dynamic": True}}
MOUNT = {"mount": {"pitch_deg": -35}}


def rig_for(camera: FakeCamera, **gimbal: Any) -> Rig:
    rig = Rig.__new__(Rig)
    rig.clock = FakeClock()
    rig.cfg = make_config(camera=MOUNT, gimbal={
        "host": "127.0.0.1", "port": camera.port, "bind": "127.0.0.1", "timeout_s": 0.1, "retries": 1,
        **DYNAMIC, **gimbal}).gimbal
    assert rig.cfg is not None
    rig.health = Health(rig.clock.seconds)
    rig.stop = threading.Event()
    rig.generation = 0
    rig.airframe = (0.0, 0.0)
    rig.asked = []
    rig.keeper = GimbalKeeper(rig.cfg, rig.health, rig.stop, rig.clock, sleep=rig.clock.advance,
                              disturbed=lambda: rig.generation, airframe=rig._airframe)
    return rig


# --- configuration -------------------------------------------------------------------------------------------------


def test_the_switch_is_off_by_default() -> None:
    cfg = make_config(camera=MOUNT, gimbal=FOLLOW).gimbal
    assert cfg is not None and cfg.tilt == GimbalTiltConfig() and cfg.tilt.dynamic is False


def test_a_dynamic_tilt_states_this_drones_own_bounds() -> None:
    cfg = make_config(camera=MOUNT, gimbal={**FOLLOW, "tilt": {"dynamic": True, "min_pitch_deg": -50,
                                                               "max_pitch_deg": -32, "poll_s": 0.5}}).gimbal
    assert cfg is not None and cfg.tilt == GimbalTiltConfig(True, -50.0, -32.0, 0.5)


@pytest.mark.parametrize(("gimbal", "camera", "why"), [
    ({"mode": "fpv", "pitch_deg": -35, "tilt": {"dynamic": True}}, MOUNT, "needs mode follow"),
    ({**FOLLOW, "pitch_deg": -20, "tilt": {"dynamic": True}}, {"mount": {"pitch_deg": -20}}, "outside tilt.min_pitch"),
    ({**FOLLOW, "tilt": {"dynamic": True, "min_pitch_deg": -30, "max_pitch_deg": -40}}, MOUNT, "must be below"),
    ({**FOLLOW, "tilt": {"dynamic": True, "max_pitch_deg": 10}}, MOUNT, "within -85..-5"),
    ({**FOLLOW, "tilt": {"dynamic": True, "speed": 3}}, MOUNT, "unknown key"),
    # The start pitch is still the mount's: the node's declared pitch and the gimbal's must describe one angle.
    (DYNAMIC, {"mount": {"pitch_deg": -45}}, "camera.mount.pitch_deg is -45"),
])
def test_a_dynamic_tilt_that_cannot_work_is_refused_at_start(gimbal: dict[str, Any], camera: dict[str, Any],
                                                             why: str) -> None:
    with pytest.raises(ConfigError, match=why):
        make_config(camera=camera, gimbal=gimbal)


# --- the keeper: a new pitch is commanded, read back and only then vouched for ---------------------------------------


def test_a_requested_pitch_moves_the_gimbal_and_every_sighting_states_the_pitch_read_back(
        camera_factory: Callable[[Handler], FakeCamera]) -> None:  # noqa: F811
    gimbal = Gimbal()
    gimbal.tilt = -0.6  # the gimbal's reading is not exactly what was commanded: the reading is what is stated
    camera = camera_factory(gimbal)
    rig = rig_for(camera)
    sink = Sink()
    gate = SightingGate(sink, rig.keeper, rig.health, rig.keeper.pitch_at)
    rig.keeper.step()
    assert gimbal.pitch == -35.0 and rig.keeper.status()["state"] == "confirmed"
    rig.clock.advance(0.5)
    gate.offer(sighting(rig.clock()))
    assert sink.offered[-1].camera_pitch_deg == pytest.approx(-35.6)
    captured_before = rig.clock()

    assert rig.keeper.request_pitch(-45.0) is True
    assert rig.keeper.confirmed_at(rig.clock())  # nothing moved yet: the worker does it at its next step
    sent = len(camera.sent(siyi.CMD_SET_ANGLES))
    rig.keeper.step()
    assert gimbal.pitch == -45.0 and len(camera.sent(siyi.CMD_SET_ANGLES)) == sent + 1
    status = rig.keeper.status()
    assert status["state"] == "confirmed" and status["pitch_wanted_deg"] == -45.0
    assert status["pitch_measured_deg"] == pytest.approx(-45.6) and rig.reasons() == {}
    # A frame captured at the old pitch that arrives after the move is not given the new one: dropped.
    gate.offer(sighting(captured_before))
    assert len(sink.offered) == 1 and rig.health.counters["dropped:gimbal-unconfirmed"] == 1
    rig.clock.advance(0.5)
    gate.offer(sighting(rig.clock()))
    assert sink.offered[-1].camera_pitch_deg == pytest.approx(-45.6)
    assert rig.health.counters["gimbal-retargeted"] == 1
    # The same pitch asked for again moves nothing.
    rig.keeper.request_pitch(-45.0)
    rig.keeper.step()
    assert len(camera.sent(siyi.CMD_SET_ANGLES)) == sent + 1


def test_while_the_gimbal_moves_nothing_is_vouched_for_and_a_move_that_fails_degrades_readiness(
        camera_factory: Callable[[Handler], FakeCamera]) -> None:  # noqa: F811
    gimbal = Gimbal()
    camera = camera_factory(gimbal)
    rig = rig_for(camera)
    rig.keeper.step()
    rig.clock.advance(1.0)
    gimbal.tilt = 8.0  # from now on the gimbal ends 8 degrees from whatever is commanded
    rig.keeper.request_pitch(-50.0)
    rig.keeper.step()
    assert not rig.keeper.confirmed_at(rig.clock()) and rig.keeper.pitch_at(rig.clock()) is None
    assert rig.keeper.status()["state"] == "unconfirmed" and "gimbal not within 2 deg" in rig.reasons()["gimbal"]
    gimbal.tilt = 0.0  # the retry, after its backoff, succeeds
    rig.clock.advance(1.1)
    rig.keeper.step()
    assert rig.keeper.status()["state"] == "confirmed" and rig.reasons() == {}
    assert rig.keeper.pitch_at(rig.clock()) == pytest.approx(-50.0)


def test_a_pitch_outside_this_drones_bounds_is_never_commanded(
        camera_factory: Callable[[Handler], FakeCamera]) -> None:  # noqa: F811
    gimbal = Gimbal()
    camera = camera_factory(gimbal)
    rig = rig_for(camera)
    rig.keeper.step()
    sent = len(camera.sent(siyi.CMD_SET_ANGLES))
    for outside in (-60.0, -56.0, -29.0, 0.0):  # -60: drone 1's landing leg is in the picture
        assert rig.keeper.request_pitch(outside) is False
        rig.keeper.step()
    assert gimbal.pitch == -35.0 and len(camera.sent(siyi.CMD_SET_ANGLES)) == sent
    assert rig.keeper.status()["pitch_wanted_deg"] == -35


def test_with_the_switch_off_a_request_changes_nothing_and_no_pitch_is_stated(
        camera_factory: Callable[[Handler], FakeCamera]) -> None:  # noqa: F811
    gimbal = Gimbal()
    camera = camera_factory(gimbal)
    rig = rig_for(camera, tilt={"dynamic": False})
    sink = Sink()
    gate = SightingGate(sink, rig.keeper, rig.health)  # as app.py builds it with the switch off
    rig.keeper.step()
    assert rig.keeper.request_pitch(-45.0) is False
    rig.clock.advance(31.0)
    rig.keeper.step()  # the periodic re-check: the mode only, no attitude judged
    assert gimbal.pitch == -35.0 and rig.health.counters["gimbal-rechecks"] == 1
    gate.offer(sighting(rig.clock()))
    assert sink.offered[-1].camera_pitch_deg is None
    assert "camera_pitch_deg" not in bearing_body(sink.offered[-1], CameraModel.from_api(CAMERA))


def test_the_recheck_reads_the_pitch_back_and_points_again_when_it_was_lost(
        camera_factory: Callable[[Handler], FakeCamera]) -> None:  # noqa: F811
    gimbal = Gimbal()
    camera = camera_factory(gimbal)
    rig = rig_for(camera)
    rig.keeper.step()
    gimbal.pitch = -36.2  # drifted inside the tolerance: the stated pitch follows the reading
    rig.clock.advance(5.1)
    rig.keeper.step()
    assert rig.keeper.pitch_at(rig.clock()) == pytest.approx(-36.2) and rig.keeper.status()["state"] == "confirmed"
    gimbal.pitch = -10.0  # pushed, or moved by another controller
    rig.clock.advance(5.1)
    rig.keeper.step()
    assert rig.keeper.pitch_at(rig.clock()) is None and rig.health.counters["gimbal-pitch-lost"] == 1
    assert "reads pitch -10.0 deg, -35.0 wanted" in rig.reasons()["gimbal"]
    rig.keeper.step()
    assert gimbal.pitch == -35.0 and rig.keeper.status()["state"] == "confirmed" and rig.reasons() == {}


# --- what is sent to the node --------------------------------------------------------------------------------------


def test_a_bearing_report_states_the_pitch_only_when_the_sighting_has_one() -> None:
    model = CameraModel.from_api(CAMERA)
    assert bearing_body(replace(sighting(1), camera_pitch_deg=-44.57), model)["camera_pitch_deg"] == -44.57


def test_a_measurement_on_the_target_stream_states_the_pitch_and_is_valid_for_the_contract() -> None:
    r = StreamRig()
    r.node(acquire())
    [candidate] = r.see(pad())
    r.node(granted(candidate["track_id"]))
    r.clock.advance(PERIOD_S)
    obs = replace(observe(frame(age_ms=20.0, now_ns=r.clock(), sigma_us=500), [pad()], MODEL, SUBJECTS),
                  camera_pitch_deg=-44.567)
    [measurement] = [valid(m, "app") for m in r.s.on_frame(obs, r.clock())]
    assert measurement["type"] == "measurement" and measurement["camera_pitch_deg"] == -44.57
    [plain] = r.see(pad())  # the tilt is fixed: nothing is stated, the message is as before
    assert "camera_pitch_deg" not in plain
    assert welcome()["type"] == "welcome"


# --- the follower: what the node asks for, or why the pitch is held --------------------------------------------------


class Taker:
    def __init__(self, low: float = -55.0, high: float = -30.0) -> None:
        self.low, self.high = low, high
        self.asked: list[float] = []

    def request_pitch(self, pitch_deg: float) -> bool:
        if not self.low <= pitch_deg <= self.high:
            return False
        self.asked.append(pitch_deg)
        return True


def serve_tilt(node: ScriptedNode, tilt: dict[str, Any] | None, pitch_deg: float = -35.0) -> None:
    mount = {**CAMERA["mount"], "pitch_deg": pitch_deg, "stabilised": "pitch_roll"}  # type: ignore[dict-item]
    if tilt is not None:
        mount["tilt"] = {"dynamic": True, "min_deg": 30.0, "max_deg": 55.0, **tilt}
    node.defaults[("GET", "/api/v2/self/cameras")] = (200, {"cameras": [{**CAMERA, "mount": mount}],
                                                            "convention": {}}, {})


def follower(node: ScriptedNode, taker: Taker) -> tuple[TiltFollower, Health, FakeClock]:
    clock = FakeClock()
    health = Health(clock.seconds)
    api = NodeApi.connect(node.url, "t", 2.0, 50.0)
    return TiltFollower(GimbalTiltConfig(dynamic=True), "front", api, taker, health, threading.Event(), clock,
                        -35.0), health, clock


def test_the_follower_hands_the_nodes_pitch_to_the_keeper_once_per_poll(node: ScriptedNode) -> None:
    serve_tilt(node, {"wanted_pitch_deg": -45.0, "state": "tracking", "reason": None, "height_m": 30.0, "seq": 1})
    taker = Taker()
    f, health, clock = follower(node, taker)
    assert f.status() == {"following": False, "held": "starting", "pitch_deg": -35.0, "node_state": None,
                          "node_reason": None, "height_m": None, "age_s": None}
    assert f.step() is True and taker.asked == [-45.0]
    assert f.step() is False and len(node.calls("GET", "/api/v2/self/cameras")) == 1  # not before poll_s
    clock.advance(1.0)
    serve_tilt(node, {"wanted_pitch_deg": -45.0, "state": "hold", "reason": "standoff", "height_m": 14.0, "seq": 1})
    f.step()
    assert f.status() == {"following": True, "held": None, "pitch_deg": -45.0, "node_state": "hold",
                          "node_reason": "standoff", "height_m": 14.0, "age_s": 0.0}
    assert health.counters["tilt:followed"] == 2 and health.snapshot()["reasons"] == {}


def test_without_a_usable_answer_the_pitch_is_held_and_the_status_says_why(node: ScriptedNode) -> None:
    serve_tilt(node, {"wanted_pitch_deg": -45.0, "state": "tracking"})
    taker = Taker()
    f, _, clock = follower(node, taker)
    f.step()
    for answer, why in (
            ((503, {"code": "node-restarting", "status": 503}, {}), "node:other"),
            ((200, {"cameras": [], "convention": {}}, {}), "not-declared"),
            ((200, {"cameras": [{**CAMERA, "mount": {"tilt": {"dynamic": True, "wanted_pitch_deg": "steep"}}}],
                    "convention": {}}, {}), "invalid"),
            ((200, {"cameras": [{**CAMERA, "mount": {"tilt": {"dynamic": True, "wanted_pitch_deg": float("nan")}}}],
                    "convention": {}}, {}), "invalid"),
            ((200, {"cameras": [CAMERA], "convention": {}}, {}), "not-declared")):  # the node declares it fixed
        clock.advance(1.0)
        node.defaults[("GET", "/api/v2/self/cameras")] = answer
        assert f.step() is True
        status = f.status()
        assert (status["following"], status["held"], status["pitch_deg"]) == (False, why, -45.0), why
    assert taker.asked == [-45.0] and status["age_s"] == 5.0  # how old what the gimbal follows is
    # The node is back: followed again.
    clock.advance(1.0)
    serve_tilt(node, {"wanted_pitch_deg": -40.0, "state": "tracking"})
    f.step()
    assert taker.asked == [-45.0, -40.0] and f.status()["held"] is None


def test_a_node_that_cannot_be_reached_holds_the_pitch() -> None:
    clock = FakeClock()
    health = Health(clock.seconds)
    taker = Taker()
    api = NodeApi.connect("http://127.0.0.1:9", "t", 0.2, 50.0)  # the discard port: nothing answers
    f = TiltFollower(GimbalTiltConfig(dynamic=True), "front", api, taker, health, threading.Event(), clock, -35.0)
    f.step()
    assert f.status()["held"] == "node-unreachable" and taker.asked == []
    assert health.counters["tilt:held:node-unreachable"] == 1


def test_a_pitch_this_drone_does_not_allow_is_held_and_readiness_says_so(node: ScriptedNode) -> None:
    serve_tilt(node, {"wanted_pitch_deg": -60.0, "state": "tracking"})
    taker = Taker()
    f, health, clock = follower(node, taker)
    f.step()
    assert f.status()["held"] == "out-of-range" and taker.asked == []
    assert "-60" in health.snapshot()["reasons"][OUT_OF_RANGE]
    clock.advance(1.0)
    serve_tilt(node, {"wanted_pitch_deg": -50.0, "state": "tracking"})
    f.step()
    assert taker.asked == [-50.0] and not health.has(OUT_OF_RANGE)


def test_wanted_pitch_reads_only_a_declared_dynamic_tilt() -> None:
    assert wanted_pitch([CAMERA], "front") == (None, None)
    assert wanted_pitch([], "front") == (None, None)
    tilt = {"dynamic": True, "wanted_pitch_deg": -41}
    assert wanted_pitch([{**CAMERA, "mount": {"tilt": tilt}}], "front") == (-41.0, tilt)
    assert wanted_pitch([{**CAMERA, "mount": {"tilt": {**tilt, "dynamic": False}}}], "front") == (None, None)
    boolean = {"dynamic": True, "wanted_pitch_deg": True}
    assert wanted_pitch([{**CAMERA, "mount": {"tilt": boolean}}], "front") == (None, boolean)


# --- the watcher: both sides must agree that the camera tilts, and how far -------------------------------------------


def tilt_watcher(node: ScriptedNode, here: GimbalTiltConfig | None) -> tuple[Watcher, NodeContext, Health]:
    cfg = make_config(camera=MOUNT)
    context, health = NodeContext(), Health(lambda: 0.0)
    api = NodeApi.connect(node.url, "t", 2.0, 8.0)
    return Watcher(api, cfg.camera, context, health, threading.Event(), "pitch_roll", here), context, health


def test_no_bearing_unless_node_and_app_agree_on_the_dynamic_tilt(node: ScriptedNode) -> None:
    on = GimbalTiltConfig(dynamic=True)
    for declared, here, agree in (
            (None, None, True), (None, GimbalTiltConfig(), True), ({"wanted_pitch_deg": -45.0}, on, True),
            (None, on, False),  # the app would tilt a camera the node turns with one fixed pitch
            ({"wanted_pitch_deg": -45.0}, None, False),  # the node would ask, nobody moves, and no pitch is stated
            ({"wanted_pitch_deg": -45.0, "max_deg": 60.0}, on, False),  # the node may ask for -60: not allowed here
            ({"wanted_pitch_deg": -45.0, "min_deg": 20.0}, on, False)):
        serve_tilt(node, declared)
        w, context, health = tilt_watcher(node, here)
        w.refresh()
        assert (context.get()[0] is not None) is agree, (declared, here)
        assert health.has("camera-tilt-mismatch") is not agree


# --- doctor ----------------------------------------------------------------------------------------------------------


def test_doctor_says_that_the_pitch_follows_the_node(camera_factory: Callable[[Handler], FakeCamera]) -> None:  # noqa: F811
    gimbal = Gimbal()
    gimbal.mode = 1  # follow
    camera = camera_factory(gimbal)
    cfg = make_config(camera=MOUNT, gimbal={"host": "127.0.0.1", "port": camera.port, "bind": "127.0.0.1",
                                            "timeout_s": 0.1, "retries": 1, **DYNAMIC})
    check = check_gimbal(cfg)
    assert check.state == "ok" and "pitch following the node within -55..-30 deg (start -35)" in check.detail
