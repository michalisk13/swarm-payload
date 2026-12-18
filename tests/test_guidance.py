"""The guidance stream's protocol and mapping on a controlled clock, without a socket. Every message the app
would send, and every message the test plays as the node, is checked against the contract's own schema."""

from __future__ import annotations

import itertools
import math
import random
from collections import Counter
from typing import Any

import pytest

pytest.importorskip("jsonschema", reason="the contract's schema needs jsonschema (pyproject extra dev)")
from conftest import CAMERA, FakeClock
from guidance_fakes import LIMITS, SUBJECTS, acquire, contract, frame, granted, pad, released, state, valid, welcome

from swarm_payload import guidance
from swarm_payload.guidance import Hello, Session, SessionEnd, observe
from swarm_payload.model import Detection, Sighting
from swarm_payload.reports import CameraModel, bearing_body

MODEL = CameraModel.from_api(CAMERA)
PERIOD_S = 0.04


class Rig:
    def __init__(self, *, welcomed: bool = True, max_missed: int = 3, **welcome_extra: Any) -> None:
        self.clock = FakeClock()
        self.counts: Counter[str] = Counter()
        self.sent: list[dict[str, Any]] = []
        self.age_ms, self.sigma_us = 20.0, 500
        self.s = Session(Hello("0.1.0", "front", 25.0, ("blue", "red")), itertools.count(1), self.clock(), gate=0.15,
                         max_missed=max_missed, count=lambda name: self.counts.update([name]))
        self._keep(self.s.start(self.clock()))
        if welcomed:
            self.node(welcome(**welcome_extra))

    def _keep(self, out: list[dict[str, Any]]) -> list[dict[str, Any]]:
        self.sent += [valid(m, "app") for m in out]
        return out

    def node(self, message: dict[str, Any]) -> list[dict[str, Any]]:
        return self._keep(self.s.on_message(valid(message, "node"), self.clock()))

    def see(self, *detections: Detection) -> list[dict[str, Any]]:
        """One camera period later, a frame with these detections."""
        self.clock.advance(PERIOD_S)
        f = frame(age_ms=self.age_ms, now_ns=self.clock(), sigma_us=self.sigma_us)
        obs = observe(f, detections, MODEL, SUBJECTS)
        return self._keep(self.s.on_frame(obs, self.clock()))

    def tick(self) -> list[dict[str, Any]]:
        return self._keep(self.s.tick(self.clock()))

    def lock(self) -> str:
        self.node(acquire())
        [candidate] = self.see(pad())
        self.node(granted(candidate["track_id"]))
        return str(candidate["track_id"])


def test_constants_are_the_contracts() -> None:
    c = contract()
    assert (c["version"], c["subprotocol"], c["path"]) == (guidance.STREAM_VERSION, guidance.SUBPROTOCOL, guidance.PATH)
    assert c["max_message_bytes"] == guidance.MAX_MESSAGE_BYTES
    assert c["capture_sigma_default_us"] == guidance.CAPTURE_SIGMA_DEFAULT_US
    assert c["max_future_frame_ms"] == guidance.MAX_FUTURE_MS and c["angle_margin_rad"] == guidance.ANGLE_MARGIN_RAD
    assert c["rate_window_ms"] == guidance.RATE_WINDOW_S * 1000
    assert c["ping_interval_ms"] > guidance.PING_INTERVAL_S * 1000
    backoff = {"initial": guidance.BACKOFF_INITIAL_S * 1000, "factor": guidance.BACKOFF_FACTOR,
               "max": guidance.BACKOFF_MAX_S * 1000}
    assert backoff == c["reconnect_backoff_ms"]
    assert set(c["states"]) == guidance.STATES and set(c["release_reasons"]) == guidance.RELEASE_REASONS
    assert set(c["holding_reasons"]) == guidance.HOLD_REASONS


def test_hello_declares_target_servo_only() -> None:
    [hello] = Rig(welcomed=False).sent
    assert hello["tasks"] == ["target_servo"] and hello["labels"] == ["blue", "red"]
    assert hello["camera_id"] == "front" and hello["frame_rate_hz"] == 25.0


def test_acquire_candidate_grant_then_one_measurement_per_frame() -> None:
    r = Rig()
    assert r.see(pad()) == []  # nothing is proposed unasked
    r.node(acquire())
    [candidate] = r.see(pad("blue", x=200), pad("red", x=700))
    assert candidate["label"] == "red"
    assert candidate["captured_at"] == {"mono_ns": r.clock() - 20_000_000, "basis": "arrival", "sigma_us": 500}
    assert r.see(pad("red", x=702)) == []  # one candidate per half second while the node decides
    r.node(granted(candidate["track_id"]))
    out = [r.see(pad("red", x=704 + i)) for i in range(5)]
    assert all(len(o) == 1 and o[0]["visible"] and o[0]["lock_id"] == "L1" for o in out)
    assert [o[0]["seq"] for o in out] == [1, 2, 3, 4, 5]
    assert {o[0]["track_id"] for o in out} == {candidate["track_id"]}
    assert "distance_m" not in out[0][0]  # no range is claimed


def test_angles_and_sizes_are_those_of_the_reports() -> None:
    d = pad("red", x=900, y=500)
    f = frame()
    [target] = observe(f, [d], MODEL, SUBJECTS).targets
    body = bearing_body(Sighting("red", d, f.capture_mono_ns, f.received_mono_ns, f.basis, 1280, 720), MODEL)
    assert (target.angle_x_rad, target.angle_y_rad) == (body["angle_x_rad"], body["angle_y_rad"])
    assert target.angle_x_rad == pytest.approx(math.atan(260 / MODEL.fx), abs=1e-6)  # right is positive
    assert target.angle_y_rad > 0  # down is positive
    assert max(target.size_x_rad, target.size_y_rad) == body["angular_size_rad"]


def test_configured_sigma_wins_and_an_unstated_one_stays_unstated() -> None:
    f = frame(sigma_us=None)
    plain = observe(f, [], MODEL, SUBJECTS)
    assert "sigma_us" not in plain.captured_at(1) and plain.effective_sigma_us == 50_000
    assert observe(f, [], MODEL, SUBJECTS, 700).captured_at(1)["sigma_us"] == 700


def test_acquire_without_a_matching_detection_lapses() -> None:
    r = Rig()
    r.node(acquire(expires_ms=1000))
    for _ in range(60):
        assert r.see(pad("blue")) == []
        r.tick()
    assert r.counts["acquire-expired:no-candidate"] == 1 and r.s.status()["state"] == "idle"
    assert r.see(pad("red")) == []  # seen too late: never proposed after the deadline


def test_acquire_for_a_label_we_do_not_know_is_not_answered() -> None:
    r = Rig()
    r.node(acquire(labels=("green",)))
    assert r.see(pad("red")) == [] and r.counts["acquire-unknown-label"] == 1


def test_stale_future_and_old_frames_are_dropped_and_counted() -> None:
    r = Rig()
    r.lock()
    r.age_ms = 99.0  # would be over 100 ms by the time the node has it
    assert r.see(pad()) == [] and r.counts["dropped:stale"] == 1
    r.age_ms = -150.0
    assert r.see(pad()) == [] and r.counts["dropped:future"] == 1
    r.age_ms = 20.0
    assert len(r.see(pad())) == 1
    r.age_ms = 70.0  # taken before the last one sent
    assert r.see(pad()) == [] and r.counts["dropped:out-of-order"] == 1


def test_limits_are_the_nodes_not_ours() -> None:
    tight = Rig(limits={**LIMITS, "max_frame_age_ms": 15})
    tight.node(acquire())
    assert tight.see(pad()) == [] and tight.counts["candidate-withheld:stale"] == 1
    loose = Rig(limits={**LIMITS, "max_frame_age_ms": 250})
    loose.age_ms = 200.0
    loose.lock()
    assert loose.see(pad())[0]["visible"]


def test_task_limits_replace_the_general_ones_for_target_servo() -> None:
    """The optional field proposed for stream 1.2 (orchestrator feat/guidance-task-limits, not released)."""
    r = Rig(task_limits={"target_servo": {"max_frame_age_ms": 200, "max_capture_sigma_us": 30000}})
    r.age_ms, r.sigma_us = 128.0, 25_000
    r.lock()
    for _ in range(60):
        assert r.see(pad())[0]["visible"]
        r.tick()
    assert r.s.status()["camera_fit"]["meets_limits"] is True
    other = Rig(task_limits={"follow": {"max_frame_age_ms": 200}})
    assert other.s.fit is not None and other.s.fit.limits.max_frame_age_ms == 100


def test_todays_camera_against_todays_limits_is_reported_before_any_lock() -> None:
    r = Rig()
    r.age_ms, r.sigma_us = 128.0, 25_000
    for _ in range(60):
        r.see(pad())
        r.tick()
    fit = r.s.status()["camera_fit"]
    assert fit["meets_limits"] is False and set(fit["misses"]) == {"frame-age", "capture-sigma"}
    assert "128 ms" in fit["misses"]["frame-age"] and "25000 us" in fit["misses"]["capture-sigma"]


def test_a_coarse_capture_time_is_sent_as_it_is_and_counted() -> None:
    r = Rig()
    r.lock()
    r.sigma_us = 25_000
    [m] = r.see(pad())
    assert m["captured_at"]["sigma_us"] == 25_000 and r.counts["sent-over-sigma"] == 1


def test_fit_recovers_only_after_a_clean_window() -> None:
    r = Rig()
    r.age_ms = 150
    for _ in range(10):
        r.see()
    r.age_ms = 20
    for _ in range(45):
        r.see()
    assert "frame-age" in r.s.status()["camera_fit"]["misses"]
    for _ in range(10):
        r.see()
    assert r.s.status()["camera_fit"]["misses"] == {}


def test_low_processed_rate_is_reported() -> None:
    r = Rig()
    for _ in range(20):
        r.clock.advance(0.2 - PERIOD_S)
        r.see()
        r.tick()
    assert "low-rate" in r.s.status()["camera_fit"]["misses"]


def test_measurements_stay_within_the_nodes_rate() -> None:
    r = Rig(limits={**LIMITS, "max_rate_hz": 12})
    r.lock()
    sent = [len(r.see(pad())) for _ in range(100)]  # 4 s at 25 Hz
    assert max(sum(sent[i:i + 50]) for i in range(50)) <= 24 and sum(sent) >= 40
    assert r.counts["dropped:rate-limited"] == 100 - sum(sent)


def test_target_lost_for_a_few_frames_is_the_same_track() -> None:
    r = Rig(max_missed=3)
    track = r.lock()
    assert r.see(pad(x=650))[0]["visible"]
    for _ in range(3):
        [m] = r.see()
        assert m["visible"] is False and "track_id" not in m
    [m] = r.see(pad(x=660))
    assert m["visible"] and m["track_id"] == track


def test_a_locked_target_coasts_until_the_nodes_lost_after_and_comes_back_under_its_own_id() -> None:
    # 2026-12-18, flight 3: the stream went blind for 2.0 s and the target pad came back 2 px from where it was;
    # after 25 frames the track had been given up, the lock got `visible: false` and the pad a new id.
    r = Rig(max_missed=3)
    track = r.lock()
    for _ in range(50):  # two seconds without it: far more than max_missed, less than lost_after (3 s)
        [m] = r.see()
        assert m["visible"] is False
    [m] = r.see(pad(x=642))
    assert m["visible"] and m["track_id"] == track
    assert r.counts["track-reattached"] == 1 and r.counts["track-lost"] == 0


def test_the_lost_after_is_the_nodes_own() -> None:
    r = Rig(max_missed=3, limits={**LIMITS, "lost_after_ms": 1000})
    track = r.lock()
    assert r.s.lost_after_s == 1.0
    for _ in range(26):  # just over a second
        r.see()
    assert r.counts["track-lost"] == 1
    measurement, candidate = r.see(pad())
    assert measurement["visible"] is False and "track_id" not in measurement
    assert candidate["type"] == "candidate" and candidate["track_id"] != track  # never measured as the old one


def test_after_a_lost_lock_the_relock_follows_the_old_track_not_the_most_confident() -> None:
    r = Rig(max_missed=3)
    r.lock()
    for _ in range(80):  # over 3 s: the node releases it as lost
        r.see()
    r.node(released(reason="lost"))
    r.node(acquire("req-2"))
    # Another red, more confident, far from where the lock was; the old target pad near it, less confident.
    [c] = r.see(pad(x=1100, y=600, confidence=0.99), pad(x=650, confidence=0.6))
    assert c["confidence_pct"] == 60 and r.counts["relock-followed"] == 1
    r.node(granted(c["track_id"], "L2"))
    [m] = r.see(pad(x=1100, y=600, confidence=0.99), pad(x=652, confidence=0.6))
    assert (m["lock_id"], m["track_id"], m["confidence_pct"]) == ("L2", c["track_id"], 60)


def test_a_relock_refuses_what_is_outside_its_gate() -> None:
    r = Rig(max_missed=3)
    r.lock()
    r.node(released(reason="lost"))
    r.node(acquire("req-2"))
    assert r.see(pad(x=1100, y=600, confidence=0.99)) == []  # 470 px from the old lock: not proposed
    assert r.counts["relock-refused:outside-gate"] == 1
    [c] = r.see(pad(x=660))
    assert c["type"] == "candidate"


def test_a_relock_is_free_again_after_its_window() -> None:
    r = Rig(max_missed=3)
    r.lock()
    r.node(released(reason="lost"))
    r.clock.advance(16.0)  # relock_window_s 15
    r.node(acquire("req-2"))
    [c] = r.see(pad(x=1100, y=600, confidence=0.99))
    assert c["type"] == "candidate" and r.s.prior is None


def test_the_nearest_of_the_same_colour_is_followed_and_a_far_one_is_not() -> None:
    r = Rig()
    r.lock()
    [m] = r.see(pad(x=900, confidence=0.99), pad(x=660, confidence=0.6), pad("blue", x=641))
    assert m["confidence_pct"] == 60
    [m] = r.see(pad(x=1100))  # 440 px away: over the gate of 192 px
    assert m["visible"] is False


def test_two_of_the_asked_colour_proposes_the_more_confident_and_counts_it() -> None:
    r = Rig()
    r.node(acquire())
    [c] = r.see(pad(x=200, confidence=0.7), pad(x=900, confidence=0.8))
    assert c["confidence_pct"] == 80 and r.counts["ambiguous-target"] == 1


def test_duplicate_and_reordered_node_messages_change_nothing() -> None:
    r = Rig()
    track = r.lock()
    r.node(granted(track))  # repeated
    r.node(acquire())  # repeated
    r.node(acquire("req-2"))  # while locked
    r.node(welcome())
    r.node(released("L0"))  # another lock's
    r.node(state("L0", "holding", "stale"))
    assert r.see(pad())[0]["lock_id"] == "L1"
    r.node(released())
    r.node(released())
    r.node(granted(track))  # after its release
    assert r.s.lock is None and r.see(pad()) == []
    assert [m["type"] for m in r.sent].count("release") == 0


def test_a_release_that_overtakes_its_grant_leaves_no_lock() -> None:
    r = Rig()
    r.node(acquire())
    [c] = r.see(pad())
    r.node(released("L1"))
    assert r.node(granted(c["track_id"], "L1")) == [] and r.s.lock is None


def test_a_grant_we_did_not_propose_is_given_back() -> None:
    r = Rig()
    assert r.node(granted("someone-else")) == [{"type": "release", "lock_id": "L1", "reason": "not-proposed"}]
    assert r.s.lock is None


def test_release_stops_measuring_at_once_and_pings_resume() -> None:
    r = Rig()
    r.lock()
    r.node(released(reason="pilot-takeover"))
    assert r.see(pad()) == [] and r.s.status()["last_release"] == "pilot-takeover"
    kinds = []
    for _ in range(100):
        r.see(pad())
        kinds += [m["type"] for m in r.tick()]
        r.node(state(None, "idle"))
    assert kinds in (["ping"] * 2, ["ping"] * 3)  # 4 s


def test_pings_go_out_while_candidates_do_and_under_a_lock_only_when_frames_stop() -> None:
    r = Rig()
    r.node(acquire(expires_ms=60_000))
    kinds: list[str] = []
    for _ in range(100):  # 4 s: the node takes its time to grant
        kinds += [m["type"] for m in [*r.see(pad()), *r.tick()]]
        r.node(state(None, "candidate"))
    assert kinds.count("ping") == 2 and kinds.count("candidate") >= 7
    assert r.s.track is not None
    r.node(granted(r.s.track.id))
    for _ in range(100):
        r.see(pad())
        assert r.tick() == []
        r.node(state("L1", "tracking"))
    r.clock.advance(1.6)
    assert [m["type"] for m in r.tick()] == ["ping"]


def test_holding_state_and_drop_counts_are_kept_for_the_status() -> None:
    r = Rig()
    r.lock()
    r.node(state("L1", "holding", "capture-uncertain", dropped={"stale": 4, "brand-new": 2}))
    node = r.s.status()["node"]
    assert (node["state"], node["reason"]) == ("holding", "capture-uncertain")
    assert node["dropped"] == {"stale": 4, "other": 2}


def test_version_mismatch_and_a_broken_welcome_end_the_session() -> None:
    r = Rig(welcomed=False)
    with pytest.raises(SessionEnd, match="unsupported-version"):
        r.node(welcome(version="2.0"))
    Rig(version="1.7")  # a newer minor is the same stream
    for bad in ({"limits": {}}, {"limits": {**LIMITS, "max_frame_age_ms": True}}, {"camera": {"id": "down"}},
                {"limits": {**LIMITS, "max_rate_hz": float("nan")}}):
        r = Rig(welcomed=False)
        with pytest.raises(SessionEnd, match="invalid-welcome"):
            r.s.on_message({**welcome(), **bad}, r.clock())


def test_a_node_that_falls_silent_ends_the_session() -> None:
    r = Rig()
    r.clock.advance(5.1)
    with pytest.raises(SessionEnd, match="node-silent"):
        r.tick()


def test_hello_refusal_is_remembered_for_the_close_that_follows() -> None:
    r = Rig(welcomed=False)
    r.node({"type": "error", "code": "unknown-camera", "detail": "camera 'front' is not declared"})
    assert r.s.refused == "unknown-camera"


def test_junk_from_the_node_never_raises_and_never_grows_the_counters() -> None:
    rng = random.Random(7)
    r = Rig()
    junk: list[Any] = [None, True, -1, 1e300, "x" * 500, [], {}, ["red"], {"a": 1}, float("inf"), "L1", "trk-1"]
    keys = ("request_id", "labels", "expires_ms", "task", "lock_id", "track_id", "reason", "code", "detail", "dropped",
            "accepted", "rate_hz", "state", "seq", "subject", "params")
    kinds = ("acquire", "lock_granted", "lock_refused", "guidance_state", "lock_released", "error", "pong", "new", 3)
    for _ in range(5000):
        message = {"type": rng.choice(kinds), **{k: rng.choice(junk) for k in rng.sample(keys, 6)}}
        for out in r.s.on_message(message, r.clock()):
            valid(out, "app")
        r.see(pad())
    assert len(r.counts) < 60
