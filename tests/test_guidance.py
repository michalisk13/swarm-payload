"""The guidance stream's protocol and mapping on a controlled clock, without a socket. Every message the app
would send, and every message the test plays as the node, is checked against the contract's own schema."""

from __future__ import annotations

import itertools
import math
import random
from collections import Counter
from dataclasses import replace
from typing import Any

import pytest

pytest.importorskip("jsonschema", reason="the contract's schema needs jsonschema (pyproject extra dev)")
from conftest import CAMERA, FakeClock
from guidance_fakes import LIMITS, SUBJECTS, acquire, contract, frame, granted, pad, released, state, valid, welcome

from swarm_payload import guidance
from swarm_payload.egomotion import EgoResult
from swarm_payload.guidance import Hello, Session, SessionEnd, observe
from swarm_payload.model import Detection, Sighting
from swarm_payload.reports import CameraModel, bearing_body

MODEL = CameraModel.from_api(CAMERA)
PERIOD_S = 0.04


class Rig:
    def __init__(self, *, welcomed: bool = True, max_missed: int = 3, attitude_at: Any = None,
                 confirm: tuple[int, int] = (1, 1),
                 **welcome_extra: Any) -> None:
        self.clock = FakeClock()
        self.counts: Counter[str] = Counter()
        self.sent: list[dict[str, Any]] = []
        self.age_ms, self.sigma_us = 20.0, 500
        self.s = Session(Hello("0.1.0", "front", 25.0, ("blue", "red")), itertools.count(1), self.clock(), gate=0.15,
                         max_missed=max_missed, count=lambda name: self.counts.update([name]), attitude_at=attitude_at,
                         confirm=confirm)
        self._keep(self.s.start(self.clock()))
        if welcomed:
            self.node(welcome(**welcome_extra))

    def _keep(self, out: list[dict[str, Any]]) -> list[dict[str, Any]]:
        self.sent += [valid(m, "app") for m in out]
        return out

    def node(self, message: dict[str, Any]) -> list[dict[str, Any]]:
        return self._keep(self.s.on_message(valid(message, "node"), self.clock()))

    def see(self, *detections: Detection, ego: EgoResult | None = None) -> list[dict[str, Any]]:
        """One camera period later, a frame with these detections (and the camera's measured motion since the
        previous one, when given)."""
        self.clock.advance(PERIOD_S)
        f = frame(age_ms=self.age_ms, now_ns=self.clock(), sigma_us=self.sigma_us)
        obs = observe(f, detections, MODEL, SUBJECTS)
        if ego is not None:
            obs = replace(obs, ego=ego, frame_width_px=1280)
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
    r.clock.advance(0.5)  # every frame below is captured after the one before (a session refuses the others)
    r.age_ms = 99.0  # would be over 100 ms by the time the node has it
    assert r.see(pad()) == [] and r.counts["dropped:stale"] == 1
    r.clock.advance(0.5)
    r.age_ms = -150.0
    assert r.see(pad()) == [] and r.counts["dropped:future"] == 1
    r.clock.advance(0.5)
    r.age_ms = 20.0
    assert len(r.see(pad())) == 1
    r.age_ms = 70.0  # taken before the last one sent: refused before the track sees it
    assert r.see(pad()) == [] and r.counts["dropped:out-of-order-frame"] == 1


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
    # after 25 frames the track had been given up, the lock got `visible: false` and the target pad a new id.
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
    assert c["type"] == "candidate" and r.s.acquire is not None and r.s.acquire.prior is None
    assert r.counts["relock-prior-expired"] == 1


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


def test_after_a_normal_release_a_new_acquire_is_free_at_once() -> None:
    # Review of 2026-12-18: after task-ended the next request for the same colour was refused for 15 s.
    r = Rig(max_missed=3)
    r.lock()
    r.node(released(reason="task-ended"))  # the task finished normally on the target pad at x=640
    r.node(acquire("req-2"))  # the node asks for red again: another target pad elsewhere
    [c] = r.see(pad(x=1100, y=600))
    assert c["type"] == "candidate" and r.counts["relock-refused:outside-gate"] == 0 and r.s.carried is None


@pytest.mark.parametrize("reason", ["operator-released", "app-released", "landed", "geofence", "pilot-takeover"])
def test_no_end_but_a_lost_picture_arms_a_relock(reason: str) -> None:
    r = Rig(max_missed=3)
    r.lock()
    r.node(released(reason=reason))
    r.node(acquire("req-2"))
    assert r.see(pad(x=1100, y=600))[0]["type"] == "candidate"


@pytest.mark.parametrize("reason", ["lost", "stale-stream"])
def test_a_lost_picture_arms_the_prior_for_the_acquires_within_the_relock_window(reason: str) -> None:
    r = Rig(max_missed=3)
    r.lock()
    r.node(released(reason=reason))
    assert r.s.carried is not None
    r.node(acquire("req-2"))
    assert r.see(pad(x=1100, y=600)) == [] and r.counts["relock-refused:outside-gate"] == 1
    # The request ends unanswered; an acquire past the relock window (15 s since the loss) is a new question.
    for _ in range(5):
        r.clock.advance(3.5)
        r.node(state(None, "idle"))  # the node speaks at 2 Hz: it is not silent
        r.tick()
    assert r.s.acquire is None
    r.node(acquire("req-3"))
    assert r.see(pad(x=1100, y=600))[0]["type"] == "candidate"


def test_the_relock_does_not_chase_a_stale_velocity() -> None:
    # Review: the lock panned at 0.1 frame widths/s for a second, was lost, and 10 s later the old estimate still
    # moved the prediction 1280 px: any red there was attached. The velocity is believed for 0.3 s only.
    r = Rig(max_missed=3)
    r.node(acquire())
    [c] = r.see(pad(x=400))
    r.node(granted(c["track_id"]))
    for i in range(1, 26):
        r.see(pad(x=400 + 2.56 * i))  # 128 px/s: 0.1 frame widths/s
    r.node(released(reason="lost"))
    r.clock.advance(10.0)
    r.node(acquire("req-2"))
    assert r.see(pad(x=1100, y=360)) == []  # 636 px from where it was last seen
    assert r.counts["relock-refused:outside-gate"] == 1
    [c2] = r.see(pad(x=480, y=370))  # near where the lock was lost: this is the one
    assert c2["type"] == "candidate" and r.counts["relock-followed"] == 1


def _turning(cut: list[int], yaw_after: float | None) -> Any:
    """An attitude source: level and still until the instant in cut[0], then yawed (None: no sample after it)."""
    def attitude(t: int) -> tuple[float, float, float] | None:
        if t <= cut[0]:
            return (0.0, -40.0, 0.0)
        return None if yaw_after is None else (yaw_after, -40.0, 0.0)
    return attitude


def _lost_lock_then_acquire(r: Rig, cut: list[int]) -> None:
    r.lock()
    r.node(released(reason="lost"))
    cut[0] = r.clock()  # the camera turns from here on
    r.clock.advance(2.0)
    r.node(acquire("req-2"))


def test_a_relock_after_a_turn_finds_the_target_where_the_camera_turn_puts_it() -> None:
    # With the attitude at both instants the prediction moves with the camera: after a 13 degree yaw to the left
    # the target pad reappears about 0.2 frame widths (256 px) to the right, further than the gate allows without.
    cut_a, cut_b = [0], [0]
    with_att = Rig(max_missed=3, attitude_at=_turning(cut_a, -13.0))
    without = Rig(max_missed=3)
    _lost_lock_then_acquire(with_att, cut_a)
    _lost_lock_then_acquire(without, cut_b)
    shifted = pad(x=640 + 0.2 * 1280)
    assert with_att.see(shifted)[0]["type"] == "candidate" and with_att.counts["relock-followed"] == 1
    assert without.see(shifted) == [] and without.counts["relock-refused:outside-gate"] == 1


def test_an_attitude_missing_at_either_instant_is_not_extrapolated() -> None:
    cut = [0]
    r = Rig(max_missed=3, attitude_at=_turning(cut, None))  # a sample before the turn, none after it
    _lost_lock_then_acquire(r, cut)
    assert r.see(pad(x=640 + 0.2 * 1280)) == []  # as without any attitude: the gate only grows with the time unseen
    assert r.counts["relock-refused:outside-gate"] == 1


def test_boxes_of_one_pad_are_merged_and_the_sent_position_is_steady() -> None:
    r = Rig(max_missed=3)
    track = r.lock()
    angles = []
    for i in range(60):
        jitter = 10 if i % 2 else -10  # a second, offset box of the same target pad: the detector's duplicate
        [m] = r.see(pad(x=640, confidence=0.9), pad(x=640 + jitter, y=360 + jitter, confidence=0.6, size=70))
        assert m["track_id"] == track
        angles.append(m["angle_x_rad"])
    assert r.counts["ambiguous-target"] == 0
    assert max(angles[10:]) - min(angles[10:]) < 1e-4  # the target pad does not move, the report does not either


def test_the_sent_centre_is_the_filtered_one() -> None:
    r = Rig(max_missed=3)
    r.lock()
    for _ in range(50):
        r.see(pad(x=640))
    [still] = r.see(pad(x=640))
    [noisy] = r.see(pad(x=646))  # one box 6 px off: the report moves by a fraction of that
    assert abs(noisy["angle_x_rad"] - still["angle_x_rad"]) < 0.8 * abs(
        observe(frame(), [pad(x=646)], MODEL, SUBJECTS).targets[0].angle_x_rad
        - observe(frame(), [pad(x=640)], MODEL, SUBJECTS).targets[0].angle_x_rad)


def test_merge_duplicates_keeps_the_most_confident_and_both_of_two_pads() -> None:
    a, b = pad(x=300, confidence=0.9), pad(x=1000, confidence=0.8)
    inside = pad(x=305, y=362, confidence=0.5, size=40)  # in a: contained
    shifted = pad(x=310, confidence=0.7)  # IoU with a ~0.78
    other_colour = pad("blue", x=300, confidence=0.4)
    kept = guidance.merge_duplicates([inside, b, shifted, a, other_colour])
    assert sorted((d.label, d.confidence) for d in kept) == [("blue", 0.4), ("red", 0.8), ("red", 0.9)]


def test_a_part_gives_way_to_the_whole_and_two_pads_side_by_side_stay() -> None:
    whole, part = pad(x=640, size=120, confidence=0.7), pad(x=650, y=380, size=60, confidence=0.9)  # part inside whole
    [kept] = guidance.merge_duplicates([part, whole])
    assert (kept.x_min, kept.x_max) == (whole.x_min, whole.x_max) and kept.confidence == 0.9
    left, right = pad(x=600, size=80), pad(x=670, size=80)  # 10 px of overlap: IoU 0.1, 12 % of either
    assert len(guidance.merge_duplicates([left, right])) == 2
    near_twins = guidance.merge_duplicates([pad(x=600, size=80, confidence=0.9), pad(x=606, size=78, confidence=0.5)])
    assert [d.confidence for d in near_twins] == [0.9]


def test_a_new_track_is_proposed_only_once_seen_in_three_of_the_last_five_frames() -> None:
    r = Rig(confirm=(3, 5))
    r.node(acquire())
    assert r.see(pad()) == [] and r.see(pad()) == []  # seen twice
    assert r.counts["candidate-unconfirmed"] == 2
    [c] = r.see(pad())
    assert c["type"] == "candidate"
    # A lone false detection (one frame, then gone) never gets there; neither does a flicker of 2 in 5.
    r2 = Rig(confirm=(3, 5))
    r2.node(acquire())
    outs = [r2.see(pad(x=300)), r2.see(), r2.see(), r2.see(pad(x=300)), r2.see(), r2.see(), r2.see()]
    assert all(o == [] for o in outs)
    r3 = Rig(confirm=(3, 5))  # one missed frame does not unconfirm a good track
    r3.node(acquire())
    r3.see(pad()), r3.see(pad())
    assert r3.see(pad())[0]["type"] == "candidate"


def test_the_confirmation_is_validated() -> None:
    from conftest import make_config  # noqa: PLC0415

    with pytest.raises(Exception, match="confirm_hits"):
        make_config(guidance={"confirm_hits": 6, "confirm_window": 5})


def pan(dx: float) -> EgoResult:
    """The camera turned so that the background moved dx pixels to the right (and nothing else)."""
    return EgoResult((1.0, 0.0, dx, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0), 200, 190)


def _lost_then_acquire(r: Rig) -> None:
    r.lock()
    r.node(released(reason="lost"))
    r.node(acquire("req-2"))


def test_a_relock_after_a_turn_follows_the_picture_motion_chain() -> None:
    # 25 frames of a pan, 10 px each: the target pad is 250 px (0.195 frame widths) from where it was lost, beyond the
    # gate without the camera's motion and inside it with. No attitude is asked of anyone: the picture measures it.
    with_ego, without = Rig(), Rig()
    for r in (with_ego, without):
        _lost_then_acquire(r)
    for _ in range(25):
        with_ego.see(ego=pan(10.0))
        without.see()
    moved = pad(x=640 + 250)
    assert with_ego.see(moved, ego=pan(10.0))[0]["type"] == "candidate"
    assert with_ego.counts["relock-followed"] == 1 and with_ego.counts["ego-measured"] == 26
    assert without.see(moved) == [] and without.counts["relock-refused:outside-gate"] == 1


def test_a_camera_motion_that_could_not_be_measured_widens_the_gate_and_moves_nothing() -> None:
    r = Rig()
    _lost_then_acquire(r)
    for _ in range(25):
        r.see(ego=EgoResult(None, 3, 0))  # blind, featureless: no matrix
    assert r.counts["ego-failed"] == 25
    track = r.s.acquire.prior if r.s.acquire else None
    assert track is not None and track.position[0] == pytest.approx(0.5, abs=0.002)  # held: not extrapolated
    assert track.sigma[0] > 0.1  # 25 transitions of 25 px added: the uncertainty says what is not known
    assert r.see(pad(x=640 + 150))[0]["type"] == "candidate"  # near enough: inside the gate


def test_the_filter_state_is_carried_through_each_frames_matrix_even_without_a_detection() -> None:
    r = Rig()
    r.lock()
    for _ in range(10):
        r.see(pad(x=640), ego=pan(0.0))
    for _ in range(5):
        r.see(ego=pan(8.0))  # the target pad is not detected for five frames, the camera pans 8 px each
    track = r.s.track
    assert track is not None
    assert track.position[0] * 1280 == pytest.approx(640 + 40, abs=2.0)
    [m] = r.see(pad(x=640 + 48), ego=pan(8.0))  # it is detected again exactly where the chain says
    assert m["visible"] and m["track_id"] == track.id


def test_a_re_acquisition_needs_a_box_that_looks_like_the_target_and_is_of_its_size() -> None:
    r = Rig()
    _lost_then_acquire(r)
    prior = r.s.acquire.prior if r.s.acquire else None
    assert prior is not None
    big, small = pad(x=650, size=300), pad(x=650, size=20)
    assert r.see(big) == [] and r.counts["identity-refused:size"] == 1  # 80 px target, a 300 px red object
    assert r.see(small) == [] and r.counts["identity-refused:size"] == 2
    [c] = r.see(pad(x=650))
    assert c["type"] == "candidate" and r.counts["relock-followed"] == 1


def _sim(r: Rig, sims: dict[int, float], *detections: Detection) -> list[dict[str, Any]]:
    """One frame in which each box (by its centre x) has this similarity to the target's template."""
    r.clock.advance(PERIOD_S)
    f = frame(age_ms=r.age_ms, now_ns=r.clock(), sigma_us=r.sigma_us)
    obs = observe(f, detections, MODEL, SUBJECTS)
    obs = replace(obs, targets=tuple(replace(t, similarity=sims[round(t.u * 1280)]) for t in obs.targets))
    return r._keep(r.s.on_frame(obs, r.clock()))


def test_a_different_red_object_inside_the_gate_does_not_take_the_lock() -> None:
    r = Rig()
    track = r.lock()
    for _ in range(10):
        r.see(pad(x=640))
    for _ in range(20):  # the target pad is hidden for 0.8 s (more than the velocity horizon)
        r.see()
    # It comes back at 670 while another red object sits at 635: nearer to the prediction, a worse look-alike.
    [m] = _sim(r, {635: 0.1, 670: 0.9}, pad(x=635), pad(x=670))
    assert m["visible"] and m["track_id"] == track and r.counts["identity-refused:appearance"] == 1
    assert round(r.s.track.position[0] * 1280) > 650  # type: ignore[union-attr]  # it took the rival, not 635
    # Inside a short gap (no re-acquisition) both are inside the gate: the better look-alike is taken.
    r.see(pad(x=670))
    r.see()
    [m] = _sim(r, {655: 0.05, 685: 0.9}, pad(x=655), pad(x=685))
    assert r.counts["identity-by-appearance"] == 1
    assert round(r.s.track.position[0] * 1280) > 672  # type: ignore[union-attr]  # toward 685, not 655
    # Only the other object in view, looking like nothing known: after a silence it is not the target.
    for _ in range(20):
        r.see()
    [m] = _sim(r, {635: 0.1}, pad(x=635))
    assert m["visible"] is False and r.counts["identity-refused:appearance"] == 2


def _visual_frame(r: Rig, x: float) -> list[dict[str, Any]]:
    """A frame whose only target is a template find (`visual`), as guidance_link makes one."""
    r.clock.advance(PERIOD_S)
    f = frame(age_ms=r.age_ms, now_ns=r.clock(), sigma_us=r.sigma_us)
    obs = observe(f, [pad(x=x, confidence=0.5)], MODEL, SUBJECTS)
    obs = replace(obs, targets=tuple(replace(t, visual=True) for t in obs.targets))
    return r._keep(r.s.on_frame(obs, r.clock()))


def test_template_finds_alone_hold_a_lock_for_bridge_s_and_lost_after_ends_it() -> None:
    """Regression (review 2): finds went through Track.take and reset the unseen clock, so 10 s of finds with no
    detection stayed visible and the lock was never lost."""
    r = Rig(max_missed=3)
    r.lock()
    for _ in range(5):
        r.see(pad(x=640))
    visible = 0
    for _ in range(250):  # 10 s without one real detection
        out = _visual_frame(r, 640)
        visible += bool(out and out[0].get("visible"))
    assert visible <= int(1.0 / PERIOD_S) + 1  # bridge_s 1 s of finds, then silence
    assert r.counts["track-lost"] == 1
    assert r.s.expected_px(1280, 1.0, r.clock()) is None


def test_a_second_acquire_still_follows_the_lost_lock_and_refuses_another_red_object() -> None:
    """Regression (review 2): the first acquire took the prior, so a re-issued acquire 2.6 s after the loss proposed
    a red object 470 px away."""
    r = Rig(max_missed=3)
    r.lock()
    r.node(released(reason="lost"))
    r.node(acquire("req-2", expires_ms=2000))
    assert r.see(pad(x=1100, y=600)) == []
    r.clock.advance(2.0)
    r.node(state(None, "idle"))
    r.node(acquire("req-3"))
    assert r.see(pad(x=1100, y=600)) == []  # still the lost lock's neighbourhood only
    assert r.s.acquire is not None and r.s.acquire.prior is not None


def test_a_rival_that_looks_a_little_better_does_not_outrank_the_candidate_the_filter_expects() -> None:
    """Review 2 (f): inside the gate the better look-alike always won; two same-coloured target pads differ in
    similarity by chance. Now the look and the place are weighed together."""
    def taken(sims: dict[int, float]) -> int:
        r = Rig()
        r.lock()
        for _ in range(10):
            r.see(pad(x=640))
        r.see()  # one frame unseen: the gate has widened a little, both boxes are inside it
        _sim(r, sims, pad(x=640), pad(x=670))
        assert r.s.taken is not None
        return round(r.s.taken.u * 1280)

    assert taken({640: 0.55, 670: 0.70}) == 640  # looks 0.15 better, 30 px further: the expected one stays
    assert taken({640: 0.20, 670: 0.95}) == 670  # looks 0.75 better: the look counts


def test_a_frame_captured_no_later_than_the_last_is_refused_before_the_track_sees_it() -> None:
    """Third round: the guard was at the send step only; the track had already taken the older frame's position."""
    r = Rig()
    r.lock()
    for _ in range(6):
        r.see(pad(x=640))
    before = r.s.track.position[0]  # type: ignore[union-attr]
    f = frame(age_ms=r.age_ms, now_ns=r.clock() - 400_000_000, sigma_us=r.sigma_us)  # captured 0.4 s earlier
    obs = observe(f, [pad(x=900)], MODEL, SUBJECTS)
    assert r.s.on_frame(obs, r.clock()) == []
    assert r.counts["dropped:out-of-order-frame"] == 1 and r.s.track.position[0] == before  # type: ignore[union-attr]
    r.see(pad(x=640))  # the next frame in order is taken as ever
    assert r.counts["dropped:out-of-order-frame"] == 1


def test_a_box_that_was_not_compared_is_not_proven_and_is_never_taken_on_a_re_acquisition() -> None:
    """Round 5: a stranger at 0.1 was refused, the same box skipped by the comparison budget was taken."""
    out = {}
    for mode in ("compared", "uncompared"):
        r = Rig()
        track = r.lock()
        for _ in range(10):
            r.see(pad(x=640))
        for _ in range(20):
            r.see()
        r.clock.advance(PERIOD_S)
        f = frame(age_ms=r.age_ms, now_ns=r.clock(), sigma_us=r.sigma_us)
        obs = observe(f, [pad(x=635)], MODEL, SUBJECTS)
        obs = replace(obs, targets=tuple(replace(t, similarity=0.1 if mode == "compared" else None,
                                                 uncompared=mode == "uncompared") for t in obs.targets))
        [m] = r._keep(r.s.on_frame(obs, r.clock()))
        out[mode] = m["visible"] and m.get("track_id") == track
    assert out == {"compared": False, "uncompared": False}
    assert r.counts["identity-refused:uncompared"] == 1
