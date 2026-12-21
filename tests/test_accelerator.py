"""The AI accelerator's recovery (accelerator.py): the root helper's decisions on a fake machine, its real
sysfs and command plumbing on a scratch root, the state file, and the app's side in the detector stage.

The scenario is drone 1's of 2026-12-21: /dev/hailo0 fails every open with ENXIO ("Device disconnected while
opening device") until the driver is unloaded, the device removed from the PCIe bus, the port rescanned and the
driver loaded again. That sequence is what brought the real device back; here it is only replayed on fakes.
"""

from __future__ import annotations

import errno
import json
import os
import threading
from pathlib import Path

import pytest
from conftest import FakeClock, make_config

from swarm_payload import accelerator
from swarm_payload.accelerator import (
    FAILED,
    RECOVERED,
    Recoverer,
    RecoveryClient,
    RecoveryState,
    read_state,
    write_state,
)
from swarm_payload.config import RecoveryConfig
from swarm_payload.detectors import MockDetector
from swarm_payload.framequeue import FrameQueue
from swarm_payload.health import Health
from swarm_payload.pipeline import DetectorStage

LOST = "ENXIO: No such device or address"
BRIDGE = "/sys/devices/platform/axi/1000110000.pcie/pci0001:00/0001:00:00.0"


class Seconds:
    def __init__(self, start: float = 500.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t


class FakeMachine:
    """A Pi whose Hailo answers or not; every action is recorded in order."""

    def __init__(self, lost: bool = True, holders: int | None = 0, comes_back: bool = True) -> None:
        self.lost, self.holders_n, self.comes_back = lost, holders, comes_back
        self.actions: list[str] = []
        self.on_bus = ["0001:01:00.0"]
        self.unload_result: str | None = None
        self.unload_hangs = False
        self.major = 510
        self.major_after_reload = 510
        self.present = True
        self.appears_on_wait = False
        self.holder_list: list[str] | None = []

    def probe(self) -> str | None:
        self.actions.append("probe")
        if not self.present:
            return "ENOENT: No such file or directory"
        return LOST if self.lost else None

    def holders(self) -> int | None:
        return self.holders_n

    def holder_names(self) -> list[str] | None:
        return self.holder_list

    def device_number(self) -> int | None:
        return os.makedev(self.major, 0) if self.present else None

    def pci_devices(self) -> list[str]:
        return list(self.on_bus)

    def unload(self, timeout_s: float) -> str | None:
        self.actions.append("unload")
        if self.unload_hangs:
            raise accelerator.Hung(f"modprobe -r hailo_pci did not finish in {timeout_s:g} s")
        return self.unload_result

    def pci_remove(self, address: str) -> str | None:
        self.actions.append(f"remove {address}")
        return BRIDGE

    def pci_rescan(self, bridge: str | None) -> None:
        self.actions.append(f"rescan {bridge or 'all'}")

    def load(self, timeout_s: float) -> str | None:
        self.actions.append("load")
        self.major = self.major_after_reload
        if self.comes_back:
            self.lost = False
        return None

    def wait_device(self, timeout_s: float) -> bool:
        self.actions.append("wait")
        if self.appears_on_wait:
            self.present = True
        return self.present

    def restart_payload(self) -> str | None:
        self.actions.append("restart payload")
        return None


RELOAD = ["unload", "remove 0001:01:00.0", f"rescan {BRIDGE}", "load", "wait"]


def helper(tmp_path: Path, machine: FakeMachine, clock: Seconds, **cfg: object) -> Recoverer:
    return Recoverer(RecoveryConfig(**cfg), machine, tmp_path / "state.json", clock)  # type: ignore[arg-type]


def test_a_device_that_opens_is_left_alone(tmp_path: Path) -> None:
    machine, clock = FakeMachine(lost=False), Seconds()
    state = helper(tmp_path, machine, clock).run()
    assert state.state == "healthy" and state.attempts == 0
    assert machine.actions == ["probe"]  # nothing unloaded, nothing removed
    assert read_state(tmp_path / "state.json") == state


def test_a_lost_device_is_reloaded_in_the_proven_order_and_opens_again(tmp_path: Path) -> None:
    machine, clock = FakeMachine(), Seconds()
    state = helper(tmp_path, machine, clock).run()
    assert machine.actions == ["probe", *RELOAD, "probe"]
    assert state.state == RECOVERED and state.attempts == 1 and state.max_attempts == 3
    # The next run (the app asking again, or the next check) finds it working and keeps the count.
    machine.actions.clear()
    again = helper(tmp_path, machine, clock).run()
    assert machine.actions == ["probe"] and again.state == RECOVERED and again.attempts == 1


def test_a_held_driver_is_never_pulled_and_no_attempt_is_spent(tmp_path: Path) -> None:
    machine, clock = FakeMachine(holders=2), Seconds()
    state = helper(tmp_path, machine, clock).run()
    assert state.state == "busy" and state.attempts == 0 and "2 handle(s)" in state.detail
    assert machine.actions == ["probe"]


def test_failed_reloads_back_off_and_stop_at_the_bound_with_the_reboot_advice(tmp_path: Path) -> None:
    machine, clock = FakeMachine(comes_back=False), Seconds()
    first = helper(tmp_path, machine, clock).run()
    assert first.state == "waiting" and first.attempts == 1 and first.next_attempt_mono == 530.0
    # Asked again within the backoff: looked at, not reloaded.
    clock.t = 529.0
    machine.actions.clear()
    assert helper(tmp_path, machine, clock).run().state == "waiting" and machine.actions == ["probe"]
    clock.t = 530.0
    second = helper(tmp_path, machine, clock).run()
    assert second.attempts == 2 and second.next_attempt_mono == 590.0  # 30 s, then 60 s
    clock.t = 590.0
    third = helper(tmp_path, machine, clock).run()
    assert third.state == FAILED and third.attempts == 3 and "reboot the Pi on the ground" in third.detail
    assert machine.actions.count("unload") == 2  # attempts 2 and 3; the first was before the clear above
    # Exhausted for this boot: nothing more is done, however often it is asked.
    machine.actions.clear()
    clock.t = 10_000.0
    assert helper(tmp_path, machine, clock).run().state == FAILED and machine.actions == []


def test_the_backoff_is_capped(tmp_path: Path) -> None:
    machine, clock = FakeMachine(comes_back=False), Seconds()
    h = helper(tmp_path, machine, clock, max_attempts=5, backoff_s=100.0, backoff_max_s=150.0)
    waits = []
    for _ in range(4):
        state = h.run()
        assert state.next_attempt_mono is not None
        waits.append(state.next_attempt_mono - clock.t)
        clock.t = state.next_attempt_mono
    assert waits == [100.0, 150.0, 150.0, 150.0]


def test_an_unload_stuck_in_the_kernel_fails_at_once(tmp_path: Path) -> None:
    machine, clock = FakeMachine(), Seconds()
    machine.unload_hangs = True
    state = helper(tmp_path, machine, clock).run()
    assert state.state == FAILED and state.attempts == 1 and "did not finish" in state.detail
    assert machine.actions == ["probe", "unload"]  # never removed from the bus with the driver half gone


def test_an_unload_refused_is_an_attempt_and_waits(tmp_path: Path) -> None:
    machine, clock = FakeMachine(), Seconds()
    machine.unload_result = "modprobe -r hailo_pci: exit 1: FATAL: Module hailo_pci is in use."
    state = helper(tmp_path, machine, clock).run()
    assert state.state == "waiting" and state.attempts == 1 and "in use" in state.detail
    assert machine.actions == ["probe", "unload"]


def test_without_the_driver_loaded_it_is_only_rescanned_and_loaded(tmp_path: Path) -> None:
    machine, clock = FakeMachine(holders=None), Seconds()
    state = helper(tmp_path, machine, clock).run()
    assert state.state == RECOVERED and "unload" not in machine.actions


def test_a_device_gone_from_the_bus_gets_the_whole_bus_rescanned(tmp_path: Path) -> None:
    machine, clock = FakeMachine(), Seconds()
    machine.on_bus = []
    helper(tmp_path, machine, clock).run()
    assert machine.actions == ["probe", "unload", "rescan all", "load", "wait", "probe"]


def test_a_new_device_number_restarts_the_payload_whose_sandbox_names_the_old_one(tmp_path: Path) -> None:
    machine, clock = FakeMachine(), Seconds()
    machine.major_after_reload = 509
    state = helper(tmp_path, machine, clock).run()
    assert state.state == RECOVERED and machine.actions[-1] == "restart payload"
    same = FakeMachine()
    (tmp_path / "b").mkdir()
    helper(tmp_path / "b", same, clock).run()
    assert "restart payload" not in same.actions


def test_at_boot_a_device_still_appearing_is_waited_for_not_reloaded(tmp_path: Path) -> None:
    machine, clock = FakeMachine(lost=False), Seconds()
    machine.present, machine.appears_on_wait = False, True
    state = helper(tmp_path, machine, clock).run()
    assert state.state == "healthy" and machine.actions == ["probe", "wait", "probe"]


def test_disabled_does_nothing_but_say_so(tmp_path: Path) -> None:
    machine = FakeMachine()
    state = helper(tmp_path, machine, Seconds(), enabled=False).run()
    assert state.state == "disabled" and machine.actions == []


def test_an_unreadable_state_never_resets_the_attempt_bound(tmp_path: Path) -> None:
    (tmp_path / "state.json").write_text("{not json")
    machine = FakeMachine()
    state = helper(tmp_path, machine, Seconds()).run()
    assert state.state == FAILED and "unload" not in machine.actions


@pytest.mark.parametrize("raw", [b"", b"[]", b'{"version": 2}', b"x" * 5000,
                                 b'{"version":1,"state":"weird","attempts":0,"max_attempts":3,"detail":"","updated_mono":1}',
                                 b'{"version":1,"state":"healthy","attempts":-1,"max_attempts":3,"detail":"","updated_mono":1}',
                                 b'{"version":1,"state":"healthy","attempts":0,"max_attempts":3,"detail":"","updated_mono":true}'])
def test_the_state_file_is_parsed_strictly(raw: bytes) -> None:
    with pytest.raises(ValueError):
        RecoveryState.parse(raw)


def test_the_state_round_trips_and_is_world_readable(tmp_path: Path) -> None:
    state = RecoveryState("waiting", 1, 3, "reload 1 failed", 12.5, 42.5)
    write_state(tmp_path / "s.json", state)
    assert read_state(tmp_path / "s.json") == state
    assert (tmp_path / "s.json").stat().st_mode & 0o777 == 0o644
    assert read_state(tmp_path / "none.json") is None


# --- the real machine's plumbing, on a scratch root -------------------------------------------------------


def scratch_pi(root: Path, vendor: str = "0x1e60") -> Path:
    bridge = root / "sys/devices/platform/axi/pci0001:00/0001:00:00.0"
    device = bridge / "0001:01:00.0"
    device.mkdir(parents=True)
    (device / "vendor").write_text(vendor + "\n")
    (bridge / "rescan").write_text("")
    other = root / "sys/devices/platform/axi/pci0002:00/0002:01:00.0"  # the RP1
    other.mkdir(parents=True)
    (other / "vendor").write_text("0x1de4\n")
    devices = root / "sys/bus/pci/devices"
    devices.mkdir(parents=True)
    (devices / "0001:01:00.0").symlink_to(device)
    (devices / "0002:01:00.0").symlink_to(other)
    (root / "sys/module/hailo_pci").mkdir(parents=True)
    (root / "sys/module/hailo_pci/refcnt").write_text("0\n")
    return bridge


def test_linux_system_finds_only_the_hailo_and_rescans_only_its_port(tmp_path: Path) -> None:
    bridge = scratch_pi(tmp_path)
    calls: list[list[str]] = []

    def run(argv: object, timeout_s: float) -> tuple[int, str]:
        calls.append(list(argv))  # type: ignore[call-overload]
        return 0, ""

    system = accelerator.LinuxSystem(tmp_path, run=run)
    assert system.pci_devices() == ["0001:01:00.0"] and system.holders() == 0
    assert system.unload(5.0) is None and system.load(5.0) is None
    assert calls == [["modprobe", "-r", "hailo_pci"], ["modprobe", "hailo_pci"]]
    port = system.pci_remove("0001:01:00.0")
    assert (bridge / "0001:01:00.0" / "remove").read_text() == "1" and port == str(bridge.resolve())
    system.pci_rescan(port)
    assert (bridge / "rescan").read_text() == "1"
    assert "ENOENT" in (system.probe() or "")  # no /dev/hailo0 on this root


def test_linux_system_reads_a_missing_or_garbled_refcount_safely(tmp_path: Path) -> None:
    system = accelerator.LinuxSystem(tmp_path)
    assert system.holders() is None  # no driver loaded
    (tmp_path / "sys/module/hailo_pci").mkdir(parents=True)
    (tmp_path / "sys/module/hailo_pci/refcnt").write_text("?")
    assert system.holders() == -1  # unknown counts as held: never unloaded


def test_a_command_that_outlives_its_timeout_is_reported_hung() -> None:
    with pytest.raises(accelerator.Hung):
        accelerator.run_command(["sleep", "5"], 0.2)
    assert accelerator.run_command(["sh", "-c", "echo no; exit 3"], 5.0) == (3, "no\n")


# --- the helper's command line ---------------------------------------------------------------------------


def config_file(tmp_path: Path, backend: str = "hailo", extra: str = "") -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(f"reports:\n  subjects:\n    target: red\ndetector:\n  backend: {backend}\n  hailo:\n"
                    f"    hef: /opt/m/best.hef\n{extra}")
    return path


def test_main_acts_on_the_configured_bounds_and_exits_1_when_a_reboot_is_needed(tmp_path: Path) -> None:
    state = tmp_path / "state.json"
    cfg = config_file(tmp_path, extra="  recovery:\n    max_attempts: 1\n")
    machine = FakeMachine(comes_back=False)
    assert accelerator.main(["--config", str(cfg), "--state", str(state)], machine) == 1
    assert read_state(state).state == FAILED  # type: ignore[union-attr]
    fine = FakeMachine(lost=False)
    (tmp_path / "b").mkdir()
    assert accelerator.main(["--config", str(config_file(tmp_path / "b")), "--state", str(tmp_path / "b/s")],
                            fine) == 0


def test_main_without_the_hailo_or_a_valid_configuration_changes_nothing(tmp_path: Path) -> None:
    machine = FakeMachine()
    assert accelerator.main(["--config", str(config_file(tmp_path, "mock"))], machine) == 0
    (tmp_path / "bad.yaml").write_text("detector: {recovery: {max_attempts: 0}}\n")
    assert accelerator.main(["--config", str(tmp_path / "bad.yaml")], machine) == 2
    assert machine.actions == []


# --- the app's side --------------------------------------------------------------------------------------


def test_the_client_rewrites_the_request_and_stops_asking_once_a_reboot_is_needed(tmp_path: Path) -> None:
    counts: list[str] = []
    request, state = tmp_path / "req", tmp_path / "state.json"
    client = RecoveryClient(RecoveryConfig(), counts.append, request, state, Seconds())
    assert client.request(3, "HailoRTDriverOperationFailedException: Failure in hailort driver ioctl")
    body = json.loads(request.read_text())
    assert body["open_failures"] == 3 and "ioctl" in body["error"] and client.requested_mono == 500.0
    write_state(state, RecoveryState(FAILED, 3, 3, "lost after 3 reload(s)", 1.0))
    assert not client.request(4, "again") and counts == ["accelerator:requested"]
    unwritable = RecoveryClient(RecoveryConfig(), counts.append, tmp_path / "missing" / "req", tmp_path / "s2",
                                Seconds())
    assert not unwritable.request(3, "x") and counts[-1] == "accelerator:request-failed"


class FailingOpen(MockDetector):
    def __init__(self) -> None:
        super().__init__(make_config().detector, lambda f: [])
        self.broken = True
        self.opens = 0

    def open(self) -> None:
        self.opens += 1
        if self.broken:
            raise RuntimeError("HailoRTDriverOperationFailedException: Failure in hailort driver ioctl")
        super().open()


def detector_stage(tmp_path: Path, mono: Seconds) -> tuple[DetectorStage, FailingOpen, Health, FakeClock]:
    clock = FakeClock()
    cfg = make_config(detector={"backend": "mock", "recovery": {"after_open_failures": 3}})
    health = Health(clock.seconds)
    client = RecoveryClient(cfg.detector.recovery, health.count, tmp_path / "req", tmp_path / "state.json", mono)
    det = FailingOpen()
    st = DetectorStage(det, cfg, FrameQueue(4), None, health, threading.Event(), clock,  # type: ignore[arg-type]
                       recovery=client)
    st.stop.wait = lambda t=None: clock.advance(t or 0) or False  # type: ignore[method-assign, func-returns-value]
    return st, det, health, clock


def step_until_opened(st: DetectorStage, clock: FakeClock, det: FailingOpen, opens: int) -> None:
    while det.opens < opens:
        st.step()
        clock.advance(0.5)


def test_the_detector_asks_after_the_configured_failures_shows_it_and_reopens_when_the_helper_answers(
        tmp_path: Path) -> None:
    mono = Seconds()
    st, det, health, clock = detector_stage(tmp_path, mono)
    step_until_opened(st, clock, det, 2)
    assert not (tmp_path / "req").exists()  # two failures: not yet
    step_until_opened(st, clock, det, 3)
    assert (tmp_path / "req").exists() and health.counters["accelerator:requested"] == 1
    # The helper starts a reload: readiness and the video say so.
    write_state(tmp_path / "state.json", RecoveryState("recovering", 1, 3, "ENXIO; reloading the driver", 501.0))
    st.step()
    assert health.has("accelerator:recovering") and health.has("detector")
    assert st.note == "AI ACCEL RECOVERING 1/3"
    snapshot = health.snapshot()["reasons"]["accelerator:recovering"]
    assert "attempt 1 of 3" in snapshot
    # The helper reports the device back: the detector opens at once, not after its 4 s backoff.
    det.broken = False
    write_state(tmp_path / "state.json", RecoveryState(RECOVERED, 1, 3, "reloaded at attempt 1", 502.0))
    clock.advance(1.0)
    st.step()
    st.step()
    assert det.opens == 4 and st.is_open
    assert not health.has("accelerator:recovering") and st.note == "" and st.open_failures == 0
    assert st.recovery is not None and st.recovery.requested_mono is None


def test_an_exhausted_helper_shows_failed_with_the_reboot_advice_and_is_not_asked_again(tmp_path: Path) -> None:
    mono = Seconds()
    st, det, health, clock = detector_stage(tmp_path, mono)
    write_state(tmp_path / "state.json", RecoveryState(FAILED, 3, 3, f"{LOST} after 3 reload(s); "
                                                       f"{accelerator.REBOOT_ADVICE}", 400.0))
    step_until_opened(st, clock, det, 5)
    st.step()
    assert health.has("accelerator:failed") and "reboot the Pi on the ground" in health.snapshot()["reasons"][
        "accelerator:failed"]
    assert not health.has("accelerator:recovering") and st.note == "AI ACCEL FAILED - REBOOT ON GROUND"
    assert not (tmp_path / "req").exists() and health.counters["accelerator:requested"] == 0


def test_the_video_header_names_the_accelerator_state_when_no_detector_ran() -> None:
    from swarm_payload import overlay  # noqa: PLC0415

    text = overlay.header_text(overlay.Header(7, 20.0, "none", note="AI ACCEL RECOVERING 1/3"), 0)
    assert "NO DETECTOR" in text and "AI ACCEL RECOVERING 1/3" in text


def test_the_recovery_settings_are_validated() -> None:
    from swarm_payload.config import ConfigError  # noqa: PLC0415

    assert make_config().detector.recovery == RecoveryConfig()
    custom = make_config(detector={"recovery": {"after_open_failures": 5, "max_attempts": 2, "backoff_s": 10}})
    assert custom.detector.recovery.after_open_failures == 5 and custom.detector.recovery.backoff_s == 10.0
    for bad in ({"max_attempts": 0}, {"after_open_failures": 0}, {"backoff_s": 60, "backoff_max_s": 30},
                {"max_busy": 0}, {"reboot": True}):
        with pytest.raises(ConfigError):
            make_config(detector={"recovery": bad})


def test_the_fixed_paths_agree_with_the_unit_files() -> None:
    deploy = Path(__file__).resolve().parent.parent / "deploy"
    path_unit = (deploy / "swarm-payload-accelerator.path").read_text()
    helper_unit = (deploy / "swarm-payload-accelerator.service").read_text()
    payload_unit = (deploy / "swarm-payload.service").read_text()
    assert f"PathModified={accelerator.REQUEST_PATH}" in path_unit
    assert f"RuntimeDirectory={accelerator.REQUEST_PATH.parent.name}\n" in payload_unit
    assert f"RuntimeDirectory={accelerator.STATE_PATH.parent.name}\n" in helper_unit
    assert "RuntimeDirectoryPreserve=yes" in helper_unit and "Before=swarm-payload.service" in helper_unit
    assert "python -m swarm_payload.accelerator" in helper_unit


def test_only_the_real_accelerator_gets_a_recovery_client() -> None:
    from swarm_payload.app import recovery_client  # noqa: PLC0415

    health = Health(FakeClock().seconds)
    hailo = {"backend": "hailo", "hailo": {"hef": "/opt/m/best.hef"}}
    assert recovery_client(make_config(), health) is None  # the mock detector
    assert isinstance(recovery_client(make_config(detector=hailo), health), RecoveryClient)
    assert recovery_client(make_config(detector={**hailo, "recovery": {"enabled": False}}), health) is None


# --- a long failure streak, the app and the helper together (review of release/2026-12-22) ----------------
#
# The path unit is replaced by a direct call: every request the app writes runs the helper at once, on the same
# clock. That is the worst case for the request rate (the real unit adds a start-up delay), so the counts below
# are upper bounds for the same streak. The helper's unit allows StartLimitBurst=30 starts per 300 s
# (deploy/swarm-payload-accelerator.service); past that systemd refuses to start it for the rest of the boot.
START_LIMIT_BURST, START_LIMIT_INTERVAL_S = 30, 300.0


class OpenFails(MockDetector):
    """A detector whose open raises `error` while `failing()` says so; every open's time is kept."""

    def __init__(self, error: Exception, failing: object, clock: FakeClock) -> None:
        super().__init__(make_config().detector, lambda f: [])
        self.error, self.failing, self.clock = error, failing, clock
        self.opens: list[float] = []

    def open(self) -> None:
        self.opens.append(self.clock.seconds())
        if self.failing():  # type: ignore[operator]
            raise self.error
        super().open()


class Streak:
    """The detector stage, its recovery client and the helper on a fake machine, one clock for all."""

    def __init__(self, tmp_path: Path, error: Exception, machine: FakeMachine,
                 failing: object = None) -> None:
        self.clock, self.machine = FakeClock(), machine
        self.cfg = make_config(detector={"backend": "mock", "recovery": {"after_open_failures": 3}})
        self.health = Health(self.clock.seconds)
        self.state_path = tmp_path / "state.json"
        self.client = RecoveryClient(self.cfg.detector.recovery, self.health.count, tmp_path / "req", self.state_path,
                                     self.clock.seconds)
        self.det = OpenFails(error, failing or (lambda: True), self.clock)
        self.st = DetectorStage(self.det, self.cfg, FrameQueue(4), None, self.health,  # type: ignore[arg-type]
                                threading.Event(), self.clock, recovery=self.client)
        self.st.stop.wait = self._wait  # type: ignore[method-assign]
        self.helper_runs: list[float] = []
        asked = self.client.request

        def request(open_failures: int, error: str) -> bool:
            written = asked(open_failures, error)
            if written:  # the path unit starts the helper
                self.helper_runs.append(self.clock.seconds())
                if len(self.helper_runs) > 200:  # far past any bound below: stop a request loop early
                    raise AssertionError(f"request loop: {self.worst_window()} helper starts in "
                                         f"{START_LIMIT_INTERVAL_S:g} s")
                Recoverer(self.cfg.detector.recovery, machine, self.state_path, self.clock.seconds).run()
            return written

        self.client.request = request  # type: ignore[method-assign]

    def _wait(self, timeout: float | None = None) -> bool:
        self.clock.advance(timeout or 0)
        return False

    def run_for(self, seconds: float) -> None:
        end = self.clock.seconds() + seconds
        while self.clock.seconds() < end and not self.st.is_open:
            before = self.clock.ns
            self.st.step()
            if self.clock.ns == before:
                self.clock.advance(0.01)  # an open that failed at once: the next step waits its backoff

    def worst_window(self) -> int:
        """The most helper starts within any START_LIMIT_INTERVAL_S."""
        runs = self.helper_runs
        return max((sum(1 for t in runs if s <= t < s + START_LIMIT_INTERVAL_S) for s in runs), default=0)

    def gaps(self) -> list[float]:
        return [round(b - a, 2) for a, b in zip(self.det.opens, self.det.opens[1:], strict=False)]


def test_a_bad_model_file_never_asks_for_a_reload_and_keeps_its_backoff(tmp_path: Path) -> None:
    """A model that cannot load is not the accelerator's fault: no request, no helper, the 30 s reopen cap."""
    from swarm_payload.hailo import ModelFileError  # noqa: PLC0415

    run = Streak(tmp_path, ModelFileError("/opt/m/best.hef has sha256 ab12, not the pinned cd34"),
                 FakeMachine(lost=False))
    run.run_for(3600.0)
    assert run.helper_runs == [] and not (tmp_path / "req").exists()
    assert run.health.counters["accelerator:requested"] == 0
    assert run.gaps()[-5:] == [30.0] * 5 and len(run.det.opens) < 130  # 1, 2, 4 ... 30 s: never a storm
    reasons = run.health.snapshot()["reasons"]
    assert "ModelFileError" in reasons["detector"] and "pinned" in reasons["detector"]
    assert "accelerator:recovering" not in reasons and "accelerator:failed" not in reasons
    assert run.st.note == ""


def test_an_open_failure_the_helper_finds_healthy_asks_once_and_says_so(tmp_path: Path) -> None:
    """The reviewer's loop: an open that fails for a reason the helper cannot see (HailoRT, the unit's
    DeviceAllow=) while /dev/hailo0 opens for root. One request per streak, the backoff kept, a clear reason."""
    error = RuntimeError("HailoRTException: Failure in hailort driver ioctl (EPERM)")
    run = Streak(tmp_path, error, FakeMachine(lost=False))
    run.run_for(3600.0)
    # One ask, then one per reask_after_s (300 s) while the same error goes on (second review, 2026-12-22).
    assert len(run.helper_runs) <= 1 + 3600 / RecoveryConfig().reask_after_s
    assert run.health.counters["accelerator:requested"] == len(run.helper_runs)
    assert run.worst_window() <= 2 <= START_LIMIT_BURST
    assert run.gaps()[-5:] == [30.0] * 5 and len(run.det.opens) < 130
    assert min(run.gaps()[3:]) >= 4.0  # no reopen at once on a `healthy` answer
    reasons = run.health.snapshot()["reasons"]
    assert reasons["detector"].startswith("detector open failing; accelerator healthy: ")
    assert "EPERM" in reasons["detector"]
    assert "accelerator:recovering" not in reasons and "accelerator:failed" not in reasons
    assert run.st.note == ""


def test_the_real_fault_still_asks_at_the_third_failed_open_and_reopens_at_once_when_recovered(
        tmp_path: Path) -> None:
    """r000288 (drone 1, 2026-12-21): ENXIO at every open until the driver is reloaded."""
    machine = FakeMachine(lost=True, comes_back=True)
    run = Streak(tmp_path, RuntimeError("HailoRTDriverOperationFailedException: Failure in hailort driver ioctl"),
                 machine, failing=lambda: machine.lost)
    run.run_for(60.0)
    assert run.st.is_open and len(run.det.opens) == 4
    assert run.helper_runs == [pytest.approx(run.det.opens[2])]  # at the 3rd failed open
    assert run.det.opens[3] - run.det.opens[2] <= accelerator_poll_s() + 0.05  # not after the 4 s backoff
    assert read_state(run.state_path).state == RECOVERED  # type: ignore[union-attr]


def test_a_device_that_never_comes_back_stays_under_the_start_limit_and_ends_failed(tmp_path: Path) -> None:
    machine = FakeMachine(lost=True, comes_back=False)
    run = Streak(tmp_path, RuntimeError("HailoRTDriverOperationFailedException: Failure in hailort driver ioctl"),
                 machine)
    run.run_for(3600.0)
    assert run.worst_window() <= START_LIMIT_BURST
    assert machine.actions.count("unload") == 3  # the bound: 3 reloads per boot
    assert run.health.has("accelerator:failed") and run.st.note == "AI ACCEL FAILED - REBOOT ON GROUND"
    assert run.gaps()[-5:] == [30.0] * 5
    # Reloads at the 3rd failed open, then after 30 and 60 s (WAITING in between); nothing asked once `failed`.
    assert run.helper_runs[-1] - run.helper_runs[0] < 300 and len(run.helper_runs) < 15


def test_a_recovered_answer_without_a_new_reload_is_not_a_reason_to_reopen_at_once(tmp_path: Path) -> None:
    """The helper keeps saying `recovered` after one reload worked. An open that fails later for another reason
    must not read that as a fresh reload (which would loop like `healthy` did)."""
    write_state(tmp_path / "state.json", RecoveryState(RECOVERED, 1, 3, "reloaded at attempt 1", 10.0))
    run = Streak(tmp_path, RuntimeError("HailoRTException: something else"), FakeMachine(lost=False))
    run.run_for(600.0)
    assert len(run.helper_runs) <= 2 and min(run.gaps()[3:]) >= 4.0  # the 2nd: the 300 s re-ask
    assert run.health.snapshot()["reasons"]["detector"].startswith("detector open failing; accelerator healthy")


def test_a_new_streak_asks_again(tmp_path: Path) -> None:
    """Settling on `healthy` lasts for one streak of failed opens only: after an open works, a new fault asks."""
    machine = FakeMachine(lost=False)
    broken = [True]
    run = Streak(tmp_path, RuntimeError("HailoRTException: x"), machine, failing=lambda: broken[0])
    run.run_for(120.0)
    assert len(run.helper_runs) == 1
    broken[0] = False
    run.run_for(60.0)
    assert run.st.is_open and not run.health.has("accelerator:recovering")
    run.st.close()
    broken[0] = True
    run.st.retry.failed()
    run.run_for(120.0)
    assert len(run.helper_runs) == 2


def accelerator_poll_s() -> float:
    from swarm_payload.pipeline import RECOVERY_POLL_S  # noqa: PLC0415

    return RECOVERY_POLL_S


# --- a driver held for good (BUSY never escalated before) --------------------------------------------------


def test_a_driver_held_through_max_busy_looks_ends_failed_and_names_the_holder(tmp_path: Path) -> None:
    machine, clock = FakeMachine(holders=1), Seconds()
    machine.holder_list = ["4242 (hailortcli)"]
    limit = RecoveryConfig().max_busy
    for n in range(1, limit):
        state = helper(tmp_path, machine, clock).run()
        assert state.state == "busy" and state.busy == n and "4242 (hailortcli)" in state.detail
        clock.t += 10.0
    state = helper(tmp_path, machine, clock).run()
    assert state.state == FAILED and "4242 (hailortcli)" in state.detail and accelerator.REBOOT_ADVICE in state.detail
    assert "unload" not in machine.actions and state.attempts == 0  # still never pulled from under it


def test_a_busy_spell_that_ends_starts_the_count_again(tmp_path: Path) -> None:
    machine, clock = FakeMachine(holders=1), Seconds()
    for _ in range(RecoveryConfig().max_busy - 1):
        helper(tmp_path, machine, clock).run()
    machine.holders_n = 0
    machine.lost = False
    assert helper(tmp_path, machine, clock).run().state == "healthy"
    machine.holders_n, machine.lost = 1, True
    state = helper(tmp_path, machine, clock).run()
    assert state.state == "busy" and state.busy == 1


def test_an_unknown_holder_is_said_to_be_unknown(tmp_path: Path) -> None:
    machine, clock = FakeMachine(holders=1), Seconds()
    machine.holder_list = None
    state = helper(tmp_path, machine, clock, max_busy=1).run()
    assert state.state == FAILED and "holder unknown" in state.detail


def test_a_version_1_state_without_the_busy_count_still_parses() -> None:
    raw = json.dumps({"version": 1, "state": "busy", "attempts": 0, "max_attempts": 3, "detail": "x",
                      "updated_mono": 1.0, "next_attempt_mono": None}).encode()
    assert RecoveryState.parse(raw).busy == 0


def test_linux_system_names_the_processes_holding_the_device(tmp_path: Path) -> None:
    fd = tmp_path / "proc/4242/fd"
    fd.mkdir(parents=True)
    (fd / "7").symlink_to("/dev/hailo0")
    (fd / "8").symlink_to("/dev/null")
    (tmp_path / "proc/4242/comm").write_text("python3\n")
    other = tmp_path / "proc/77/fd"
    other.mkdir(parents=True)
    (other / "1").symlink_to("/dev/null")
    (tmp_path / "proc/self").mkdir()
    system = accelerator.LinuxSystem(tmp_path)
    assert system.holder_names() == ["4242 (python3)"]
    other.chmod(0)  # another user's process, as the helper sees it without CAP_SYS_PTRACE
    try:
        if not os.access(other, os.R_OK):  # not when the tests run as root
            assert system.holder_names() == ["4242 (python3)"]
            (fd / "7").unlink()
            assert system.holder_names() is None  # nothing found, and one process could not be read
    finally:
        other.chmod(0o755)


def test_which_open_errors_may_ask_for_a_reload() -> None:
    from swarm_payload.hailo import ModelFileError  # noqa: PLC0415

    assert accelerator.device_suspect(RuntimeError("HailoRTDriverOperationFailedException: driver ioctl"))
    assert accelerator.device_suspect(OSError(6, "No such device or address", "/dev/hailo0"))
    assert accelerator.device_suspect(FileNotFoundError(2, "No such file or directory", "/dev/hailo0"))
    assert not accelerator.device_suspect(FileNotFoundError("HEF not found: /opt/m/best.hef"))
    assert not accelerator.device_suspect(ModelFileError("the HEF has 3 classes but the labels are 4"))
    assert not accelerator.device_suspect(ImportError("No module named 'hailo_platform'"))


# --- second review of fix/hailo-loop-1222 -----------------------------------------------------------------


def test_after_a_healthy_answer_a_different_error_asks_again(tmp_path: Path) -> None:
    """Settled on an error the helper could not see (the device in use by a tool), then the device really drops:
    the new kind of error must ask, or the drone stays blind until a reboot."""
    machine = FakeMachine(lost=False, comes_back=True)
    broken = [True]
    run = Streak(tmp_path, RuntimeError("HailoRTOutOfPhysicalDevicesException: device in use"), machine,
                 failing=lambda: broken[0])
    run.run_for(120.0)
    assert len(run.helper_runs) == 1 and run.client.settled
    machine.lost = True  # the device drops: ENXIO at the app's open from now on
    run.det.error = OSError(errno.ENXIO, "No such device or address", "/dev/hailo0")
    broken[0] = False  # it opens again as soon as the reload made it come back ...

    def failing() -> bool:
        return machine.lost

    run.det.failing = failing
    run.run_for(120.0)
    assert len(run.helper_runs) == 2 and "unload" in machine.actions  # asked again, and reloaded
    assert run.st.is_open


def test_the_same_error_after_a_healthy_answer_is_asked_about_again_only_after_a_long_quiet_spell(
        tmp_path: Path) -> None:
    run = Streak(tmp_path, RuntimeError("HailoRTException: something the helper cannot see"),
                 FakeMachine(lost=False))
    run.run_for(3600.0)
    every = RecoveryConfig().reask_after_s
    assert every == 300.0
    assert 2 <= len(run.helper_runs) <= 1 + 3600 / every  # one ask, then one per quiet spell
    assert run.worst_window() <= 2  # far under the 30 starts per 300 s
    assert run.gaps()[-5:] == [30.0] * 5  # the backoff is never reset by a `healthy` answer


def test_a_request_written_during_a_reload_still_reopens_at_once_on_its_recovered(tmp_path: Path) -> None:
    """The helper writes `recovering` with the new attempt count before it reloads. A failed open in that window
    asks again; the `recovered` that follows is that very reload and must reopen at once, not settle."""
    counts: list[str] = []
    clock = Seconds()
    state = tmp_path / "state.json"
    client = RecoveryClient(RecoveryConfig(), counts.append, tmp_path / "req", state, clock)
    assert client.request(3, "ENXIO")
    clock.t += 1.0
    write_state(state, RecoveryState("recovering", 1, 3, "ENXIO; reloading the driver", clock.t))
    clock.t += 1.0
    assert client.request(4, "ENXIO")  # the 4th failed open, mid-reload
    clock.t += 1.0
    write_state(state, RecoveryState(RECOVERED, 1, 3, "reloaded at attempt 1", clock.t))
    assert client.answer(read_state(state)) == accelerator.REOPEN and not client.settled
    # Also a first request that lands mid-reload (no request outstanding): that reload is still news.
    fresh = RecoveryClient(RecoveryConfig(), counts.append, tmp_path / "req2", state, clock)
    write_state(state, RecoveryState("recovering", 2, 3, "ENXIO; reloading the driver", clock.t))
    clock.t += 1.0
    assert fresh.request(3, "ENXIO")
    clock.t += 1.0
    write_state(state, RecoveryState(RECOVERED, 2, 3, "reloaded at attempt 2", clock.t))
    assert fresh.answer(read_state(state)) == accelerator.REOPEN
