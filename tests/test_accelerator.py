"""The AI accelerator's recovery (accelerator.py): the root helper's decisions on a fake machine, its real
sysfs and command plumbing on a scratch root, the state file, and the app's side in the detector stage.

The scenario is drone 1's of 2026-12-21: /dev/hailo0 fails every open with ENXIO ("Device disconnected while
opening device") until the driver is unloaded, the device removed from the PCIe bus, the port rescanned and the
driver loaded again. That sequence is what brought the real device back; here it is only replayed on fakes.
"""

from __future__ import annotations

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

    def probe(self) -> str | None:
        self.actions.append("probe")
        if not self.present:
            return "ENOENT: No such file or directory"
        return LOST if self.lost else None

    def holders(self) -> int | None:
        return self.holders_n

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
                {"reboot": True}):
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
