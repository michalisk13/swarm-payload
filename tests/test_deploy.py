"""The systemd unit's ordering on the node: the node is a template unit (swarm-orchestrator@.service),
so the order is written per Pi into a drop-in naming the enabled instance, never as a dependency."""

from __future__ import annotations

import subprocess
from pathlib import Path

DEPLOY = Path(__file__).resolve().parent.parent / "deploy"


def unit_lines() -> list[str]:
    return [line.strip() for line in (DEPLOY / "swarm-payload.service").read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")]


def test_the_unit_never_names_a_node_unit_that_does_not_exist_nor_requires_the_node() -> None:
    lines = unit_lines()
    assert not [x for x in lines if "swarm-orchestrator.service" in x]  # the old no-op ordering
    assert not [x for x in lines if x.startswith(("Requires=", "Wants=", "BindsTo=", "Requisite="))]


def run(systemd: Path) -> str:
    return subprocess.run(["bash", str(DEPLOY / "node-order.sh"), str(systemd)], check=True,
                          capture_output=True, text=True).stdout


def test_the_drop_in_orders_after_the_enabled_node_instance(tmp_path: Path) -> None:
    wants = tmp_path / "multi-user.target.wants"
    wants.mkdir()
    (wants / "swarm-orchestrator@2.service").symlink_to("/etc/systemd/system/swarm-orchestrator@.service")
    (wants / "swarm-orchestrator@evil;rm.service").touch()  # not a sysid: never written into a unit
    run(tmp_path)
    dropin = (tmp_path / "swarm-payload.service.d" / "10-after-node.conf").read_text()
    assert "[Unit]" in dropin and "After=swarm-orchestrator@2.service" in dropin
    assert "evil" not in dropin and "Requires" not in dropin.replace("never Requires", "")
    (wants / "swarm-orchestrator@2.service").unlink()
    run(tmp_path)  # the node was removed: the ordering goes with it
    assert not (tmp_path / "swarm-payload.service.d").exists()


def test_the_installer_pins_hailort_and_installs_the_ordering() -> None:
    text = (DEPLOY / "install.sh").read_text()
    assert "HAILORT_PIN=4.23.0-1" in text and "node-order.sh" in text
    assert "python -m swarm.api.clients --file" in text
    subprocess.run(["bash", "-n", str(DEPLOY / "install.sh")], check=True)


def test_the_unit_runs_in_the_apps_slice_and_does_not_pin_onto_the_vio_cores() -> None:
    """The node pins no cores (swarm-orchestrator@.service: Slice=swarm-node.slice, CPUQuota=150%); the VIO
    units pin to cores 2-3. The old unit claimed the node held 0-1 and pinned the payload onto 2-3."""
    lines = unit_lines()
    assert "Slice=swarm-apps.slice" in lines
    assert not [x for x in lines if x.startswith(("CPUAffinity=", "AllowedCPUs="))]
    assert "CPUQuota=180%" in lines and "MemoryMax=768M" in lines
    assert "pins there" not in (DEPLOY / "swarm-payload.service").read_text()


def test_the_installer_never_enables_a_service_whose_check_failed() -> None:
    text = (DEPLOY / "install.sh").read_text()
    assert 'if [ "$ENABLE" -eq 1 ] && [ "$CHECK_OK" -ne 1 ]; then' in text
    assert text.index("\"$CHECK_OK\" -ne 1") < text.index("systemctl enable swarm-payload.service")


def apps_slice(systemd: Path, lib: Path) -> None:
    subprocess.run(["bash", str(DEPLOY / "apps-slice.sh"), str(systemd), str(lib)], check=True, capture_output=True)


def test_the_apps_slice_is_installed_when_the_node_has_none(tmp_path: Path) -> None:
    """On a node branch without swarm-apps.slice (merge/flight-build-vio) systemd would create an empty slice
    at the default CPUWeight 100, level with the node and the VIO; the payload ships the node's own file."""
    systemd, lib = tmp_path / "etc", tmp_path / "lib"
    apps_slice(systemd, lib)
    text = (systemd / "swarm-apps.slice").read_text()
    slice_lines = text[text.index("[Slice]"):].split()
    # The node's values (swarm-orchestrator integ/apiv2-on-db14b24f deployment/swarm-apps.slice).
    assert slice_lines == ["[Slice]", "CPUWeight=10", "IOWeight=10", "TasksMax=2048"]
    assert text == (DEPLOY / "swarm-apps.slice").read_text()


def test_the_nodes_own_apps_slice_is_never_replaced(tmp_path: Path) -> None:
    systemd, lib = tmp_path / "etc", tmp_path / "lib"
    systemd.mkdir()
    (systemd / "swarm-apps.slice").write_text("[Slice]\nCPUWeight=10\n# the node's newer file\n")
    apps_slice(systemd, lib)
    assert "newer" in (systemd / "swarm-apps.slice").read_text()
    lib.mkdir()
    (lib / "swarm-apps.slice").write_text("[Slice]\nCPUWeight=10\n")
    (systemd / "swarm-apps.slice").unlink()
    apps_slice(systemd, lib)
    assert not (systemd / "swarm-apps.slice").exists()


def test_the_installer_installs_the_apps_slice_before_reloading_systemd() -> None:
    text = (DEPLOY / "install.sh").read_text()
    assert text.index('deploy/apps-slice.sh"') < text.index("systemctl daemon-reload")
