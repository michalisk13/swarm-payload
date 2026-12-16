"""The systemd unit and its drop-ins. Ordering on the node: the node is a template unit
(swarm-orchestrator@.service), so the order is written per Pi into a drop-in naming the enabled instance,
never as a dependency. Network: the unit allows loopback only, and deploy/net-allow.sh adds exactly the
addresses it is given. The installer as a whole is tests/test_install.py."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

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


# -- the network sandbox ---------------------------------------------------------------------------------


def test_the_unit_itself_reaches_loopback_only() -> None:
    lines = unit_lines()
    assert [x for x in lines if x.startswith("IPAddress")] == ["IPAddressDeny=any", "IPAddressAllow=localhost"]
    assert "RestrictAddressFamilies=AF_UNIX AF_INET AF_INET6 AF_NETLINK" in lines
    assert "NoNewPrivileges=yes" in lines and "CapabilityBoundingSet=" in lines and "User=swarm-payload" in lines


def net_allow(systemd: Path, lines: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["bash", str(DEPLOY / "net-allow.sh"), str(systemd)], input=lines, capture_output=True,
                          text=True, check=False)


def dropin_settings(systemd: Path) -> list[str]:
    text = (systemd / "swarm-payload.service.d" / "20-network.conf").read_text()
    return [line for line in text.splitlines() if line and not line.startswith("#")]


def test_the_network_drop_in_allows_exactly_the_addresses_given(tmp_path: Path) -> None:
    camera = "192.168.144.25\tcamera\n192.168.144.25\tgimbal\n"
    assert net_allow(tmp_path, camera).returncode == 0
    # The camera's stream and its gimbal port are one host: one line, a single address, no network range.
    assert dropin_settings(tmp_path) == ["[Service]", "IPAddressAllow=192.168.144.25"]
    assert net_allow(tmp_path, camera + "192.168.144.30\tvideo\n").returncode == 0
    assert dropin_settings(tmp_path) == ["[Service]", "IPAddressAllow=192.168.144.25", "IPAddressAllow=192.168.144.30",
                                         "TasksMax=128"]
    again = net_allow(tmp_path, camera + "192.168.144.30\tvideo\n")
    assert "unchanged" in again.stdout
    # Video off again: the ground station goes, and with nothing to allow the drop-in goes too.
    assert net_allow(tmp_path, camera).returncode == 0
    assert dropin_settings(tmp_path) == ["[Service]", "IPAddressAllow=192.168.144.25"]
    assert net_allow(tmp_path, "").returncode == 0
    assert not (tmp_path / "swarm-payload.service.d").exists()


@pytest.mark.parametrize("lines", [
    "192.168.144.0/24\tcamera\n",  # a network, not a host
    "any\tcamera\n", "camera.local\tcamera\n", "192.168.144.256\tcamera\n",
    "192.168.144.25\tcamera\nIPAddressAllow=any\n",  # a line that would be a unit setting
    "192.168.144.25\tanything\n", "192.168.144.25\tcamera\textra\n", "192.168.144.25\n",
])
def test_anything_but_a_single_ipv4_host_with_a_known_role_writes_nothing(tmp_path: Path, lines: str) -> None:
    assert net_allow(tmp_path, "192.168.144.25\tcamera\n").returncode == 0
    before = dropin_settings(tmp_path)
    done = net_allow(tmp_path, lines)
    assert done.returncode == 1 and "nothing written" in done.stderr
    assert dropin_settings(tmp_path) == before
    assert sorted(p.name for p in (tmp_path / "swarm-payload.service.d").iterdir()) == ["20-network.conf"]


def test_the_deploy_scripts_parse_and_document_their_options() -> None:
    for name in ("install.sh", "host-setup.sh", "net-allow.sh", "node-order.sh", "apps-slice.sh", "gimbal.sh"):
        subprocess.run(["bash", "-n", str(DEPLOY / name)], check=True)
    usage = subprocess.run(["bash", str(DEPLOY / "install.sh"), "--help"], capture_output=True, text=True, check=True)
    for option in ("--camera siyi-a8", "--replace-config", "--video IP[:PORT]", "--no-video", "--enable", "--start",
                   "status"):
        assert option in usage.stdout
    usage = subprocess.run(["bash", str(DEPLOY / "host-setup.sh"), "--help"], capture_output=True, text=True,
                           check=True)
    assert "--apply" in usage.stdout and "--video" in usage.stdout and "4.23.0-1" in usage.stdout
