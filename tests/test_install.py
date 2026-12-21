"""deploy/install.sh, run for real under bash against a scratch root with stubbed system commands
(tests/deploy_stubs.py): options are refused before anything changes, the two drone set-ups come out as
documented, a second run changes nothing, and `status` is read-only."""

from __future__ import annotations

from pathlib import Path

import pytest
from deploy_stubs import DEPLOY, Pi

from swarm_payload.config import load

TEMPLATE = (DEPLOY / "config.siyi_a8.yaml").read_text()


def allowed(pi: Pi) -> list[str]:
    return [line.split("=")[1] for line in pi.dropin.read_text().splitlines() if line.startswith("IPAddressAllow=")]


@pytest.mark.parametrize("args, message", [
    (["--video", "ground.local"], "not IP[:PORT]"),
    (["--video", "192.168.144.30:80"], "not IP[:PORT]"),
    (["--video", "192.168.144.255"], "not IP[:PORT]"),
    (["--video", "192.168.144.30:5600;reboot"], "not IP[:PORT]"),
    (["--video"], "needs the ground station"),
    (["--camera", "gopro"], "only camera configuration shipped is siyi-a8"),
    (["--camera", "siyi-a8", "--video", "192.168.144.30", "--no-video"], "together"),
    (["--replace-config"], "needs --camera"),
    (["--frobnicate"], "unknown option"),
    (["status", "--start"], "status takes no options"),
    (["--video", "192.168.144.30"], "say which camera"),
])
def test_a_bad_option_is_refused_before_anything_is_changed(tmp_path: Path, args: list[str], message: str) -> None:
    pi = Pi(tmp_path)
    done = pi.run("install.sh", *args)
    assert done.returncode == 1 and message in done.stderr
    assert not (pi.root / "opt").exists() and not pi.etc.exists() and not pi.systemd.exists()
    assert pi.calls("useradd") == [] and pi.calls("pip") == [] and pi.calls("systemctl") == []


def test_the_wrong_machine_or_a_missing_package_is_refused_before_anything_is_changed(tmp_path: Path) -> None:
    pi = Pi(tmp_path)
    assert "expected aarch64" in pi.run("install.sh", STUB_ARCH="x86_64").stderr
    assert "run as root" in pi.run("install.sh", STUB_UID="1000").stderr
    pi.package("python3-hailort", "4.22.0-1")
    assert "this release needs 4.23.0-1" in pi.run("install.sh").stderr
    pi.package("python3-hailort", "4.23.0-1")
    # ffmpeg is asked for only where video is turned on, and the message names the script that installs it.
    done = pi.run("install.sh", "--camera", "siyi-a8", "--video", "192.168.144.30")
    assert done.returncode == 1
    assert "missing packages: ffmpeg (sudo deploy/host-setup.sh --apply --video)" in done.stderr
    assert not (pi.root / "opt").exists() and not pi.etc.exists()


def test_a_drone_without_the_video_link_gets_the_camera_and_nothing_else(tmp_path: Path) -> None:
    pi = Pi(tmp_path, token=True)
    done = pi.run("install.sh", "--camera", "siyi-a8", "--start")
    assert done.returncode == 0, done.stdout + done.stderr
    assert pi.config.read_text() == TEMPLATE
    cfg = load(pi.config)
    assert not cfg.video_out.enabled and cfg.gimbal is not None
    assert (cfg.gimbal.mode, cfg.gimbal.pitch_deg) == ("follow", -35) and cfg.guidance.enabled
    assert allowed(pi) == ["192.168.144.25"] and "TasksMax" not in pi.dropin.read_text()
    unit = (pi.systemd / "swarm-payload.service").read_text()
    assert "IPAddressDeny=any" in unit and "IPAddressAllow=localhost" in unit
    assert pi.calls("systemctl") == [
        "systemctl daemon-reload",
        "systemctl enable swarm-payload.service swarm-payload-accelerator.service swarm-payload-accelerator.path",
        "systemctl start swarm-payload-accelerator.path", "systemctl restart swarm-payload.service"]
    # The accelerator's recovery helper is installed beside the service, byte for byte (README "AI accelerator
    # recovery"); the request file it watches is in the service's own runtime directory.
    for name in ("swarm-payload-accelerator.service", "swarm-payload-accelerator.path"):
        assert (pi.systemd / name).read_bytes() == (DEPLOY / name).read_bytes()
    assert "PathModified=/run/swarm-payload/accelerator-recover.request" in (
        pi.systemd / "swarm-payload-accelerator.path").read_text()
    assert "dpkg -s ffmpeg" not in pi.calls("dpkg")
    assert "network        loopback, 192.168.144.25 (camera), 192.168.144.25 (gimbal); nothing else" in done.stdout
    assert "check          passed" in done.stdout and "service        enabled and restarted" in done.stdout
    assert "WARNING: no /dev/hailo0" in done.stdout  # said, not fatal: the detector retries


def test_drone_1_gets_video_to_the_ground_station_and_that_one_address_more(tmp_path: Path) -> None:
    pi = Pi(tmp_path, token=True)
    pi.package("ffmpeg", "8:7.1.1")
    done = pi.run("install.sh", "--camera", "siyi-a8", "--video", "192.168.144.30:5600", "--start")
    assert done.returncode == 0, done.stdout + done.stderr
    cfg = load(pi.config)
    assert cfg.video_out.enabled and (cfg.video_out.sink, cfg.video_out.udp_target) == ("udp", "192.168.144.30:5600")
    assert allowed(pi) == ["192.168.144.25", "192.168.144.30"] and "TasksMax=128" in pi.dropin.read_text()
    assert "192.168.144.30 (video)" in done.stdout
    assert "systemctl restart swarm-payload.service" in pi.calls("systemctl")
    # The only lines that differ from the shipped file are the two the option names.
    changed = [new for old, new in zip(TEMPLATE.splitlines(), pi.config.read_text().splitlines(), strict=True)
               if old != new]
    assert [line.split("#")[0].strip() for line in changed] == ["enabled: true"]


def test_a_second_run_with_the_same_options_changes_nothing(tmp_path: Path) -> None:
    pi = Pi(tmp_path, token=True)
    pi.package("ffmpeg", "8:7.1.1")
    args = ["--camera", "siyi-a8", "--replace-config", "--video", "192.168.144.30:5700", "--enable"]
    assert pi.run("install.sh", *args).returncode == 0
    config, dropin = pi.config.read_text(), pi.dropin.read_text()
    stamp = pi.dropin.stat().st_mtime_ns
    done = pi.run("install.sh", *args)
    assert done.returncode == 0, done.stdout + done.stderr
    assert pi.config.read_text() == config and pi.dropin.read_text() == dropin
    assert pi.dropin.stat().st_mtime_ns == stamp and "net-allow: unchanged" in done.stdout
    assert sorted(p.name for p in pi.etc.iterdir()) == ["config.yaml", "token"]  # nothing moved aside
    assert "config.yaml unchanged" in done.stdout


def test_an_existing_configuration_is_kept_unless_replacing_is_asked_for(tmp_path: Path) -> None:
    pi = Pi(tmp_path, token=True)
    assert pi.run("install.sh").returncode == 0  # the example configuration
    example = pi.config.read_text()
    assert example == (DEPLOY / "config.example.yaml").read_text() and not pi.dropin.exists()
    kept = pi.run("install.sh", "--camera", "siyi-a8")
    assert kept.returncode == 0 and pi.config.read_text() == example and "exists and is kept" in kept.stdout
    replaced = pi.run("install.sh", "--camera", "siyi-a8", "--replace-config")
    assert replaced.returncode == 0 and pi.config.read_text() == TEMPLATE
    backups = [p for p in pi.etc.iterdir() if p.name.startswith("config.yaml.before-")]
    assert len(backups) == 1 and backups[0].read_text() == example
    assert allowed(pi) == ["192.168.144.25"]


def test_no_video_takes_the_ground_station_out_again(tmp_path: Path) -> None:
    pi = Pi(tmp_path, token=True)
    pi.package("ffmpeg", "8:7.1.1")
    assert pi.run("install.sh", "--camera", "siyi-a8", "--video", "192.168.144.30").returncode == 0
    assert allowed(pi) == ["192.168.144.25", "192.168.144.30"]
    assert pi.run("install.sh", "--no-video").returncode == 0
    assert allowed(pi) == ["192.168.144.25"] and pi.config.read_text() == TEMPLATE


def test_without_a_token_nothing_is_enabled_or_started(tmp_path: Path) -> None:
    pi = Pi(tmp_path)
    done = pi.run("install.sh", "--camera", "siyi-a8", "--start")
    assert done.returncode == 1 and "not enabling or starting" in done.stderr
    assert "python -m swarm.api.clients --file" in done.stdout and "--id payload --scope app" in done.stdout
    assert pi.calls("systemctl") == ["systemctl daemon-reload"]
    assert allowed(pi) == ["192.168.144.25"]  # installed and sandboxed, just not started


def test_a_configuration_that_does_not_load_is_never_enabled_and_the_network_is_left_alone(tmp_path: Path) -> None:
    pi = Pi(tmp_path, token=True)
    assert pi.run("install.sh", "--camera", "siyi-a8").returncode == 0
    before = pi.dropin.read_text()
    pi.config.write_text(pi.config.read_text().replace("mode: follow", "mode: spin"))
    done = pi.run("install.sh", "--start")
    assert done.returncode == 1 and "the network drop-in is left as it was" in done.stdout
    assert pi.dropin.read_text() == before and "systemctl enable swarm-payload.service" not in pi.calls("systemctl")


def test_status_changes_nothing_and_reports_each_check(tmp_path: Path) -> None:
    pi = Pi(tmp_path, token=True)
    assert pi.run("install.sh", "--camera", "siyi-a8").returncode == 0
    pi.log.unlink()
    snapshot = {p: p.read_bytes() for p in pi.root.rglob("*") if p.is_file() and "venv" not in p.parts}
    done = pi.run("install.sh", "status")
    out = done.stdout
    assert "ok    hailort  python3-hailort 4.23.0-1" in out and "warn  hold" in out and "ok    unit" in out
    names = [line.split()[1] for line in out.splitlines() if line.split()[0] in ("ok", "FAIL", "warn", "off")]
    assert names == ["hailort", "hold", "unit", "unit", "unit", "config", "token", "camera", "gimbal", "hailo",
                     "accel", "model", "node", "video", "sandbox", "service"]
    assert "ok    unit     swarm-payload-accelerator.path; enabled: enabled" in out
    # The helper has never run on a laptop: no state, said as a warning (the boot check writes it on a Pi).
    assert "warn  accel    /run/swarm-payload-accelerator/state.json: the helper has not run in this boot" in out
    assert "ok    sandbox  the unit allows loopback and 192.168.144.25" in out
    assert "off   video" in out
    assert done.returncode == 1  # no camera, gimbal, Hailo or node on a laptop: the checks say so
    assert {p: p.read_bytes() for p in pi.root.rglob("*") if p.is_file() and "venv" not in p.parts} == snapshot
    assert [c.split()[1] for c in pi.calls("systemctl")] == ["is-enabled", "is-active", "is-enabled", "is-enabled"]
    assert pi.calls("useradd") == [] and pi.calls("pip") == []


def node_config(pi: Pi, name: str, port: object) -> None:
    folder = pi.root / "opt" / "swarm-orchestrator" / "config"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(f"api:\n  host: 127.0.0.1\n  port: {port}\n")


def test_the_app_is_pointed_at_this_drones_own_node_port(tmp_path: Path) -> None:
    pi = Pi(tmp_path)
    node_config(pi, "node-3.yaml", 5003)
    assert pi.run("install.sh", "--camera", "siyi-a8").returncode == 0
    assert load(pi.config).node.url == "http://127.0.0.1:5003"
    # Only that value changed, and a second run (even a replacing one) moves nothing aside.
    assert pi.config.read_text() == TEMPLATE.replace("http://127.0.0.1:5000", "http://127.0.0.1:5003", 1)
    again = pi.run("install.sh", "--camera", "siyi-a8", "--replace-config")
    assert again.returncode == 0 and list(pi.etc.glob("config.yaml.before-*")) == []
    assert load(pi.config).node.url == "http://127.0.0.1:5003"


@pytest.mark.parametrize("ports", [["none"], [5001, 5002]])
def test_a_node_port_that_is_not_clear_leaves_the_configuration_alone_and_says_so(tmp_path: Path,
                                                                                  ports: list[object]) -> None:
    pi = Pi(tmp_path)
    for index, port in enumerate(ports, 1):
        node_config(pi, f"node-{index}.yaml", port)
    done = pi.run("install.sh", "--camera", "siyi-a8")
    assert done.returncode == 0 and load(pi.config).node.url == "http://127.0.0.1:5000"
    assert "node.url" in done.stdout


def model(folder: Path, hef: bytes = b"weights") -> Path:
    folder.mkdir()
    (folder / "best.hef").write_bytes(hef)
    (folder / "metadata.yaml").write_text("names: {0: red}\n")
    (folder / "nms_config.json").write_text("{}")
    return folder


def test_a_model_that_is_not_the_pinned_one_is_refused_before_anything_is_changed(tmp_path: Path) -> None:
    pi = Pi(tmp_path)
    folder = model(tmp_path / "targets_rgb_640")
    for args, message in ((["--camera", "siyi-a8", "--model", str(folder)], "not the model"),
                          (["--camera", "siyi-a8", "--model", str(tmp_path / "nowhere")], "no best.hef"),
                          (["--model"], "needs the folder")):
        done = pi.run("install.sh", *args)
        assert done.returncode == 1 and message in done.stderr, done.stderr
    assert not (pi.root / "opt" / "swarm-payload").exists() and not pi.config.exists()


def test_the_pinned_model_is_copied_where_the_configuration_looks_for_it(tmp_path: Path) -> None:
    pi = Pi(tmp_path)
    folder = model(tmp_path / "targets_rgb_640")
    # The real file is not in the repository: a sha256sum that answers with the pinned value stands in for it.
    pinned = load(DEPLOY / "config.siyi_a8.yaml").detector.hailo.hef_sha256
    stub = pi.bin / "sha256sum"
    stub.write_text(f'#!/bin/bash\necho "{pinned}  $1"\n')
    stub.chmod(0o755)
    done = pi.run("install.sh", "--camera", "siyi-a8", "--model", f"{folder}/")
    assert done.returncode == 0, done.stdout + done.stderr
    there = pi.root / "opt" / "swarm-payload" / "models" / "targets_rgb_640"
    assert sorted(p.name for p in there.iterdir()) == ["best.hef", "metadata.yaml", "nms_config.json"]


def test_the_app_is_not_built_inside_the_checkout(tmp_path: Path) -> None:
    pi = Pi(tmp_path)
    assert pi.run("install.sh", "--camera", "siyi-a8").returncode == 0
    built = [line.split()[-1] for line in pi.calls("pip") if "--force-reinstall" in line]
    assert len(built) == 1 and Path(built[0]) != DEPLOY.parent and not Path(built[0]).exists()
