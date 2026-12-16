"""deploy/host-setup.sh under bash with a stubbed package database (tests/deploy_stubs.py): the check mode
changes nothing, --apply installs only what is missing at the pinned Hailo version and holds the Hailo
packages, and another HailoRT version is never replaced."""

from __future__ import annotations

from pathlib import Path

from deploy_stubs import Pi


def held(pi: Pi) -> list[str]:
    path = pi.state / "held"
    return sorted(path.read_text().split()) if path.exists() else []


def hailo_device(pi: Pi) -> None:
    (pi.root / "dev").mkdir()
    (pi.root / "dev" / "hailo0").touch()


def test_the_check_reports_what_is_missing_and_changes_nothing(tmp_path: Path) -> None:
    pi = Pi(tmp_path)
    done = pi.run("host-setup.sh", "--video", STUB_UID="1000")  # no root needed to look
    assert done.returncode == 1
    assert "ok    python3-hailort 4.23.0-1" in done.stdout
    assert "FAIL  ffmpeg is not installed (sudo deploy/host-setup.sh --apply --video)" in done.stdout
    assert "FAIL  python3-hailort is not held" in done.stdout and "FAIL  hailort is not held" in done.stdout
    assert "FAIL  /dev/hailo0 is missing" in done.stdout
    assert pi.calls("apt-get") == [] and held(pi) == []
    assert not any("hold " in call for call in pi.calls("apt-mark"))


def test_apply_installs_only_what_is_missing_and_holds_every_hailo_package(tmp_path: Path) -> None:
    pi = Pi(tmp_path)
    hailo_device(pi)
    pi.package("python3-hailort", None)
    done = pi.run("host-setup.sh", "--apply", "--video")
    assert done.returncode == 0, done.stdout + done.stderr
    assert pi.calls("apt-get") == [
        "apt-get update -q -o Acquire::Queue-Mode=access -o Acquire::http::Timeout=20 -o Acquire::Retries=5",
        "apt-get install -y --no-install-recommends --no-upgrade -o Acquire::Queue-Mode=access "
        "-o Acquire::http::Timeout=20 -o Acquire::Retries=5 python3-hailort=4.23.0-1 ffmpeg"]
    assert held(pi) == ["hailort", "hailort-test-driver", "python3-hailort"]  # whatever Hailo's the Pi carries
    assert "host-setup: everything is in place" in done.stdout
    # Again: nothing to install, nothing to hold.
    pi.log.unlink()
    again = pi.run("host-setup.sh", "--apply", "--video")
    assert again.returncode == 0 and pi.calls("apt-get") == []
    assert not any("hold " in call for call in pi.calls("apt-mark"))


def test_without_video_ffmpeg_is_neither_wanted_nor_installed(tmp_path: Path) -> None:
    pi = Pi(tmp_path)
    hailo_device(pi)
    done = pi.run("host-setup.sh", "--apply")
    assert done.returncode == 0 and pi.calls("apt-get") == [] and "ffmpeg" not in done.stdout


def test_another_hailort_version_is_never_replaced(tmp_path: Path) -> None:
    pi = Pi(tmp_path)
    pi.package("python3-hailort", "4.20.0-1")
    done = pi.run("host-setup.sh", "--apply")
    assert done.returncode == 1 and "python3-hailort is 4.20.0-1, swarm-payload needs 4.23.0-1" in done.stderr
    assert pi.calls("apt-get") == [] and held(pi) == []


def test_apply_needs_root_and_the_right_machine(tmp_path: Path) -> None:
    pi = Pi(tmp_path)
    assert "--apply needs root" in pi.run("host-setup.sh", "--apply", STUB_UID="1000").stderr
    assert "expected aarch64" in pi.run("host-setup.sh", STUB_ARCH="x86_64").stderr
    assert "unknown option" in pi.run("host-setup.sh", "--upgrade-everything").stderr
    assert pi.calls("apt-get") == []
