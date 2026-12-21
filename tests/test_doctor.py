"""doctor.py: each read-only check against something real on loopback (a TCP server that speaks one RTSP
line, the scripted gimbal, the scripted node, files in a temp dir), and the command's lines and status."""

from __future__ import annotations

import hashlib
import json
import os
import socket
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from conftest import ScriptedNode, make_config
from test_siyi import FakeCamera, Gimbal, Handler, camera_factory  # noqa: F401  (camera_factory is a fixture)

from swarm_payload import doctor
from swarm_payload.config import Config
from swarm_payload.doctor import FAIL, OFF, OK, WARN


class RtspServer:
    """Answers the first request line on each connection with one RTSP status line; records the requests."""

    def __init__(self, status: str = "RTSP/1.0 200 OK") -> None:
        self.status, self.requests = status, []
        self._sock = socket.socket()
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(4)
        self.port: int = self._sock.getsockname()[1]
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        while True:
            try:
                conn, _ = self._sock.accept()
            except OSError:
                return
            with conn:
                self.requests.append(conn.recv(1024).decode())
                conn.sendall(f"{self.status}\r\nCSeq: 1\r\n\r\n".encode())

    def close(self) -> None:
        self._sock.close()


@pytest.fixture
def rtsp() -> Iterator[RtspServer]:
    server = RtspServer()
    yield server
    server.close()


def camera_config(port: int, **more: Any) -> Config:
    return make_config(camera={"backend": "rtsp", "rtsp": {"url": f"rtsp://127.0.0.1:{port}/main.264",
                                                           "latency_ms": 240, "latency_sigma_ms": 25}}, **more)


def test_the_camera_check_asks_for_the_configured_path_and_starts_no_stream(rtsp: RtspServer) -> None:
    check = doctor.check_camera(camera_config(rtsp.port), 1.0)
    assert check.state == OK and "DESCRIBE 200" in check.detail
    assert rtsp.requests[0].startswith(f"DESCRIBE rtsp://127.0.0.1:{rtsp.port}/main.264 RTSP/1.0\r\n")
    assert "SETUP" not in rtsp.requests[0] and "PLAY" not in rtsp.requests[0]


def test_a_wrong_path_an_unreachable_camera_and_another_backend_are_told_apart(rtsp: RtspServer) -> None:
    rtsp.status = "RTSP/1.0 404 Not Found"  # what the A8 answers for /video1
    assert "DESCRIBE 404" in doctor.check_camera(camera_config(rtsp.port), 1.0).detail
    closed = socket.socket()
    closed.bind(("127.0.0.1", 0))
    port = closed.getsockname()[1]
    closed.close()
    started = time.monotonic()
    assert doctor.check_camera(camera_config(port), 0.5).state == FAIL
    assert time.monotonic() - started < 2.0  # bounded
    assert doctor.check_camera(make_config(), 1.0).state == OFF


def test_credentials_in_the_url_are_never_sent_or_printed() -> None:
    cfg = make_config(camera={"backend": "rtsp", "rtsp": {"url": "rtsp://user:secret@127.0.0.1:9/x", "latency_ms": 1,
                                                          "latency_sigma_ms": 1}})
    check = doctor.check_camera(cfg, 0.2)
    assert check.state == WARN and "secret" not in check.detail


def gimbal_config(camera: FakeCamera, mode: str = "fpv") -> Config:
    return make_config(gimbal={"mode": mode, "pitch_deg": 0, "host": "127.0.0.1", "port": camera.port,
                               "bind": "127.0.0.1", "timeout_s": 0.1, "retries": 0})


def test_the_gimbal_check_reads_and_never_writes(camera_factory: Callable[[Handler], FakeCamera]) -> None:  # noqa: F811
    gimbal = Gimbal()  # follow mode
    camera = camera_factory(gimbal)
    wrong = doctor.check_gimbal(gimbal_config(camera))
    assert wrong.state == FAIL and "mode is follow, wanted fpv" in wrong.detail
    right = doctor.check_gimbal(gimbal_config(camera, "follow"))
    assert right.state == OK and "reads pitch +0.0" in right.detail
    assert {f.cmd for f in camera.requests} == {0x19, 0x0D}  # mode and attitude reads only
    assert gimbal.mode == 1
    silent = camera_factory(lambda frame, index: [])
    assert "no reply" in doctor.check_gimbal(gimbal_config(silent)).detail
    assert doctor.check_gimbal(make_config()).state == OFF


def test_the_hailo_and_model_checks(tmp_path: Path) -> None:
    hef = tmp_path / "best.hef"
    hef.write_bytes(b"model bytes")
    digest = hashlib.sha256(b"model bytes").hexdigest()

    def cfg(**hailo: Any) -> Config:
        return make_config(detector={"backend": "hailo", "hailo": {"hef": str(hef), **hailo}})

    assert doctor.check_model(cfg(hef_sha256=digest)).state == OK
    wrong = doctor.check_model(cfg(hef_sha256="0" * 64))
    assert wrong.state == FAIL and digest in wrong.detail
    assert doctor.check_model(cfg()).state == WARN  # not pinned
    hef.unlink()
    assert doctor.check_model(cfg(hef_sha256=digest)).state == FAIL
    assert doctor.check_model(make_config()).state == OFF
    assert doctor.check_hailo(cfg(), tmp_path / "hailo0").state == FAIL
    assert doctor.check_hailo(cfg(), Path("/dev/null")).state == OK  # a character device
    (tmp_path / "hailo0").write_text("")
    assert "not a character device" in doctor.check_hailo(cfg(), tmp_path / "hailo0").detail


def test_the_node_check_needs_only_an_http_answer_and_sends_no_token(node: ScriptedNode) -> None:
    check = doctor.check_node(make_config(node={"url": node.url}), 1.0)
    assert check.state == OK
    call = node.calls("GET", "/healthz")[0]
    assert "Authorization" not in call["headers"]
    assert doctor.check_node(make_config(node={"url": "http://127.0.0.1:9"}), 0.5).state == FAIL


def test_the_token_check_looks_at_the_file_not_into_it(tmp_path: Path) -> None:
    token = tmp_path / "token"
    cfg = make_config(node={"token_file": str(token)})
    assert doctor.check_token(cfg).state == FAIL
    token.write_text("not-a-real-token")
    os.chmod(token, 0o644)
    assert "readable by others" in doctor.check_token(cfg).detail
    os.chmod(token, 0o640)
    check = doctor.check_token(cfg)
    assert check.state == OK and "not-a-real-token" not in check.detail


def test_the_video_check_says_off_or_the_target_and_wants_ffmpeg() -> None:
    assert doctor.check_video(make_config()).state == OFF
    on = make_config(video_out={"enabled": True, "sink": "udp", "udp_target": "192.168.144.30:5600"})
    found = doctor.check_video(on, lambda name: "/usr/bin/ffmpeg")
    assert found.state == OK and "udp://192.168.144.30:5600" in found.detail
    assert "ffmpeg is not on the PATH" in doctor.check_video(on, lambda name: None).detail


def test_the_sandbox_check_compares_the_drop_in_with_the_configuration(tmp_path: Path) -> None:
    cfg = make_config(camera={"backend": "rtsp", "rtsp": {"url": "rtsp://192.168.144.25:8554/main.264",
                                                          "latency_ms": 240, "latency_sigma_ms": 25}},
                      video_out={"enabled": True, "sink": "udp", "udp_target": "192.168.144.30:5600"})
    missing = doctor.check_sandbox(cfg, tmp_path)
    assert missing.state == FAIL and "allows nothing" in missing.detail and "192.168.144.25" in missing.detail
    dropin = tmp_path / doctor.NETWORK_DROPIN
    dropin.parent.mkdir()
    dropin.write_text("[Service]\n# camera\nIPAddressAllow=192.168.144.25\nIPAddressAllow=192.168.144.30\n")
    assert doctor.check_sandbox(cfg, tmp_path).state == OK
    # One address too many is as wrong as one too few: the unit must allow exactly what is configured.
    dropin.write_text("[Service]\nIPAddressAllow=192.168.144.25 192.168.144.30\nIPAddressAllow=192.168.144.11\n")
    assert doctor.check_sandbox(cfg, tmp_path).state == FAIL
    assert doctor.check_sandbox(make_config(), tmp_path / "none").state == OK  # loopback only, no drop-in


def test_the_service_check_reads_the_status_file_and_its_age(tmp_path: Path) -> None:
    path = tmp_path / "status.json"
    cfg = make_config(status={"path": str(path), "interval_s": 2})
    assert doctor.check_service(cfg).state == WARN  # no file: not running
    path.write_text(json.dumps({"ready": True, "reasons": {}, "gimbal": {"state": "confirmed"}}))
    ready = doctor.check_service(cfg)
    assert ready.state == OK and "gimbal confirmed" in ready.detail
    path.write_text(json.dumps({"ready": False, "reasons": {"gimbal": "x", "starting:gimbal": ""},
                                "gimbal": {"state": "starting"}}))
    not_ready = doctor.check_service(cfg)
    assert not_ready.state == FAIL and "gimbal, starting:gimbal" in not_ready.detail
    assert doctor.check_service(cfg, now=lambda: time.time() + 60).state == WARN  # a stale file
    assert doctor.check_service(make_config()).state == OFF


def test_the_command_prints_one_line_a_check_and_fails_when_one_does(
        tmp_path: Path, node: ScriptedNode, rtsp: RtspServer, capsys: pytest.CaptureFixture[str]) -> None:
    token = tmp_path / "token"
    token.write_text("not-a-real-token")
    os.chmod(token, 0o640)
    config = tmp_path / "config.yaml"
    config.write_text(
        f"node: {{url: '{node.url}', token_file: {token}}}\n"
        f"camera: {{backend: rtsp, rtsp: {{url: 'rtsp://127.0.0.1:{rtsp.port}/main.264', latency_ms: 240, "
        f"latency_sigma_ms: 25}}}}\n"
        f"reports: {{subjects: {{red: red}}}}\nstatus: {{path: {tmp_path / 'status.json'}}}\n")
    assert doctor.main(["--config", str(config), "--systemd-dir", str(tmp_path), "--timeout", "1"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[1] for line in lines[:-1]] == [
        "config", "token", "camera", "gimbal", "hailo", "accel", "model", "node", "video", "sandbox", "service"]
    assert lines[-1] == "swarm-payload doctor: all 11 checks passed or are off"
    rtsp.status = "RTSP/1.0 404 Not Found"
    assert doctor.main(["--config", str(config), "--systemd-dir", str(tmp_path), "--json"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["ok"] is False
    assert [c["name"] for c in result["checks"] if c["state"] == FAIL] == ["camera"]
    config.write_text("reports: {}\n")
    assert doctor.main(["--config", str(config)]) == 2
    assert capsys.readouterr().out.startswith("FAIL  config")
