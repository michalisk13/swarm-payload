"""`python -m swarm_payload.doctor --config FILE [--json]`: is this Pi ready to run the service?

Read-only: it changes nothing on the Pi, the camera, the gimbal or the node (`deploy/install.sh status`
runs it as the service's user). One line per check:

    ok    camera     rtsp://192.168.144.25:8554/main.264 answers DESCRIBE 200
    FAIL  gimbal     mode is follow, wanted fpv (the service sets it at start)

| Check | What it proves |
|---|---|
| config | the file loads (every key and range) |
| token | the node token file exists and is not readable by others (its content is never read here) |
| camera | rtsp: the camera answers an RTSP DESCRIBE for the configured path (no stream is started) |
| gimbal | with a `gimbal:` section: the SDK answers, the mode is the wanted one; the attitude as read |
| hailo | `/dev/hailo0` is there (detector.backend: hailo) |
| accel | the accelerator's recovery helper is installed, and what its last run found (accelerator.py) |
| model | the `.hef` exists and its sha256 is the pinned one |
| node | the node's loopback API answers HTTP (the unauthenticated `/healthz`) |
| video | off, or on with its target and `ffmpeg` on the PATH |
| sandbox | the unit's network drop-in allows exactly the addresses the configuration names |
| service | the running service's own status file: ready or its reasons, and how old the file is |

Run outside the unit, this process is not inside the unit's network sandbox: `sandbox` compares the drop-in
with the configuration instead. Exit status: 0 no check failed, 1 at least one failed, 2 the configuration
does not load. Every network wait is bounded (2 s per probe by default).
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import shutil
import socket
import stat
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from .accelerator import FAILED, HEALTHY, RECOVERED, STATE_PATH, read_state
from .config import Config, ConfigError, load
from .provision import ProvisionError, allowed_addresses
from .siyi import SiyiClient, SiyiError

OK, FAIL, WARN, OFF = "ok", "FAIL", "warn", "off"
PROBE_TIMEOUT_S = 2.0
HAILO_DEVICE = Path("/dev/hailo0")
SYSTEMD_DIR = Path("/etc/systemd/system")
NETWORK_DROPIN = "swarm-payload.service.d/20-network.conf"
ACCELERATOR_UNITS = ("swarm-payload-accelerator.service", "swarm-payload-accelerator.path")
MAX_HEF_BYTES = 512 * 1024 * 1024  # a bound on what is hashed; the model in use is about 5 MB


@dataclass(frozen=True)
class Check:
    name: str
    state: str  # ok | FAIL | warn | off
    detail: str


def check_token(cfg: Config) -> Check:
    path = cfg.node.token_file
    try:
        info = path.stat()
    except OSError as error:
        return Check("token", FAIL, f"{path}: {error.strerror} (README \"Identity with the node\")")
    if info.st_mode & stat.S_IROTH:
        return Check("token", FAIL, f"{path} is readable by others (chmod 640, root:swarm-payload)")
    if info.st_size == 0:
        return Check("token", FAIL, f"{path} is empty")
    return Check("token", OK, f"{path} present, mode {stat.S_IMODE(info.st_mode):o} (content not read)")


def rtsp_describe(url: str, timeout_s: float) -> int:
    """The status of an RTSP DESCRIBE for `url` (no SETUP or PLAY: no stream is started). Raises OSError."""
    parts = urlsplit(url)
    host, port = parts.hostname or "", parts.port or 554
    with socket.create_connection((host, port), timeout=timeout_s) as sock:
        sock.settimeout(timeout_s)
        sock.sendall(f"DESCRIBE {url} RTSP/1.0\r\nCSeq: 1\r\nAccept: application/sdp\r\n\r\n".encode())
        line = sock.makefile("rb").readline(256).decode("ascii", "replace").split()
    if len(line) < 2 or not line[0].startswith("RTSP/") or not line[1].isdecimal():
        raise OSError("the answer is not RTSP")
    return int(line[1])


def check_camera(cfg: Config, timeout_s: float) -> Check:
    rtsp = cfg.camera.rtsp
    if cfg.camera.backend != "rtsp" or rtsp is None:
        return Check("camera", OFF, f"backend {cfg.camera.backend}: not probed here")
    parts = urlsplit(rtsp.url)
    if parts.username is not None or parts.password is not None:
        return Check("camera", WARN, f"{rtsp.safe_url}: has credentials, not probed (they are never sent from here)")
    try:
        status = rtsp_describe(rtsp.url, timeout_s)
    except OSError as error:
        return Check("camera", FAIL, f"{rtsp.url}: {error}")
    if status != 200:
        return Check("camera", FAIL, f"{rtsp.url} answers DESCRIBE {status}")
    return Check("camera", OK, f"{rtsp.url} answers DESCRIBE 200")


def check_gimbal(cfg: Config, connect: Callable[[], SiyiClient] | None = None) -> Check:
    g = cfg.gimbal
    if g is None:
        return Check("gimbal", OFF, "no gimbal section: the service leaves the gimbal alone")
    wanted = f"wanted {g.mode} {g.pitch_deg:g} deg"
    if g.tilt.dynamic:
        # The service moves the pitch with what the node asks for: only the mode and the range can be judged here.
        wanted = (f"wanted {g.mode}, pitch following the node within {g.tilt.min_pitch_deg:g}.."
                  f"{g.tilt.max_pitch_deg:g} deg (start {g.pitch_deg:g})")
    elif g.tilt.inactive:
        wanted += f" (the pitch does not follow the node: {g.tilt.inactive})"
    try:
        client = connect() if connect is not None else SiyiClient.open(
            g.host, g.port, bind=g.bind, timeout_s=g.timeout_s, retries=g.retries)
        with client:
            mode = client.gimbal_mode().name
            att = client.attitude()
    except SiyiError as error:
        return Check("gimbal", FAIL, f"{g.host}:{g.port}: {error} ({wanted})")
    reading = f"reads pitch {att.pitch_deg:+.1f} yaw {att.yaw_deg:+.1f} roll {att.roll_deg:+.1f}"
    if mode != g.mode:
        return Check("gimbal", FAIL, f"mode is {mode}, {wanted} (the service sets it at start); {reading}")
    note = " (fpv: the reading is against the horizon, the wanted pitch against the airframe)" if mode == "fpv" else ""
    return Check("gimbal", OK, f"mode {mode}, {wanted}; {reading}{note}")


def check_hailo(cfg: Config, device: Path = HAILO_DEVICE) -> Check:
    if cfg.detector.backend != "hailo":
        return Check("hailo", OFF, f"detector backend {cfg.detector.backend}")
    try:
        info = device.stat()
    except OSError as error:
        return Check("hailo", FAIL, f"{device}: {error.strerror} (the Hailo-8 or its driver is missing)")
    if not stat.S_ISCHR(info.st_mode):
        return Check("hailo", FAIL, f"{device} is not a character device")
    return Check("hailo", OK, f"{device} present")


def check_model(cfg: Config) -> Check:
    if cfg.detector.backend != "hailo":
        return Check("model", OFF, f"detector backend {cfg.detector.backend}")
    hef, pin = cfg.detector.hailo.hef, cfg.detector.hailo.hef_sha256
    digest = hashlib.sha256()
    try:
        if hef.stat().st_size > MAX_HEF_BYTES:
            return Check("model", FAIL, f"{hef}: larger than {MAX_HEF_BYTES} bytes, not hashed")
        with hef.open("rb") as stream:
            while chunk := stream.read(1 << 20):
                digest.update(chunk)
    except OSError as error:
        return Check("model", FAIL, f"{hef}: {error.strerror}")
    found = digest.hexdigest()
    if pin is None:
        return Check("model", WARN, f"{hef} sha256 {found}: not pinned (set detector.hailo.hef_sha256)")
    if found != pin:
        return Check("model", FAIL, f"{hef} sha256 {found}, the configuration pins {pin}")
    return Check("model", OK, f"{hef} sha256 {found[:16]}... is the pinned one")


def check_node(cfg: Config, timeout_s: float) -> Check:
    parts = urlsplit(cfg.node.url)
    host, port = parts.hostname or "127.0.0.1", parts.port or 80
    connection = http.client.HTTPConnection(host, port, timeout=timeout_s)
    try:
        connection.request("GET", "/healthz")  # the node's readiness probe: no token is sent from here
        status = connection.getresponse().status
    except (OSError, http.client.HTTPException) as error:
        return Check("node", FAIL, f"{cfg.node.url}: {type(error).__name__}: {error}")
    finally:
        connection.close()
    return Check("node", OK, f"{cfg.node.url} answers HTTP ({status} on /healthz); the token is checked by the service")


def check_video(cfg: Config, which: Callable[[str], str | None] = shutil.which) -> Check:
    video = cfg.video_out
    if not video.enabled:
        return Check("video", OFF, "video_out.enabled: false (only a drone with a video link turns it on)")
    target = {"udp": f"udp://{video.udp_target}", "rtsp": video.url, "file": str(video.path)}[video.sink]
    what = f"on: {target}, {video.width}x{video.height} {video.fps} fps {video.bitrate_kbps} kbit/s"
    if which("ffmpeg") is None:
        return Check("video", FAIL, f"{what}; ffmpeg is not on the PATH (deploy/host-setup.sh --video)")
    return Check("video", OK, what)


def dropin_addresses(text: str) -> list[str]:
    """Every address on the drop-in's IPAddressAllow= lines, in order."""
    found: list[str] = []
    for line in text.splitlines():
        key, sep, value = line.strip().partition("=")
        if sep and key == "IPAddressAllow":
            found.extend(value.split())
    return found


def check_sandbox(cfg: Config, systemd_dir: Path = SYSTEMD_DIR) -> Check:
    try:
        needed = sorted({address for address, _ in allowed_addresses(cfg)})
    except ProvisionError as error:
        return Check("sandbox", FAIL, str(error))
    path = systemd_dir / NETWORK_DROPIN
    try:
        allowed = sorted(set(dropin_addresses(path.read_text())))
    except FileNotFoundError:
        allowed = []
    except OSError as error:
        return Check("sandbox", FAIL, f"{path}: {error.strerror}")
    if allowed != needed:
        return Check("sandbox", FAIL, f"{path} allows {allowed or 'nothing'}, the configuration needs "
                                      f"{needed or 'nothing'}: re-run deploy/install.sh")
    return Check("sandbox", OK, f"the unit allows loopback and {', '.join(needed) if needed else 'nothing else'}")


def check_accelerator(cfg: Config, systemd_dir: Path = SYSTEMD_DIR, state_path: Path = STATE_PATH) -> Check:
    if cfg.detector.backend != "hailo":
        return Check("accel", OFF, f"detector.backend: {cfg.detector.backend}")
    if not cfg.detector.recovery.enabled:
        return Check("accel", WARN, "detector.recovery.enabled: false: a lost Hailo stays lost until a reboot")
    missing = [unit for unit in ACCELERATOR_UNITS if not (systemd_dir / unit).exists()]
    if missing:
        return Check("accel", FAIL, f"{', '.join(missing)} not installed: re-run deploy/install.sh")
    try:
        state = read_state(state_path)
    except ValueError as error:
        return Check("accel", FAIL, f"{state_path}: {error}")
    if state is None:
        return Check("accel", WARN, f"{state_path}: the helper has not run in this boot")
    what = f"{state.state}, {state.attempts} of {state.max_attempts} reload(s) used: {state.detail}"
    if state.state == FAILED:
        return Check("accel", FAIL, what)
    return Check("accel", OK if state.state in (HEALTHY, RECOVERED) else WARN, what)


def check_service(cfg: Config, now: Callable[[], float] = time.time) -> Check:
    path = cfg.status.path
    if path is None:
        return Check("service", OFF, "status.path is off")
    try:
        age_s = now() - path.stat().st_mtime
        snap: Any = json.loads(path.read_bytes()[:65536])
    except FileNotFoundError:
        return Check("service", WARN, f"{path}: no status file (the service is not running)")
    except (OSError, ValueError) as error:
        return Check("service", FAIL, f"{path}: {error}")
    if not isinstance(snap, dict):
        return Check("service", FAIL, f"{path}: not a status object")
    if snap.get("stopped") or age_s > 3 * cfg.status.interval_s + 5:
        return Check("service", WARN, f"{path} is {age_s:.0f} s old: the service is not running")
    gimbal = snap.get("gimbal")
    extra = f"; gimbal {gimbal.get('state')}" if isinstance(gimbal, dict) else ""
    tilt = snap.get("tilt")
    if isinstance(tilt, dict):
        extra += (f"; tilt {tilt.get('pitch_deg')} deg " + (f"held ({tilt.get('held')})" if tilt.get("held")
                  else f"following the node ({tilt.get('node_state')})"))
        if isinstance(gimbal, dict) and isinstance(gimbal.get("pitch_measured_deg"), int | float):
            extra += f", gimbal reads {gimbal['pitch_measured_deg']:+.1f}"
    if snap.get("ready"):
        return Check("service", OK, f"ready{extra}")
    reasons = snap.get("reasons")
    listed = ", ".join(sorted(reasons)) if isinstance(reasons, dict) else "unknown"
    return Check("service", FAIL, f"not ready: {listed}{extra}")


def run_checks(cfg: Config, *, timeout_s: float = PROBE_TIMEOUT_S, systemd_dir: Path = SYSTEMD_DIR,
               hailo_device: Path = HAILO_DEVICE) -> list[Check]:
    return [
        check_token(cfg), check_camera(cfg, timeout_s), check_gimbal(cfg), check_hailo(cfg, hailo_device),
        check_accelerator(cfg, systemd_dir), check_model(cfg), check_node(cfg, timeout_s), check_video(cfg),
        check_sandbox(cfg, systemd_dir), check_service(cfg),
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m swarm_payload.doctor",
                                     description="Read-only readiness checks for the installed service")
    parser.add_argument("--config", type=Path, default=Path("/etc/swarm-payload/config.yaml"))
    parser.add_argument("--json", action="store_true", help="one JSON object instead of lines")
    parser.add_argument("--systemd-dir", type=Path, default=SYSTEMD_DIR, help="where the unit's drop-ins are")
    parser.add_argument("--timeout", type=float, default=PROBE_TIMEOUT_S, help="seconds per network probe (0.1..10)")
    args = parser.parse_args(argv)
    if not 0.1 <= args.timeout <= 10:
        print("swarm-payload doctor: --timeout must be within 0.1..10", file=sys.stderr)
        return 2
    try:
        cfg = load(args.config)
    except ConfigError as error:
        if args.json:
            print(json.dumps({"ok": False, "checks": [asdict(Check("config", FAIL, str(error)))]}))
        else:
            print(f"{FAIL:<5} {'config':<8} {error}")
        return 2
    checks = [Check("config", OK, f"{args.config} loads"),
              *run_checks(cfg, timeout_s=args.timeout, systemd_dir=args.systemd_dir)]
    failed = [c for c in checks if c.state == FAIL]
    if args.json:
        print(json.dumps({"ok": not failed, "checks": [asdict(c) for c in checks]}, indent=2))
    else:
        for c in checks:
            print(f"{c.state:<5} {c.name:<8} {c.detail}")
        print(f"swarm-payload doctor: {len(failed)} failed of {len(checks)}" if failed
              else f"swarm-payload doctor: all {len(checks)} checks passed or are off")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
