"""`python -m swarm_payload --config /etc/swarm-payload/config.yaml` (or `--check` to validate only).

Exit status: 0 after a clean stop (SIGTERM, Ctrl-C), 1 when a worker would not stop or the camera could
not be closed (a wedged event loop: systemd restarts the service, Restart=on-failure), 2 for a bad
configuration or token, or picamera2 not installed (systemd does not restart on 2:
RestartPreventExitStatus). An absent camera is not an exit: the service runs degraded and retries.
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import threading
from pathlib import Path

from . import logs
from .app import App
from .cameras import CameraSelectionError, camera_infos, select_camera
from .config import ConfigError, load
from .node import load_token

DEFAULT_CONFIG = Path("/etc/swarm-payload/config.yaml")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="swarm-payload", description="Onboard target detector (API v2 app)")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--check", action="store_true", help="validate the configuration and token, then exit")
    args = parser.parse_args(argv)
    try:
        cfg = load(args.config)
        token = load_token(cfg.node.token_file)
    except (ConfigError, ValueError) as error:
        print(f"swarm-payload: {error}", file=sys.stderr)
        return 2
    logs.setup(cfg.log_level)
    if cfg.camera.backend == "picamera2":
        # A camera that is absent, ambiguous or not the configured one is not fatal: exit 2 is never
        # restarted (RestartPreventExitStatus=2), so a camera late at boot or reseated would leave the
        # drone without detection for the whole flight. The camera worker re-selects at every open and
        # retries with backoff, readiness degraded with the reason. Only a missing picamera2 (an
        # installation fault no retry can fix) stops the service.
        try:
            num = select_camera(camera_infos(), cfg.camera)
        except ImportError as error:
            logs.log(logging.getLogger("swarm_payload"), logging.ERROR, "camera-selection-failed", error=str(error))
            return 2
        except CameraSelectionError as error:
            logs.log(logging.getLogger("swarm_payload"), logging.WARNING, "camera-not-ready", error=str(error),
                     action="running degraded; the camera worker keeps retrying")
            if args.check:
                print(f"swarm-payload: warning: {error} (the service will run degraded and retry)", file=sys.stderr)
        else:
            logs.log(logging.getLogger("swarm_payload"), logging.INFO, "camera-selected", num=num,
                     sensor_id=cfg.camera.sensor_id, sensor_model=cfg.camera.sensor_model)
    if args.check:
        logs.log(logging.getLogger("swarm_payload"), logging.INFO, "config-ok", path=str(args.config))
        return 0
    app = App(cfg, token=token)
    signal.signal(signal.SIGTERM, lambda *_: app.stop.set())
    signal.signal(signal.SIGINT, lambda *_: app.stop.set())
    if app.run():
        return 0
    main_thread = threading.main_thread()
    stuck = [t.name for t in threading.enumerate() if t.is_alive() and not t.daemon and t is not main_thread]
    if stuck:
        # A worker still stuck in a driver call is a non-daemon thread, and the interpreter joins those
        # before it exits: returning would hang the stop until systemd's TimeoutStopSec kill. Exit now;
        # the devices are released by the kernel with the process.
        logs.log(logging.getLogger("swarm_payload"), logging.ERROR, "exit-with-stuck-workers", workers=stuck,
                 status=1)
        logging.shutdown()
        sys.stderr.flush()
        os._exit(1)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
