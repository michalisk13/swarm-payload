"""Launch the app for the swarm repo's app conformance check (`python -m swarm.apps.appcheck`).

appcheck substitutes `{url}` and `{token_file}`; this writes a config around them (synthetic camera,
mock detector) and runs the real entry point, so the check judges exactly what runs on a drone.

    python -m swarm.apps.appcheck --app payload --subject landing_pad.v1:red --camera-id front \
        --camera-pitch 0 -- python tests/appcheck_launch.py {url} {token_file}
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import yaml

from swarm_payload.__main__ import main

if __name__ == "__main__":
    url, token_file = sys.argv[1], sys.argv[2]
    Path(token_file).chmod(0o600)
    config = {
        "node": {"url": url, "token_file": str(Path(token_file).resolve())},
        "camera": {"backend": "synthetic", "camera_id": "front", "width": 640, "height": 480, "fps": 10},
        "detector": {"backend": "mock", "mock": {"label": "target"}},
        "reports": {"subjects": {"target": "red"}, "min_interval_s": 1.0},
        "status": {"path": None},
    }
    with tempfile.TemporaryDirectory(prefix="swarm-payload-appcheck-") as tmp:
        path = Path(tmp) / "config.yaml"
        path.write_text(yaml.safe_dump(config))
        raise SystemExit(main(["--config", str(path)]))
