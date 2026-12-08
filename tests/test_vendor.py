from __future__ import annotations

import hashlib
import re
from pathlib import Path

from swarm_payload._vendor import swarm_apps_v2
from swarm_payload.node import PINNED_API_VERSION

VENDOR = Path(swarm_apps_v2.__file__).parent


def test_the_vendored_client_is_the_pinned_version_byte_for_byte() -> None:
    assert swarm_apps_v2.API_VERSION == PINNED_API_VERSION == "2.0.0-beta.2"
    recorded = re.search(r"sha256 \| `([0-9a-f]{64})`", (VENDOR / "VENDORED.md").read_text())
    assert recorded is not None
    assert hashlib.sha256((VENDOR / "swarm_apps_v2.py").read_bytes()).hexdigest() == recorded.group(1)
