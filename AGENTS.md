# Engineering guide (swarm-payload)

This repository is the onboard payload software of the swarm drones (Raspberry Pi 5). Phase 1 is a
target detector that reports through the swarm node's local API v2. It mirrors the swarm repo's guide.

- **The app measures and reports; the swarm decides; the drone's own gateway flies.** This code publishes
  only to the node's loopback API v2 with its `app` token. It never opens the flight-controller port or
  any serial device, never sends a flight command, and opens no network listener. Do not add any of these.
  The one device it commands is its own camera, and only when the configuration says so: the SIYI gimbal's
  mode and pitch (`gimbal.py`, README "Gimbal ownership"; owner's task of 2026-12-15, wording of this
  sentence still to be confirmed by the owner). The unit's sandbox allows the camera's address and, on the
  demo drone, the video ground station, and nothing else beyond loopback.
- Keep the layers separate: frame sources, detectors, report mapping, the API v2 boundary, supervision.
  Backends are swapped behind the typed Protocols in `model.py`; prefer small typed interfaces and
  explicit dependencies (clocks are injected). Preserve unrelated changes.
- The vendored API v2 client (`src/swarm_payload/_vendor/swarm_apps_v2.py`) is generated upstream and
  pinned: replace it whole from the swarm repo (and update `VENDORED.md` and the version test), never
  edit it. Use existing report kinds as specified; an API need that a kind cannot express is written
  up as an API gap, not worked around.
- Validate inputs (config, frames, detections, node answers) before side effects. Bound queues,
  retries, rates and anything written to disk; keep a free-space floor. Count every drop; never
  silently truncate. Repeated requests are safe (same Idempotency-Key and body); document restart
  behaviour.
- Use monotonic time for local deadlines. Keep source (capture) time, receipt time and freshness apart.
  Never extrapolate a pose: no pose at the capture time means skip and count.
- Catch expected exceptions at the owning boundary and log structured context. A detector or camera
  fault degrades readiness; it never crashes the pipeline. Supervise workers, expose degraded
  readiness, release the camera and the accelerator on partial startup and on shutdown.
- A network address is not authentication: the bearer token file must be private to the service.
  Defaults stay local (127.0.0.1); the service runs unprivileged with only the camera and /dev/hailo0.
- Add focused comments for non-obvious invariants, protocol constraints and tradeoffs; don't restate code.
- Add regression tests that assert observable outcomes, with controlled clocks, isolated temp dirs and
  ephemeral ports. Exercise the real HTTP client against the swarm repo's conformance node; cover loss,
  duplicates, expiry and recovery as applicable.
- Run (Python 3.13, e.g. in `dev/Dockerfile`): `python -m pytest`, `ruff check .`, `mypy`. For
  deployment changes, run `bash -n deploy/install.sh` and `systemd-analyze verify` where available.
  Document compatibility changes and report what was verified and what was not.
