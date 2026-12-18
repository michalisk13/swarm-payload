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

## Tests, simulations and scope (owner rules, 2026-12-18)

Tests and simulations must never give a wrong impression or a wrong conclusion. Flight decisions rest on them.

1. **Measured inputs.** Model inputs are measured values with their source (flight run, bench log, datasheet and page). A value that was not measured is marked *assumed*, with its realistic range and the reason for it.
2. **Realistic first, bad end labelled.** The main runs use the likely values and decide whether something works. A separate, labelled run at the bad end of the realistic range (not an absurd value) shows the risk; it does not block by itself. Report both. Exception: for safety-critical behaviour (separation, flight authority and the command gateway, locking onto the wrong object, failsafes), a failure at the bad end goes to the owner as an explicit decision; it is never accepted silently. Avoid both wrong impressions: an over-optimistic pass, and a design rejected by absurd worst cases.
3. **No tuning to pass.** Never adjust a model, noise value, threshold or scenario so that your own code passes. A failing test means fixing the code or reporting the failure. Every changed test expectation has its reason in the commit message.
4. **Say where it was shown.** Every claim names its evidence: unit test, simulator, SITL, replay of real data, or real flight. Only real data or a real flight counts as *proven*; everything else is *simulated, not proven*. A replay of real data proves only what it replays (detection, estimation, decisions on recorded inputs); closed-loop behaviour (how the drone moves in response) is proven only in flight.
5. **List what is not modelled** and how it could change the conclusion (for example gimbal timing, wind, the real height reference, SD stalls, radio loss).
6. **Worst case and failure rate**, not only the mean or the nominal run. The orchestrator's fault-run verdict rule is unchanged: FAIL below its fault floor, PASS (DEGRADED) above it but under a normal stage rule.
7. **Observable outcomes.** Tests assert what the drone does, what is sent, and what the operator sees, not internals that pass by construction.
8. **Scope.** A change passes the tests and simulations for the work it owns. A failure in another branch's area is listed as *other owner*, not fixed and not blocking. The full suite and every scenario simulation run on the release branch once the branches are merged; failures there are grouped by owning area.
9. **No new breakage.** A test that passes on your base must still pass with your change, unless the change is intended and the reason is in the commit. Anything that newly fails because of your change is yours to fix, in any area.
10. **Provisions, not everything now.** Build what today's missions need, and leave clean provisions for later features without building them. For example, several target pads of one colour are not supported now, but nothing may hard-wire "colour = identity"; target pads are keyed by their own id. Provisions matter most where a later change is expensive: radio messages and stored formats get a version or room to grow. Reviews do not fail a design for a later feature that has its provision; they do flag designs that would block it.
11. **Best in class, not patches.** Prefer the established, proven method (cite it) over a tuned heuristic. Where a heuristic stays, document how its constants were derived from measured data.
12. **Independent review and trial merge.** Before a branch is merged into the release branch, an independent review reproduces every claimed defect and checks the claims against real data where it exists. A trial merge with the other open branches shows conflicts early.
13. **Honesty check.** Every work report and review ends with a short "Honesty check" covering items 1–6.
