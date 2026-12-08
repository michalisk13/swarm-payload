# Vendored: the API v2 Python client

`swarm_apps_v2.py` is copied byte for byte from the swarm repository; it is generated there from
`docs/api/apps-v2.openapi.yaml` by `python -m swarm.apps.spec --write`. Do not edit it.

| | |
|---|---|
| Source | `swarm-orchestrator`, branch `integ/api-v2-next`, commit `d2119873`, `clients/python/swarm_apps_v2.py` |
| `API_VERSION` | `2.0.0-beta.2` (pinned; `tests/test_vendor.py` fails if it changes) |
| sha256 | `120b0c02f2508262344ff52278c39b5b4372ecdc0af8ab34a9ffb2da0845eff0` |

To update: copy the new file, update this table and `PINNED_API_VERSION` in `node.py`, run the tests
(the conformance e2e runs the new node code against the new client).
