#!/usr/bin/env bash
# Run every scriptable bench test on a Pi with the front camera and the Hailo-8, unchanged from the
# laptop's code, and write one summary (docs/bench-pi.md).
#
#   tools/pi-suite.sh [--config /etc/swarm-payload/config.yaml] [--out DIR] [--quick]
#
# Each step is PASS or FAIL; a skipped test counts as FAIL (missing hardware is never a pass). Exit 0
# only when every step passed. Stop the service first (sudo systemctl stop swarm-payload): the camera and
# the Hailo can have one user.
set -uo pipefail

CONFIG=/etc/swarm-payload/config.yaml
OUT=/var/tmp/swarm-payload-bench/$(date -u +%Y%m%dT%H%M%SZ)
QUICK=0
PY=${PYTHON:-python3}
while [ $# -gt 0 ]; do
    case "$1" in
        --config) CONFIG=$2; shift 2 ;;
        --out) OUT=$2; shift 2 ;;
        --quick) QUICK=1; shift ;;
        *) echo "pi-suite: unknown option $1" >&2; exit 2 ;;
    esac
done
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
mkdir -p "$OUT"
export SWARM_PAYLOAD_RESULTS="$OUT" SWARM_PAYLOAD_CONFIG="$CONFIG" PYTHONPATH="$HERE/src:$HERE/tests:${PYTHONPATH:-}"
if [ "$QUICK" -eq 1 ]; then
    export SWARM_PAYLOAD_LEAK_S=30 SWARM_PAYLOAD_SOAK_FRAMES=20000
    BENCH_S=60
else
    BENCH_S=3600
fi
if systemctl is-active --quiet swarm-payload 2>/dev/null; then
    echo "pi-suite: swarm-payload is running: stop it first (it holds the camera and the Hailo)" >&2
    exit 2
fi

declare -A RESULT
run_pytest() {  # name, marker, extra args...
    local name=$1 marker=$2; shift 2
    (cd "$HERE" && $PY -X dev -m pytest -m "$marker" -p no:cacheprovider -rA --junitxml="$OUT/$name.xml" "$@") \
        > "$OUT/$name.log" 2>&1
    local rc=$?
    # A skip is a FAIL here: "SKIP: no Hailo device" must never read as a pass.
    local skipped
    skipped=$($PY - "$OUT/$name.xml" <<'PYEOF'
import sys, xml.etree.ElementTree as ET
try:
    root = ET.parse(sys.argv[1]).getroot()
except Exception:
    print(-1); raise SystemExit
print(sum(int(s.get("skipped", 0)) for s in root.iter("testsuite")))
PYEOF
)
    if [ "$rc" -eq 0 ] && [ "$skipped" = 0 ]; then RESULT[$name]=PASS; else RESULT[$name]="FAIL (rc $rc, skipped $skipped)"; fi
}

THERMAL_BEFORE=$(vcgencmd get_throttled 2>/dev/null; vcgencmd measure_temp 2>/dev/null)
run_pytest hardware hardware tests/test_hardware.py
run_pytest unit "not stress and not hardware" tests
run_pytest stress stress tests/test_stress.py
(cd "$HERE" && $PY -m swarm_payload.bench --config "$CONFIG" --duration "$BENCH_S" --out "$OUT/bench.json") \
    > "$OUT/bench.log" 2>&1 && RESULT[bench]=PASS || RESULT[bench]="FAIL (see bench.log)"
THERMAL_AFTER=$(vcgencmd get_throttled 2>/dev/null; vcgencmd measure_temp 2>/dev/null)

ARGS=()
for k in hardware unit stress bench; do ARGS+=("$k" "${RESULT[$k]}"); done
$PY - "$OUT" "$THERMAL_BEFORE" "$THERMAL_AFTER" "${ARGS[@]}" <<'PYEOF'
import json, socket, sys, time
out, before, after, *kv = sys.argv[1:]
pairs = dict(zip(kv[0::2], kv[1::2]))
summary = {"host": socket.gethostname(), "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "steps": pairs, "throttled_before": before, "throttled_after": after,
           "verdict": "PASS" if all(v == "PASS" for v in pairs.values()) else "FAIL"}
open(f"{out}/summary.json", "w").write(json.dumps(summary, indent=1) + "\n")
for k, v in pairs.items():
    print(f"{k:10} {v}")
print(f"throttled before: {before!r} after: {after!r}")
print(f"verdict {summary['verdict']}  ({out}/summary.json)")
PYEOF
for v in "${RESULT[@]}"; do [ "$v" = PASS ] || exit 1; done
exit 0
