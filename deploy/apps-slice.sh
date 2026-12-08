#!/usr/bin/env bash
# Install swarm-apps.slice when this Pi does not have it yet (run by install.sh).
#
#   deploy/apps-slice.sh [SYSTEMD_DIR] [LIB_DIR]     (defaults /etc/systemd/system, /usr/lib/systemd/system)
#
# swarm-payload.service runs in swarm-apps.slice, the onboard apps' slice the swarm node's installer
# creates (swarm-orchestrator integ/apiv2-on-db14b24f deployment/swarm-apps.slice). A node built from a
# branch without it (merge/flight-build-vio) has no such slice, and systemd then creates an empty one at
# the default CPUWeight 100: the payload would compete with the node and the VIO (system.slice) as an
# equal. deploy/swarm-apps.slice is a byte-for-byte copy of the node's file (CPUWeight 10, IOWeight 10,
# TasksMax 2048), so the node's own installer finds it identical and does not restart the node for it,
# and overwrites it if its own differs. An existing slice is never replaced here: the node owns it.
set -euo pipefail
DIR=${1:-/etc/systemd/system}
LIB=${2:-/usr/lib/systemd/system}
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/swarm-apps.slice"
if [ -e "$DIR/swarm-apps.slice" ] || [ -e "$LIB/swarm-apps.slice" ]; then
    echo "apps-slice: swarm-apps.slice present (the node's): left as it is"
    exit 0
fi
install -d -m 0755 "$DIR"
tmp=$(mktemp "$DIR/.swarm-apps.slice.XXXXXX")
cp "$SRC" "$tmp"
chmod 0644 "$tmp"
mv -f "$tmp" "$DIR/swarm-apps.slice"
echo "apps-slice: installed swarm-apps.slice (CPUWeight 10: the node and system.slice keep priority)"
