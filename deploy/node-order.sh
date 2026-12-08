#!/usr/bin/env bash
# Write (or remove) the drop-in that starts swarm-payload after this Pi's swarm node instance(s).
#
#   deploy/node-order.sh [SYSTEMD_DIR]      (default /etc/systemd/system; run by install.sh)
#
# The node's unit is the template swarm-orchestrator@.service, enabled once per drone as
# swarm-orchestrator@<sysid>.service. systemd cannot order on a template, so the enabled instances are
# found in multi-user.target.wants and named in an After= line. Ordering only: never Requires/Wants, so
# the app still starts (degraded, node-unreachable) when the node is absent or failing. Idempotent; with
# no enabled instance the drop-in is removed.
set -euo pipefail
DIR=${1:-/etc/systemd/system}
DROPIN_DIR="$DIR/swarm-payload.service.d"
DROPIN="$DROPIN_DIR/10-after-node.conf"
instances=()
for link in "$DIR"/multi-user.target.wants/swarm-orchestrator@*.service; do
    [ -e "$link" ] || [ -L "$link" ] || continue
    name=$(basename "$link")
    # Only well-formed instance names (sysid digits) reach the unit file.
    [[ "$name" =~ ^swarm-orchestrator@[0-9]{1,3}\.service$ ]] && instances+=("$name")
done
if [ ${#instances[@]} -eq 0 ]; then
    rm -f "$DROPIN"
    rmdir "$DROPIN_DIR" 2>/dev/null || true
    echo "node-order: no enabled swarm-orchestrator@<sysid>.service: no ordering drop-in"
    exit 0
fi
install -d -m 0755 "$DROPIN_DIR"
tmp=$(mktemp "$DROPIN_DIR/.10-after-node.XXXXXX")
{
    echo "# Written by deploy/node-order.sh: start after this Pi's node. Ordering only (never Requires/Wants)."
    echo "[Unit]"
    echo "After=${instances[*]}"
} > "$tmp"
chmod 0644 "$tmp"
mv "$tmp" "$DROPIN"
echo "node-order: swarm-payload starts after ${instances[*]}"
