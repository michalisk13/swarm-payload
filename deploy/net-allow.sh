#!/usr/bin/env bash
# Write (or remove) the drop-in that lets swarm-payload reach its camera and, on the demo drone, the
# video ground station. Run by install.sh.
#
#   python -m swarm_payload.provision allow --config CONFIG | deploy/net-allow.sh [SYSTEMD_DIR]
#
# Standard input: one "ADDRESS<TAB>ROLE" per line (role: camera, gimbal or video), as
# `swarm_payload.provision allow` prints them from the configuration file. The unit itself allows
# loopback only (IPAddressDeny=any, IPAddressAllow=localhost); this drop-in adds exactly the addresses
# listed, each a single IPv4 host, and nothing else. No lines: the drop-in is removed and the service is
# back to loopback only. Idempotent; the file is replaced atomically.
#
# What it cannot do: systemd's IPAddressAllow= filters by address, not by port, so the service may use
# any port of an allowed host (the camera: RTSP 8554/TCP and the SDK 37260/UDP; the ground station: the
# video's UDP port). Every other host stays unreachable.
set -euo pipefail
DIR=${1:-/etc/systemd/system}
DROPIN_DIR="$DIR/swarm-payload.service.d"
DROPIN="$DROPIN_DIR/20-network.conf"
MAX_LINES=8

die() { echo "net-allow: $*" >&2; exit 1; }

addresses=()
roles=()
video=0
while IFS=$'\t' read -r address role extra || [ -n "${address:-}" ]; do
    [ -n "${address:-}" ] || continue
    [ -z "${extra:-}" ] || die "a line has more than two fields: nothing written"
    # A plain dotted quad, each part 0..255: nothing else may reach the unit file.
    [[ "$address" =~ ^([0-9]{1,3})\.([0-9]{1,3})\.([0-9]{1,3})\.([0-9]{1,3})$ ]] \
        || die "'$address' is not an IPv4 address: nothing written"
    for part in "${BASH_REMATCH[@]:1}"; do
        [ "$((10#$part))" -le 255 ] || die "'$address' is not an IPv4 address: nothing written"
    done
    case "$role" in
        camera|gimbal) ;;
        video) video=1 ;;
        *) die "unknown role '$role' for $address: nothing written" ;;
    esac
    addresses+=("$address")
    roles+=("$role")
    [ "${#addresses[@]}" -le "$MAX_LINES" ] || die "more than $MAX_LINES addresses: nothing written"
done

if [ ${#addresses[@]} -eq 0 ]; then
    rm -f "$DROPIN"
    rmdir "$DROPIN_DIR" 2>/dev/null || true
    echo "net-allow: nothing beyond loopback is needed: no network drop-in"
    exit 0
fi
install -d -m 0755 "$DROPIN_DIR"
tmp=$(mktemp "$DROPIN_DIR/.20-network.XXXXXX")
trap 'rm -f "$tmp"' EXIT
{
    echo "# Written by deploy/net-allow.sh from the configuration file: re-run deploy/install.sh after"
    echo "# changing an address there. Added to the unit's IPAddressAllow=localhost; everything else stays denied."
    echo "[Service]"
    seen=" "
    for i in "${!addresses[@]}"; do
        echo "# ${roles[$i]}"
        case "$seen" in
            *" ${addresses[$i]} "*) ;;  # one host in two roles (the camera's stream and its gimbal)
            *) echo "IPAddressAllow=${addresses[$i]}"; seen="$seen${addresses[$i]} " ;;
        esac
    done
    if [ "$video" -eq 1 ]; then
        echo "# Video out runs an ffmpeg child process in this unit (x264 and its threads): room for them."
        echo "TasksMax=128"
    fi
} > "$tmp"
chmod 0644 "$tmp"
if [ -f "$DROPIN" ] && cmp -s "$tmp" "$DROPIN"; then
    echo "net-allow: unchanged: ${addresses[*]}"
    exit 0
fi
mv -f "$tmp" "$DROPIN"
trap - EXIT
echo "net-allow: swarm-payload may reach ${addresses[*]} (and loopback), nothing else"
