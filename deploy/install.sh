#!/usr/bin/env bash
# Install or update swarm-payload on a Raspberry Pi 5 (Raspberry Pi OS trixie, Python 3.13).
#
#   sudo deploy/install.sh [OPTIONS]      install or update
#   sudo deploy/install.sh status         read-only: is this Pi ready to run the service?
#
# Options:
#   --camera siyi-a8        a new configuration is written from deploy/config.siyi_a8.yaml (the SIYI A8
#                           mini over RTSP, the gimbal kept in follow at 35 degrees down, guidance on, video out off).
#                           Without it: from deploy/config.example.yaml.
#   --replace-config        replace an existing /etc/swarm-payload/config.yaml with the one --camera
#                           names; the old file is kept beside it as config.yaml.before-<UTC time>.
#                           Without it an existing configuration is never overwritten.
#   --video IP[:PORT]       the demo drone only (the one with the SIYI HM30): turn video out on, sent to
#                           that ground station over UDP (port 5600 unless given). Sets video_out.enabled,
#                           sink and udp_target in the configuration and changes nothing else in it.
#   --no-video              turn video out off again.
#   --model DIR             copy the detector's model (best.hef, metadata.yaml, nms_config.json) from DIR to
#                           /opt/swarm-payload/models/<DIR's name>. best.hef must have the sha256 that the
#                           camera's configuration pins; another file is refused before anything is changed.
#   --enable                enable the service at boot (only when the configuration check passes), with the
#                           AI accelerator's check and recovery (swarm-payload-accelerator.service and .path).
#   --start                 --enable, and (re)start it now (and start watching for the app's recovery requests).
#
# Examples:
#   sudo deploy/install.sh --camera siyi-a8 --video 192.168.144.30:5600 --start    # drone 1
#   sudo deploy/install.sh --camera siyi-a8 --start                                # drones 2-6
#
# Idempotent: running it again with the same options updates the code and dependencies and changes
# nothing else. Options are checked before anything is changed. It writes the unit's network drop-in
# from the configuration (deploy/net-allow.sh): the service reaches loopback, the camera's address and,
# with video on, the ground station's, and nothing else. It never overwrites the token, never touches
# the swarm node, the flight controller or any serial device, and refuses to run against a layout it
# did not create.
# Host packages (the Hailo runtime, ffmpeg) are deploy/host-setup.sh's, not this script's.
set -euo pipefail

# Tests relocate every path under a scratch root and stub the system commands (tests/test_install.py).
ROOT=${SWARM_PAYLOAD_TEST_ROOT:-}
PREFIX=$ROOT/opt/swarm-payload
ETC=$ROOT/etc/swarm-payload
SYSTEMD_DIR=$ROOT/etc/systemd/system
USER_NAME=swarm-payload
UNIT=$SYSTEMD_DIR/swarm-payload.service
ACCELERATOR_UNITS=(swarm-payload-accelerator.service swarm-payload-accelerator.path)
MARKER="$PREFIX/.swarm-payload-layout"
LAYOUT_VERSION=1
MIN_FREE_MB=300
# The HailoRT the Hailo backend was verified against (its Python source; bench tests T3/T4 on the Pi).
# Another version is refused: the NMS output shape and activate() semantics change between releases.
HAILORT_PIN=4.23.0-1
SRC=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
COMMAND=install
ENABLE=0
START=0
CAMERA=
MODEL=
REPLACE_CONFIG=0
VIDEO=
NO_VIDEO=0

die() { echo "install.sh: $*" >&2; exit 1; }
say() { echo "install.sh: $*"; }
usage() { sed -n '2,35p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }

# IP[:PORT] of one ground station -> "IP:PORT" (port 5600 unless given). The configuration check is the
# authority (unicast, port 1024..65535); this refuses a malformed value before anything is changed.
video_target() {
    local value="$1" host port part
    host=${value%%:*}
    port=5600
    [ "$host" = "$value" ] || port=${value#*:}
    [[ "$port" =~ ^[0-9]{1,5}$ ]] && [ "$((10#$port))" -ge 1024 ] && [ "$((10#$port))" -le 65535 ] || return 1
    [[ "$host" =~ ^([0-9]{1,3})\.([0-9]{1,3})\.([0-9]{1,3})\.([0-9]{1,3})$ ]] || return 1
    for part in "${BASH_REMATCH[@]:1}"; do [ "$((10#$part))" -le 255 ] || return 1; done
    # Not broadcast, multicast or "this network": one station.
    [ "$((10#${BASH_REMATCH[4]}))" -ne 255 ] && [ "$((10#${BASH_REMATCH[1]}))" -lt 224 ] \
        && [ "$((10#${BASH_REMATCH[1]}))" -ne 0 ] || return 1
    echo "$host:$((10#$port))"
}

# --- options: all checked before anything is changed ------------------------------------------------
while [ $# -gt 0 ]; do
    case "$1" in
        status) COMMAND=status ;;
        -h|--help) usage; exit 0 ;;
        --enable) ENABLE=1 ;;
        --start) ENABLE=1; START=1 ;;
        --replace-config) REPLACE_CONFIG=1 ;;
        --no-video) NO_VIDEO=1 ;;
        --camera)
            [ $# -ge 2 ] || die "--camera needs a name (siyi-a8)"
            CAMERA=$2; shift ;;
        --model)
            [ $# -ge 2 ] || die "--model needs the folder with best.hef, metadata.yaml and nms_config.json"
            MODEL=${2%/}; shift ;;
        --video)
            [ $# -ge 2 ] || die "--video needs the ground station's IP[:PORT]"
            VIDEO=$(video_target "$2") || die "--video '$2': not IP[:PORT] of one station (IPv4, port 1024..65535)"
            shift ;;
        *) die "unknown option $1 (see --help)" ;;
    esac
    shift
done
case "$CAMERA" in
    "") TEMPLATE=$SRC/deploy/config.example.yaml ;;
    siyi-a8) TEMPLATE=$SRC/deploy/config.siyi_a8.yaml ;;
    *) die "--camera '$CAMERA': the only camera configuration shipped is siyi-a8" ;;
esac
[ -z "$VIDEO" ] || [ "$NO_VIDEO" -eq 0 ] || die "--video and --no-video together"
MODEL_FILES=(best.hef metadata.yaml nms_config.json)
if [ -n "$MODEL" ]; then
    [[ "$(basename "$MODEL")" =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]*$ ]] || die "--model '$MODEL': name the model's own folder"
    for f in "${MODEL_FILES[@]}"; do [ -f "$MODEL/$f" ] || die "--model '$MODEL': no $f in it"; done
    pinned=$(sed -n 's/^ *hef_sha256: *\([0-9a-f]\{64\}\).*/\1/p' "$TEMPLATE" | head -1)
    [ -n "$pinned" ] || die "--model: $(basename "$TEMPLATE") pins no best.hef to check it against (use --camera siyi-a8)"
    [ "$(sha256sum "$MODEL/best.hef" | cut -d' ' -f1)" = "$pinned" ] \
        || die "--model '$MODEL': best.hef is not the model $(basename "$TEMPLATE") pins (models/MODELS.md)"
fi
[ "$REPLACE_CONFIG" -eq 0 ] || [ -n "$CAMERA" ] || die "--replace-config needs --camera (which configuration to write)"
if [ "$COMMAND" = status ] && [ "$ENABLE$NO_VIDEO$REPLACE_CONFIG$CAMERA$VIDEO$MODEL" != 000 ]; then
    die "status takes no options (it changes nothing)"
fi

[ "$(id -u)" -eq 0 ] || die "run as root (sudo)"

# --- status: read-only ------------------------------------------------------------------------------
if [ "$COMMAND" = status ]; then
    echo "== swarm-payload on $(hostname) =="
    hailort=$(dpkg-query -W -f='${Version}' python3-hailort 2>/dev/null || true)
    if [ "$hailort" = "$HAILORT_PIN" ]; then
        echo "ok    hailort  python3-hailort $hailort"
    else
        echo "FAIL  hailort  python3-hailort is ${hailort:-not installed}, this release needs $HAILORT_PIN (deploy/host-setup.sh)"
    fi
    if apt-mark showhold 2>/dev/null | grep -qx python3-hailort; then
        echo "ok    hold     python3-hailort is held"
    else
        echo "warn  hold     python3-hailort is not held: an upgrade may replace it (deploy/host-setup.sh --apply)"
    fi
    if [ -f "$UNIT" ]; then
        echo "ok    unit     $UNIT; enabled: $(systemctl is-enabled swarm-payload.service 2>/dev/null || true);" \
             "active: $(systemctl is-active swarm-payload.service 2>/dev/null || true)"
    else
        echo "FAIL  unit     $UNIT is not installed (sudo deploy/install.sh)"
    fi
    for accel_unit in "${ACCELERATOR_UNITS[@]}"; do
        if [ -f "$SYSTEMD_DIR/$accel_unit" ]; then
            echo "ok    unit     $accel_unit; enabled: $(systemctl is-enabled "$accel_unit" 2>/dev/null || true)"
        else
            echo "FAIL  unit     $accel_unit is not installed (sudo deploy/install.sh)"
        fi
    done
    [ -x "$PREFIX/venv/bin/python" ] || die "$PREFIX/venv is not installed: nothing more to check (sudo deploy/install.sh)"
    # As the service's user: what it can read is what the service can read. Outside the unit, so not
    # inside its network sandbox: the doctor compares the drop-in with the configuration instead.
    exec runuser -u "$USER_NAME" -- "$PREFIX/venv/bin/python" -m swarm_payload.doctor \
        --config "$ETC/config.yaml" --systemd-dir "$SYSTEMD_DIR"
fi

# --- refuse anything that is not the expected machine and checkout ---------------------------------
[ -f "$SRC/pyproject.toml" ] && grep -q '^name = "swarm-payload"' "$SRC/pyproject.toml" \
    && [ -f "$SRC/deploy/swarm-payload.service" ] && [ -f "$SRC/requirements.lock" ] && [ -f "$TEMPLATE" ] \
    || die "run from a swarm-payload checkout (deploy/install.sh inside it)"
case "$SRC" in "$PREFIX"|"$PREFIX"/*) die "run from a checkout, not from $PREFIX" ;; esac
# shellcheck source=/dev/null
. "$ROOT/etc/os-release"
[ "${VERSION_CODENAME:-}" = trixie ] || die "expected Raspberry Pi OS trixie, found ${VERSION_CODENAME:-unknown}"
[ "$(uname -m)" = aarch64 ] || die "expected aarch64 (Raspberry Pi 5), found $(uname -m)"
python3 -c 'import sys; sys.exit(sys.version_info[:2] != (3, 13))' || die "expected Python 3.13"
if [ -e "$PREFIX" ]; then
    [ -f "$MARKER" ] || die "$PREFIX exists but was not created by this installer: move it away first"
    [ "$(cat "$MARKER")" = "$LAYOUT_VERSION" ] || die "$PREFIX has layout $(cat "$MARKER"), this installer writes $LAYOUT_VERSION"
fi
if [ -e "$UNIT" ] && ! grep -q 'swarm_payload' "$UNIT"; then
    die "$UNIT exists and is not this service's unit"
fi
if [ ! -e "$ETC/config.yaml" ] && [ -z "$CAMERA" ] && [ -n "$VIDEO" ]; then
    # The example configuration reads a camera this Pi may not have; video for it is not what was meant.
    die "--video on a Pi with no configuration yet: say which camera (--camera siyi-a8)"
fi
FREE_MB=$(df -Pm "$(dirname "$PREFIX")" | awk 'NR==2 {print $4}')
[ "$FREE_MB" -ge "$MIN_FREE_MB" ] || die "only ${FREE_MB} MB free under $(dirname "$PREFIX"), need $MIN_FREE_MB"

# System packages built against this kernel's libcamera and Hailo driver (not pinned from PyPI); ffmpeg
# is the video encoder, needed only where video out is turned on. deploy/host-setup.sh installs them.
needed=(python3-venv python3-setuptools python3-numpy python3-picamera2 python3-opencv python3-hailort)
[ -z "$VIDEO" ] || needed+=(ffmpeg)
missing=()
for pkg in "${needed[@]}"; do
    dpkg -s "$pkg" >/dev/null 2>&1 || missing+=("$pkg")
done
[ ${#missing[@]} -eq 0 ] || die "missing packages: ${missing[*]} (sudo deploy/host-setup.sh --apply${VIDEO:+ --video})"
hailort=$(dpkg-query -W -f='${Version}' python3-hailort)
[ "$hailort" = "$HAILORT_PIN" ] || die "python3-hailort is $hailort, this release needs $HAILORT_PIN" \
    "(sudo apt install python3-hailort=$HAILORT_PIN && sudo apt-mark hold python3-hailort)"

# --- the service user: unprivileged, no login, cameras and the Hailo only ---------------------------
if ! id "$USER_NAME" >/dev/null 2>&1; then
    useradd --system --no-create-home --home-dir /nonexistent --shell /usr/sbin/nologin "$USER_NAME"
    say "created user $USER_NAME"
fi
usermod -a -G video "$USER_NAME"
if [ -e "$ROOT/dev/hailo0" ]; then
    group=$(stat -c %G "$ROOT/dev/hailo0")
    perms=$(stat -c %a "$ROOT/dev/hailo0")
    if [ "${perms: -1}" -lt 6 ] && [ "$group" != root ]; then usermod -a -G "$group" "$USER_NAME"; fi
else
    say "WARNING: no /dev/hailo0 (the Hailo-8 or its driver): the detector stays degraded until it appears"
fi
for g in dialout tty sudo; do
    if id -nG "$USER_NAME" | tr ' ' '\n' | grep -qx "$g"; then
        gpasswd -d "$USER_NAME" "$g" >/dev/null
        say "removed $USER_NAME from $g (no serial or admin access)"
    fi
done

# --- code and pinned dependencies -----------------------------------------------------------------
install -d -m 0755 "$PREFIX" "$PREFIX/models"
echo "$LAYOUT_VERSION" > "$MARKER"
if [ ! -x "$PREFIX/venv/bin/python" ]; then
    # System site packages: picamera2, hailo_platform, numpy and cv2 come from Raspberry Pi OS.
    python3 -m venv --system-site-packages "$PREFIX/venv"
fi
"$PREFIX/venv/bin/pip" install --quiet --disable-pip-version-check --require-hashes --only-binary=:all: \
    -r "$SRC/requirements.lock"
# Built from a copy: pip leaves a root-owned build/ beside the sources, which stops the next copy to this Pi and
# whose old files a later build would pick up (drone 1, 2026-12-16).
build=$(mktemp -d)
cp -r "$SRC/src" "$SRC/pyproject.toml" "$SRC/README.md" "$build/"
"$PREFIX/venv/bin/pip" install --quiet --disable-pip-version-check --no-deps --no-build-isolation --force-reinstall "$build" \
    || { rm -rf "${build:?}"; die "could not install the app into $PREFIX/venv"; }
rm -rf "${build:?}"
install -m 0644 "$SRC/README.md" "$PREFIX/README.md"
if [ -n "$MODEL" ]; then
    install -d -m 0755 "$PREFIX/models/$(basename "$MODEL")"
    for f in "${MODEL_FILES[@]}"; do
        # Through a temporary name: a running service or a power loss never sees half a file.
        install -m 0644 "$MODEL/$f" "$PREFIX/models/$(basename "$MODEL")/.$f.new"
        mv -f "$PREFIX/models/$(basename "$MODEL")/.$f.new" "$PREFIX/models/$(basename "$MODEL")/$f"
    done
    say "model $(basename "$MODEL") installed"
fi
provision() { "$PREFIX/venv/bin/python" -m swarm_payload.provision "$@"; }

# --- configuration (never overwritten unless --replace-config; --video edits three keys of it) --------
install -d -m 0750 -o root -g "$USER_NAME" "$ETC"
CONFIG_NOTE="kept as it was"
if [ ! -e "$ETC/config.yaml" ]; then
    install -m 0640 -o root -g "$USER_NAME" "$TEMPLATE" "$ETC/config.yaml"
    CONFIG_NOTE="written from deploy/$(basename "$TEMPLATE")"
    say "wrote $ETC/config.yaml from deploy/$(basename "$TEMPLATE"): check the camera, model and subjects"
elif [ "$REPLACE_CONFIG" -eq 1 ]; then
    # An installed file may differ from the template by the installer's own edits alone: compare copies of
    # the two with the same video and port edits made to both, so that a repeated run moves nothing aside.
    same=0
    scratch=$(mktemp -d)
    cp "$ETC/config.yaml" "$scratch/installed.yaml"
    cp "$TEMPLATE" "$scratch/template.yaml"
    if provision video --config "$scratch/installed.yaml" --target 192.0.2.1:5600 >/dev/null 2>&1 \
        && provision video --config "$scratch/template.yaml" --target 192.0.2.1:5600 >/dev/null 2>&1 \
        && printf 'api: {port: 5000}\n' > "$scratch/port.yaml" \
        && provision node --config "$scratch/installed.yaml" --node-config "$scratch/port.yaml" >/dev/null 2>&1 \
        && provision node --config "$scratch/template.yaml" --node-config "$scratch/port.yaml" >/dev/null 2>&1 \
        && cmp -s "$scratch/installed.yaml" "$scratch/template.yaml"; then same=1; fi
    rm -rf "${scratch:?}"
    if [ "$same" -eq 0 ]; then
        backup="$ETC/config.yaml.before-$(date -u +%Y%m%dT%H%M%SZ)"
        cp -p "$ETC/config.yaml" "$backup"
        install -m 0640 -o root -g "$USER_NAME" "$TEMPLATE" "$ETC/config.yaml"
        CONFIG_NOTE="replaced from deploy/$(basename "$TEMPLATE") (the old one: $backup)"
        say "replaced $ETC/config.yaml; the old one is $backup"
    fi
elif [ -n "$CAMERA" ]; then
    say "$ETC/config.yaml exists and is kept: --camera writes only a new one (--replace-config replaces it)"
fi
if [ -n "$VIDEO" ]; then
    result=$(provision video --config "$ETC/config.yaml" --target "$VIDEO") \
        || die "could not turn video out on in $ETC/config.yaml (it is unchanged)"
    say "video out on, to udp://$VIDEO ($ETC/config.yaml $result)"
elif [ "$NO_VIDEO" -eq 1 ]; then
    result=$(provision video --config "$ETC/config.yaml" --off) \
        || die "could not turn video out off in $ETC/config.yaml (it is unchanged)"
    say "video out off ($ETC/config.yaml $result)"
fi
# The node's API port differs per drone (5000 + its number): taken from the node's own configuration.
node_configs=("$ROOT"/opt/swarm-orchestrator/config/node-*.yaml)
if [ ${#node_configs[@]} -eq 1 ] && [ -f "${node_configs[0]}" ]; then
    if result=$(provision node --config "$ETC/config.yaml" --node-config "${node_configs[0]}"); then
        say "node.url follows $(basename "${node_configs[0]}") ($result)"
    else
        say "WARNING: node.url was not set from ${node_configs[0]}: check it in $ETC/config.yaml"
    fi
else
    say "no single node configuration on this Pi: node.url is left as it is in $ETC/config.yaml"
fi
sync  # a power loss once left a just-copied configuration full of NUL bytes
if [ -e "$ETC/token" ]; then
    chown root:"$USER_NAME" "$ETC/token"
    chmod 0640 "$ETC/token"
else
    say "no token yet: on the node run 'python -m swarm.api.clients --file <security.api_clients_file> add --id payload --scope app' (as the node's user; then restart the node) and put the token in $ETC/token"
fi

# --- the unit and its drop-ins ----------------------------------------------------------------------
install -d -m 0755 "$SYSTEMD_DIR"
install -m 0644 "$SRC/deploy/swarm-payload.service" "$UNIT"
# The AI accelerator's check and recovery (root, briefly; README "AI accelerator recovery"): at boot before the
# app, and on the app's request through the path unit. Enabled and started with the service below.
for accel_unit in "${ACCELERATOR_UNITS[@]}"; do
    install -m 0644 "$SRC/deploy/$accel_unit" "$SYSTEMD_DIR/$accel_unit"
done
# Order after this Pi's node instance (swarm-orchestrator@<sysid>.service), never requiring it.
bash "$SRC/deploy/node-order.sh" "$SYSTEMD_DIR"
# The payload runs in the node's apps slice (CPUWeight 10 against the node's 1000). A node without it
# (an older branch) would leave systemd to create an empty slice at the default weight 100: install ours,
# a byte-for-byte copy of the node's, when there is none (deploy/apps-slice.sh).
bash "$SRC/deploy/apps-slice.sh" "$SYSTEMD_DIR" "$ROOT/usr/lib/systemd/system"
# The unit allows loopback only; the drop-in adds exactly the addresses the configuration names (the
# camera, its gimbal port on the same host, the video ground station). A configuration that does not
# load allows nothing more than it did, and the service is then not enabled below.
NETWORK_OK=0
if allowed=$(provision allow --config "$ETC/config.yaml"); then
    printf '%s' "${allowed:+$allowed
}" | bash "$SRC/deploy/net-allow.sh" "$SYSTEMD_DIR"
    NETWORK_OK=1
else
    say "the configuration does not load: the network drop-in is left as it was"
fi
systemctl daemon-reload
CHECK_OK=0
if [ -e "$ETC/token" ] && [ "$NETWORK_OK" -eq 1 ]; then
    if runuser -u "$USER_NAME" -- "$PREFIX/venv/bin/python" -m swarm_payload --config "$ETC/config.yaml" --check; then
        CHECK_OK=1
    else
        say "the configuration check failed: fix $ETC/config.yaml (the stock COCO model is refused)"
    fi
fi
if [ "$ENABLE" -eq 1 ] && [ "$CHECK_OK" -ne 1 ]; then
    # Never enable or start a service that would exit 2 at once (and never be restarted).
    die "not enabling or starting: the configuration check did not pass (token in $ETC/token, then re-run)"
fi
[ "$ENABLE" -eq 1 ] && systemctl enable swarm-payload.service "${ACCELERATOR_UNITS[@]}"
# The path unit first, so that a request the app makes at once is seen; the helper itself runs at boot (and
# whenever it is asked), not here.
[ "$START" -eq 1 ] && systemctl start swarm-payload-accelerator.path && systemctl restart swarm-payload.service

# --- summary ----------------------------------------------------------------------------------------
say "installed $(cd "$SRC" && git rev-parse --short HEAD 2>/dev/null || echo unknown) to $PREFIX"
echo "  configuration  $ETC/config.yaml ($CONFIG_NOTE)"
if [ "$NETWORK_OK" -eq 1 ]; then
    hosts=$(printf '%s\n' "$allowed" | awk -F'\t' 'NF == 2 {printf ", %s (%s)", $1, $2}')
    echo "  network        loopback$hosts; nothing else"
else
    echo "  network        NOT UPDATED: the configuration does not load"
fi
if [ -e "$ETC/token" ]; then echo "  token          present"; else echo "  token          MISSING: $ETC/token"; fi
echo "  accelerator    ${ACCELERATOR_UNITS[*]} installed$([ "$ENABLE" -eq 1 ] && echo ', enabled')"
if [ "$CHECK_OK" -eq 1 ]; then echo "  check          passed"; else echo "  check          NOT passed"; fi
if [ "$START" -eq 1 ]; then
    echo "  service        enabled and restarted"
elif [ "$ENABLE" -eq 1 ]; then
    echo "  service        enabled (not started by this run)"
else
    echo "  service        not enabled or started by this run (--enable, --start)"
fi
echo "  then           sudo deploy/install.sh status"
