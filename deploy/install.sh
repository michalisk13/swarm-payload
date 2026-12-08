#!/usr/bin/env bash
# Install or update swarm-payload on a Raspberry Pi 5 (Raspberry Pi OS trixie, Python 3.13).
#
#   sudo deploy/install.sh [--enable] [--start]
#
# Idempotent: running it again updates the code and dependencies and changes nothing else. It never
# overwrites /etc/swarm-payload/config.yaml or the token, never touches the swarm node, the flight
# controller or any serial device, and refuses to run against a layout it did not create.
set -euo pipefail

PREFIX=/opt/swarm-payload
ETC=/etc/swarm-payload
USER_NAME=swarm-payload
UNIT=/etc/systemd/system/swarm-payload.service
MARKER="$PREFIX/.swarm-payload-layout"
LAYOUT_VERSION=1
MIN_FREE_MB=300
SRC=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ENABLE=0
START=0

die() { echo "install.sh: $*" >&2; exit 1; }
say() { echo "install.sh: $*"; }

for arg in "$@"; do
    case "$arg" in
        --enable) ENABLE=1 ;;
        --start) ENABLE=1; START=1 ;;
        *) die "unknown option $arg (use --enable, --start)" ;;
    esac
done

# --- refuse anything that is not the expected machine and checkout ---------------------------------
[ "$(id -u)" -eq 0 ] || die "run as root (sudo)"
[ -f "$SRC/pyproject.toml" ] && grep -q '^name = "swarm-payload"' "$SRC/pyproject.toml" \
    && [ -f "$SRC/deploy/swarm-payload.service" ] && [ -f "$SRC/requirements.lock" ] \
    || die "run from a swarm-payload checkout (deploy/install.sh inside it)"
case "$SRC" in "$PREFIX"|"$PREFIX"/*) die "run from a checkout, not from $PREFIX" ;; esac
# shellcheck source=/dev/null
. /etc/os-release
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
FREE_MB=$(df -Pm "$(dirname "$PREFIX")" | awk 'NR==2 {print $4}')
[ "$FREE_MB" -ge "$MIN_FREE_MB" ] || die "only ${FREE_MB} MB free under $(dirname "$PREFIX"), need $MIN_FREE_MB"

# System packages built against this kernel's libcamera and Hailo driver (not pinned from PyPI).
missing=()
for pkg in python3-venv python3-setuptools python3-numpy python3-picamera2 python3-opencv python3-hailort; do
    dpkg -s "$pkg" >/dev/null 2>&1 || missing+=("$pkg")
done
[ ${#missing[@]} -eq 0 ] || die "missing packages: ${missing[*]} (sudo apt install ${missing[*]})"

# --- the service user: unprivileged, no login, cameras and the Hailo only ---------------------------
if ! id "$USER_NAME" >/dev/null 2>&1; then
    useradd --system --no-create-home --home-dir /nonexistent --shell /usr/sbin/nologin "$USER_NAME"
    say "created user $USER_NAME"
fi
usermod -a -G video "$USER_NAME"
if [ -e /dev/hailo0 ]; then
    group=$(stat -c %G /dev/hailo0)
    perms=$(stat -c %a /dev/hailo0)
    if [ "${perms: -1}" -lt 6 ] && [ "$group" != root ]; then usermod -a -G "$group" "$USER_NAME"; fi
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
"$PREFIX/venv/bin/pip" install --quiet --disable-pip-version-check --no-deps --no-build-isolation --force-reinstall "$SRC"
install -m 0644 "$SRC/README.md" "$PREFIX/README.md"

# --- configuration (never overwritten) -------------------------------------------------------------
install -d -m 0750 -o root -g "$USER_NAME" "$ETC"
if [ ! -e "$ETC/config.yaml" ]; then
    install -m 0640 -o root -g "$USER_NAME" "$SRC/deploy/config.example.yaml" "$ETC/config.yaml"
    say "wrote $ETC/config.yaml from the example: edit the camera, model and subjects"
fi
if [ -e "$ETC/token" ]; then
    chown root:"$USER_NAME" "$ETC/token"
    chmod 0640 "$ETC/token"
else
    say "no token yet: on the node run 'python -m swarm.api.clients add --id payload --scope app' and put it in $ETC/token"
fi

install -m 0644 "$SRC/deploy/swarm-payload.service" "$UNIT"
systemctl daemon-reload
if [ -e "$ETC/token" ]; then
    runuser -u "$USER_NAME" -- "$PREFIX/venv/bin/python" -m swarm_payload --config "$ETC/config.yaml" --check \
        || say "the configuration check failed: fix $ETC/config.yaml before starting"
fi
[ "$ENABLE" -eq 1 ] && systemctl enable swarm-payload.service
[ "$START" -eq 1 ] && systemctl restart swarm-payload.service
say "installed $(cd "$SRC" && git rev-parse --short HEAD 2>/dev/null || echo unknown) to $PREFIX"
