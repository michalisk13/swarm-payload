#!/usr/bin/env bash
# The host packages swarm-payload needs on a Raspberry Pi 5 (Raspberry Pi OS trixie), checked or installed.
#
#   deploy/host-setup.sh [--video]               check only: changes nothing (no root needed)
#   sudo deploy/host-setup.sh --apply [--video]  install what is missing and hold the Hailo packages
#
#   --video    also ffmpeg, the video encoder: the demo drone only (the one with the SIYI HM30)
#   --hailo-always-on
#              keep the Hailo-8 in full power between uses (hailo_pci no_power_mode=Y, in
#              /etc/modprobe.d/swarm-payload-hailo.conf; from the next boot). NOT PROVEN: see below.
#
# What it looks after, and why:
# - python3-hailort at exactly 4.23.0-1, the version the Hailo backend was checked against. It installs
#   that version when the package is missing, never replaces another version by itself (that is a decision:
#   the kernel driver and the firmware must match it), and holds every installed Hailo package
#   (apt-mark hold) so that an upgrade cannot move them.
# - /dev/hailo0: the Hailo-8 and its kernel driver. Reported, not fixed here (Raspberry Pi's AI Kit
#   instructions install the driver; a reboot is needed after it).
# - The Hailo-8's power mode. By default the driver puts the device in D3hot whenever nothing has it open (at
#   load, and at every last close) and wakes it to D0 at the next open. On drone 1 on 2026-12-21 that wake
#   failed twice ("Refused to change power state from D3hot to D0", then "Device disconnected while opening
#   device" at every open until the driver was reloaded: README "AI accelerator recovery"). Hailo's own
#   /etc/modprobe.d/hailo_pci.conf says to set no_power_mode on platforms that do not support the transition.
#   Always reported; changed only with --apply --hailo-always-on, because it is not proven that it prevents
#   the fault (no flight or soak with it yet). The recovery helper (swarm-payload-accelerator.service,
#   installed by install.sh) is what brings a lost device back either way.
# - python3-venv, python3-setuptools, python3-numpy, python3-picamera2, python3-opencv: built against
#   this system's libcamera, so they come from Raspberry Pi OS, not from PyPI. OpenCV must have FFmpeg
#   and GStreamer (the RTSP camera is read through one of them).
# - gstreamer1.0-plugins-good, -plugins-bad, -libav: the RTSP, H.265 and decoder elements. OpenCV brings
#   GStreamer's core without them, and the SIYI A8 mini is read through them (README, "Camera delay").
#
# --apply needs the package archive reachable (on a drone's Pi: swarm-orchestrator's
# deployment/pi-internet.sh). Idempotent. It installs nothing but the packages named above, and never
# upgrades the system. Exit status: 0 everything is in place, 1 something is missing or wrong.
#
# NOT VERIFIED ON A PI (written on a laptop, 2026-12-15; its logic is tested with stubbed commands in
# tests/test_host_setup.py). On drone 1 these packages were installed by hand.
set -euo pipefail

HAILORT_PIN=4.23.0-1
# Tests point this at a scratch root for /etc/os-release and /dev/hailo0 (tests/test_host_setup.py).
ROOT=${SWARM_PAYLOAD_TEST_ROOT:-}
APPLY=0
VIDEO=0
ALWAYS_ON=0
PROBLEMS=0
HAILO_POWER_CONF=$ROOT/etc/modprobe.d/swarm-payload-hailo.conf
HAILO_PARAM=$ROOT/sys/module/hailo_pci/parameters/no_power_mode

die() { echo "host-setup: $*" >&2; exit 1; }
ok() { echo "ok    $1"; }
bad() { echo "FAIL  $1"; PROBLEMS=$((PROBLEMS + 1)); }
note() { echo "warn  $1"; }
usage() { sed -n '2,35p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }

for arg in "$@"; do
    case "$arg" in
        --apply) APPLY=1 ;;
        --video) VIDEO=1 ;;
        --hailo-always-on) ALWAYS_ON=1 ;;
        -h|--help) usage; exit 0 ;;
        *) die "unknown option $arg (see --help)" ;;
    esac
done

# shellcheck source=/dev/null
. "$ROOT/etc/os-release"
[ "${VERSION_CODENAME:-}" = trixie ] || die "expected Raspberry Pi OS trixie, found ${VERSION_CODENAME:-unknown}"
[ "$(uname -m)" = aarch64 ] || die "expected aarch64 (Raspberry Pi 5), found $(uname -m)"
if [ "$APPLY" -eq 1 ]; then [ "$(id -u)" -eq 0 ] || die "--apply needs root (sudo)"; fi

installed() { [ "$(dpkg-query -W -f='${db:Status-Status}' "$1" 2>/dev/null || true)" = installed ]; }
version() { dpkg-query -W -f='${Version}' "$1" 2>/dev/null || true; }

packages=(python3-venv python3-setuptools python3-numpy python3-picamera2 python3-opencv
          gstreamer1.0-plugins-good gstreamer1.0-plugins-bad gstreamer1.0-libav)
[ "$VIDEO" -eq 0 ] || packages+=(ffmpeg)

# --- the Hailo runtime: the pinned version, or a refusal ---------------------------------------------
want=()
if installed python3-hailort; then
    found=$(version python3-hailort)
    if [ "$found" != "$HAILORT_PIN" ]; then
        # Not replaced here: the driver and the firmware go with the runtime's version.
        die "python3-hailort is $found, swarm-payload needs $HAILORT_PIN: change it deliberately" \
            "(sudo apt install python3-hailort=$HAILORT_PIN, with the matching driver), then run this again"
    fi
else
    want+=("python3-hailort=$HAILORT_PIN")
fi
for pkg in "${packages[@]}"; do
    installed "$pkg" || want+=("$pkg")
done

if [ ${#want[@]} -gt 0 ] && [ "$APPLY" -eq 1 ]; then
    echo "host-setup: installing ${want[*]}"
    # Only the packages named: no upgrade of anything else, no recommended extras.
    # One download at a time, with a timeout and retries: the archive stalled for minutes when asked for
    # several at once over a drone's Wi-Fi (drone 1, 2026-12-15), and apt by itself waits without a word.
    # The package lists first: with old ones the archive's file no longer matches its recorded checksum and apt
    # refuses it (drone 1, 2026-12-16, python3-setuptools). Not fatal by itself: the install below decides.
    apt-get update -q -o Acquire::Queue-Mode=access -o Acquire::http::Timeout=20 -o Acquire::Retries=5 \
        || echo "host-setup: the package lists could not be refreshed: trying with the ones here"
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends --no-upgrade \
        -o Acquire::Queue-Mode=access -o Acquire::http::Timeout=20 -o Acquire::Retries=5 "${want[@]}"
fi

# --- report (after any install) ----------------------------------------------------------------------
found=$(version python3-hailort)
if installed python3-hailort && [ "$found" = "$HAILORT_PIN" ]; then
    ok "python3-hailort $found"
else
    bad "python3-hailort $HAILORT_PIN is not installed (sudo deploy/host-setup.sh --apply)"
fi
for pkg in "${packages[@]}"; do
    if installed "$pkg"; then ok "$pkg $(version "$pkg")"; else bad "$pkg is not installed (sudo deploy/host-setup.sh --apply$([ "$VIDEO" -eq 0 ] || echo ' --video'))"; fi
done

# Every installed Hailo package is held: the runtime, and whatever else of Hailo's this Pi carries
# (their names are read from the Pi, not assumed).
held=$(apt-mark showhold 2>/dev/null || true)
while read -r pkg; do
    [ -n "$pkg" ] || continue
    if printf '%s\n' "$held" | grep -qx "$pkg"; then
        ok "$pkg is held"
    elif [ "$APPLY" -eq 1 ]; then
        apt-mark hold "$pkg" >/dev/null
        ok "$pkg is now held"
    else
        bad "$pkg is not held: an upgrade may replace it (sudo deploy/host-setup.sh --apply)"
    fi
done < <(dpkg-query -W -f='${db:Status-Status} ${Package}\n' 'hailo*' 'python3-hailo*' 2>/dev/null \
            | awk '$1 == "installed" {print $2}' | sort -u)

if [ -c "$ROOT/dev/hailo0" ] || { [ -n "$ROOT" ] && [ -e "$ROOT/dev/hailo0" ]; }; then
    ok "/dev/hailo0 present"
else
    bad "/dev/hailo0 is missing: the Hailo-8 is not fitted or its kernel driver is not loaded (reboot after installing it)"
fi

# The Hailo-8's power mode (see the header). The running driver's value is in sysfs (an inverted boolean: N
# means the power mode is on); the configured one takes effect when the driver is next loaded.
running=$(cat "$HAILO_PARAM" 2>/dev/null || echo unknown)
if [ "$ALWAYS_ON" -eq 1 ] && [ "$APPLY" -eq 1 ] && ! grep -qs '^options hailo_pci no_power_mode=Y' "$HAILO_POWER_CONF"; then
    install -d -m 0755 "$(dirname "$HAILO_POWER_CONF")"
    printf '%s\n' "# swarm-payload (deploy/host-setup.sh --hailo-always-on): the Hailo-8 stays in D0 between uses." \
        "options hailo_pci no_power_mode=Y" > "$HAILO_POWER_CONF"
    echo "host-setup: wrote $HAILO_POWER_CONF (from the next boot)"
fi
if grep -qs '^options hailo_pci no_power_mode=Y' "$HAILO_POWER_CONF"; then
    if [ "$running" = Y ]; then ok "hailo_pci keeps the Hailo-8 in D0 (no_power_mode=Y)"
    else ok "hailo_pci no_power_mode=Y is configured; the running driver has $running until the next boot"; fi
else
    note "hailo_pci puts the Hailo-8 in D3hot between uses (no_power_mode=$running); the wake failed on drone 1 on 2026-12-21 (--apply --hailo-always-on changes it; not proven)"
fi

if installed python3-opencv; then
    if python3 -c 'import cv2, re, sys; sys.exit(0 if re.search(r"FFMPEG:\s+YES", cv2.getBuildInformation()) else 1)' 2>/dev/null; then
        ok "OpenCV $(python3 -c 'import cv2; print(cv2.__version__)') has FFmpeg (the RTSP camera is read through it)"
    else
        bad "this OpenCV has no FFmpeg: the RTSP camera cannot be read"
    fi
    if python3 -c 'import cv2, re, sys; sys.exit(0 if re.search(r"GStreamer:\s+YES", cv2.getBuildInformation()) else 1)' 2>/dev/null; then
        ok "OpenCV has GStreamer (the SIYI A8 mini is read through it)"
    else
        bad "this OpenCV has no GStreamer: set camera.rtsp.transport_api: ffmpeg, and expect 37 ms more delay"
    fi
fi

if [ "$PROBLEMS" -eq 0 ]; then
    echo "host-setup: everything is in place"
    exit 0
fi
echo "host-setup: $PROBLEMS problem(s)"
exit 1
