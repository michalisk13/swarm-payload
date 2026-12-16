#!/usr/bin/env bash
# Point the SIYI A8 mini's gimbal and choose its mode during tests. Run on the drone's Pi.
#
#   gimbal.sh status            read the mode and the angles (changes nothing)
#   gimbal.sh 40                fpv mode, 40 degrees down (the default set-up; owner, 2026-12-15)
#   gimbal.sh 90                fpv mode, straight down
#   gimbal.sh 0                 fpv mode, level
#   gimbal.sh follow 30         follow mode, 30 degrees down    (also: lock, fpv)
#   gimbal.sh watch             print the angles twice a second until Ctrl-C
#
# The number is degrees DOWN from level (0..90); "up 10" looks 10 degrees up (0..25).
# Modes (SIYI's names): fpv = the camera is held fixed to the airframe, as if bolted on (the default:
#   it always looks where the drone looks; the angle is against the airframe, not the horizon);
#   follow = pitch and roll held steady against the horizon, yaw turns with the drone;
#   lock = the camera keeps its compass direction when the drone turns.
# A mode change recentres the gimbal, so this script always sets the angle after the mode.
# Every command reads the camera back and fails loudly if it did not do what was asked.
set -euo pipefail

# readlink: the script may be reached through a symlink (~/gimbal) and still finds the code beside it.
here="$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"
src="${SWARM_PAYLOAD_SRC:-$here/../src}"
cli() { PYTHONPATH="$src${PYTHONPATH:+:$PYTHONPATH}" python3 -m swarm_payload.siyi_cli "$@"; }

DEFAULT_MODE=fpv

usage() { sed -n '2,16p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit "${1:-2}"; }

# Degrees down (or "up N") -> the SDK's pitch, where down is negative.
pitch_of() {
  local dir=down value="$1"
  if [[ "$1" == up || "$1" == down ]]; then dir="$1"; value="${2:-}"; fi
  [[ "$value" =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "gimbal.sh: '$value' is not an angle in degrees" >&2; exit 2; }
  if [[ "$dir" == up ]]; then echo "$value"; else echo "-$value"; fi
}

[[ $# -ge 1 ]] || usage
case "$1" in
  -h|--help|help) usage 0 ;;
  status) cli probe ;;
  watch) cli attitude --watch 100000 --interval 0.5 ;;
  lock|follow|fpv)
    mode="$1"; shift
    if [[ $# -ge 1 ]]; then cli set-mode "$mode" --pitch "$(pitch_of "$@")"; else cli set-mode "$mode"; fi ;;
  *) cli set-mode "$DEFAULT_MODE" --pitch "$(pitch_of "$@")" ;;
esac
