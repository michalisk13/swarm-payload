#!/usr/bin/env bash
# Install the front camera's recorder on the drone, start it at every power-up, and check that it really records.
#
#   sudo deploy/install-recorder.sh            install or update, start, check
#   sudo deploy/install-recorder.sh status     changes nothing: is it recording, how much space is left
#   sudo deploy/install-recorder.sh remove     stop and remove it; the recordings stay in /var/lib/swarm-camera
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
DIR=/opt/swarm-camera-recorder UNIT=swarm-camera-recorder.service OUT=/var/lib/swarm-camera
[[ $EUID -eq 0 ]] || { echo "run it with sudo"; exit 1; }
size() { find "$OUT" -name 'video-*.mkv' -printf '%s\n' 2>/dev/null | awk '{s+=$1} END {print s+0}'; }
status() {
  local a b
  echo "service:  $(systemctl is-active $UNIT 2>/dev/null || true), at power-up: $(systemctl is-enabled $UNIT 2>/dev/null || true)"
  echo "space:    $(df -Pm "$OUT" 2>/dev/null | awk 'NR==2 {print $4}') MB free (about 12 MB a minute; cleans up under 3000, stops at 2000)"
  echo "flights without a checked copy or not surely bench are never deleted; $(ls -d "$OUT"/*/ 2>/dev/null | wc -l) recording(s), $(ls "$OUT"/*/COPIED 2>/dev/null | wc -l) copied"
  a=$(size); sleep 6; b=$(size)
  if (( b > a )); then echo "RECORDING: $(( (b - a) / 6144 )) kB a second into $(ls -td "$OUT"/*/ | head -1)"
  else echo "NOT RECORDING: journalctl -u $UNIT -n 20"; return 1; fi
}
case ${1:-install} in
  status) status;;
  remove) systemctl disable --now $UNIT || true; rm -rf "$DIR" /etc/systemd/system/$UNIT; systemctl daemon-reload
          echo "removed; the recordings stay in $OUT";;
  install)
    command -v ffmpeg >/dev/null || { echo "ffmpeg is missing: sudo deploy/host-setup.sh"; exit 1; }
    id swarm-payload >/dev/null || { echo "install the AI app first: sudo deploy/install.sh"; exit 1; }
    install -d -m 755 "$DIR"
    install -m 755 "$here/record_camera.py" "$DIR/record_camera.py"
    rm -f "$DIR/record-camera.sh"  # the first version
    install -m 644 "$here/$UNIT" /etc/systemd/system/$UNIT
    systemctl daemon-reload; systemctl enable -q $UNIT; systemctl restart $UNIT
    sleep 8; status;;
  *) sed -n '2,7p' "$0"; exit 2;;
esac
