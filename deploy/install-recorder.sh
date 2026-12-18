#!/usr/bin/env bash
# Install the front camera's recorder on the drone, start it at every power-up, and check that it runs: it records
# from arming until POST_S after disarming (deploy/record_camera.py), so on the bench it says WAITING.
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
  local a b last age
  echo "service:  $(systemctl is-active $UNIT 2>/dev/null || true), at power-up: $(systemctl is-enabled $UNIT 2>/dev/null || true)"
  echo "space:    $(df -Pm "$OUT" 2>/dev/null | awk 'NR==2 {print $4}') MB free (about 12 MB a minute while recording; cleans up under 3000, stops at 2000)"
  echo "flights without a checked copy or not surely bench are never deleted; $(ls -d "$OUT"/*/ 2>/dev/null | wc -l) recording(s), $(ls "$OUT"/*/COPIED 2>/dev/null | wc -l) copied"
  echo "memory:   $(du -sk /run/swarm-camera-recorder 2>/dev/null | cut -f1) kB in the ring (the stream passes through it; at most 64 MB)"
  # The last tick: wall clock, uptime, free MB, armed (1, 0, ?), state (waiting, recording, full).
  last=$(tail -n 1 "$OUT/recorder-clock.log" 2>/dev/null || true)
  age=$(awk -v now="$(date +%s)" '{print int(now - $1)}' <<<"$last")
  if [[ -z $last || ${age:-99} -gt 30 ]]; then echo "NOT RUNNING: no tick for ${age:-ever} s: journalctl -u $UNIT -n 20"; return 1; fi
  case $(awk '{print $5}' <<<"$last") in
    waiting) echo "WAITING: armed $(awk '{print $4}' <<<"$last") (1, 0, ? = not known); it records from the arm";;
    full) echo "NOT RECORDING: the disk is full: deploy/pull-recordings.sh, then it goes on"; return 1;;
    recording)
      a=$(size); sleep 12; b=$(size)  # pieces of 5 s reach the card each tick
      if (( b > a )); then echo "RECORDING: $(( (b - a) / 12288 )) kB a second into $(ls -td "$OUT"/*/ | head -1) (armed $(awk '{print $4}' <<<"$last"))"
      else echo "NOT RECORDING: journalctl -u $UNIT -n 20"; return 1; fi;;
    *) echo "unknown state: $last"; return 1;;
  esac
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
