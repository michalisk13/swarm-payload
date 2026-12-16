#!/usr/bin/env bash
# ON THE LAPTOP: copy a drone's camera recordings, compare every file, and only then mark them as copied on the drone
# (the recorder may delete a copied flight when it needs the space, never another one). Deletes nothing itself.
#
#   deploy/pull-recordings.sh pi@drone-1.local [DIR]      DIR: default ~/flight-videos/drone-1.local
#
# The recording in progress is left out; run it again later: what is already here is not copied twice.
set -euo pipefail
[[ $# -ge 1 && $1 == *@* ]] || { sed -n '2,7p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
drone=$1 to=${2:-$HOME/flight-videos/${1#*@}} from=${FROM:-/var/lib/swarm-camera} failed=0
ssh=${SSH:-ssh} rsync=${RSYNC:-rsync}
mkdir -p "$to"
# In progress: clock.log written in the last half minute.
names=$($ssh "$drone" "cd $from && for d in */; do d=\${d%/}; [ -f \"\$d/COPIED\" ] && continue; [ -n \"\$(find \"\$d/clock.log\" -newermt '-30 seconds' 2>/dev/null)\" ] && continue; echo \"\$d\"; done")
for name in $names; do
  [[ $name =~ ^[0-9]{8}T[0-9]{6}Z-[0-9]+$ ]] || continue
  echo "== $name"
  if $rsync -a -e "$ssh" "$drone:$from/$name/" "$to/$name/" </dev/null &&
     different=$($rsync -anc --out-format=%n -e "$ssh" "$drone:$from/$name/" "$to/$name/" </dev/null | grep -v '/$' || true) &&
     [[ -z $different && -s $to/$name/clock.log ]]; then
    $ssh -n "$drone" "sudo touch $from/$name/COPIED" && echo "   copied and checked: $to/$name"
  else echo "   NOT complete: not marked as copied; run this again"; failed=1; fi
done
[[ -n $names ]] || echo "nothing new to copy"
# The AI app's detection log: every file again (the newest is still growing), only what changed is sent.
log=${DETECTIONS:-/var/lib/swarm-payload/detections}
if $ssh -n "$drone" "[ -d $log ]"; then
  if $rsync -a -e "$ssh" "$drone:$log/" "$to/detections/" </dev/null; then echo "detection log: $to/detections"
  else echo "detection log NOT copied: run this again"; failed=1; fi
else echo "no detection log on the drone"; fi
exit $failed
