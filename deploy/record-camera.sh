#!/usr/bin/env bash
# Record the front camera's own stream on the drone, as it comes: no boxes, nothing re-encoded. Run by
# swarm-camera-recorder.service (deploy/install-recorder.sh); the AI app and the flight software do not know of it.
#
#   OUT/<UTC start>-<n>/video-000-00000.mkv ... one file a minute: a power cut costs the last seconds, not the flight
#   OUT/<UTC start>-<n>/pictures-<k>.txt      one line per picture: its arrival on the Pi (third column / 90000 = unix
#                                             seconds). Capture is earlier by the camera's delay (camera.latency_ms)
#   OUT/<UTC start>-<n>/clock.log             wall clock, seconds since boot, free MB, armed (1, 0, ? = not known),
#                                             every 5 s: a Pi has no clock battery, so the wall clock may jump when the
#                                             GPS time arrives
#
# Space. Under CLEAN_FREE_MB it deletes, oldest first and only until there is room again: bench recordings (the newest
# KEEP stay), then flights that have the file COPIED (deploy/pull-recordings.sh writes it after comparing every file).
# A flight without a checked copy is never deleted, and whatever is not surely a bench recording counts as a flight.
# Under MIN_FREE_MB it stops writing and waits: the flight software needs the disk.
# URL, OUT, MIN_FREE_MB, CLEAN_FREE_MB, KEEP, SEGMENT_S, NODE (the swarm node's health page) from the environment.
set -u
URL=${URL:-rtsp://192.168.144.25:8554/main.264}
OUT=${OUT:-/var/lib/swarm-camera}
MIN_FREE_MB=${MIN_FREE_MB:-2000}
CLEAN_FREE_MB=${CLEAN_FREE_MB:-3000}
KEEP=${KEEP:-3}
NODE=${NODE:-http://127.0.0.1:5001/healthz}
SEGMENT_S=${SEGMENT_S:-60}
TICK_S=${TICK_S:-5}

free_mb() { df -Pm "$OUT" | awk 'NR==2 {print $4}'; }
enough() { local f; f=$(free_mb); [[ $f =~ ^[0-9]+$ ]] && (( f >= MIN_FREE_MB )); }

armed() {  # 1 or 0 only when the node answers and hears the flight controller now; otherwise ? and why, in the log
  local h why="" _
  for _ in 1 2 3; do
    # No -f: a node that is not ready answers 503 for a second or two, with the same page (seen on drone 1).
    if ! h=$(curl -sS -m 1 "$NODE" 2>&1); then why="no answer: ${h:0:120}"
    elif [[ ! $h =~ \"flight_link\":[[:space:]]*\"ONLINE\" ]]; then why="the node does not hear the flight controller"
    elif [[ $h =~ \"armed\":[[:space:]]*true ]]; then echo 1; return
    elif [[ $h =~ \"armed\":[[:space:]]*false ]]; then echo 0; return
    else why="no armed state in the answer"; fi
    sleep 0.3
  done
  echo "record-camera: armed not known ($why)" >&2
  echo "?"
}
# Surely a bench recording: disarmed was read, armed never, and after the first reading never more than 20 s without
# one (too short to arm, fly, land and disarm unseen). Before the first reading the node is still starting: at most
# 3 minutes of that.
bench() {
  awk 'NF!=4 || $4!~/^[01?]$/ || $4=="1" {bad=1} NR==1 {first=$2} {last=$2}
       $4=="0" {if ($2-(zero ? seen : first) > (zero ? 20 : 180)) bad=1; zero=1; seen=$2}
       END {exit !(zero && !bad && last-seen<=20)}' "$1/clock.log" 2>/dev/null
}
room() { local f; f=$(free_mb); [[ ! $f =~ ^[0-9]+$ ]] || (( f >= CLEAN_FREE_MB )); }  # not readable: delete nothing
clean() {
  local name all=() benches=() copied=() i
  for name in $(ls -1 "$OUT" 2>/dev/null | LC_ALL=C sort); do  # only our own directories, never the one in use
    [[ $name =~ ^[0-9]{8}T[0-9]{6}Z-[0-9]+$ && ! -L $OUT/$name && -d $OUT/$name && $OUT/$name != "$dir" ]] && all+=("$name")
  done
  for name in "${all[@]}"; do
    if bench "$OUT/$name"; then benches+=("$name"); elif [[ -f $OUT/$name/COPIED ]]; then copied+=("$name"); fi
  done
  for (( i = 0; i < ${#benches[@]} - KEEP; i++ )); do
    room && return; rm -rf -- "${OUT:?}/${benches[i]}" && echo "record-camera: deleted the bench recording ${benches[i]}"
  done
  for name in "${copied[@]}"; do
    room && return; rm -rf -- "${OUT:?}/$name" && echo "record-camera: deleted the flight $name (it has a checked copy)"
  done
}

pid=""
stop() {  # ffmpeg closes its file on SIGTERM (a background job starts with SIGINT ignored); 5 s, then it is killed
  [[ -n $pid ]] || return 0
  kill -TERM "$pid" 2>/dev/null
  for _ in $(seq 1 50); do kill -0 "$pid" 2>/dev/null || break; sleep 0.1; done
  kill -KILL "$pid" 2>/dev/null
  wait "$pid" 2>/dev/null
  pid=""
}
# Only noted here and acted on in the loop, so that it may come many times (the unit's ExecStop repeats it): a stop between the start of ffmpeg and pid=$! would leave it running.
stopping=0
trap 'stopping=1' TERM INT

# A new directory for every start, also when the clock stands at the same second as before a power cut.
n=0; stamp=$(date -u +%Y%m%dT%H%M%SZ)
until mkdir "$OUT/$stamp-$n" 2>/dev/null; do
  n=$((n + 1)); (( n < 1000 )) || { echo "record-camera: cannot write in $OUT"; exit 1; }
done
dir=$OUT/$stamp-$n
echo "record-camera: $URL into $dir"

k=0 full=0 syncing=""
while (( ! stopping )); do
  room || clean
  if ! enough; then
    stop
    (( full )) || echo "record-camera: STOPPED: less than $MIN_FREE_MB MB free: copy the flights (deploy/pull-recordings.sh)"
    full=1
  elif [[ -z $pid ]] || ! kill -0 "$pid" 2>/dev/null; then
    [[ -n $pid ]] && { wait "$pid"; echo "record-camera: the stream ended (ffmpeg exit $?): trying again"; }
    full=0
    # setsid: a signal to the service's shell does not reach ffmpeg by another way than stop().
    # -copyts with the wall clock: the picture list carries each picture's arrival, not a time from zero.
    setsid ffmpeg -hide_banner -nostdin -nostats -loglevel error -rtsp_transport tcp -timeout 5000000 \
      -use_wallclock_as_timestamps 1 -i "$URL" \
      -map 0:v:0 -c copy -copyts -f segment -segment_time "$SEGMENT_S" -segment_format matroska \
      -reset_timestamps 1 "$dir/video-$(printf %03d "$k")-%05d.mkv" \
      -map 0:v:0 -c copy -copyts -f framecrc -flush_packets 1 "$dir/pictures-$(printf %03d "$k").txt" </dev/null &
    pid=$!; k=$((k + 1))
  fi
  echo "$(date +%s.%N) $(cut -d' ' -f1 /proc/uptime) $(free_mb) $(armed)" >>"$dir/clock.log" 2>/dev/null
  # Beside the loop, one at a time: on a busy disk it takes many seconds, and a stop or a full disk cannot wait.
  if [[ -z $syncing ]] || ! kill -0 "$syncing" 2>/dev/null; then
    sync -f "$dir" >/dev/null 2>&1 & syncing=$!
  fi
  (( stopping )) || { sleep "$TICK_S" & wait $!; }
done
stop
exit 0
