# Bench tests on the Pi

**Props off.** Every test here runs the camera, the Hailo and, for T9, the node with the FC link on the
bench: take the propellers off before powering the drone, and never run these on a drone in the swarm.

The same code and tests that run on the laptop run on the drone's Pi 5. The camera and the Hailo are
chosen by the app's own config (`--config`, `$SWARM_PAYLOAD_CONFIG`). On the laptop the backends are the
synthetic camera and the mock detector, so laptop numbers are only a proxy. **A missing device is a
FAIL, never a skip:** the hardware tests call `pytest.fail` with the reason, `tools/pi-suite.sh` counts
any skipped test as a failure, and the benchmark's verdict is FAIL when no frame or no inference was
measured.

## Install (once per Pi)

Prerequisites: the swarm-payload checkout `deploy/install.sh` was run from (`~/swarm-payload`), and a
swarm-orchestrator checkout that has the branch `integ/apiv2-on-db14b24f` (`~/swarm-orchestrator`). The
branch is local to the development laptop (not on origin, 2026-12-09): if the Pi's checkout lacks it, make
the export on the laptop with `git -C swarm-orchestrator archive -o swarm-export.tar integ/apiv2-on-db14b24f swarm
config`, copy the tar to the Pi and use `tar -xf swarm-export.tar -C /var/tmp/swarm-export` instead of the
archive line below. The stress suite's e2e test runs the node's own code from it and FAILS without it.

```
sudo systemctl stop swarm-payload                 # the camera and the Hailo have one user
cd ~/swarm-payload && git pull                    # the checkout deploy/install.sh was run from
python3 -m venv --system-site-packages /var/tmp/sp-test
/var/tmp/sp-test/bin/pip install pytest==9.2.0 hypothesis==6.170.34
# The stress suite's e2e test needs the node's own code (the orchestrator export):
mkdir -p /var/tmp/swarm-export
git -C ~/swarm-orchestrator archive integ/apiv2-on-db14b24f swarm config | tar -x -C /var/tmp/swarm-export
export PYTHONPATH=/var/tmp/swarm-export
```

## Run everything

```
PYTHON=/var/tmp/sp-test/bin/python tools/pi-suite.sh --config /etc/swarm-payload/config.yaml   # ~1 h 20 min
PYTHON=/var/tmp/sp-test/bin/python tools/pi-suite.sh --quick                                   # ~12 min
```

It writes `/var/tmp/swarm-payload-bench/<UTC time>/`: `summary.json` (each step PASS/FAIL, the
firmware's `get_throttled` and temperature before and after, the verdict), each step's JUnit XML and
log, `bench.json`, and one JSON per stress test. Exit status 0 only if every step passed.

## The tests

| Bench test | Command (one step of pi-suite.sh) | Duration | Pass threshold | What it proves, and why the threshold |
|---|---|---|---|---|
| T1 clock | `pytest -m hardware -k t1` | 5 s | capture before arrival by 0..3 frame periods, basis not `arrival` | The capture time is the sensor's CLOCK_MONOTONIC stamp, the clock the node's pose history uses; more than a couple of periods would mean a wrong clock or a stale buffer. |
| T2 exposure (LED) | manual: an LED blinking at a known monotonic time, filmed | 10 min | residual < 2 ms | `SensorTimestamp - ExposureTime/2` is mid-exposure of the first row; the LED fixes the row term and gives `camera.readout_us`. Needs the LED rig. |
| T3 `.hef` on 4.23 | `pytest -m hardware -k t3` | 10 s | opens on HailoRT 4.23.0 via the scheduler, inference < 200 ms | The model, its sidecars and the pinned runtime agree; a mismatch is refused at open, not discovered in flight. |
| T4 parity | manual: the prototype's `yolo.py` and this app on the same 100 frames | 15 min | IoU > 0.95, same labels | The preprocessing (letterbox 114, BGR to RGB, inverse map) matches the model's training. |
| T5 leak at 1 fps | `pytest -m hardware -k t5` (`SWARM_PAYLOAD_LEAK_S`, 300) | 5 min | 300 +- 2 frames, every request released | At 1 fps every other read times out; the old code leaked a buffer per timeout and stopped after four. |
| T6 stall / unplug | manual: cover or unplug the camera ribbon with the service running; also boot with the camera unplugged and plug it in | 5 min | `camera-stalled` < 3 s, frames again < 10 s after the camera returns (30 s at the backoff cap); boot without a camera: service up and degraded, detection after the camera appears | Readiness shows the fault and the app recovers without a restart. Whether libcamera sees a camera that appears after the process started is only verifiable here. |
| T7 Hailo unload | manual: `sudo rmmod hailo_pci; sleep 10; sudo modprobe hailo_pci` with the service running | 2 min | `detector` degraded, then recovered; the node unaffected | The detector stage's reopen with backoff on real device loss. |
| T8 soak | `python -m swarm_payload.bench --config ... --duration 3600` (then 24 h) | 1 h / 24 h | camera >= 90 % of the configured fps (30 fps), p95 `capture_to_accepted_less_pose_wait` < 100 ms, CPU within the unit's 180 % quota, SoC < 80 degC, `get_throttled` 0x0, flat RSS (end - start < 16 MB), no VIO drops | Sustained load in the drone's thermal envelope; the firmware throttles from 80 degC. |
| T9 pose skips | the service against the node with the FC link (`--real-node` on a bench node, never the live swarm) | 10 min | `skipped:pose-unavailable:*` < 5 % of published | The default `pose_wait_ms` (300) covers the node's 5 Hz attitude. |
| T10-T13 | video, ESP-NOW, HM30 link, encode | - | - | The video process; not this app. Video out's own UDP path: "Video out over UDP" below. |
| unit + stress | `pytest`, `pytest -m stress` | 1 + 10 min | all pass | The same suites as the laptop, on the Pi's CPU (budgets: app overhead p99 < 2 ms/frame at 30 fps, no per-frame allocation growth, the slow-node and soak invariants). |
| thermal sources | `pytest -m hardware -k thermal` | 1 s | sysfs temperature within 3 degC of `vcgencmd measure_temp`; `rpi_volt` present | The status file's `thermal` reads real sensors. |

## Video out over UDP (sink `udp`, drone 1)

`tools/udp_sender_bench.py` runs video out's UDP path (VideoOut, the ffmpeg child, `udpsend.UdpSender`) as a
separate process beside the service: synthetic 1280x720 frames at 15 fps with a noisy patch (x264 reaches its
2000 kbit/s cap) and the real overlay header. It never touches the service, its configuration or the FC. On the
ground, `tools/udp_receiver_check.py` listens, writes the stream to a file and measures it (datagrams per second,
gaps, MPEG-TS alignment, and how late each picture arrived against the steady state, from its PTS: no common
clock needed); check the file with `ffmpeg -v error -i OUT -f null -`.

```
# Pi (copy src/ and tools/ to /tmp first; remove them afterwards)
PYTHONPATH=src nice -n 19 python3 tools/udp_sender_bench.py --target 192.168.144.30:5699 --seconds 60
# laptop, then on the Pi --target <laptop IP>:<port>
python3 tools/udp_receiver_check.py --port 5698 --seconds 45 --out /tmp/live.ts
```

| Run | Pass | Measured on drone 1, 2026-12-22 (Pi 5, the service running beside it, `nice 19`; the laptop over the hotspot's Wi-Fi, not the HM30) |
|---|---|---|
| No station (`192.168.144.30`, nothing answers ARP), 70 s | `restarts` 0, no `-12`/`-9`, `receiver` `not_resolved`, drops counted | 0 restarts, 0 stalls, no warning or error logged; one `video-receiver` line (`not_resolved`); 138 probes, no video sent; 6478 `queue_drops` + 7389 `expired_drops` counted; sender thread 0.7 % of a core, encoder 19.8 %. The service's own ffmpeg `udp://` encoder, in the same 10 minutes: 19 `encoder-ended` (stalled, -9, "Cannot allocate memory"), one every ~31 s |
| To the laptop, 120 s | every datagram aligned, the file decodes, `queue_drops` 0 | 24146 sent, 24143 received (Wi-Fi), 203 datagrams/s, 2.07 Mbit/s, 0 decode errors, 1782 pictures; longest wait in the sender 153 ms; sender thread 2.6 % of a core, encoder 19.6 % |
| Receiver appears: sending to a closed laptop port for 20 s, then the receiver starts | first datagram at once; nothing old at the start | first datagram 6 ms after the receiver opened its port; the first pictures arrived 22-42 ms *earlier* than the steady state (no backlog); `receiver` `refused` while the port was closed, `reachable` 5 s after the last refusal; 0 restarts |

Found and fixed by these runs (each now has a regression test): the encoder's last frame was left in the
sender's queue at its end (a corrupt last picture); the queue's byte bound at the video rate (62.5 kB) cut key
pictures with their MPEG-TS overhead (3 drops in 35 s), now what the paced rate sends in `udp_queue_ms`
(93.75 kB); the `refused` state flapped with a 3 s hold (refusals came up to 3.2 s apart), now 5 s.
After the independent review (same day, the final code; the laptop by then on the Pi's switch by cable, so the
"no station" address was `192.168.144.99`): no station 60 s: 0 restarts, `not_resolved`, 119 probes and nothing
else sent (no video reached the kernel to arrive late), sender thread 0.57 % of a core, encoder 18.1 %; to the
laptop 30 s: 5889 sent, 5889 received, 0 decode errors, 436 pictures, `queue_drops` 0, first key picture 24.7 kB
(vbv-init=0.5; 70-74 kB before), longest wait in the sender 98 ms, one 253 ms arrival gap.
Not run: the HM30 ground unit receiving (the station appearing through ARP, `not_resolved` to `reachable`, is
covered by the unit tests on a controlled clock only); the Wi-Fi path showed gaps up to 0.96 s once that the
sender's counters place after the socket (no queue drop, longest wait 162 ms).

## Pi targets (T8, T13)

- 30 fps sustained at 1280x720 with the Hailo (`fps.camera` and `fps.detected` in `bench.json`).
- p95 capture-to-accepted under 100 ms excluding the pose wait (`latency_ms.capture_to_accepted_less_pose_wait.p95`).
- CPU within the unit's quota: `cpu_pct_of_one_core` < 180 (README "CPU budget").
- SoC under 80 degC (`summary.json` `throttled_after`, the status file's `thermal.soc_temp_c`), `get_throttled` 0x0.

The laptop runs (`python -m swarm_payload.bench --duration 30`) are a proxy for this code's overhead
only: the synthetic camera delivers no pixels and the mock detector does no inference.
