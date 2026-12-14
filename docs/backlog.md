# swarm-payload backlog

Open work for this repository. The swarm-side work (the node, API v2, guidance) is in swarm-orchestrator's
`docs/backlog.md`; rows there that depend on this repository say so. Each row: what, why, acceptance, status.

| # | Item | Accept | Status |
|---|---|---|---|
| P1 | **Adopt the useful features of Marios's app before the SIYI arrives** (owner, 2026-12-14). In order: T1 colour stability (white balance / exposure lock); T2 range in metres by PnP, sent as `distance_m`; T3 tracking IDs (ByteTrack's method, our own code); T4 the colour outline inside the box; T5 the SIYI RTSP source with a measured latency and gimbal angles; T6 training-data capture (**required**). Marios's code is reference only, never imported. Plan: [camera-integration-2026-12-16.md](camera-integration-2026-12-16.md) §1 | per row of the plan §1; tests per feature; `bench.py` before and after | ⏳ 2026-12-15 |
| P2 | **SIYI A8 mini on the bench** (owner, 2026-12-14): W1-W11 of the plan §2: connect, fix settings (1× zoom, follow mode, 40-45° down), colour, the LED delay test (stop and report above 300 ms), lens and mount calibration, the model on real target pads (5-40 m, 0-60°), range and outline, the Pi under load, end to end over API v2, the shadow-flight config | per row of the plan §2; every number recorded | ⏳ 2026-12-16 |
| P3 | **Model `targets_rgb_640` (Marios's red/blue/yellow YOLO11n)** in `models/` beside the code, not in git; record in [models/MODELS.md](../models/MODELS.md). Fine-tune with images from our camera (P1 T6) if P2 W7 shows a clear drop; Marios holds the original dataset | P2 W7 detection rate and confidence per distance and angle; a fine-tuned model gets a new row and sha256 in MODELS.md | ⏳ with P2 |
| P4 | **After Wednesday:** tiled detection for small, distant target pads (only if W7 shows misses at 30-40 m; measured on the Hailo first); annotated video and per-frame log (with swarm-orchestrator B184 and the `design/video-output` branch) | measured gain on recorded search footage; Pi CPU within budget | ⏳ after 2026-12-16 |
