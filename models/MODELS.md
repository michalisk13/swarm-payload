# Models

The model files sit in this folder **but are not in git** (see `.gitignore`): they are binary and large, and the
config pins each one by sha256 (`detector.hef_sha256`), so the app refuses any other file. This manifest is
committed and is the record of what each one is. Copy a model to `/opt/swarm-payload/models/<name>/` on a drone
(`deploy/config.targets_rgb_640.yaml`).

## targets_rgb_640: red, blue and yellow target pads (the demo model)

| Field | Value |
|---|---|
| Classes | 0 red, 1 blue, 2 yellow |
| Architecture | Ultralytics YOLO11n, detection, input 640×640 |
| Trained | 2026-12-03 (metadata date), by Marios (partner), on the coloured target pads ("bedsheets") |
| Source | Marios's `positioning_v3` (received 2026-12-09; `~/Downloads/positioning_v3 10.zip`, archive sha256 prefix 360fdac9abab2a25), folders `models/yolov11n_bedsheets_hailo/` and `models/yolov11n_bedsheets/` |
| Licence | AGPL-3.0, as stated in `metadata.yaml` (Ultralytics). Owner, 2026-12-12: licence not a concern for the demo. Ask Marios and the partner before the file goes to any shared or public place |
| Training images | **not included**: Marios holds the dataset. A fine-tune needs it, or new images (`docs/camera-integration-2026-12-16.md` T6) |

| File | Use | sha256 |
|---|---|---|
| `best.hef` | Hailo-8 compiled model, loaded by the app | `c5e4e926766637fd450bada66c36acd0d53603b635019dd0543f4864ac50e662` |
| `metadata.yaml` | class names, input size (read by the app) | `62f22e97182085a22660054e55038229acef9715cfe2a43764a020a5b082ff46` |
| `nms_config.json` | on-chip NMS settings | `63dda2f58e8eb5159072af2394ef9a37a277b3e4a3707385baba09c06b785291` |
| `best.pt` | PyTorch weights: the starting point for a fine-tune, then recompiled to `.hef` (new sha256 in the config) | `a058dbd1cb481ce37b43903a599b13fa9f9414b866fcfd92c5c8cf551b0e300a` |

**Not taken from his v3:** `yolovn11_640_*` (one class, "item") and `yolovn11_720_*` ("military_tank").

**Verify a copy:** `sha256sum models/targets_rgb_640/*`, compared with the table above.
