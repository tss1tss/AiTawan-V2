# Analysis of customer flows from another node-based tool (`.npj`)

> Written 2026-10-10. Source: 6 `.npj` files the owner uploaded (ai_tech_v302_cal, AjinomotoV14, 14,
> 4_defind_error, ver_3_0_0_1, ver_4_0_0_3). The tool is **probably CiRA CORE** (a topic name
> `cira_image_service` appears), not confirmed. ~1,000 nodes, 35 node types in total.
> Purpose: learn what real factory projects need so AiTawan Platform can do the same jobs better.
> Nothing here is a decision yet; decisions go to `DECISIONS.md`.

## 1. File format (for reference only)

- JSON: `{"scene_array": [{"name": "...", "data": "<JSON string>"}]}` — one file holds several **scenes** (tabs).
- Scene data: `nodes`, `connections`, `scene_data` (view position / zoom).
- Node: `id` (GUID), `model.name` (node type), `model.data` (settings), `position {x, y, fix}`,
  `ngo.comment {data, show}`, often `node_enable`.
- Connection: `out_id`, `out_index` → `in_id`, `in_index` (same idea as our `source_port`).
- A message carries a JSON `payload` and an image.

## 2. What the projects do

| File | Job |
|---|---|
| ai_tech_v302_cal | Find bags in camera image → pixel offset → robot coordinates (mm/px ratio) → MQTT to robot. Camera undistort, two-stage detection, reference points stored in Excel. |
| AjinomotoV14 | Robot bag picking, 4 layouts (scenes Flow/type3/type4), zone counting, XY distance measuring, MQTT Pub + Sub (robot trigger). |
| 14, 4_defind_error | Bag counting per zone, layout classification, 17 MQTT topics for error codes. |
| ver_3_0_0_1, ver_4_0_0_3 | Car inspection: 4 IP cameras over RTSP (FrontLH/RH, RearLH/RH), anomaly detection against a "golden" model, results to PLC over serial (COM port), VIN read. |

Common shape of every project: **camera → AI → decision logic → output to PLC / robot**, plus an **HMI screen**
for operators.

## 3. Node usage (all 6 files)

| Node type | Count | What it is |
|---|---|---|
| JavaScript | 160 | Small logic scripts; `setGlobal` (466 calls), `getGlobal` (161), `print`/`println` |
| FlowDataSet / FlowDataGet | 119 / 37 | Named data channels between scenes and to HMI widgets |
| PythonScript / Python+ | 71 / 14 | Python code (cv2, numpy, serial, torch, json) |
| ImageCapture | 57 | Save images (png/jpg, fixed / payload / custom name) |
| HMI: Text, Image, LED, Button, Label | 45, 25, 15, 12, 2 | Operator screen widgets, bound by data name; Text/LED run JS on payload |
| Debug / DebugGlobal | 41 / 4 | Show payload / show global variables |
| Delay | 34 | Wait N ms |
| IfElse / Mux | 29 / 14 | JS condition → 2 outputs / up to 10 outputs (`mux0`…`mux9`) |
| AutoRun / ButtonRun | 28 / 16 | Start automatically / manually |
| MqttPub / MqttSub | 26 / 4 | MQTT (host, port, topic, QoS, SSL / cert option) |
| DeepDetect / DeepD->D | 26 / 6 | Object detection (several models, CPU/CUDA per model, ROI rect or polygon, tracking) / two-stage detection (object inside object) |
| GstCam | 25 | GStreamer camera, several RTSP cameras in one node |
| PipeConnection | 20 | Connects flow parts (exact behaviour not verified) |
| ZoneCounterP | 17 | Count detections inside named polygon zones (color, alpha) |
| ImageSlide / ImageCall / WebCam | 16 / 10 / 1 | Image sources |
| Gray | 14 | Grayscale (same idea as our built-in Gray) |
| GroupNote | 14 | Colored note frame to group nodes on the canvas |
| Cart-XY | 12 | Distance between named points |
| CamCalib | 8 | Lens undistortion (fx, fy, cx, cy, k1–k5) |
| DeepTrain | 5 | Training inside the flow (YOLOv4-tiny, augmentation) |
| Rectangle, RelaySwitch | 2, 1 | Draw rectangle / on-off switch with 2 inputs (not verified) |

## 4. Comparison with AiTawan Platform

| Theirs | Ours |
|---|---|
| Node canvas, JSON file, port-indexed wires | Same idea (`.aiflow`, `source_port`) |
| ButtonRun / AutoRun | Trigger / AutoTrigger |
| Debug, Delay, ImageSlide | Debug, Delay, Image Slide |
| WebCam / ImageCall / GstCam | Camera Input (no RTSP multi-camera yet) |
| PythonScript / Python+ | Python Script + Node Builder boxes (setup separated from `process()`) |
| DeepDetect (CPU/CUDA) | Object Detection Model (`.aimodel`, ONNX/PyTorch, CPU/CUDA) |
| DeepTrain (in the flow) | AiTawan Trainer (separate program) — same YOLOv4-tiny family |
| IfElse / Mux | Multi-output boxes (Node Builder routing template) |
| Gray | Built-in Gray |

## 5. Features we lack, by real usage

1. **Global variables** (set / get / has) + a node or panel to watch them.
2. **HMI screen** bound to the flow (Text, Image, LED, Button, Label) + named data channels.
3. **Multi-way condition nodes** (if/else, switch with N outputs) usable without writing a box.
4. **Communication:** Serial (pyserial), MQTT Pub/Sub. (Modbus not seen in these files.)
5. **ImageCapture** — links naturally to our Trainer datasets.
6. **Zone counter**, distance measuring, camera calibration (undistort).
7. **RTSP / multi-camera** source.
8. Several scenes per file, group notes, node comments, lock node position, enable/disable per node.

## 6. Weak points in their flows we can do better

1. **Whole scenes copied** (Flow/type3/type4 = 54 identical nodes each; Main/aaaaa ≈ 180 nodes) → we need
   **subflows / reusable groups**.
2. **Constants hard-coded in many nodes** (robot points repeated in 3 nodes; Windows and Linux paths mixed) →
   project-level settings / variables.
3. **Serial port opened and closed for every message** (PythonScript runs the whole script each time) → our
   setup-once / `process()` split is the right design; a Serial node should keep the port open.
4. **Camera passwords stored as plain text.** The GstCam node keeps full RTSP URLs including user name and
   password inside the flow file. Anyone who receives the `.npj` gets the camera login.
   **Rule for us:** never store camera (or MQTT / any device) passwords as plain text in `.aiflow`. Keep the
   credential out of the flow file (e.g. Windows Credential Manager / DPAPI-encrypted local store, referenced by
   a name), show it masked in the settings dialog, and never write it to logs or debug output. Flows must be
   shareable without leaking logins. (Exact mechanism still to be decided → `DECISIONS.md`.)
   This note intentionally does not repeat the credentials found in the source files; those files should not be
   shared further.

## 7. Do not copy (licensing rule §2.2)

- One Python+ node uses `ultralytics` (YOLOv8-OBB) → **AGPL**, not allowed.
- The car-inspection anomaly detector loads **torchvision ResNet18 ImageNet weights**
  (`resnet18-f37072fd.pth`) → not allowed. If we build golden / anomaly detection, use **DINOv2** features.
- DeepTrain likely relies on Darknet-family weights → not allowed.
- Learn ideas and UI only; copy no code or weights.

## 8. Suggested backlog impact (owner to decide)

Candidates, in order of real usage: global variables + HMI → condition / switch nodes → Serial + MQTT →
ImageCapture → zone counter / measuring / calibration → RTSP cameras → subflows. Existing backlog item 1
(instance segmentation) has to be ranked against these.
