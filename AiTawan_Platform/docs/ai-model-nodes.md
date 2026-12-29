# AI Model Nodes (Classification / Object Detection)

Run models trained with **AiTawan Trainer** inside a flow. Each node is a separate box in the library
(category **AI Vision**):

| Node | Model task | Output in `msg.payload[<output key>]` |
|---|---|---|
| **Classification Model** | `classify` | `{"model", "class", "conf", "top": [{"class", "conf"}], "backend", "time_ms"}` |
| **Object Detection Model** | `detect` | `{"model", "objects": [{"class", "conf", "box": [x1, y1, x2, y2]}], "count", "counts": {class: n}, "conf_threshold", "image_size": [w, h], "backend", "time_ms"}` |

Segmentation gets its own node together with instance-segmentation training in AiTawan Trainer (its output
format depends on that model).

## Settings (gear)

| Setting | Meaning |
|---|---|
| Name | Shown in the node header on the canvas (e.g. "Station 3 - scratch"). |
| Model file (.aimodel) | Exported from AiTawan Trainer: **Predict** tab → **ส่งออกไป AiTawan Platform…** |
| Backend | `ONNX Runtime (CPU)`, `ONNX Runtime (CUDA)`, `PyTorch (CPU)`, `PyTorch (CUDA)` |
| Output key | Key in `msg.payload`; give each model node its own key when several run in one flow. |
| Draw results | On: `msg.img` becomes a copy of the frame with the results drawn (node-owned shared-memory block). Off: `msg.img` passes through unchanged. |
| Top-k (classification) | Number of classes listed in `top`. |
| Min. confidence (detection) | `0` = threshold chosen on the validation set during training (best F1). |

The model is loaded on the first image and kept; it is reloaded only when the file (path, size or time) or
the backend changes. Loading and inference run in a worker thread (AGENTS.md rule 6). Errors (missing file,
wrong task, damaged file, backend not installed, no CUDA) appear in red on the node, with one log line.

## Backends

| Backend | Needs on the PC | Notes |
|---|---|---|
| ONNX Runtime (CPU) | `onnxruntime` **or** `onnxruntime-gpu` | Recommended default. |
| ONNX Runtime (CUDA) | `onnxruntime-gpu` + CUDA 12 / cuDNN 9 runtime + NVIDIA driver | If CUDA cannot start, the node reports it; it never falls back to CPU silently. |
| PyTorch (CPU / CUDA) | `torch` (CUDA build for CUDA) | Not bundled (several GB); for PCs that already have PyTorch. |

`onnxruntime` and `onnxruntime-gpu` must not be installed together (they overwrite each other). DirectML is
not offered: Microsoft has put DirectML in maintenance mode and its package conflicts with the CUDA one.

Install from source: `pip install -e .[onnx-gpu]` (NVIDIA PC) or `pip install -e .[onnx-cpu]`.
`--self-test` reports which backends are available ("AI model nodes" line).

**Not decided yet (release build):** whether the installer bundles `onnxruntime-gpu` and the CUDA/cuDNN
runtime DLLs (size, NVIDIA redistribution terms). Until then the release exe can open `.aimodel` files but the
ONNX backend needs the package on the build PC; test on the clean VM before shipping.

## The `.aimodel` file

One file, encrypted (AES-256-GCM, key compiled into Trainer and Platform):

```
b"AIMODEL\0" | header length (u32 LE) | header JSON | nonce (12) | ciphertext + tag
```

* header (readable): title, task, arch, classes, input size, backends, creation time, `payload_sha256`
* encrypted zip: `model.json` (input/decoding description), `model.onnx` and/or `model.ts` (TorchScript)
* `payload_sha256` → "damaged / incomplete, copy again"; failed authentication → "modified or not created by
  AiTawan Trainer" (the header is authenticated too, so changing the task or classes is detected)
* code: `AiTawan/core/aimodel.py` (identical copy in the trainer: `aitawan_trainer/aimodel_format.py`)

The key is inside the compiled program, so the encryption stops casual copying/inspection of the weights; it
cannot stop a determined attacker who takes the running program apart.

## Processing (must match the trainer)

* frame from shared memory (BGR uint8, grayscale or BGRA accepted) → RGB
* classification: resize to `size × size` (bilinear; OpenCV area filter when shrinking), `/255`, mean/std
* detection: letterbox exactly like the trainer (`r = size / max(w, h)`, rounded size, centred, grey 114)
* the network is raw: softmax, YOLO decoding (sigmoid xy with `scale_xy`, `exp(min(t, 4)) × anchor`,
  objectness × class), top-10000, per-class NMS (IoU 0.45, max 300) and mapping back to the original image are
  done in numpy (`AiTawan/core/inference.py`)
* Known difference: the trainer resizes with Pillow, the platform with OpenCV, so confidences can differ in
  the 2nd-3rd decimal. Check a few images against the trainer's Predict tab.

Supported models: every classification model, YOLOv3, YOLOv3-tiny, YOLOv4, YOLOv4-tiny. The torchvision
detectors (FCOS, RetinaNet, Faster R-CNN, SSDlite) cannot be exported yet.

## Tests

`tests/test_ai_models.py`: package checks, letterbox geometry, YOLO decode against a hand calculation, NMS,
both nodes end-to-end with a fake runtime (no onnxruntime / torch needed).
