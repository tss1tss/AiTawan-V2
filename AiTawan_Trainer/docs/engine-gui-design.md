# AiTawan Trainer: โครงสร้างข้อมูล, Engine, GUI (Labeling + Training) และ Checkpoint

**สถานะ:** ข้อเสนอการออกแบบ (ยังไม่ได้ implement) · **ต่อยอดจาก:** `V1.0.0.1\docs\trainer-design.md` (เรียกย่อว่า *TD*) · **โค้ดที่มีแล้ว:** `aitawan_dataset` (P0)

**กฎที่ใช้ตลอดเอกสาร (ข้อตัดสินใจ #5):** อะไรที่ไม่แน่ใจจะไม่ทำและไม่ใส่ รายการที่ตัดออกพร้อมเหตุผลอยู่ในหัวข้อ 7

---

## 0. สรุปสั้น

| หัวข้อ | ข้อเสนอ |
|---|---|
| **แอปเดียว 2 process** | โปรแกรม **AiTawan Trainer** (PySide6) มีหน้า Project / Label / Split / Train / Results โดย **process GUI ไม่ import `torch` เลย** การ train รันใน **process แยก** (`aitawan-train run`) คุยกันด้วย **ZeroMQ** เหมือน platform |
| **ความจริงอยู่ในไฟล์** | ทุกอย่างของ run อยู่ในโฟลเดอร์ `runs\<run_id>\` (config, status, log เหตุการณ์, checkpoint, รายงาน) ปิด GUI แล้วเปิดใหม่ หรือไฟดับ ก็ยังรู้สถานะและ train ต่อได้ |
| **Engine กลาง + Task adapter** | loop การ train, checkpoint, AMP, EMA, early stop, OOM และ NaN guard เขียนครั้งเดียว ส่วนงานแต่ละแบบ (classify / detect / segment) เป็น adapter ที่เสียบเข้าไป |
| **Checkpoint** | `last.pt` ทุก epoch **และทุก 15 นาที** (กลาง epoch ได้), เขียนแบบ atomic พร้อมสำรอง `last.prev.pt`, resume กลาง epoch ได้โดยไม่ข้ามหรือซ้ำภาพ, โหลดด้วย `torch.load(weights_only=True)` |
| **3 แบบของ "train ต่อ"** | **Resume** (run เดิมต่อจากจุดค้าง), **Train more** (run เดิมเพิ่ม epoch), **Fine-tune** (run ใหม่เริ่มจาก weights ของ run เก่า เช่นหลังเพิ่มภาพ) |
| **Labeling** | เครื่องมือวาด bbox / polygon / tag ระดับภาพ, autosave, undo, สลับ class ด้วยปุ่มตัวเลข, แผงปัญหาจาก `validate`, ส่งภาพที่ model ทายผิดกลับมาแก้ label ได้ในคลิกเดียว |

---

## 1. โครงสร้างข้อมูล

### 1.1 ความสัมพันธ์ของข้อมูล

```
Project ─┬─ Dataset (dataset.json + images + labels)        ← aitawan_dataset (มีแล้ว)
         ├─ Split ×N (train/val/test lists + SHA256)         ← aitawan_dataset (มีแล้ว)
         ├─ Run ×N ──┬─ อ้างถึง Split 1 ชุด + Dataset fingerprint
         │           ├─ TrainConfig (ค่าทั้งหมด, hash)
         │           ├─ Checkpoint (last / last.prev / best / epoch_XXXX)
         │           ├─ Events (train_log.jsonl) + Status (status.json)
         │           ├─ Eval (val ทุก epoch, test ครั้งเดียว) + Report
         │           └─ Export (.aimodel) ──→ AiTawan Platform (plugin "AI Inference")
         └─ .studio  (สถานะของเครื่องมือ labeling / GUI ไม่ใช่ข้อมูล train)
```

- **Run อ้างถึงข้อมูล ไม่คัดลอก:** เก็บชื่อ split + SHA256 ของทุก list + fingerprint ของ label ตอนเริ่ม ถ้าข้อมูลเปลี่ยนภายหลังจะรู้ทันที (หัวข้อ 1.5)
- **Run ต่อยอดกันได้:** `run.json` มี `parent_run` เมื่อเป็น Fine-tune จึงย้อนดูได้ว่าโมเดลนี้มาจากไหน

### 1.2 โฟลเดอร์ Project ทั้งหมด

```
D:\AiTawan-Projects\line1_defect\
├── dataset\                      (TD 2.2 – format aitawan-yolo-json/1)
├── splits\split_v1\              train.txt val.txt test.txt split.json report.json
├── runs\
│   └── 20261001-1432_detect_yolov4-tiny\
│       ├── run.json              ข้อมูลคงที่ของ run (หัวข้อ 1.4)
│       ├── config.json           TrainConfig ที่ resolve แล้ว (หัวข้อ 1.3)
│       ├── status.json           สถานะล่าสุด + heartbeat (GUI อ่านตัวนี้)
│       ├── train_log.jsonl       เหตุการณ์ทั้งหมด 1 บรรทัด/เหตุการณ์ (append-only)
│       ├── env.json              GPU, driver, CUDA, PyTorch, trainer version
│       ├── checkpoints\
│       │   ├── last.pt   last.json          ← สถานะล่าสุด (มี optimizer, RNG)
│       │   ├── last.prev.pt  last.prev.json ← สำรอง 1 รุ่นก่อนหน้า
│       │   ├── best.pt   best.json          ← เฉพาะ weights (+EMA) ของ epoch ที่ดีที่สุด
│       │   └── epoch_0050.pt …              ← เก็บเพิ่มตาม keep_every (ค่าเริ่มต้นปิด)
│       ├── eval\  val_history.json  test_report.json  report.html  plots\  samples\
│       ├── export\model.aimodel\
│       └── logs\trainer.log      log ข้อความสำหรับฝ่าย support
└── .studio\                      (GUI เท่านั้น ลบทิ้งได้โดยไม่เสียข้อมูล train)
    ├── studio.json               สี class, ค่าหน้าจอ, ภาพล่าสุดที่เปิด
    ├── review.json               สถานะตรวจของแต่ละภาพ (todo / labeled / reviewed)
    ├── thumbs\                   ภาพย่อ cache
    └── backups\                  สำรอง labels ก่อนงานแก้หลายไฟล์ (เช่น rename class)
```

- **`run_id`** = `YYYYMMDD-HHMM_<task>_<arch>` ถ้าชนกันเติม `-2`, `-3`
- **สถานะ GUI อยู่แยกใน `.studio\`:** ไม่ต้องแก้ format `aitawan-yolo-json/1` ที่ล็อกไว้แล้ว (`extra="forbid"`)

### 1.3 `TrainConfig` (pydantic, ไฟล์ `config.json`)

```json
{
  "schema": "aitawan-train-config/1",
  "task": "detect",
  "split": "split_v1",
  "model": {
    "arch": "yolov4-tiny",
    "init": { "kind": "distill", "teacher": "dinov2-vits14" },
    "mode": null
  },
  "input": { "size": 416, "letterbox": true },
  "batch": { "size": 32, "accumulate": 2, "oom_fallback": true },
  "optim": { "name": "sgd", "lr": 0.01, "momentum": 0.937, "weight_decay": 0.0005 },
  "schedule": { "epochs": 300, "warmup_epochs": 3, "kind": "cosine", "min_lr_ratio": 0.01 },
  "precision": "fp16",
  "ema": { "enabled": true, "decay": 0.9999 },
  "augment": { "preset": "default" },
  "eval": { "every_epochs": 1, "metric": "map50_95" },
  "early_stop": { "patience": 50, "min_delta": 0.0 },
  "checkpoint": { "every_epochs": 1, "every_minutes": 15, "keep_every_epochs": 0 },
  "data": { "workers": 4, "cache": "none" },
  "seed": 42
}
```

| ฟิลด์ | ค่าที่เลือกได้ | หมายเหตุ |
|---|---|---|
| `task` | `classify`, `detect`, `segment_semantic`, `segment_instance` | |
| `model.init.kind` | `pretrained` (DINOv2), `distill`, `scratch`, `from_run` | `from_run` ต้องมี `run` + `checkpoint` (`best`/`last`) ตาม TD 4.2 (ค) |
| `model.mode` (classify) | `linear`, `finetune_last_k` (+`k`) | `full` fine-tune ของ ViT-L ไม่มีให้เลือก (TD 4.9) |
| `precision` | `fp16` (ค่าเริ่มต้น), `bf16`, `fp32` | RTX 30 series รองรับ bf16 |
| `data.cache` | `none`, `ram`, `disk` | `disk` เก็บภาพที่ decode + resize แล้วใน `runs\…\cache` หรือ cache ของ project |

- **Preset (Fast / Balanced / Accurate)** คือชุดค่าของ `TrainConfig` ที่ GUI เติมให้ ผู้ใช้แก้เพิ่มในหน้า Advanced ได้
- **`config.json` เก็บค่าที่ resolve แล้วทั้งหมด:** ไม่มีค่า "auto" หลงเหลือ รันซ้ำได้ตรงตัว และมี `config_hash` (SHA256 ของ JSON แบบเรียง key) เก็บใน `run.json`

### 1.4 `run.json`, `status.json`, `train_log.jsonl`

**`run.json`** (เขียนครั้งเดียวตอนสร้าง run เพิ่มแค่ส่วน `resumes`):
```json
{
  "schema": "aitawan-run/1",
  "run_id": "20261001-1432_detect_yolov4-tiny",
  "created": "2026-10-01T14:32:05+07:00",
  "kind": "new",
  "parent_run": null,
  "config_hash": "5b1f…",
  "split": { "name": "split_v1", "sha256": { "train": "…", "val": "…", "test": "…" } },
  "dataset_fingerprint": "c09e…",
  "classes": ["scratch", "dent", "stain"],
  "trainer_version": "1.0.1.0",
  "resumes": [ { "at": "2026-10-02T08:10:00+07:00", "from": "last.pt", "epoch": 118, "step": 51220 } ]
}
```
`kind` = `new` | `train_more` | `fine_tune`

**`status.json`** (เขียนทับแบบ atomic ทุก ~5 วินาที):
```json
{
  "state": "running", "pid": 12345, "heartbeat": "2026-10-01T16:02:11+07:00",
  "epoch": 57, "epochs": 300, "step": 24510, "samples_in_epoch": 1664,
  "best": { "metric": "map50_95", "value": 0.612, "epoch": 51 },
  "eta_seconds": 23110, "last_checkpoint": "2026-10-01T15:58:40+07:00",
  "control": { "rep": "tcp://127.0.0.1:53811", "pub": "tcp://127.0.0.1:53812", "token": "…" },
  "message": null
}
```

**`train_log.jsonl`**: 1 บรรทัดต่อเหตุการณ์ ต่อท้ายไปเรื่อย ๆ (ไม่เขียนทับ)

| `type` | ส่งเมื่อ | ข้อมูลหลัก |
|---|---|---|
| `run_start` / `resume` | เริ่มหรือ resume | config_hash, epoch/step ที่เริ่ม |
| `step` | ทุก 20 step หรือทุก 1 วินาที (อย่างใดถึงก่อน) | loss แยกส่วน, lr, it/s, VRAM ที่ใช้ |
| `epoch_end` | จบ epoch | loss เฉลี่ย, เวลา |
| `eval` | ประเมิน val เสร็จ | metric ทั้งหมด + ค่าหลัก, is_best |
| `checkpoint` | บันทึกเสร็จ | ไฟล์, ขนาด, เวลาที่ใช้, เหตุผล (epoch / timer / manual / stop) |
| `warning` | เช่น OOM fallback, NaN rollback, ดิสก์ใกล้เต็ม | code + ข้อความไทย/อังกฤษ |
| `state` | เปลี่ยนสถานะ (หัวข้อ 2.7) | state เดิม → ใหม่ |
| `test_report` | ประเมิน test เสร็จ | path รายงาน + ค่าหลัก |
| `error` / `run_end` | จบ | สาเหตุ, traceback อยู่ใน `logs\trainer.log` |

GUI วาดกราฟจากไฟล์นี้ได้ทันทีตอนเปิด run เก่า และใช้เหตุการณ์เดียวกันจาก ZMQ PUB ตอนกำลัง train

### 1.5 Dataset fingerprint

```
fingerprint = SHA256( dataset.json (classes, tasks)
                    + สำหรับทุกไฟล์ใน train/val/test list: path + SHA256 ของเนื้อหา label JSON
                    + SHA256 ของแต่ละ list )
```

- **ไม่รวมไฟล์ภาพ:** ภาพใหญ่และ hash นาน label เปลี่ยนบ่อยกว่ามาก ส่วนการเปลี่ยนตัวภาพใน `validate` จะเจอเป็น `SIZE_MISMATCH` หรือไฟล์หาย
- **Trainer อ่าน label ทั้งหมดเข้าหน่วยความจำตอนเริ่ม:** ระหว่าง train ผู้ใช้แก้ label ใน GUI ได้โดยไม่กระทบ run ที่กำลังรัน GUI จะขึ้นป้าย "label เปลี่ยนหลังจาก run นี้เริ่ม"

### 1.6 `model.json` ใน `.aimodel` (ขยายจาก TD 4.6)

```json
{
  "schema": "aitawan-model/1",
  "task": "detect",
  "arch": "yolov4-tiny",
  "classes": ["scratch", "dent", "stain"],
  "input": { "width": 416, "height": 416, "channels": 3, "color": "RGB", "layout": "NCHW",
             "dtype": "float32", "scale": 0.00392156862745098, "mean": [0, 0, 0], "std": [1, 1, 1],
             "resize": "letterbox", "pad_value": 114, "exif_orientation": "ignore" },
  "output": { "format": "yolo_decoded", "boxes": "xyxy_pixels_of_input" },
  "postprocess": { "conf_threshold": 0.31, "nms_iou": 0.45, "max_detections": 300,
                   "threshold_source": "best F1 on val" },
  "onnx": { "file": "model.onnx", "opset": 17, "sha256": "…", "dynamic_batch": true },
  "metrics": { "split": "test", "map50": 0.912, "map50_95": 0.655, "per_class": { } },
  "provenance": { "run_id": "…", "config_hash": "…", "dataset_fingerprint": "…",
                  "split_sha256_test": "…", "trainer_version": "1.0.1.0", "exported": "…" }
}
```

- **ค่า threshold มาจาก val ไม่ใช่ test:** ตามข้อห้ามใน TD 4.4 (test ห้ามใช้เลือกค่าใด ๆ) ส่วน test ใช้รายงานผลเท่านั้น
- **`exif_orientation: "ignore"`:** ทั้งระบบใช้ pixel ตามที่เก็บในไฟล์ ไม่หมุนตาม EXIF (ตรงกับที่ `validate` เตือน `EXIF_ROTATION`) ฝั่ง platform ต้องไม่หมุนภาพเช่นกัน
- **`output` ของแต่ละ task:** ตัวอย่างนี้เป็นของ detection รูปแบบจริงของทุก task จะกำหนดตายตัวพร้อม test ตอน implement task นั้น (classify ใน P1, detect ใน P2)
- **ตอน export ระบบตรวจ:** ผลของ onnxruntime ต้องตรงกับ PyTorch ภายใน tolerance บนภาพ val 16 ภาพ ถ้าไม่ตรงจะ export ไม่สำเร็จ

---

## 2. Engine

### 2.1 Process และการสื่อสาร

```
┌──────────────────────── AiTawan Trainer (GUI process) ────────────────────────┐
│ PySide6 · aitawan_dataset · aitawan_trainer.protocol   (ห้าม import torch)      │
│ หน้า Project / Label / Split / Train / Results                                │
└───────┬───────────────────────────────▲───────────────────────────┬───────────┘
        │ สร้าง run: เขียน config.json   │ ZMQ SUB (events live)      │ ZMQ REQ
        │ แล้ว spawn process             │                            │ (pause/stop/save_now/status)
        ▼                               │                            ▼
┌──────────────────────── Trainer process: aitawan-train run <run_dir> ──────────┐
│ torch · CUDA · Engine · TaskAdapter                                            │
│ thread หลัก = loop การ train   ·   thread ควบคุม = ZMQ REP + PUB               │
│ เขียนไฟล์: status.json (ทุก 5 วิ), train_log.jsonl, checkpoints\, eval\       │
└────────────────────────────────────────────────────────────────────────────────┘
```

- **แยก process เหมือน platform (AGENTS.md ข้อ 1–2):** GUI เปิดเร็ว ไม่กิน VRAM และถ้า train crash (เช่น driver ล่ม) GUI ไม่ปิดตาม
- **ปิด GUI แล้ว train ยังรันต่อ:** เปิด GUI ใหม่จะอ่าน `status.json` แล้วต่อ ZMQ ตาม address ที่เก็บไว้
- **ZMQ bind เฉพาะ `127.0.0.1`** ด้วย port ที่ระบบเลือกให้ (ไม่ชนกับ 5555/5556 ของ platform) ทุกคำสั่งต้องแนบ `token` จาก `status.json`
- **CLI ใช้ช่องทางเดียวกัน:** `aitawan-train stop <run_dir>` ส่งคำสั่งเดียวกับปุ่ม Stop ใน GUI
- **1 GPU train ได้ทีละ run:** lock ที่ `%LOCALAPPDATA%\AiTawan\trainer\gpu.lock` ถ้ามี run อื่นรันอยู่ GUI จะแจ้งและไม่เริ่มซ้อน (8 GB ไม่พอสำหรับ 2 งานพร้อมกัน) ส่วนการ labeling ทำได้ตลอดเพราะไม่ใช้ GPU

### 2.2 โครงสร้าง package (แทนส่วน `aitawan_trainer` ใน TD 8)

```
aitawan_trainer\
├── protocol\        ← ไม่มี torch · GUI import ได้
│   ├── config.py      TrainConfig + presets + validate ค่าที่ขัดกัน
│   ├── run.py         RunDir (path ทั้งหมด), run.json / status.json อ่าน-เขียนแบบ atomic
│   ├── events.py      ชนิดเหตุการณ์ (pydantic) + อ่าน train_log.jsonl
│   └── control.py     คำสั่ง ZMQ + client
├── runtime\
│   ├── main.py        entry ของ `aitawan-train run` / resume / evaluate / export / doctor
│   ├── control_server.py  thread ZMQ REP+PUB, heartbeat
│   ├── guards.py      disk space, Windows sleep guard, gpu.lock
│   └── doctor.py
├── engine\
│   ├── trainer.py     loop หลัก (หัวข้อ 2.4)
│   ├── checkpoint.py  save/load/rotate/verify (หัวข้อ 3)
│   ├── sampler.py     DeterministicSampler (หัวข้อ 2.5)
│   ├── oom.py  nan_guard.py  ema.py  schedule.py
│   └── fingerprint.py
├── tasks\           ← TaskAdapter ต่องาน
│   ├── base.py  classify.py  detect.py  segment_semantic.py  segment_instance.py
├── data\  models\  losses\  metrics\  report\  export\  store\      (ตาม TD 8)
└── gui\             ← PySide6 (หัวข้อ 4–5) import เฉพาะ protocol + aitawan_dataset
```

มี test อัตโนมัติตรวจว่า `aitawan_trainer.gui` และ `aitawan_trainer.protocol` ไม่ import `torch` ทั้งทางตรงและทางอ้อม

### 2.3 TaskAdapter: สิ่งที่แต่ละงานต้องมี

```python
class TaskAdapter(Protocol):
    task: str                                     # "classify" | "detect" | ...
    primary_metric: str                           # ใช้เลือก best, เช่น "macro_f1", "map50_95", "miou"
    higher_is_better: bool

    def build_model(self, cfg: TrainConfig, store: ModelStore) -> nn.Module: ...
    def trainable_parameters(self, model) -> list[nn.Parameter]: ...
    def build_dataset(self, cfg, items: list[Annotation], subset: str) -> Dataset: ...
    def collate(self, samples) -> Batch: ...
    def train_step(self, model, batch) -> dict[str, Tensor]:   # {"loss": ..., "loss_box": ...}
    def evaluate(self, model, loader) -> EvalResult: ...       # metrics + ค่าหลัก + ข้อมูลกราฟ
    def predict_samples(self, model, loader, n) -> list[SamplePrediction]: ...   # ภาพตัวอย่างในรายงาน
    def export_spec(self, model, cfg) -> ExportSpec: ...       # input/output ของ ONNX + postprocess
```

- **Engine ไม่รู้จัก YOLO หรือ DINOv2:** รู้แค่ interface นี้ การเพิ่มงานใหม่จึงไม่ต้องแตะโค้ด checkpoint, OOM guard หรือ GUI
- **Classification linear probe มีทางลัด:** backbone ถูก freeze จึงคำนวณ feature ของทุกภาพครั้งเดียวเก็บ cache แล้ว train แค่ head ภายในไม่กี่วินาทีถึงนาที (ใช้ได้เฉพาะตอนไม่เปิด augmentation ซึ่งเป็นค่าเริ่มต้นของ linear probe)

### 2.4 Loop การ train และจุดที่ตรวจคำสั่ง

```python
state = restore_or_init()                       # หัวข้อ 3.4
for epoch in range(state.epoch, cfg.epochs):
    sampler.set_epoch(epoch, start_sample=state.samples_in_epoch)
    for batch in loader:
        with autocast(precision):
            losses = adapter.train_step(model, batch)
        scaler.scale(losses["loss"] / accumulate).backward()
        if micro_step_complete():               # ครบ accumulation
            scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)
            ema.update(model); scheduler.step(); state.step += 1
            nan_guard.check(losses, scaler)     # หัวข้อ 2.8
            emit_step_event_throttled()
            # ---- จุดปลอดภัย (safe point): ครบ optimizer step แล้วเท่านั้น ----
            handle_control()                    # pause / stop / save_now
            if checkpoint_timer_due(): save("last", reason="timer")
    state.epoch += 1; state.samples_in_epoch = 0
    if eval_due(): result = adapter.evaluate(ema_model, val_loader); update_best(result)
    save("last", reason="epoch")
    if early_stop.should_stop(): break
finalize(): test_once_with_best() → report → state = "completed"
```

- **Checkpoint และคำสั่งจากผู้ใช้ทำงานเฉพาะที่ safe point:** คือหลัง optimizer step ครบ accumulation จึงไม่มีทางได้ checkpoint ที่ gradient ค้างครึ่ง ๆ
- **ประเมิน val ด้วย EMA weights** (ถ้าเปิด EMA) และ `best.pt` เก็บ EMA weights ที่ใช้ประเมิน
- **Test ทำครั้งเดียวตอนจบ** ตาม TD 4.4 ถ้าผู้ใช้กด Stop ก่อนจบ GUI จะถามว่าจะประเมิน test ด้วย `best.pt` ตอนนี้เลยไหม

### 2.5 Data pipeline

- **DeterministicSampler:** ลำดับภาพของ epoch `e` = `permutation(seed, e)` จึงสร้างซ้ำได้เสมอ ตอน resume ข้ามไปที่ภาพลำดับ `samples_in_epoch` ได้ทันทีโดยไม่ต้องโหลดภาพที่ข้าม
- **Random ของ augmentation ผูกกับภาพ:** แต่ละภาพใช้ RNG ที่ seed จาก `(seed, epoch, ตำแหน่งภาพใน epoch)` ผลการสุ่มจึงไม่ขึ้นกับจำนวน worker หรือการ resume ภาพเดียวกันใน epoch เดียวกันได้ augmentation เหมือนเดิม
- **ใช้ตำแหน่ง "ภาพ" ไม่ใช่ "batch":** ถ้า OOM fallback ลด batch กลาง epoch การนับยังถูกต้อง
- **Windows:** DataLoader ใช้ `spawn` จึงต้องให้ dataset pickle ได้ (ไม่เก็บ handle ของไฟล์หรือ lambda) ค่าเริ่มต้น `workers = min(4, CPU−1)` พร้อม `persistent_workers` และ `pin_memory`
- **Cache (ทางเลือก):** `ram` สำหรับ dataset เล็ก, `disk` เก็บภาพที่ resize แล้ว (key = SHA ของไฟล์ภาพ + ขนาด input) ช่วยได้มากเมื่อภาพต้นฉบับใหญ่ เช่น 12 MP แต่ train ที่ 416
- **อ่าน label ครั้งเดียวตอนเริ่ม:** ใช้ `aitawan_dataset` ตรวจแบบเดียวกับ `validate` ถ้ามี ERROR จะไม่เริ่ม train

### 2.6 คำสั่งควบคุม (ZMQ REQ/REP)

| คำสั่ง | ผล | ตอบกลับ |
|---|---|---|
| `status` | อ่านสถานะ | เหมือน `status.json` |
| `pause` | หยุดที่ safe point ถัดไป, **บันทึก `last.pt`**, ถือ VRAM ไว้ | `ok` + เวลาที่หยุด |
| `resume` | ทำงานต่อจาก pause | `ok` |
| `stop` | หยุดที่ safe point, บันทึก `last.pt`, ปิด process (state = `stopped`) | `ok` |
| `save_now` | บันทึก `last.pt` ที่ safe point ถัดไป | ชื่อไฟล์เมื่อเสร็จ (ผ่าน PUB) |

- **คำสั่งเหล่านี้ตอบกลับทันที** (reply-first แบบเดียวกับ StartFlow/StopFlow ของ platform) แล้วงานจริงไปทำที่ safe point ส่วนผลลัพธ์แจ้งผ่านเหตุการณ์ PUB
- **ถ้า process ไม่ตอบเลย** (เช่น ค้างใน driver) GUI มีปุ่ม "บังคับปิด" ที่ใช้ได้หลังกด Stop ไปแล้ว 60 วินาที โดยจะ train ต่อได้จาก checkpoint ล่าสุด

### 2.7 สถานะของ Run

```
created ──start──► running ◄──resume── paused
                    │  ▲  └──pause──►──┘
                    │  └──resume (process ใหม่)── stopped / interrupted
                    ├──stop──► stopped
                    ├──จบ epoch หรือ early stop──► evaluating_test ──► completed
                    ├──error──► failed          (มี last.pt → resume ได้หลังแก้สาเหตุ)
                    └──process หาย / ไฟดับ──► interrupted   (GUI ตรวจพบจาก heartbeat)
```

- **ตรวจ `interrupted`:** `status.json` ยังเป็น `running` แต่ heartbeat เก่ากว่า 60 วินาที **และ** PID นั้นไม่มีอยู่หรือไม่ใช่ process ของ trainer แล้ว
- **เปิด GUI ครั้งถัดไป** จะแสดงป้าย "run นี้หยุดไม่ปกติ — Resume จาก epoch 118 (บันทึกเมื่อ 08:02)"

### 2.8 ตัวป้องกัน (Guards)

| ตัวป้องกัน | ทำงานอย่างไร |
|---|---|
| **CUDA OOM** | จับ `torch.cuda.OutOfMemoryError` → คืน memory → batch ÷ 2 และ accumulate × 2 (batch เสมือนเท่าเดิม) → ทำ step นั้นใหม่ → บันทึกค่าใหม่ใน checkpoint และแจ้ง `warning` ถ้า batch เหลือ 1 แล้วยัง OOM จะหยุดพร้อมคำแนะนำ (ลดขนาด input หรือเลือก model เล็กลง) |
| **NaN / Inf** | loss ไม่เป็นตัวเลขจริง 3 step ติดกัน หรือ GradScaler scale ต่ำกว่า 1e-4 → โหลด `last.pt` → ลด lr ครึ่งหนึ่ง → ทำต่อได้ 1 ครั้ง ถ้าเกิดซ้ำจะหยุดเป็น `failed` พร้อมข้อความ |
| **ดิสก์เต็ม** | ก่อนเริ่มตรวจว่ามีพื้นที่ ≥ ขนาด checkpoint × 3 + 1 GB และตรวจซ้ำก่อนบันทึกทุกครั้ง ถ้าไม่พอจะ pause และแจ้ง ไม่เขียนทับ `last.pt` เดิม |
| **Windows เข้า sleep** | ระหว่าง train เรียก `SetThreadExecutionState(ES_CONTINUOUS \| ES_SYSTEM_REQUIRED)` จอดับได้แต่เครื่องไม่หลับ และคืนค่าเมื่อจบ |
| **2 run พร้อมกัน** | `gpu.lock` (หัวข้อ 2.1) |
| **ข้อมูลเสีย** | ตรวจแบบ `validate` ก่อนเริ่ม ภาพที่เปิดไม่ได้ระหว่าง train จะถูกข้ามและนับรวมในเหตุการณ์ `warning` (เกิน 1% ของ dataset จะหยุด) |

---

## 3. Checkpoint และการ Train ต่อ

### 3.1 ไฟล์และนโยบาย

| ไฟล์ | บันทึกเมื่อ | เนื้อหา | ใช้ทำอะไร |
|---|---|---|---|
| `last.pt` | จบทุก epoch, **ทุก 15 นาที** (ตั้งได้), ตอน Pause/Stop, ปุ่ม "Save now" | สถานะครบ (หัวข้อ 3.2) | Resume |
| `last.prev.pt` | ทุกครั้งที่มี `last.pt` ใหม่ (ไฟล์เดิมเลื่อนมาเป็นตัวนี้) | เหมือน `last.pt` รุ่นก่อน | สำรองเมื่อ `last.pt` เสีย |
| `best.pt` | ทุกครั้งที่ val ดีขึ้น | weights ชุดที่ใช้ประเมิน (EMA ถ้าเปิด) + metric + config | Test, Export, Fine-tune |
| `epoch_NNNN.pt` | ทุก `keep_every_epochs` (ค่าเริ่มต้น 0 = ปิด) | เหมือน `best.pt` | ย้อนดู epoch เก่า |

- **คู่ไฟล์ `.json` (sidecar):** ทุก `.pt` มีไฟล์ `.json` เก็บ epoch, step, metric, เวลา, ขนาด, SHA256, `config_hash` และ `dataset_fingerprint` GUI อ่านไฟล์นี้ได้โดยไม่ต้องมี torch
- **ตั้งเวลาเป็นนาที ไม่ใช่แค่ต่อ epoch:** epoch ของ dataset ใหญ่อาจยาว 30–60 นาที ถ้าไฟดับจะเสียงานไม่เกิน 15 นาที

### 3.2 เนื้อหาใน `last.pt`

| กลุ่ม | รายการ |
|---|---|
| รุ่นของไฟล์ | `format: "aitawan-ckpt/1"`, `trainer_version`, `arch_signature` (SHA256 ของชื่อ + shape ของทุก parameter) |
| Model | `model_state` (**เฉพาะ parameter ที่ train ได้** ส่วนที่ freeze อ้างถึง model store ด้วย id + SHA256), `ema_state`, `ema_updates` |
| Optimizer | `optimizer_state`, `scheduler_state`, `scaler_state` (AMP) |
| ตำแหน่ง | `epoch`, `global_step`, `samples_in_epoch`, `elapsed_seconds` |
| ความสุ่ม | `rng.python`, `rng.numpy` (สถานะของ bit generator เป็นตัวเลขล้วน), `rng.torch_cpu`, `rng.torch_cuda` |
| การเลือก best | `best.metric`, `best.value`, `best.epoch`, `early_stop.bad_epochs` |
| ค่าที่เปลี่ยนระหว่างทาง | `oom.batch`, `oom.accumulate`, `nan_guard.rollbacks`, `lr_scale` |
| ความถูกต้องของข้อมูล | `config_hash`, `dataset_fingerprint`, `split_sha256` |

- **โหลดด้วย `torch.load(..., weights_only=True)`** (ค่าเริ่มต้นตั้งแต่ PyTorch 2.6) จึงไม่รันโค้ดที่ฝังในไฟล์
  - เงื่อนไข: ทุกค่าในไฟล์ต้องเป็น tensor, ตัวเลข, string, list หรือ dict เท่านั้น ห้ามมี numpy array หรือ object อื่น
  - มี test บังคับว่า checkpoint ของทุก task โหลดแบบนี้ได้
- **`best.pt` เก็บ weights ที่ใช้ประเมิน** ส่วนที่ freeze โหลดจาก model store ตอน test และ export
- **ไม่เก็บ parameter ที่ freeze:** checkpoint ของ linear probe บน DINOv2 จึงเล็กมาก (หลัก KB–MB) แทนที่จะเป็นหลายร้อย MB

### 3.3 เขียนแบบปลอดภัย (atomic)

```
1. torch.save → checkpoints\last.pt.tmp      2. flush + fsync
3. คำนวณ SHA256 ระหว่างเขียน                    4. last.pt → last.prev.pt  (os.replace)
5. last.pt.tmp → last.pt (os.replace)          6. เขียน last.json (atomic เหมือนกัน)
```

- **ไฟดับระหว่างขั้นใดก็ตาม** จะยังมีไฟล์ที่สมบูรณ์อย่างน้อย 1 ไฟล์ (`last.pt` หรือ `last.prev.pt`) และ `.tmp` ที่ค้างจะถูกลบตอนเริ่มครั้งถัดไป
- **ตอนโหลดตรวจ SHA256 เทียบกับ `.json`** ถ้าไม่ตรงหรือโหลดไม่ได้จะใช้ `last.prev.pt` แทนและแจ้งผู้ใช้
- **บันทึกใน thread หลักที่ safe point:** checkpoint ขนาด ~1 GB บน SSD ใช้เวลาไม่กี่วินาที ความเร็วจริงจะวัดใน P1 ถ้าช้าเกินไปจะพิจารณาเขียนใน thread แยกหลังคัดลอก state ไป CPU แล้ว

### 3.4 ขั้นตอน Resume

1. **ล็อก:** ได้ `gpu.lock` และ lock ของ run
2. **เลือกไฟล์:** `last.pt` → ถ้าเสียใช้ `last.prev.pt` → ถ้าเสียทั้งคู่ แจ้งว่าเริ่มใหม่ได้ หรือ Fine-tune จาก `best.pt`
3. **ตรวจความเข้ากันได้:**
   - `format` และ `arch_signature` ต้องตรงกับโค้ดปัจจุบัน
   - `config_hash` ต้องตรง (ยกเว้นฟิลด์ที่เปลี่ยนได้ในหัวข้อ 3.5)
   - `dataset_fingerprint` ต้องตรง ถ้าข้อมูลเปลี่ยน **ไม่ resume** และเสนอ Fine-tune แทน
4. **คืนสถานะ:** model, EMA, optimizer, scheduler, scaler, RNG ทั้งหมด, ค่า OOM (batch/accumulate)
5. **ต่อ data:** `sampler.set_epoch(epoch, start_sample=samples_in_epoch)`
6. **บันทึก:** เพิ่มรายการใน `run.json.resumes` และเหตุการณ์ `resume` ใน log แล้ว train ต่อ

### 3.5 "Train ต่อ" 3 แบบ

| | **Resume** | **Train more** | **Fine-tune** |
|---|---|---|---|
| ใช้เมื่อ | ไฟดับ, Stop, crash | train จบแล้วอยากเพิ่ม epoch | เพิ่มหรือแก้ภาพหรือ label, เปลี่ยน setting |
| Run | เดิม | เดิม (`kind` ในประวัติ = `train_more`) | **ใหม่** (`parent_run` = run เก่า) |
| จุดเริ่ม | `last.pt` ครบทุกอย่าง | `last.pt` ครบทุกอย่าง | weights จาก `best.pt` หรือ `last.pt` ส่วน optimizer เริ่มใหม่ |
| ข้อมูล | ต้องเหมือนเดิม | ต้องเหมือนเดิม | เปลี่ยนได้ (classes ต้องเหมือนเดิม หรือเพิ่มท้ายรายการ) |
| เปลี่ยนค่าได้ | `workers`, `cache`, นโยบาย checkpoint, `patience` | + `epochs` (เพิ่มเท่านั้น) | ทุกค่า |
| Learning rate | ต่อจากเดิม | cosine ช่วงใหม่จาก lr ปัจจุบันลงถึง min ในจำนวน epoch ที่เพิ่ม (ไม่กระโดด) | warmup ใหม่ ด้วย lr เริ่มต้นที่ต่ำกว่า (preset) |

- **ถ้าผู้ใช้เพิ่ม class ใหม่ตอน Fine-tune:** ชั้นสุดท้ายขยายขนาด โดย weights ของ class เดิมคงไว้และของ class ใหม่สุ่มเริ่มต้น ถ้าลบหรือสลับลำดับ class ต้องเริ่ม run ใหม่
- **Test set ของ Fine-tune:** ใช้ split ใหม่ที่สร้างด้วย `--base` หรือ `--reuse-test` จาก split เดิม ผล test จึงเทียบกับ run แม่ได้ GUI แสดงเทียบให้

### 3.6 ขนาด checkpoint (ประมาณการ, fp32)

| Model | Parameter ที่ train | `last.pt` ประมาณ | `best.pt` ประมาณ |
|---|---|---|---|
| DINOv2 ViT-S/B/L linear probe | head เท่านั้น | < 10 MB | < 5 MB |
| DINOv2 ViT-B fine-tune 4 block สุดท้าย (AdamW) | ~28 M | ~0.5 GB | ~0.1 GB |
| YOLOv4-tiny (SGD) | ~6 M | ~0.1 GB | ~0.03 GB |
| YOLOv4 (SGD) | ~64 M | ~0.8 GB | ~0.26 GB |

วิธีคิด: weights 4 byte ต่อ parameter ที่ train ได้; `last.pt` = weights + EMA + state ของ optimizer (SGD+momentum 1 ชุด, AdamW 2 ชุด); `best.pt` = weights ชุดเดียว ค่าจริงจะวัดใน P1/P2 แล้วนำไปใช้ในการตรวจพื้นที่ดิสก์

### 3.7 สิ่งที่รับประกันและไม่รับประกัน

- **รับประกัน:** หลัง resume ไม่มีภาพถูกข้ามหรือถูก train ซ้ำใน epoch นั้น, lr/EMA/optimizer ต่อเนื่อง, augmentation ของแต่ละภาพเหมือนกรณีไม่หยุด
- **ไม่รับประกันผลตรงกันทุกบิตกับกรณีที่ไม่หยุด:** CUDA/cuDNN บาง operation ไม่ deterministic ผลสุดท้ายจึงต่างกันเล็กน้อยในระดับเดียวกับการ train ซ้ำ 2 ครั้ง จะไม่อ้างว่า "เหมือนกันทุกบิต"

### 3.8 Test ของระบบ checkpoint

| Test | วิธี |
|---|---|
| Kill ระหว่าง train | สุ่ม kill process 20 ครั้งในจังหวะต่าง ๆ (รวมระหว่างเขียนไฟล์) ต้อง resume ได้ทุกครั้ง |
| ไฟล์เสีย | ตัดท้าย `last.pt` แล้ว resume → ต้องใช้ `last.prev.pt` อัตโนมัติ |
| ความต่อเนื่อง | train 2 epoch รวดกับ train 1 epoch + resume 1 epoch บน CPU แบบ deterministic → weights ต้องตรงกัน (บน CPU ทำได้) |
| resume กลาง epoch | หยุดที่ภาพลำดับ 37 → ลำดับภาพหลัง resume ต้องตรงกับกรณีไม่หยุด |
| `weights_only` | โหลด checkpoint ของทุก task ด้วย `weights_only=True` |
| OOM fallback | จำลอง OOM → batch ÷ 2 และค่าที่ได้ต้องอยู่ใน checkpoint หลัง resume |

---

## 4. GUI: Labeling

### 4.1 หลักการ

- **หน้า Label อยู่ในโปรแกรม AiTawan Trainer เดียวกัน** แต่ใช้แค่ PySide6 + `aitawan_dataset` จึงเปิดบนเครื่องที่ไม่มี GPU ได้ เช่นให้พนักงาน label บนโน้ตบุ๊ก
- **เขียนไฟล์ format เดียวกับที่ `validate` ตรวจ:** `labels\<rel>.json` แบบ `aitawan-yolo-json/1` และใช้ `Annotation` + `save_annotation` ของ `aitawan_dataset` โดยตรง จึงไม่มี format ที่สอง
- **Canvas ทำงานเป็น pixel แต่บันทึกเป็นค่า normalized** ตาม format และแสดงภาพตาม pixel ที่เก็บในไฟล์ (ไม่หมุนตาม EXIF) ให้ตรงกับที่ trainer เห็น

### 4.2 หน้าจอ

```
┌─ AiTawan Trainer ── line1_defect ─────────────────────────────────────── GPU: RTX 3060 Ti 8 GB ─┐
│ [Project] [Label] [Split] [Train] [Results]                                                    │
├───────────────────┬────────────────────────────────────────────────────┬─────────────────────┤
│ ค้นหา [_______]   │  V Select  B Box  P Polygon  | ◐ แสง  ⊡ Fit  100%  │ Classes             │
│ กรอง: [ทั้งหมด ▾] │ ┌────────────────────────────────────────────────┐ │ 1 ■ scratch   (412) │
│ ○ ยังไม่ label 38 │ │                                                │ │ 2 ■ dent      (130) │
│ ● label แล้ว  812 │ │            ┌─────────┐                         │ │ 3 ■ stain      (57) │
│ ◆ ตรวจแล้ว    500 │ │            │ scratch │                         │ │ [+ class] [จัดการ]  │
│ ⚠ มีปัญหา       3 │ │            └─────────┘      ◇─◇                │ ├─────────────────────┤
│───────────────────│ │                           ◇   ◇ dent           │ │ Objects ในภาพนี้    │
│ ▣ cam1/img_0001 ◆ │ │                             ◇─◇                │ │ ☑ scratch   ◻ diff. │
│ ▣ cam1/img_0002 ● │ │                                                │ │ ☑ dent      ◻ diff. │
│ ▣ cam1/img_0003 ○ │ └────────────────────────────────────────────────┘ │ ├─────────────────────┤
│ ▣ cam2/img_0107 ⚠ │  [◀ A]  128 / 1,353  [D ▶]   [N ภาพว่าง (background)] │ ภาพ: group [_____]  │
│ …                 │                                     [✔ ตรวจแล้ว R] │ tags [night ×] [+]  │
│                   │                                                    │ Image class: ◻ok ☑ng│
├───────────────────┴────────────────────────────────────────────────────┴─────────────────────┤
│ Problems (validate): 3   ⚠ BBOX_TINY cam2/img_0107 objects[2] …   บันทึกแล้ว 14:02:11  x=812 y=403 │
└──────────────────────────────────────────────────────────────────────────────────────────────┘
```

### 4.3 เครื่องมือและปุ่มลัด

| ปุ่ม | การทำงาน |
|---|---|
| `V` / `B` / `P` | Select-แก้ไข / วาด box (ลาก 2 มุม) / วาด polygon (คลิกทีละจุด, `Enter` หรือดับเบิลคลิกเพื่อปิดรูป, `Backspace` ลบจุดล่าสุด, `Esc` ยกเลิก) |
| `1`–`9` | เลือก class สำหรับ object ที่จะวาด หรือเปลี่ยน class ของ object ที่เลือกอยู่ |
| `Shift+1`–`9` | สลับ image class (classification) |
| `A` / `D` หรือ `←` / `→` | ภาพก่อนหน้า / ถัดไป (บันทึกอัตโนมัติก่อนเปลี่ยน) |
| `Ctrl+Z` / `Ctrl+Y` | undo / redo (แยกกองต่อภาพ ย้อนได้ไม่จำกัดขณะเปิดภาพนั้น) |
| `Del` | ลบ object ที่เลือก, หรือลบจุดของ polygon ที่เลือก |
| `Tab` / `Shift+Tab` | เลือก object ถัดไป / ก่อนหน้า |
| `Ctrl+Shift+V` | คัดลอก object ทั้งหมดจากภาพก่อนหน้า (ภาพต่อเนื่องจากกล้องเดียวกัน) |
| `N` | ทำเครื่องหมายว่า "ภาพว่าง ไม่มีวัตถุ" (เขียน `objects: []` อย่างตั้งใจ) |
| `R` | ทำเครื่องหมายว่าตรวจแล้ว |
| `E` | สลับ `difficult` |
| `H` | ซ่อน/แสดง label ทั้งหมด (ดูภาพเปล่า) |
| `Space`+ลาก, ล้อเมาส์, `F` | เลื่อน, ซูม, พอดีจอ (เหมือน canvas ของ platform) |

- **แก้ polygon:** ลากจุดเพื่อย้าย, `Alt`+คลิกบนเส้นเพื่อแทรกจุด
- **แก้ box:** ลากที่จับ 8 จุด และ box ถูกจำกัดไม่ให้ออกนอกภาพเสมอ จึงไม่เกิด `BBOX_OUT_OF_IMAGE` จากเครื่องมือของเรา
- **เส้น crosshair ตามเมาส์:** ช่วยวาง box ได้ตรงขอบวัตถุ
- **ปรับแสง/contrast เฉพาะการแสดงผล:** ไม่แก้ไฟล์ภาพ

### 4.4 พฤติกรรมสำคัญ

- **Autosave:** บันทึกเมื่อเปลี่ยนภาพ, ทุก 5 วินาทีหลังแก้ และตอนปิดโปรแกรม เขียนแบบ atomic (`write_json` ของ `aitawan_dataset`)
- **ไฟล์ถูกแก้จากที่อื่น:** ก่อนบันทึกตรวจ mtime ของไฟล์ label ถ้าเปลี่ยนจากตอนเปิด (เช่นมีคนแก้ผ่านโฟลเดอร์ที่แชร์) จะถามว่าจะเก็บฉบับไหน ไม่เขียนทับเงียบ ๆ
- **ภาพที่ยังไม่มี label ≠ ภาพว่าง:** ตรงกับกติกาของ `aitawan-dataset` คือต้องกด `N` เพื่อยืนยันว่าเป็นภาพว่าง
- **จัดการ class** (หน้า "จัดการ class"):
  - เพิ่ม class ได้ทุกเมื่อ (ต่อท้ายรายการ)
  - เปลี่ยนชื่อ หรือรวม 2 class เป็นหนึ่ง: แก้ทุกไฟล์ label พร้อมแถบความคืบหน้า และสำรอง `labels\` เป็น zip ใน `.studio\backups\` ก่อนเสมอ
  - ลบ class: ต้องยืนยันพร้อมบอกจำนวน object ที่จะหาย
  - สลับลำดับ class: ทำได้ แต่เตือนว่า run เก่าจะ resume ไม่ได้ (fingerprint เปลี่ยน)
- **แผง Problems:** รัน `validate` เบื้องหลัง (ไม่รวมการหาภาพซ้ำ) หลังบันทึก ดับเบิลคลิกปัญหาเพื่อกระโดดไปที่ภาพและ object นั้น
- **สถานะตรวจ (todo / labeled / reviewed):** เก็บใน `.studio\review.json` ใช้แบ่งงานคนทำกับคนตรวจ ไม่กระทบการ train
- **Import ในหน้า Project:** ปุ่มเดียวกับ CLI (YOLO txt / COCO / LabelMe / โฟลเดอร์ตาม class) และแสดงสรุปผล import

### 4.5 ความเร็วกับ dataset ใหญ่

- **รายการภาพ:** ใช้ `QListView` + model (ไม่สร้าง widget ต่อภาพ) รองรับหลักหมื่นภาพ
- **ภาพย่อ:** สร้างใน thread pool แล้ว cache เป็น JPEG ขนาด 128 px ใน `.studio\thumbs\` โดยใช้ key จาก path + mtime + ขนาดไฟล์
- **ภาพถัดไป 2 ภาพ:** โหลดล่วงหน้าเพื่อให้กด `D` แล้วเปลี่ยนภาพทันที
- **สถิติ class ด้านขวา:** อัปเดตทีละภาพที่แก้ ไม่สแกนใหม่ทั้ง dataset

### 4.6 Labeling ช่วยด้วยโมเดลของลูกค้าเอง (เฟสหลัง)

- **เมื่อมี `.aimodel` จาก run ของลูกค้าแล้ว:** ปุ่ม "เสนอ label" รันโมเดลด้วย onnxruntime กับภาพที่ยังไม่ label
- **ผลที่ได้แสดงเป็นเส้นประ:** กด `Enter` เพื่อยอมรับทั้งหมด หรือแก้ทีละ object ก่อนยอมรับ ข้อเสนอที่ยังไม่ยอมรับจะไม่ถูกบันทึกเป็น label
- **ใช้เฉพาะโมเดลที่ลูกค้า train เอง** จึงไม่ต้องมี weights ภายนอกเพิ่ม (ดูหัวข้อ 7)

---

## 5. GUI: Training

### 5.1 หน้า Train: รายการ Run

```
┌ Runs ──────────────────────────────────────────────────────────────────────────── [+ New run] ┐
│ Run                               งาน / model         Split      สถานะ          Best    วันที่ │
│ 20261002-0910_detect_yolov4-tiny  detect/v4-tiny      split_v2   ● running 57%  0.612  2 ต.ค.│
│ 20261001-1432_detect_yolov4-tiny  detect/v4-tiny      split_v1   ✔ completed    0.588  1 ต.ค.│
│ 20260930-1105_classify_dinov2-s   classify/ViT-S lin  split_v1   ⚠ interrupted  0.941 30 ก.ย.│
├───────────────────────────────────────────────────────────────────────────────────────────────┤
│ [Resume] [Train more…] [Fine-tune…] [Compare] [Open folder] [ลบ run…]                         │
└───────────────────────────────────────────────────────────────────────────────────────────────┘
```

ปุ่มที่กดได้ขึ้นกับสถานะตามหัวข้อ 3.5 เช่น run ที่ `completed` แล้วจะ Resume ไม่ได้ แต่ Train more ได้

### 5.2 สร้าง Run ใหม่ (wizard 4 ขั้น)

| ขั้น | เนื้อหา |
|---|---|
| **1. งานและ model** | การ์ดเลือกงาน → model → preset **Fast / Balanced / Accurate** แต่ละการ์ดแสดง VRAM ที่คาดว่าใช้เทียบกับ VRAM ของเครื่อง และปุ่ม **"วัดความเร็ว"** (รัน 20 step จริงแล้วประมาณเวลาทั้งหมด) |
| **2. ข้อมูล** | เลือก split, ตารางจำนวนภาพ/object ต่อ class ต่อ subset, คำเตือน (class น้อย, ไม่มี val หรือ test, มีปัญหาใน validate) |
| **3. ตั้งค่า** | แบบง่าย: epoch, ขนาด input, batch (อัตโนมัติ); Advanced (พับไว้): optimizer, lr, schedule, augmentation, EMA, early stop, checkpoint ทุกกี่นาที; ปุ่ม **"ดูตัวอย่าง augmentation"** แสดง 8 ภาพหลัง augment จริง |
| **4. ตรวจและเริ่ม** | สรุปค่าทั้งหมด + ผล Doctor (GPU, driver, Model Pack, พื้นที่ดิสก์ ≥ ที่ต้องใช้) → ปุ่ม Start |

### 5.3 หน้าติดตามการ train

```
┌ 20261002-0910_detect_yolov4-tiny ─────────────────────────────── ● running ─────────────────────┐
│ Epoch 171 / 300   ▓▓▓▓▓▓▓▓▓▓▓▓▓▓░░░░░░░░░░  57%    step 51,220   38.2 it/s   เหลือ ~6 ชม. 25 นาที │
│ ┌ Loss ──────────────────────┐ ┌ mAP (val) ───────────────────┐ ┌ GPU ─────────────────────────┐ │
│ │ ╲___ train                 │ │        ___/‾‾‾ 0.612 (best 151)│ │ VRAM 4.1 / 8.0 GB            │ │
│ │     ‾‾‾‾‾‾‾‾‾‾‾‾‾ val      │ │   ___/                      │ │ ใช้งาน 97 %  (ถ้าอ่านได้)    │ │
│ └────────────────────────────┘ └─────────────────────────────┘ └──────────────────────────────┘ │
│ Checkpoint ล่าสุด 15:58 (last.pt, 2 นาทีที่แล้ว)     Best: epoch 151 mAP 0.612                   │
│ เหตุการณ์: 14:40 ⚠ GPU memory ไม่พอ ลด batch 32→16 (accumulate 2→4) ทำงานต่ออัตโนมัติ           │
│ [⏸ Pause] [⏹ Stop] [💾 Save checkpoint now]                                                     │
└────────────────────────────────────────────────────────────────────────────────────────────────┘
```

- **กราฟ:** loss train/val แยกส่วน (box / obj / cls), metric หลัก, lr (อยู่ในแท็บย่อย) วาดจาก `train_log.jsonl` + เหตุการณ์สด
- **GPU:** VRAM อ่านจาก PyTorch ใน trainer process แล้วส่งมาในเหตุการณ์ `step` ส่วน % การใช้งานและอุณหภูมิแสดงเมื่ออ่านผ่าน NVML ได้ (ถ้าอ่านไม่ได้จะซ่อนช่องนั้น ไม่แสดงค่าเดา)
- **ปิดหน้าต่างระหว่าง train:** ถามว่า "train จะทำงานต่อเบื้องหลัง" หรือ "หยุดและบันทึก"

### 5.4 หน้า Results

- **สรุปเป็นคำพูด** (TD 4.8) + ตัวเลขทั้งหมดของ TD 4.4 ระบุชัดว่าเป็น **test** หรือ **val**
- **Confusion matrix กดได้:** คลิกช่องเพื่อเปิดแกลเลอรีภาพของช่องนั้น เช่น "จริง = dent แต่ทาย = scratch"
- **แกลเลอรี FP / FN / ทายผิด:** เลือกภาพแล้วกด **"ส่งไปแก้ใน Label"** จะเปิดหน้า Label เฉพาะภาพชุดนั้น ช่วยให้วนหา label ผิดได้เร็ว (label ผิดเป็นสาเหตุที่พบบ่อยของความแม่นยำต่ำ)
- **Compare runs:** ตารางเทียบ run ที่ใช้ test set เดียวกัน (SHA256 ตรงกัน) ถ้า test set ต่างกันจะไม่ให้เทียบตัวเลขตรง ๆ และแจ้งเหตุผล
- **Export:** ปุ่ม **Export to AiTawan Platform** → สร้าง `.aimodel` (ตรวจ ONNX เทียบ PyTorch ตามหัวข้อ 1.6) → คัดลอกไปโฟลเดอร์ model ของ platform (ตำแหน่งโฟลเดอร์จะกำหนดพร้อม plugin "AI Inference" ใน P4 ก่อนหน้านั้นเป็นปุ่ม "Export เป็นไฟล์")

---

## 6. สิ่งที่ควรมีเพิ่ม (ใช้ร่วมทุกส่วน)

| เรื่อง | ข้อเสนอ |
|---|---|
| **Doctor** | ตรวจ GPU/driver/CUDA ที่ PyTorch เห็น, Model Pack (SHA256), พื้นที่ดิสก์, สิทธิ์เขียนโฟลเดอร์ project, lock ที่ค้าง และแจ้งวิธีแก้เป็นภาษาไทย ใช้ทั้งในหน้า "ตรวจและเริ่ม" และเมนู Help |
| **Project บน network drive** | ถ้า path เป็น UNC (`\\server\…`) หรือ mapped drive จะเตือนว่าการ train ช้าและ lock ไฟล์อาจไม่น่าเชื่อถือ แนะนำคัดลอกมาดิสก์ในเครื่อง |
| **รุ่นของไฟล์ (schema version)** | ทุก JSON มี `schema` หรือ `format` เช่น `aitawan-run/1` ตัวอ่านรับรุ่นเก่าได้ผ่านฟังก์ชัน migrate ที่มี test ส่วนรุ่นที่ใหม่กว่าโปรแกรม จะแจ้งให้อัปเดตโปรแกรม ไม่เดาอ่าน |
| **Log และชุดข้อมูลสำหรับ support** | เมนู "Export diagnostics" สร้าง zip ที่มี `env.json`, `config.json`, `status.json`, `train_log.jsonl`, `trainer.log` และผล `validate` **ไม่มีภาพและไม่มี label** (ข้อมูลของลูกค้า) และแสดงรายการไฟล์ก่อนบันทึก |
| **Offline และความเป็นส่วนตัว** | ไม่มี telemetry ไม่เรียก network (TD 5.2) และข้อมูลทั้งหมดอยู่ในโฟลเดอร์ project ของลูกค้า |
| **ความปลอดภัยของไฟล์** | `torch.load(weights_only=True)`, ตรวจ SHA256 ของ model store และ `.aimodel`, ZMQ ฟังเฉพาะ `127.0.0.1` + token |
| **ภาษา** | ข้อความ UI ผ่านระบบแปลของ Qt (`.ts`) มีไทยและอังกฤษ ข้อความ error ในเหตุการณ์มี `code` คงที่ GUI แปลงเป็นภาษาที่เลือก |
| **ทดสอบ GUI** | pytest-qt (MIT) สำหรับ flow หลัก: วาด box → บันทึก → `validate` ผ่าน, สร้าง run → เหตุการณ์ปลอม → กราฟอัปเดต |
| **ทดสอบ engine** | CPU test เล็ก ๆ ทุก commit (overfit 1 batch, checkpoint/resume ตามหัวข้อ 3.8) และ GPU test บน 3060 Ti ก่อนปิดแต่ละเฟส |
| **ประสิทธิภาพ** | AMP, `cudnn.benchmark`, `pin_memory`, cache ภาพ, linear-probe feature cache และวัด it/s จริงบน 3060 Ti แล้วนำไปใช้ใน preset |

---

## 7. สิ่งที่ตั้งใจไม่ทำหรือยังไม่ใส่ (ตามข้อตัดสินใจ #5)

| รายการ | เหตุผล |
|---|---|
| Pre-trained weights อื่นนอกจาก DINOv2 (Darknet, torchvision, COCO/ImageNet) | license ไม่ชัดเจน (TD 7) |
| ช่วย label ด้วย foundation model ภายนอก (เช่น SAM) | ยังไม่ได้ตรวจ license ของ weights และข้อมูลที่ใช้ train จึงใช้เฉพาะโมเดลที่ลูกค้า train เอง (หัวข้อ 4.6) พิจารณาใหม่ได้ถ้าฝ่ายกฎหมายยืนยัน |
| `torch.compile` | ยังไม่ได้ทดสอบความเสถียรบน Windows ของเรา ความเร็วที่ได้ไม่คุ้มความเสี่ยงในเวอร์ชันแรก |
| Multi-GPU / distributed training | เครื่องเป้าหมายมี GPU เดียว (RTX 3060 Ti) |
| Resume ที่ผลตรงกันทุกบิต | CUDA บาง operation ไม่ deterministic (หัวข้อ 3.7) จึงไม่สัญญาสิ่งที่ทำไม่ได้จริง |
| พู่กันระบาย mask (segmentation แบบ `mask`) | เครื่องมือ label รองรับ polygon ก่อน ส่วน mask ตรวจได้ใน `validate` แล้ว จะทำเครื่องมือระบายเมื่อมีงานที่ต้องใช้จริง |
| ค้นหา hyperparameter อัตโนมัติ | ใช้ preset ที่วัดบน 3060 Ti แทน (เฟส 5 ถ้าจำเป็น) |
| Sync ขึ้น cloud / ทำงานหลายคนบน project เดียวพร้อมกันผ่าน network | lock ไฟล์บน network ไม่น่าเชื่อถือ แนะนำแบ่งภาพกันคนละ project แล้ว import รวม (`--prefix`) |

---

## 8. แผนงาน (แทนตาราง TD 9)

| เฟส | งาน | ประมาณ |
|---|---|---|
| **P0 ✔** | `aitawan_dataset` (format, validate, import/export, split, CLI) | เสร็จแล้ว |
| **P1** | `protocol` + engine กลาง + **checkpoint/resume ครบตามหัวข้อ 3** + guards + **classification DINOv2** (linear / fine-tune k block) + test report + `.aimodel`; GUI: Project, **Label (image class, ภาพว่าง, Problems)**, Split, Train, Results | 5–6 สัปดาห์ |
| **P2** | **Label: box + polygon**, YOLOv3/v4 (+tiny) + distillation + from scratch + DINOv2-YOLO + mAP report | 7–9 สัปดาห์ |
| **P3** | Segmentation Semantic → Instance | 3–5 สัปดาห์ |
| **P4** | Installer trainer + Model Pack + plugin "AI Inference" ใน platform + ด่าน license CUDA | 2–3 สัปดาห์ |
| **P5** | Labeling ช่วยด้วยโมเดลของลูกค้า, k-fold, TensorRT, active learning | ภายหลัง |

**เกณฑ์ปิด P1:**
- Test checkpoint ทั้งหมดในหัวข้อ 3.8 ผ่าน
- ดึงปลั๊กเครื่องจริงระหว่าง train บน 3060 Ti แล้ว resume ได้
- Classification ผ่าน preset ทั้ง 3 ระดับภายใน VRAM 8 GB
- `.aimodel` ที่ export ให้ผลตรงกับ PyTorch

---

## 9. สิ่งที่ยังต้องตัดสินใจ (ไม่กระทบการเริ่ม P1)

1. ~~**วิธี build trainer เป็น `.exe`**~~ → ตัดสินแล้ว: ไม่ freeze PyTorch ใช้ runtime แบบ embeddable Python + runtime pack แยก (`E:\dev\AiTawan_installer\trainer\docs\distribution.md`) เหลือเรื่องเดียวคือจะ compile โค้ดของเราเป็น `.pyd` ด้วย Nuitka `--module` หรือไม่ (ลองกับโค้ด P1)
2. **ด่าน license CUDA/cuDNN** (TD 7) ก่อน P4
3. **ผู้ label:** ถ้าหลายคน label พร้อมกัน ให้แบ่งเป็น project ย่อยแล้วรวม (หัวข้อ 7) ถ้าต้องการแบบอื่นต้องออกแบบเพิ่ม

---

## 10. สถานะการ implement (P1 ขั้นที่ 1: โครงสร้างข้อมูล + engine)

**มีแล้วใน `aitawan_trainer/`**

| ส่วน | ไฟล์ | ทดสอบ |
|---|---|---|
| โครงสร้างข้อมูล (หัวข้อ 1) | `protocol/config.py` (TrainConfig + preset), `protocol/run.py` (run.json, status.json, สถานะ interrupted), `protocol/events.py` (train_log.jsonl), `protocol/fingerprint.py` | test ทุกไฟล์ ไม่ต้องมี torch |
| Engine กลาง (หัวข้อ 2.4–2.8) | `engine/loop.py` (TrainLoop), `engine/sampler.py`, `engine/schedule.py`, `engine/control.py`, `runtime_guards.py` (gpu.lock, กันเครื่อง sleep) | ใช้ backend numpy ทดสอบครบ loop |
| Checkpoint (หัวข้อ 3) | `engine/checkpoint.py` (atomic, last/last.prev, sidecar SHA256, fallback) | หยุด/crash แล้ว resume ได้ weights **ตรงกันทุกบิต** กับการ train รวดเดียว (numpy) |
| PyTorch | `torch_backend/stepper.py` (AMP fp16/bf16, GradScaler, EMA, OOM → ลด batch), `torch_backend/data.py`, `torch_backend/models.py` (`tinycnn`), `session.py` | `tests/test_torch_backend.py` รันได้เฉพาะเครื่องที่มี torch |
| CLI | `aitawan-train selftest / run / resume / train-more / stop / pause / continue / save-now / runs` | |

**ต่างจากที่ออกแบบไว้เล็กน้อย**
- **แยก engine ออกเป็น 2 ชั้น:** `TrainLoop` ไม่รู้จัก PyTorch และคุยผ่าน interface `Stepper` + `DataSource` จึงทดสอบ checkpoint/resume/OOM/NaN/pause ได้ละเอียดบนเครื่องที่ไม่มี GPU ส่วน `TorchStepper` เป็นชั้นบาง ๆ
- **ช่องทางควบคุมตอนนี้ใช้ไฟล์ `runs/<id>/control.json`** (สั่งจาก terminal อีกหน้าต่างได้) ส่วน ZMQ (หัวข้อ 2.6) จะเพิ่มพร้อม GUI โดยใช้ interface `poll()` เดียวกัน
- **OOM ระหว่าง optimizer step หรือ evaluate ก็จัดการด้วย:** evaluate จะลด batch ของการประเมินเอง
- **batch เสมือน (effective batch) คงที่เสมอ:** เมื่อ OOM ระบบลดแค่ micro-batch ตำแหน่งภาพ ลำดับภาพ และ LR schedule จึงไม่เปลี่ยน

### 10.1 P1 ขั้นที่ 2: GUI + เลือก model + ตรวจ VRAM + inference

| ส่วน | ไฟล์ |
|---|---|
| Model classification (train จากศูนย์, ไม่มี pretrained) | `torch_backend/models.py`: tinycnn, MobileNetV3-L, EfficientNet-B0, ResNet-18/50, ConvNeXt-T, ViT-B/16 (torchvision, `weights=None`) |
| ตรวจ VRAM ก่อน train | `torch_backend/probe.py`: train จริง 2 step + eval forward บนข้อมูลสุ่ม วัด peak เทียบ 95% ของหน่วยความจำว่าง ถ้าไม่พอหา batch สูงสุดด้วยการหารครึ่ง · `aitawan-train probe` |
| VRAM เต็มระหว่าง train | ค่าเริ่มต้นหยุด run พร้อมข้อความ `VRAM_NOT_ENOUGH` และคำแนะนำ (`batch.oom_fallback=false`) เปิดลด batch อัตโนมัติได้ |
| Inference | `torch_backend/predict.py` · `aitawan-train predict` |
| GUI (PySide6) | `gui/`: Project, Label, Split, Train (แก้ hyperparameter ได้ทุกค่า + monitor), Results (confusion matrix → ภาพ → แก้ label), Predict · logic ที่ไม่ขึ้นกับ Qt อยู่ใน `gui/logic.py` |

- GUI สั่ง trainer เป็น process แยก (`aitawan-train start`) และอ่านสถานะจากไฟล์ใน `runs/<id>/` (ยังไม่ใช้ ZMQ)
- คู่มือทดสอบครบวงจร: `docs/E2E_TEST_TH.md`

### 10.2 P1 ขั้นที่ 3: ใช้โฟลเดอร์ภาพของผู้ใช้ + augmentation + autosave + backup + export ระหว่าง train

**เปลี่ยนจากที่ออกแบบไว้:** classification ไม่คัดลอกภาพและไม่มีหน้าจอ label ภาพทีละภาพแล้ว

| เรื่อง | การทำงาน |
|---|---|
| Project แบบโฟลเดอร์ class | `aitawan_dataset/class_folders.py` · `project.json` (schema `aitawan-project/1`) อ้างถึง `<root>\<class>\` ของผู้ใช้ class = ชื่อโฟลเดอร์ · สแกนด้วย `os.scandir` ใน thread แยก (ยกเลิกได้) · index ใน `.studio\index.txt` · ปัญหาแยกระดับ error (แดง) / warning (เหลือง) |
| Split | แบ่งแบบ stratified ต่อ class · "ต่อจาก split" เก็บ subset เดิมของภาพเดิม · ตัดไฟล์เสียออก · fingerprint = class + SHA256 ของ list (label อยู่ใน path) |
| Trainer | `aitawan_trainer/projects.py` เลือกอ่าน project ได้ทั้ง 2 แบบ · ภาพที่หายไปจะหยุดพร้อม `IMAGES_MISSING` |
| Label (GUI) | แสดงภาพทีละ class ด้วย grid เสมือน (โหลดภาพย่อเฉพาะที่เห็น ใน thread pool) รองรับหลักแสนภาพ |
| Augmentation | `aitawan_trainer/augment.py` (numpy + Pillow, ใช้ร่วมกันระหว่าง trainer กับหน้าตัวอย่าง) · `TrainConfig.augment` เก็บค่าทุกตัว · preset ไม่ใช้/เบา/มาตรฐาน/แรง |
| Advanced config | hyperparameter และ augmentation ละเอียดซ่อนไว้ใต้ checkbox |
| Autosave | ฟอร์มทั้งหมดใน `.studio\ui_state.json` (debounce 0.5 วิ + ตอนปิด) · เปิด project ล่าสุดเอง · excepthook บันทึก log และแสดง error สีแดงโดยไม่ปิดโปรแกรม · faulthandler |
| Backup | `checkpoint.backup_every_epochs` (ค่าเริ่มต้น 2) คัดลอก `last.pt` ไป `checkpoints\backup\epoch_NNNN.pt` เก็บ `backup_keep` (3) อัน · resume ลอง `last` → `last.prev` → backup ล่าสุด |
| Export ระหว่าง train | คำสั่ง `export` (ปุ่มในหน้า Train / `aitawan-train export RUN --current`) → trainer เขียน weights ปัจจุบันที่ safe point ถัดไปเป็น `runs\<id>\exports\<ชื่อ>\model.pt` + `model.json` แล้ว train ต่อ · หลัง train คัดลอก `best.pt` โดยไม่ใช้ torch · หน้า Predict เลือก export ได้ และใช้ CPU เมื่อมี run กำลัง train |

### 10.3 P1 ขั้นที่ 4: Object detection

| เรื่อง | การทำงาน |
|---|---|
| Project | `aitawan_dataset/detection.py` · task `detect` · ภาพอยู่ในโฟลเดอร์ผู้ใช้ (ไม่คัดลอก) · annotation `annotations\<rel>.txt` รูปแบบ `aitawan-det/1` (1 ไฟล์ต่อภาพ, พิกัด pixel, `box` / `poly`) · ไม่มีไฟล์ = ยังไม่ label · header อย่างเดียว = ground truth ว่าง · นำเข้า YOLO, ส่งออก YOLO / COCO |
| Split | stratified แบบ greedy ตาม class ที่หายากที่สุดในภาพ · fingerprint รวมเนื้อหาไฟล์ annotation ทุกไฟล์ |
| Label (GUI) | `gui/annotate.py` (logic ไม่พึ่ง Qt, undo/redo) + `gui/detect_label_page.py` (canvas วาด box/polygon, แก้จุด, ซูม/เลื่อน, autosave 1 วิ, ไม่เขียนทับไฟล์ที่อ่านไม่ได้, ล็อกการแก้ไขระหว่างนำเข้า YOLO) |
| Augmentation | `detection/augment.py` letterbox, mosaic, scale/translate/rotate ด้วย affine · polygon ถูกแปลงทีละจุดแล้วคำนวณ box ใหม่ (พอดีวัตถุหลังหมุน) |
| Models | `torch_backend/detect_models.py`: YOLOv3, YOLOv3-tiny, YOLOv4, YOLOv4-tiny เขียนจาก paper (CIoU + objectness BCE + class BCE, anchor จาก k-means เก็บใน `runs\<id>\model_meta.json`) · torchvision FCOS / RetinaNet / Faster R-CNN / SSDlite320 ด้วย `weights=None, weights_backbone=None` |
| ค่าวัด | `detection/metrics.py`: AP แบบ COCO 101 จุด, mAP50, mAP50-95, precision/recall/F1 ที่ confidence ที่ดีที่สุด, ต่อ class |
| Results / Predict | ตาราง AP ต่อ class, gallery ภาพที่ผิดพร้อม box · Predict วาด box, ปรับ confidence · `model.json` เก็บ anchors, letterbox, conf, NMS 0.45 |
| ทดสอบ | `tests/test_detection.py` (ไม่ต้องใช้ torch) · `tests/test_detect_torch.py` · `aitawan-train selftest --task detect [--arch all]` |

**ยังไม่ทำ (บันทึกไว้):** eval worker แบบคงอยู่ระหว่าง epoch, GroupNorm สำหรับ torchvision detector ที่ train จากศูนย์, split detection ใน background thread

### 10.4 Label 1 ไฟล์ + `.aimodel` สำหรับ AiTawan Platform

| เรื่อง | การทำงาน |
|---|---|
| Label 1 ไฟล์ | `aitawan_dataset/detection.py`: `export_labels_file` / `import_labels_file` (`aitawan-labels/1`: `classes`, `image WxH <rel>`, `box` / `poly`) และ `export_labels_coco` / `import_coco` · import ข้ามทั้งภาพเมื่อมีปัญหา (path ไม่พบ, ขนาดภาพไม่ตรง, บรรทัดผิด, class ใช้ไม่ได้) · ในโปรแกรมยังเก็บ 1:1 |
| `.aimodel` | `aitawan_trainer/aimodel_format.py` (สำเนาเดียวกับ `AiTawan/core/aimodel.py` ของ platform): magic + header JSON (อ่านได้) + AES-256-GCM ของ zip (`model.json`, `model.onnx`, `model.ts`), header เป็น associated data, `payload_sha256` แยกไฟล์เสียกับไฟล์ถูกแก้ |
| Export | `torch_backend/aimodel_export.py`: network ดิบ (logits / YOLO head maps), ONNX opset 17 (`dynamo=False`, batch 1) + TorchScript trace, เทียบกับ PyTorch ก่อนเขียนไฟล์ (ONNX Runtime ถ้าติดตั้ง) · `model.json` = input (resize, mean/std หรือ letterbox) + decode YOLO (strides, anchors ต่อชั้น, scale_xy) + postprocess (conf จาก val, NMS 0.45, 300) · CLI `aitawan-train aimodel` · ปุ่มในหน้า Predict |
| Platform | กล่อง Classification Model / Object Detection Model (ดู `docs/ai-model-nodes.md` ใน platform) |

### 10.5 DINOv2 classification (1.0.1.0)

| เรื่อง | การทำงาน |
|---|---|
| Model | `torch_backend/dinov2.py`: ViT-S/14, ViT-B/14, ViT-L/14 เขียนตามโค้ดทางการของ DINOv2 (Apache-2.0) ชื่อ parameter ตรงกับไฟล์ `dinov2_vit*14_pretrain.pth` จึงโหลดแบบ `strict=True` · head = Linear(cls token ต่อกับค่าเฉลี่ยของ patch tokens) แบบ `hub/classifiers.py` |
| Weights | จาก model store เท่านั้น (`aitawan_setup.models` catalog, ตรวจขนาด + SHA256 ครั้งแรกของแต่ละ process) ไม่ใช้ `torch.hub` / internet · ไม่มีไฟล์ → `PRETRAINED_MISSING`, ไฟล์เสีย → `PRETRAINED_DAMAGED` |
| วิธี train (`model.mode`) | `linear` (ค่าเริ่มต้น, lr 1e-3, weight decay 0) · `finetune_last_k` (+`k`, ค่าเริ่มต้น 1/4 ของ block) · `full` · ViT-L ได้เฉพาะ `linear` · patch embedding / cls token / position embedding ไม่ถูก train ทุกโหมด จึงคำนวณ position embedding ของขนาดภาพที่เลือกครั้งเดียว (ไม่มี bicubic resize ใน model ที่ export) · ขนาดภาพต้องหาร 14 ลงตัว |
| Checkpoint | เก็บเฉพาะส่วนที่ train (head + block ที่ fine-tune) พร้อม SHA256 ของไฟล์ backbone ส่วนที่เหลือโหลดจาก model store ใหม่ · ถ้าไฟล์ใน store เปลี่ยน → `PRETRAINED_CHANGED` · EMA ใช้ backbone ส่วนที่ freeze ร่วมกับ model (ไม่กิน VRAM ซ้ำ) |
| GUI / CLI | หน้า Train: แถว "วิธี train" + k (แสดงเฉพาะ DINOv2) · `aitawan-train run ... --arch dinov2-vits14 --mode linear` |
| Export | `.aimodel` เหมือน classification อื่น (resize stretch, mean/std ImageNet, softmax) ใช้กับกล่อง Classification Model ใน platform ได้เลย |
| ทดสอบ | `tests/test_dinov2.py` (model store ปลอมที่มี ViT-S สุ่ม: โหมด, checkpoint, EMA, SHA256, train + resume + predict + export บน CPU; โหลดไฟล์ของจริงแบบ strict ถ้าดาวน์โหลดไว้) · `AiTawan_Installer\trainer\models\verify_dinov2.py` เทียบ token กับโค้ดทางการผ่าน torch.hub (ใช้ internet ครั้งเดียว สำหรับนักพัฒนา) |

**ยังไม่ทำ:** feature cache ของ linear probe (คำนวณ feature ครั้งเดียวแล้ว train head เร็วขึ้นมาก, ใช้ได้เมื่อไม่เปิด augmentation), layer-wise lr decay สำหรับ fine-tune

**ขั้นถัดไป:** Instance segmentation (train + กล่องใน platform), export torchvision detectors
