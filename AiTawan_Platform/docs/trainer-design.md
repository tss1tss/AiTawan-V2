# AiTawan Trainer: การออกแบบระบบ Train AI แบบ Offline ด้วย CUDA

**สถานะ:** ออกแบบ v2 (ปรับตามคำตอบทีม 2026-09-27) · ยังไม่ได้ implement · **เกี่ยวข้อง:** `plugin-architecture.md`, `RELEASE.md`

### ข้อตัดสินใจจากทีม (v2)

| # | คำถาม | คำตอบ | ผลต่อการออกแบบ |
|---|---|---|---|
| 1 | Format annotation | ใช้ YOLO-JSON ตามข้อเสนอ | หัวข้อ 2 เป็นมาตรฐานของเรา |
| 2 | Segmentation แบบไหน | ให้เลือกได้ | มีทั้ง **Semantic** และ **Instance** (หัวข้อ 4.1) |
| 3 | ใครเป็นคน train | **ลูกค้าที่หน้างาน** | **GUI เป็นหลัก** (หัวข้อ 4.8) ส่วน CLI เป็นทางเลือกสำหรับทีมเรา/IT และทำ GUI ใน P1 |
| 4 | GPU | **RTX 3060 Ti, VRAM 8 GB** | ค่าตั้งต้นทุกอย่างปรับให้พอดี 8 GB (หัวข้อ 4.9) ตัด DINOv2 ViT-g ออก |
| 5 | สิ่งที่ไม่แน่ใจ | **ห้ามทำ ห้ามใส่** | **ตัด Darknet pre-trained weights ทั้งหมด** ไม่ใช้โค้ด AGPL/GPL และไม่ใช้ weights จาก torchvision หรือ COCO ใด ๆ (หัวข้อ 7) |

---

## 0. สรุปสั้น

| หัวข้อ | ข้อเสนอ |
|---|---|
| โครงสร้าง | **แยก 2 module อิสระจาก platform หลัก:** `aitawan-dataset` (format, ตรวจ, import, **split**) และ `aitawan-trainer` (train, test, export ด้วย CUDA) |
| ความเกี่ยวข้องกับ platform | ไม่ import กันเลย ทั้งสองฝั่งคุยกันผ่าน "สัญญา" 2 อย่างคือ **Dataset format** และ **Model package (`.aimodel`)** |
| Detection | YOLOv3, YOLOv3-tiny, YOLOv4, YOLOv4-tiny เขียนเองด้วย PyTorch (อ่าน `.cfg` ได้) **ไม่มี pre-trained weights จาก Darknet** ให้เริ่มจาก **(ก) DINOv2 distillation บนภาพของลูกค้า** หรือ **(ข) train from scratch** และมีตัวเลือกเพิ่ม **DINOv2-YOLO** (แนะนำเมื่อมีข้อมูลน้อย) |
| Classification | **DINOv2** (ViT-S/B/L) แบบ linear probe หรือ fine-tune (license Apache-2.0) |
| Segmentation | เลือกได้: **Semantic** (DINOv2 + Linear/DPT head) หรือ **Instance** (DINOv2 backbone + Mask R-CNN head จากโค้ด torchvision BSD-3 ที่ train head ใหม่ทั้งหมด **ไม่ใช้ COCO weights**) |
| Annotation | "YOLO-JSON": JSON 1 ไฟล์ต่อ 1 ภาพ พิกัดแบบ YOLO (normalized cx, cy, w, h) import จาก YOLO `.txt`, COCO และ LabelMe ได้ |
| Split | train/val, train/val/test หรือ train/test เลือกได้ มี stratify, group กัน data leak, seed คงที่ และ test set ที่ "ล็อก" ไว้ |
| ผล Test | ถ้ามี test split: เมื่อ train จบ ใช้ **best model (เลือกจาก val)** ประเมิน test **ครั้งเดียว** แล้วออกรายงาน JSON + HTML + รูปตัวอย่าง |
| Offline | Pre-trained ที่ใส่ได้มีเพียง **DINOv2 ViT-S/B/L** (Apache-2.0) เก็บที่ `C:\ProgramData\AiTawan\models\` พร้อม catalog (`catalog.d\`) และ SHA256 **ไม่มีการดาวน์โหลดขณะใช้งาน** |
| การติดตั้ง | **installer แยก 2 ตัว:** "AiTawan Trainer" (Python + PyTorch CUDA + GUI ~4 GB) และ "AiTawan Model Pack" (DINOv2 เลือก S/B/L ได้) platform หลักไม่ต้องมี PyTorch |
| เครื่องเป้าหมาย | ลูกค้าหน้างาน, **RTX 3060 Ti 8 GB**, GUI แบบ wizard |

---

## 1. ภาพรวมสถาปัตยกรรม

```
┌───────────────────────┐   dataset/ (YOLO-JSON)    ┌──────────────────────────────┐
│  เครื่องมือ annotate  │ ────────────────────────▶ │  aitawan-dataset  (ไม่มี torch)│
│  (LabelMe / CVAT /    │                           │  validate · import · stats   │
│   ของเราในอนาคต)      │                           │  split → splits/<name>/      │
└───────────────────────┘                           └──────────────┬───────────────┘
                                                                   │ split manifest
                                                                   ▼
┌───────────────────────────────────────────────────────────────────────────────────┐
│  aitawan-trainer  (Python + PyTorch + CUDA, process แยก, offline 100%)              │
│  detect: YOLOv3/v4 (+tiny) │ classify: DINOv2 │ segment: DINOv2 + head             │
│  train (AMP, EMA, early stop) → evaluate val ทุก epoch → best.pt → TEST ครั้งเดียว │
│  → report.json / report.html → export ONNX → model.aimodel                        │
│  weights ตั้งต้น: C:\ProgramData\AiTawan\models\pretrained\  (catalog.d + SHA256)  │
└──────────────────────────────────────────────┬────────────────────────────────────┘
                                               │ model.aimodel (ONNX + metadata)
                                               ▼
┌───────────────────────────────────────────────────────────────────────────────────┐
│  AiTawan Platform (มีอยู่แล้ว): Inference node (plugin) โหลด .aimodel ด้วย          │
│  onnxruntime (CUDA/DirectML/CPU) รับ/ส่งภาพทาง shared memory ตามกฎ AGENTS.md       │
└───────────────────────────────────────────────────────────────────────────────────┘
```

**กฎการแยกกัน**
- **Trainer ไม่ import `AiTawan.*` และ platform ไม่ import `torch`:** platform จึงยังเล็กและ build ได้เร็วเหมือนเดิม
- **รันเป็น process แยก:** เรียกผ่าน CLI หรือ GUI ของ trainer เอง หรือให้ platform สั่งผ่านเมนู "Train…" ที่แค่เรียกโปรแกรม trainer พร้อม config
- **ความคืบหน้าส่งเป็น JSON Lines:** เขียนลง `train_log.jsonl` ทำให้ GUI ใดก็ได้อ่านไปแสดงผลได้โดยไม่ผูกกัน

---

## 2. Dataset format

### 2.1 เรื่อง "YOLO ที่เป็น JSON" (ขอยืนยัน)

YOLO มาตรฐานใช้ **`.txt` 1 ไฟล์ต่อภาพ** เขียนแบบ `class cx cy w h` (normalized 0–1) ไม่ใช่ JSON ส่วน JSON ที่นิยมคือ **COCO** (ไฟล์ใหญ่ไฟล์เดียว พิกัด pixel มุมซ้ายบน) หรือ **LabelMe** (1 JSON ต่อภาพ) ผมจึงเสนอ **"YOLO-JSON"** ที่รวมข้อดีทั้งสองแบบ:

- **JSON 1 ไฟล์ต่อ 1 ภาพ:** แก้ไขง่าย และ merge ใน git ได้ไม่ชนกัน
- **พิกัด bbox แบบ YOLO:** `[cx, cy, w, h]` normalized 0–1 จึงไม่ขึ้นกับความละเอียดภาพ
- **ใช้ชื่อ class แทนเลข id:** เพิ่มหรือลบ class แล้วไม่ต้องไล่แก้ทุกไฟล์ id จริงมาจากลำดับใน `dataset.json`
- **รองรับ 3 งานใน format เดียว**

> ถ้าทีมใช้ JSON แบบอื่นอยู่แล้ว (เช่น export จากโปรแกรม annotate ที่ใช้) ส่งไฟล์ตัวอย่าง 1–2 ไฟล์มา ผมจะออกแบบ importer ให้ตรงกัน

### 2.2 โครงสร้างโฟลเดอร์ Dataset

```
D:\AiTawan-Projects\line1_defect\          ← "project" 1 งาน
├── dataset\
│   ├── dataset.json                      ← class list, ชนิดงาน, เวอร์ชัน format
│   ├── images\                           ← jpg/png/bmp/tif (มีโฟลเดอร์ย่อยได้)
│   │   ├── cam1\img_0001.jpg
│   │   └── cam2\img_0107.png
│   ├── labels\                           ← JSON ชื่อตรงกับภาพ (โครงสร้างโฟลเดอร์เหมือน images\)
│   │   ├── cam1\img_0001.json
│   │   └── cam2\img_0107.json
│   └── masks\                            ← (ทางเลือก) semantic mask PNG แบบ index สำหรับ segmentation
├── splits\                               ← ผลจาก aitawan-dataset split (ไม่คัดลอกภาพ)
│   └── split_v1\ train.txt val.txt test.txt split.json report.json
└── runs\                                 ← ผลการ train แต่ละครั้ง (หัวข้อ 5.5)
```

### 2.3 `dataset.json`

```json
{
  "format": "aitawan-yolo-json/1",
  "name": "Line 1 defects",
  "tasks": ["detect", "classify", "segment"],
  "classes": ["scratch", "dent", "stain"],
  "image_classes": ["ok", "ng"],
  "segmentation": { "type": "polygon", "background": "background" },
  "created": "2026-10-01",
  "notes": "Camera 1+2, lighting setup B"
}
```

### 2.4 Annotation ต่อภาพ: `labels\cam1\img_0001.json`

```json
{
  "image": "cam1/img_0001.jpg",
  "width": 1920,
  "height": 1080,
  "group": "cam1_2026-09-27_batch3",
  "tags": ["night"],
  "classification": ["ng"],
  "objects": [
    {
      "class": "scratch",
      "bbox": [0.5120, 0.4330, 0.1200, 0.0800],
      "polygon": [[0.455, 0.401], [0.571, 0.398], [0.569, 0.470], [0.452, 0.468]],
      "difficult": false
    }
  ]
}
```

| ฟิลด์ | ใช้กับ | หมายเหตุ |
|---|---|---|
| `bbox` | detect | **`[cx, cy, w, h]` normalized 0–1** ตาม YOLO |
| `polygon` | segment | จุด normalized ถ้ามี polygon แต่ไม่มี bbox ระบบคำนวณ bbox ให้ |
| `classification` | classify | label ระดับภาพ ใส่ได้หลายค่า (multi-label) |
| `group` | split | ภาพใน group เดียวกันจะอยู่ split เดียวกันเสมอ (หัวข้อ 3.3) |
| `difficult` | eval | ไม่นับเป็น false negative ตอนคำนวณ mAP |
| `objects: []` | detect | ถือเป็น **ภาพ background (negative)** ซึ่งช่วยลด false positive |
| ไม่มีไฟล์ label | ทุกงาน | **ไม่ถูกใช้ train** และ `validate` เตือน `IMAGE_WITHOUT_LABEL` เพราะแยกไม่ออกว่าลืม label หรือเป็นภาพว่าง ถ้าเป็นภาพว่างจริงให้สั่ง `aitawan-dataset add-negatives` (ยกเว้นตอน import YOLO txt ที่ภาพไม่มี `.txt` = background ตามธรรมเนียม YOLO) |

### 2.5 Import / Export

`aitawan-dataset import` แปลงจาก **YOLO `.txt`** (detect และ seg), **COCO JSON**, **LabelMe JSON** และ **โฟลเดอร์แยกตาม class** (สำหรับ classification) และ export กลับเป็น YOLO `.txt` หรือ COCO ได้ จึงไม่ติดกับ format ของเรา

`aitawan-dataset validate` ตรวจ:
- **ความครบของไฟล์:** ภาพที่ไม่มี label และ label ที่ไม่มีภาพ
- **ความถูกต้องของค่า:** bbox เกินขอบภาพ, bbox ขนาด 0, class ที่ไม่อยู่ใน `dataset.json`
- **ภาพเสียและภาพซ้ำ:** ภาพเปิดไม่ได้ และภาพซ้ำ (ตรวจด้วย perceptual hash)
- **สรุปสถิติ:** จำนวน object ต่อ class, ขนาด bbox เล็ก/กลาง/ใหญ่ และความไม่สมดุลของ class

---

## 3. Module `aitawan-dataset`: Split (แยกเป็น module ได้ครับ)

**แยกได้และควรแยก:**
- **ใช้ได้ทุกเครื่อง:** split ใช้แค่ `numpy` และ `Pillow` ไม่ต้องมี GPU หรือ PyTorch คนเตรียมข้อมูลรันบนเครื่องธรรมดาได้
- **ผล split เป็นไฟล์อ้างอิงที่ตามรอยได้:** train หลายครั้ง หลาย model บน split เดียวกัน ทำให้เทียบผลกันได้อย่างยุติธรรม

### 3.1 ตัวเลือกการแบ่ง

| โหมด | ตัวอย่างคำสั่ง | ใช้เมื่อ |
|---|---|---|
| **train/val/test** (แนะนำ) | `--ratios 0.7 0.2 0.1` | งานจริงที่ต้องมีตัวเลขยืนยันคุณภาพ |
| **train/val** | `--ratios 0.8 0.2` | ทดลองเร็ว หรือข้อมูลน้อยมาก |
| **train/test** | `--ratios 0.8 0 0.2` | ไม่ต้องการ early stopping (ใช้ epoch สุดท้าย) |
| **train only** | `--ratios 1 0 0` | train ด้วยข้อมูลทั้งหมดหลังเลือก hyperparameter ได้แล้ว |
| **k-fold** (เฟส 2) | `--kfold 5` | ข้อมูลน้อย ต้องการประเมินผลที่นิ่ง |
| **ใช้ test set เดิม** | `--reuse-test splits/split_v1` | เพิ่มภาพใหม่แล้ว split ใหม่ แต่ test ต้องเป็นชุดเดิม |

### 3.2 Stratify (ให้สัดส่วน class ในทุก split ใกล้กัน)
- **Classification:** stratify ตาม label ของภาพ
- **Detection และ segmentation:** 1 ภาพมีหลาย class จึงใช้ **iterative stratification** (multi-label) ให้จำนวน object ของแต่ละ class กระจายตามสัดส่วนที่ตั้ง
- **รับประกันขั้นต่ำ:** ทุก class ต้องมีใน val และ test อย่างน้อย N ภาพ (ตั้งได้) ถ้าไม่พอจะเตือน

### 3.3 กันข้อมูลรั่ว (Data leakage)
ภาพจากกล้องติดกันหรือ video เดียวกันแทบเหมือนกัน ถ้าตกไปอยู่ทั้งใน train และ test ผล test จะสูงเกินจริง จึงแบ่งตาม **group**:
- `--group-by group` ใช้ฟิลด์ `group` ใน annotation
- `--group-by regex:"^(cam\d+_\d{8})"` ดึง group จากชื่อไฟล์
- ภาพที่ `perceptual hash` ใกล้กันมากถูกรวมเป็น group เดียวกันอัตโนมัติ (ทางเลือก)

### 3.4 ทำซ้ำได้และมั่นคง
- **`--seed 42`:** ได้ผลเหมือนเดิมทุกครั้ง
- **ภาพเดิมไม่ย้าย split เมื่อเพิ่มภาพใหม่:** stratification กับ hash ใช้พร้อมกันไม่ได้ จึงมี 2 ทาง
  - `--base splits/split_v1` (แนะนำ): เก็บการจัดเดิมทั้งหมด แล้ว stratify เฉพาะภาพใหม่
  - `--method hash`: จัดจาก hash ของ `(seed, group)` ภาพไม่ย้ายแม้ไม่มี `--base` แต่ไม่ stratify
- **Test lock:** `split.json` เก็บ SHA256 ของรายการ test ถ้าจะเปลี่ยน test set ต้องใส่ `--allow-test-change` และจะมีบันทึกไว้ในรายงาน

### 3.5 ผลลัพธ์
```
splits\split_v1\
├── train.txt / val.txt / test.txt   ← path ของ label JSON บรรทัดละไฟล์ (relative)
├── split.json                       ← ratios, seed, stratify, group_by, จำนวน, SHA256 ของแต่ละ list
└── report.json                      ← จำนวนภาพ/object ต่อ class ต่อ split, คำเตือน
```

---

## 4. Module `aitawan-trainer`

### 4.1 Model ที่รองรับ (ทั้งหมดใช้งานได้บน 8 GB)

| งาน | ตัวเลือกในโปรแกรม | จุดเริ่มต้น (initialization) | เหมาะกับ |
|---|---|---|---|
| **Detection** | YOLOv3-tiny, **YOLOv4-tiny** (ค่าเริ่มต้น) | DINOv2 distillation (หัวข้อ 4.2) หรือ from scratch | งานเร็ว, real-time |
| | YOLOv3, YOLOv4 | เหมือนข้างบน | งานที่ต้องแม่นขึ้นและมีข้อมูลมาก |
| | **DINOv2-YOLO** (DINOv2 ViT-S/B + YOLO head) | DINOv2 pre-trained (ใช้ได้ทันที) | **ข้อมูลน้อย** (หลักร้อยภาพ) แม่นแต่ช้ากว่า tiny |
| **Classification** | DINOv2 ViT-S/14, B/14, L/14 | DINOv2 pre-trained | ทุกกรณี (linear probe ใช้ข้อมูลน้อยได้ดี) |
| **Segmentation – Semantic** | DINOv2 + Linear head / DPT head | DINOv2 pre-trained | แยกพื้นที่ตาม class เช่น บริเวณคราบ/รอย |
| **Segmentation – Instance** | DINOv2 + Mask R-CNN head | DINOv2 pre-trained (head train ใหม่) | ต้องแยกนับทีละชิ้น เช่น ชิ้นงานที่ติดกัน |

**ทำไม DINOv2 ถึงเหมาะกับงานโรงงาน:** feature ของ DINOv2 ดีมากจนแค่ **linear probe** (freeze backbone แล้ว train แค่ชั้นสุดท้าย) ก็ได้ผลสูง ด้วยข้อมูลเพียงหลักสิบถึงหลักร้อยภาพต่อ class และใช้ VRAM น้อย

### 4.2 YOLOv3/v4 แบบไม่มี pre-trained weights ภายนอก

**ปัญหา:** YOLO มักเริ่มจาก weights ที่ Darknet train ไว้บน ImageNet/COCO แต่เงื่อนไขการนำไปแจกจ่ายเชิงพาณิชย์ **ไม่ชัดเจน** จึง **ไม่ใส่** ตามข้อตัดสินใจ #5

**ทางออก (ผู้ใช้เลือกได้ในหน้า Model):**

| วิธี | ทำงานอย่างไร | ข้อดี | ข้อเสีย |
|---|---|---|---|
| **(ก) DINOv2 distillation** (ค่าเริ่มต้น) | ก่อน train จริง ให้ backbone ของ YOLO (Darknet-53 / CSPDarknet) "เรียนเลียนแบบ" feature ของ DINOv2 บน **ภาพของลูกค้าเอง** (ไม่ต้องมี label) แล้วค่อย train detection | ได้ backbone ที่ "เข้าใจภาพ" ดีคล้าย pre-trained, license สะอาด (teacher Apache-2.0 + ภาพลูกค้า) | ใช้เวลาเพิ่ม (ประมาณ 1–3 ชม. บน 3060 Ti สำหรับ tiny) |
| **(ข) From scratch** | สุ่ม weights เริ่มต้น | ง่าย ไม่ต้องทำขั้นเพิ่ม | ต้องมีข้อมูลมาก (แนะนำ ≥ 1,500 ภาพ) และ epoch มากกว่า |
| **(ค) ต่อยอดจากโมเดลของลูกค้าเอง** | ใช้ `best.pt` จาก run ก่อนหน้าของลูกค้าเป็นจุดเริ่ม | เพิ่มข้อมูลแล้ว train ต่อได้เร็ว | ต้องเคย train มาก่อน |
| **DINOv2-YOLO** (โมเดลแยก) | ใช้ DINOv2 เป็น backbone ตรง ๆ แล้วต่อ neck + YOLO head | แม่นมากเมื่อข้อมูลน้อย ไม่ต้องทำ (ก) | ช้ากว่า tiny ตอน inference |

**รายละเอียดการ implement YOLO** (เขียนเองทั้งหมดด้วย PyTorch ไม่คัดลอกโค้ด AGPL/GPL):
- **สถาปัตยกรรม:**
  - YOLOv3: Darknet-53 + FPN 3 scale
  - YOLOv4: CSPDarknet53 + SPP + PANet, Mish, CIoU loss
  - tiny ทั้งสองรุ่น: 2 scale
  - อ่านโครงสร้างจากไฟล์ `.cfg` ที่เราเขียนเอง (อิงจากสถาปัตยกรรมที่ตีพิมพ์ใน paper)
- **Augment:** Mosaic, random affine, HSV, flip และ multi-scale และ anchor คำนวณด้วย k-means จาก dataset ของลูกค้า
- **ความถูกต้อง:** unit test ของทุก layer และ loss, test "overfit ภาพเดียว" (ต้อง loss → 0) และ benchmark บน dataset ตัวอย่างภายในทีม (ไม่แจกจ่าย)

### 4.3 การ Train
- **ความเร็วบน CUDA:** AMP (fp16), `cudnn.benchmark`, และ **EMA** ของ weights (ช่วยให้ YOLO นิ่งขึ้นมาก)
- **Scheduler:** warmup + cosine และ gradient accumulation สำหรับ GPU ที่ VRAM น้อย
- **Checkpoint:** เก็บ `last.pt` ทุก epoch และทุก 15 นาที พร้อม `last.prev.pt` สำรอง และ `best.pt` ตาม metric บน val (รายละเอียด: `engine-gui-design.md` หัวข้อ 3)
- **Resume:** ถ้าไฟดับหรือเครื่องค้าง resume ต่อได้ถึงกลาง epoch โดยไม่ข้ามหรือซ้ำภาพ
- **Early stopping:** หยุดเมื่อ val ไม่ดีขึ้นครบ N epoch
- **ป้องกัน GPU memory ไม่พอ:** ถ้าเจอ CUDA OOM ระบบลด batch ครึ่งหนึ่งแล้วใช้ gradient accumulation แทนอัตโนมัติ (แจ้งผู้ใช้ใน GUI) แทนที่จะ crash
- **Metric ที่ใช้เลือก best model:**
  - detect: mAP@0.5:0.95 ตั้งเป็น mAP@0.5 ได้
  - classify: top-1 accuracy หรือ macro-F1
  - segment (semantic): mIoU
  - segment (instance): mask mAP@0.5:0.95
- **ตรวจความพร้อมก่อนเริ่ม:** ต้องมี GPU/CUDA, พื้นที่ดิสก์พอ, dataset ผ่าน validate และมี weights ตั้งต้นใน model store

### 4.4 ผล Test (ตามที่ขอ)

| มี val? | มี test? | สิ่งที่ระบบทำ |
|---|---|---|
| ✔ | ✔ | ใช้ val เลือก best และหยุดก่อนกำหนด แล้ว **ประเมิน test ครั้งเดียวด้วย best.pt** ออก `test_report` |
| ✔ | ✘ | รายงานผลจาก val (ระบุชัดว่าเป็น val ไม่ใช่ test) |
| ✘ | ✔ | train ครบจำนวน epoch แล้วประเมิน test ด้วย `last.pt` |
| ✘ | ✘ | train อย่างเดียว ไม่มีตัวเลขคุณภาพ (เตือนผู้ใช้) |

**ข้อห้าม:** test set ไม่ถูกใช้ระหว่าง train เลย ไม่ว่าจะเพื่อเลือก epoch, threshold หรืออะไรก็ตาม ถ้าผู้ใช้สั่งประเมิน test ซ้ำหลายครั้ง รายงานจะแสดงคำเตือน

**เนื้อหารายงาน test**

| งาน | ตัวเลข | กราฟ / รูป |
|---|---|---|
| Detection | mAP@0.5, mAP@0.5:0.95, Precision/Recall/F1 ต่อ class, จำนวน TP/FP/FN, confidence threshold ที่ให้ F1 สูงสุด, ความเร็ว (ms/ภาพ) | PR curve, F1–confidence curve, confusion matrix (รวม background), รูปตัวอย่าง TP/FP/FN |
| Classification | Top-1 (Top-5), Precision/Recall/F1 ต่อ class, macro/weighted F1 | Confusion matrix, ภาพที่ทายผิดพร้อม confidence |
| Segmentation – Semantic | mIoU, IoU ต่อ class, pixel accuracy, Dice | ภาพ overlay: mask จริงกับ mask ที่ทาย |
| Segmentation – Instance | mask mAP@0.5 / 0.5:0.95, box mAP, P/R ต่อ class | ภาพ overlay แยกสีทีละชิ้น |

ผลลัพธ์ที่ได้:
- `report.json` สำหรับเครื่องอ่าน
- `report.html` เปิดดูในเบราว์เซอร์ได้แบบ offline เพราะ inline ทุกอย่าง
- ข้อมูลที่ตามรอยได้: ใช้ split ไหน, test hash, seed, config และเวอร์ชันของ trainer

### 4.5 ผลของแต่ละ Run

```
runs\2026-10-01_1432_yolov4-tiny\
├── config.json            ← ค่าทั้งหมดที่ใช้ (รันซ้ำได้ตรงตัว)
├── env.json               ← GPU, driver, CUDA, PyTorch, trainer version
├── train_log.jsonl        ← 1 บรรทัดต่อ epoch/step (loss, lr, val metrics, เวลา)
├── weights\ best.pt  last.pt
├── val\ history.json  curves.png
├── test_report\ report.json  report.html  confusion.png  pr_curve.png  samples\
└── export\ model.aimodel\       ← นำไปใช้ใน platform
```

### 4.6 Model package `.aimodel` (สัญญากับ platform)

```
model.aimodel\
├── model.onnx         ← opset 17, dynamic batch
├── model.json         ← task, arch, classes, input size, normalize, letterbox, anchors,
│                         conf/NMS thresholds แนะนำ (ได้จาก test), metrics, trainer version, SHA256
└── README.txt
```

ฝั่ง platform ทำเพิ่มเฉพาะ **plugin "AI Inference"** ที่อ่าน `model.json` แล้วรัน ONNX ด้วย **onnxruntime** (CUDA / DirectML / CPU) platform จึงไม่ต้องมี PyTorch

### 4.7 วิธีใช้ (CLI ก่อน แล้วค่อยทำ GUI)

```powershell
# เตรียม dataset (module แยก, ไม่ต้องมี GPU)
aitawan-dataset import  --from yolo-txt  D:\raw\line1  D:\AiTawan-Projects\line1_defect\dataset
aitawan-dataset validate D:\AiTawan-Projects\line1_defect\dataset
aitawan-dataset split    D:\AiTawan-Projects\line1_defect --name split_v1 `
                        --ratios 0.7 0.2 0.1 --stratify --group-by group --seed 42

# Train (ถ้ามี test จะ train → เลือก best → test → รายงาน ให้อัตโนมัติ)
aitawan-train detect   --project D:\AiTawan-Projects\line1_defect --split split_v1 `
                      --arch yolov4-tiny --img 416 --epochs 300 --batch 16
aitawan-train classify --project ... --split split_v1 --arch dinov2-vits14 --mode linear
aitawan-train segment  --project ... --split split_v1 --arch dinov2-vitb14 --head dpt

aitawan-train evaluate --run runs\2026-10-01_1432_yolov4-tiny --on test
aitawan-train export   --run runs\2026-10-01_1432_yolov4-tiny --format onnx
aitawan-setup doctor                     # ตรวจ GPU, driver, CUDA, runtime, model store
aitawan-train models list | verify       # ดู/ตรวจ pre-trained weights ในเครื่อง
```

CLI ใช้สำหรับทีมเรา ฝ่าย IT และการทดสอบอัตโนมัติ **ลูกค้าใช้ GUI (หัวข้อ 4.8)**

### 4.8 GUI สำหรับลูกค้า (AiTawan Trainer)

> **รายละเอียดล่าสุด** (หน้า Label, หน้า Train, การสื่อสารกับ trainer process, checkpoint/resume) อยู่ใน `AiTawan_Trainer\docs\engine-gui-design.md` ถ้าขัดกัน ให้ถือเอกสารนั้นเป็นหลัก

โปรแกรม Qt แยกจาก platform ใช้ธีมเดียวกัน ทำงานเป็น **wizard 6 ขั้น** และทุกขั้นเรียกโค้ดเดียวกับ CLI

| ขั้น | หน้าจอ | สิ่งที่ลูกค้าทำ / เห็น |
|---|---|---|
| 1 | **Project** | สร้างหรือเปิด project, เลือกโฟลเดอร์ภาพ |
| 2 | **Dataset** | import (YOLO txt / COCO / LabelMe), ปุ่ม **Validate** แสดงปัญหาเป็นรายการคลิกดูภาพได้, สถิติ class |
| 3 | **Split** | เลือกโหมด (train/val/test ฯลฯ) ด้วย slider %, ติ๊ก stratify / group, ดูตารางจำนวนต่อ class ก่อนกดยืนยัน |
| 4 | **Model** | เลือกงาน → model → preset **Fast / Balanced / Accurate** (ตั้งค่าให้พอดีกับ GPU อัตโนมัติ) หรือเปิด Advanced เพื่อปรับเอง |
| 5 | **Train** | กราฟ live (loss, mAP/accuracy/mIoU), เวลาที่เหลือ, อุณหภูมิ/VRAM ของ GPU, ปุ่ม Pause / Stop / Resume |
| 6 | **Results** | รายงาน test (หัวข้อ 4.4) เปิดในโปรแกรม, ปุ่ม **Export to AiTawan Platform** (สร้าง `.aimodel` แล้วคัดลอกไปโฟลเดอร์ที่ platform อ่าน) |

**ออกแบบให้ลูกค้าไม่ต้องรู้ ML:**
- **หน้าตรวจความพร้อม (Doctor):** ตรวจ GPU, driver, พื้นที่ดิสก์ และ Model Pack ก่อนเริ่ม ถ้าขาดอะไรจะบอกเป็นภาษาไทยว่าต้องทำอะไร
- **คำเตือนก่อน train:** เช่น "class 'dent' มีแค่ 8 ภาพใน train แนะนำอย่างน้อย 30"
- **แปลผลให้:** หน้า Results สรุปเป็นคำพูด เช่น "ตรวจพบรอยขีดข่วนได้ 96% (Recall) แจ้งเตือนผิด 3% (1 − Precision)"

### 4.9 ค่าตั้งต้นสำหรับ RTX 3060 Ti 8 GB (AMP fp16)

| Model | Input | Batch (จริง) | Batch เสมือน (accumulation) | VRAM ประมาณ |
|---|---|---|---|---|
| YOLOv4-tiny / v3-tiny | 416 | 32 | 64 | 3–5 GB |
| YOLOv4 / v3 | 416 | 8 | 64 | 6–7.5 GB |
| DINOv2-YOLO (ViT-S) | 448 | 8 | 32 | 5–6 GB |
| Classification DINOv2 ViT-S / B (linear probe) | 224 | 64 | — | 2–4 GB |
| Classification DINOv2 ViT-B (fine-tune) | 224 | 16 | 64 | 6–7 GB |
| Classification DINOv2 ViT-L (linear probe เท่านั้น) | 224 | 32 | — | 4–6 GB |
| Semantic seg DINOv2 ViT-S/B + DPT | 448 | 4 | 16 | 5–7 GB |
| Instance seg DINOv2 ViT-S + Mask R-CNN | 448 | 2 | 8 | 6–7.5 GB |

- **ตัดออกเพราะไม่พอดี 8 GB:** DINOv2 ViT-g และ ViT-L แบบ fine-tune
- **ค่าในตารางเป็นประมาณการ:** จะวัดจริงบน 3060 Ti ใน P1/P2 แล้วปรับ preset ส่วน `doctor` ปรับ batch ตาม VRAM จริงของเครื่องลูกค้าด้วย

---

## 5. Pre-trained แบบ Offline

### 5.1 Model store ในเครื่อง

```
C:\ProgramData\AiTawan\models\
├── catalog.d\                  ← 1 ไฟล์ต่อ pack: รายการ weights (id, file, sha256, size, license)
├── LICENSES\                   ← ข้อความ license + NOTICE ของทุกไฟล์ที่ติดตั้ง
└── pretrained\
    └── dinov2\  dinov2_vits14.pth  dinov2_vitb14.pth  dinov2_vitl14.pth
```

- **ไม่มีโฟลเดอร์ `darknet\`:** ไม่ใส่ weights ของ Darknet ตามข้อตัดสินใจ #5
- **weights ที่เกิดจากการ train ของลูกค้า:** รวมถึง backbone จาก DINOv2 distillation จะเก็บใน `runs\` ของ project ลูกค้าเอง ไม่ใช่ใน model store

ตัวอย่าง 1 รายการใน `catalog.d\<pack>.json` (ไฟล์จริงมีหัว `schema` / `pack` / `entries` ดู `aitawan_setup/models.py`):
```json
{ "id": "dinov2-vits14", "task": "backbone", "file": "pretrained/dinov2/dinov2_vits14.pth",
  "sha256": "…", "size": 88283115, "license": "Apache-2.0", "license_file": "LICENSES/dinov2.txt" }
```

### 5.2 บังคับ Offline จริง
- **ไม่เรียก internet เลยขณะทำงาน:** ไม่ใช้ `torch.hub.load` จาก GitHub และไม่ใช้ HuggingFace download โค้ด DINOv2 (Apache-2.0) เก็บไว้ใน trainer เลย ส่วน weights โหลดจาก model store เท่านั้น
- **ตั้ง environment ตอนเริ่ม:** `TORCH_HOME`, `HF_HUB_OFFLINE=1` และ `TRANSFORMERS_OFFLINE=1` ถ้ามีโค้ดส่วนใดพยายามเรียก network จะ error ทันทีและบอกชัดว่าไฟล์ไหนขาด
- **ตรวจความถูกต้องของ weights:** เช็ค SHA256 ตอนติดตั้ง และ `aitawan-train models verify` ตรวจซ้ำได้

### 5.3 ขนาดโดยประมาณ (สำหรับวางแผน media ติดตั้ง)

| Pack | เนื้อหา | ขนาดประมาณ |
|---|---|---|
| **dinov2-small-base** (จำเป็น) | ViT-S/14 + ViT-B/14 | ~450 MB |
| **dinov2-large** (ทางเลือก) | ViT-L/14 (ใช้แบบ linear probe บน 8 GB) | ~1.2 GB |

---

## 6. การติดตั้ง (ขยายจาก `RELEASE.md`)

> **แผนล่าสุดและเครื่องมือที่ทำแล้ว** อยู่ที่ `AiTawan_Installer\trainer\docs\distribution.md` หัวข้อนี้เป็นสรุป

### 6.1 แยกเป็น 2 installer + pack ภายนอก

| ส่วน | เนื้อหา | ขนาดประมาณ | ใครต้องลง |
|---|---|---|---|
| **AiTawan Platform** (มีอยู่แล้ว) | UI + Engine + plugin runtime | ~200 MB | ทุกเครื่อง |
| **AiTawan Trainer Setup.exe** | โค้ด trainer, `aitawan-dataset`, `aitawan-setup` (Doctor), ตัวติดตั้ง | < 50 MB | เครื่องที่ train (มี NVIDIA GPU) |
| └ `packs\runtime-….7z` | Python 3.12 (embeddable) + PyTorch CUDA + ไลบรารี (Setup ตรวจ SHA256 แล้วแตกให้) | ~2.5–3.5 GB (ติดตั้งแล้ว ~5–7 GB) | |
| └ `packs\models-….7z` | DINOv2 (ข้อ 5.3) เลือกได้ในหน้าติดตั้ง | 0.4–1.6 GB | |

**ทำไมแยกแบบนี้**
- **Platform ไม่ต้องแบก PyTorch:** เครื่องหน้างานที่แค่รัน inference ไม่ต้องมี PyTorch
- **อัปเดตโปรแกรมได้ไฟล์เล็ก:** runtime กับ model pack ไม่ต้องส่งซ้ำ ถ้า runtime id เดิม Setup ข้ามการแตก
- **ไม่ต้อง freeze PyTorch:** ใช้ runtime สำเร็จรูป จึงไม่ต้องใช้ Nuitka/PyInstaller กับ PyTorch

### 6.2 Offline media

```
AiTawan-Trainer-<ver>\
├── AiTawan-Trainer-Setup-<ver>.exe
├── packs\ runtime-<id>.7z  models-dinov2-small-base-v1.7z  models-dinov2-large-v1.7z  vc_redist.x64.exe
├── QUICKSTART_TH.txt  INSTALL_TRAINER_TH.pdf
├── SHA256SUMS.txt
└── media.json          ← เวอร์ชัน, runtime id, hash, เลขอนุมัติด้านกฎหมาย (ข้อ 7)
```
- **Model pack:** แต่ละ pack เพิ่มไฟล์ `catalog.d\<pack>.json` ของตัวเองใน model store จึงติดตั้งหรือถอด pack แยกกันได้โดยไม่ต้องแก้ไฟล์กลาง
- **หลังติดตั้ง:** ตรวจ SHA256 ทุกไฟล์ของ runtime แล้วรัน Doctor อัตโนมัติ

### 6.3 ความต้องการเครื่อง Train

| รายการ | ขั้นต่ำ | แนะนำ |
|---|---|---|
| GPU | NVIDIA RTX, VRAM 8 GB (**เป้าหมายหลัก: RTX 3060 Ti 8 GB**) | RTX 30/40 series VRAM 12 GB ขึ้นไป (train ได้เร็วและใหญ่ขึ้น) |
| NVIDIA Driver | runtime CUDA 12.x: ≥ 525 · CUDA 13.x: ≥ 580 (Doctor ตรวจให้) | driver รุ่นล่าสุดจาก NVIDIA |
| RAM / Disk | 16 GB / 20 GB ว่าง + ขนาด dataset | 32 GB / SSD |
| ไม่ต้องติดตั้ง | CUDA Toolkit, cuDNN, Python (มากับ PyTorch และ installer แล้ว) | |

ค่าตั้งต้นต่อ model สำหรับ 8 GB ดูหัวข้อ 4.9

**AiTawan Trainer Doctor** (`aitawan-setup doctor`) ตรวจ driver, CUDA, VRAM, runtime และ model pack และบอกวิธีแก้เป็นภาษาไทย

---

## 7. License: ใส่เฉพาะที่ชัดเจน (ข้อตัดสินใจ #5)

| ส่วนประกอบ | License | ตัดสินใจ |
|---|---|---|
| PyTorch, torchvision (**โค้ด**) | BSD-3-Clause | ✔ ใส่ |
| DINOv2 (โค้ด + weights) | Apache-2.0 (ระบุในไฟล์ LICENSE ของ repo ทางการ ครอบคลุมทั้งโค้ดและ weights) | ✔ ใส่ พร้อม LICENSE + NOTICE |
| onnx / onnxruntime / numpy / Pillow / albumentations / pydantic / PySide6 (LGPL, dynamic link เหมือน platform) | Apache-2.0 / MIT / BSD / HPND / MIT / MIT / LGPL-3.0 | ✔ ใส่ |
| **Darknet pre-trained weights** (`yolov3.weights`, `yolov4.weights`, `*.conv.*` ฯลฯ) | โค้ด Darknet เป็น "YOLO License v2" (ใช้ได้เสรี) แต่ไฟล์ weights **ไม่มี license ของตัวเอง**; backbone (`darknet53.conv.74`, `yolov4.conv.137`) train จาก ImageNet ซึ่งข้อตกลงระบุว่า *"only for non-commercial research and educational purposes"* และรูปใน COCO เป็นของผู้ใช้ Flickr (CC BY 4.0 ครอบคลุมแค่ annotation) | ✘ **ไม่ใส่** และไม่มีฟีเจอร์นำเข้า `.weights` (ทีมยืนยันตัวเลือก A เมื่อ 27 ก.ย. 2026) ใช้ distillation, from scratch หรือ run เดิมของลูกค้าแทน |
| **torchvision pre-trained weights** (ResNet, Mask R-CNN COCO ฯลฯ) | ขึ้นกับ dataset ที่ใช้ train | ✘ **ไม่ใส่** (Mask R-CNN ใช้แค่โค้ด โดย head train ใหม่บน DINOv2) |
| Ultralytics YOLO (โค้ด/weights) | AGPL-3.0 | ✘ **ไม่ใช้** |
| PyTorch_YOLOv4 (WongKinYiu) | GPL-3.0 | ✘ **ไม่ใช้** |
| Dataset สาธารณะ (COCO, ImageNet ฯลฯ) | แตกต่างกัน | ✘ **ไม่แจกจ่าย** ใช้แค่ข้อมูลของลูกค้า |
| **CUDA/cuDNN runtime** (มากับ PyTorch CUDA wheel) | NVIDIA EULA (มีรายการไฟล์ที่อนุญาตให้แจกจ่ายพร้อมแอป) | ⚠ **ด่านก่อนขายครั้งแรก:** ฝ่ายกฎหมายต้องยืนยันก่อน ถ้าไม่ยืนยัน installer จะไม่รวมไฟล์ของ NVIDIA และให้ลูกค้าติดตั้ง PyTorch CUDA เองจากแพ็กเกจที่ทีมเตรียม (แผนสำรองอยู่ใน `RELEASE.md`) |

> ผมไม่ใช่นักกฎหมาย รายการ ✔ อิงจากไฟล์ license ทางการของแต่ละโครงการ ทุกเวอร์ชันที่ขายควรผ่านการตรวจของฝ่ายกฎหมาย
> **กฎในโค้ด:** `aitawan-trainer` จะไม่โหลดไฟล์ weights ที่ไม่อยู่ใน catalog (`catalog.d\`) ของเรา ป้องกันไม่ให้ weights ที่ไม่ผ่านการตรวจหลุดเข้ามาใน pipeline ที่ส่งมอบ (ลูกค้าต่อยอดจาก run ของตัวเองได้ตามปกติ)

---

## 8. โครงสร้างโค้ด (repo แยกจาก platform)

```
aitawan-ml\                              ← repo ใหม่
├── aitawan_dataset\                     ← module 1 (numpy, Pillow เท่านั้น)
│   ├── format.py        schema (pydantic) + Project paths
│   ├── validate.py      ตรวจ dataset (รหัส ERROR/WARNING)
│   ├── imaging.py       ขนาดภาพ, EXIF, SHA256, dHash
│   ├── importers\       yolo_txt.py coco.py labelme.py folders.py
│   ├── exporters\       yolo_txt.py coco.py
│   ├── split.py         stratify / group / stable hash / test lock
│   ├── stats.py
│   └── cli.py           → aitawan-dataset
├── aitawan_trainer\                     ← module 2 (torch)
│   ├── data\            datasets, augment (mosaic, affine, hsv), letterbox, collate
│   ├── models\
│   │   ├── darknet\     cfg_parser.py  layers.py  weights_io.py  (YOLOv3/v4/tiny)
│   │   ├── dinov2\      vendored architecture (Apache-2.0) + loader จาก model store
│   │   └── heads\       yolo_head.py  linear_cls.py  linear_seg.py  dpt_seg.py
│   ├── losses\          yolo_loss.py (CIoU/GIoU)  seg_loss.py
│   ├── engine\          trainer.py (AMP, EMA, sched, ckpt, resume, early stop)  evaluator.py
│   ├── metrics\         detection_map.py  classification.py  segmentation.py
│   ├── report\          report_json.py  report_html.py (offline, inline assets)  plots.py
│   ├── export\          onnx_export.py  aimodel.py
│   ├── store\           catalog.py (model store, SHA256, offline guard)
│   └── cli.py           → aitawan-train
├── tests\               unit + structure tests (เทียบ layer/shape กับ `.cfg` เท่านั้น ไม่ใช้ weights ของ Darknet) + tiny dataset end-to-end บน GPU
└── installer\           Trainer.iss  ModelPack.iss  build_runtime.py
```

---

## 9. แผนงานแบ่งเฟส (ประมาณการคร่าว ๆ)

> **ฉบับปรับล่าสุด** (P0 เสร็จแล้ว, P1 รวม GUI Label ของ classification, P2 รวมเครื่องมือ box/polygon) อยู่ใน `engine-gui-design.md` หัวข้อ 8

| เฟส | งาน | ผลที่ได้ | ประมาณ |
|---|---|---|---|
| **P0** | `aitawan-dataset`: format, validate, import (YOLO txt/COCO/LabelMe), **split** + CLI | เตรียมข้อมูลและ split ได้ครบ | 1–2 สัปดาห์ |
| **P1** | Engine กลาง + **DINOv2 classification** + test report + `.aimodel` + **GUI wizard (ขั้น 1–6)** + preset 8 GB | ลูกค้าใช้งาน classification ได้จริงผ่าน GUI | 3–4 สัปดาห์ |
| **P2** | **YOLOv4-tiny / v3-tiny** + DINOv2 distillation + from scratch → จากนั้น **YOLOv4 / v3** และ **DINOv2-YOLO** + mAP report | Detection ครบทุกตัวเลือก | 5–7 สัปดาห์ |
| **P3** | Segmentation **Semantic** (Linear/DPT) → **Instance** (DINOv2 + Mask R-CNN head) | Segmentation เลือกได้ 2 แบบ | 3–5 สัปดาห์ |
| **P4** | Installer Trainer + Model Pack + offline media + plugin "AI Inference" ฝั่ง platform + **ผ่านด่าน license CUDA** | ส่งมอบแบบ offline ได้จริง | 2–3 สัปดาห์ |
| P5 | k-fold, TensorRT export, active learning (เลือกภาพที่ควร annotate เพิ่ม) | ใช้งานเก่งขึ้น | ภายหลัง |

ทุกเฟสวัดผลจริงบน **RTX 3060 Ti 8 GB** ก่อนปิดงาน

---

## 10. สิ่งที่ยังต้องยืนยัน (ไม่กระทบการเริ่ม P0)

1. **ด่าน license CUDA/cuDNN (ข้อ 7):** ฝ่ายกฎหมายยืนยันก่อน P4
2. ~~**โปรแกรม annotate ที่ลูกค้าใช้**~~ → ตัดสินแล้ว: มีหน้า Label ใน AiTawan Trainer เอง (`engine-gui-design.md` หัวข้อ 4) และยัง import จากโปรแกรมอื่นได้
