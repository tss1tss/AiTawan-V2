# AiTawan Trainer (aitawan-ml)

© AiTawan Solution. Offline training tools for AiTawan Platform (internal package names stay `aitawan_*`). This repository is separate from the platform:
it never imports `AiTawan.*`, and the platform never imports anything from here.

| Module | Status | Needs |
|---|---|---|
| `aitawan_dataset`: format, validate, import/export, split | **P0 (this version)** | Python 3.11+, numpy ≥ 2, Pillow, pydantic 2. No GPU needed |
| `aitawan_setup`: doctor, runtime manifest, offline model store | installer support | standard library (PyTorch only for GPU checks) |
| `aitawan_trainer`: config/run/events, TrainLoop + checkpoint/resume, PyTorch backend (`tinycnn`), `aitawan-train` | P1 in progress | PyTorch CUDA build (installed separately) |

Design: `..\AiTawan_Platform\docs\trainer-design.md` (overall) and `docs/engine-gui-design.md` (data structures, engine, labeling/training GUI, checkpoint/resume).

## ติดตั้ง (เครื่องนักพัฒนา)

```bat
cd /d E:\dev\AiTawan_V2.0.0.0\AiTawan_Trainer
setup_venv.bat                 :: creates .venv: torch 2.14.0 + torchvision 0.29.0 (cu126), trainer [dev,gui,onnx]
.venv\Scripts\activate
pytest -q
aitawan-train selftest          # train + stop mid-epoch + resume on this GPU
```

A `.venv` cannot be moved or copied to another folder on Windows (its `.exe` launchers keep the old path):
create it again with `setup_venv.bat` in the new folder.

## ขั้นตอนใช้งานทั่วไป

```bat
:: 1) นำเข้าข้อมูล (สร้าง project ให้อัตโนมัติถ้ายังไม่มี)
aitawan-dataset import yolo-txt  D:\raw\yolo_export   D:\AiTawan-Projects\line1 --names scratch,dent
aitawan-dataset import coco      D:\raw\instances.json D:\AiTawan-Projects\line1 --images D:\raw\images
aitawan-dataset import labelme   D:\raw\labelme        D:\AiTawan-Projects\line1 --prefix batch2
aitawan-dataset import folders   D:\raw\ok_ng          D:\AiTawan-Projects\cls1

:: 2) ตรวจ แก้จนไม่มี ERROR
aitawan-dataset validate D:\AiTawan-Projects\line1 --json D:\validate.json
aitawan-dataset stats    D:\AiTawan-Projects\line1

:: 3) แบ่ง train/val/test
aitawan-dataset split D:\AiTawan-Projects\line1 --name split_v1 --ratios 0.7 0.2 0.1 --group-by group

:: 4) (ทางเลือก) export ออกไปใช้กับเครื่องมืออื่น
aitawan-dataset export coco D:\AiTawan-Projects\line1 D:\out\coco --split split_v1
```

`python -m aitawan_dataset ...` ใช้แทน `aitawan-dataset` ได้

## โครงสร้าง project

```
<project>\
├── dataset\
│   ├── dataset.json        format "aitawan-yolo-json/1", tasks, classes, image_classes
│   ├── images\<rel>        jpg / png / bmp / tif
│   ├── labels\<rel>.json   1 JSON ต่อภาพ, bbox = [cx, cy, w, h] normalized 0-1
│   └── masks\<rel>.png     (เฉพาะ segmentation.type = "mask")
└── splits\<name>\          train.txt val.txt test.txt split.json report.json
```

## กติกาที่ควรรู้

- **ภาพที่ไม่มีไฟล์ label จะไม่ถูกใช้ train:** `validate` เตือนเป็น `IMAGE_WITHOUT_LABEL` เพราะแยกไม่ออกว่า "ลืม label" หรือ "ไม่มีวัตถุจริง ๆ"
  - ถ้าเป็นภาพว่างจริง ให้ใช้ `aitawan-dataset add-negatives <project> --pattern "empty_belt/*"`
  - ข้อยกเว้น: ตอน import จาก **YOLO txt** ภาพที่ไม่มี `.txt` จะเป็น background ตามธรรมเนียมของ YOLO และมีบันทึกไว้ในผล import
- **ค่าใน mask:** `0` = background, `1..N` = `classes[0..N-1]`, `255` = ignore
- **Split:** แบ่งเป็นหน่วย group ภาพใน group เดียวกันจะอยู่ subset เดียวกันเสมอ
  - `--method stratified` (ค่าเริ่มต้น): สัดส่วนของทุก class ใกล้กับที่ตั้งไว้ ถ้า dataset และ seed เหมือนเดิม ผลจะเหมือนเดิม
  - `--base splits/split_v1`: ใช้เมื่อเพิ่มภาพใหม่ ภาพเดิมไม่ย้าย subset
  - `--method hash`: ภาพไม่ย้าย subset แม้ไม่มี `--base` แต่ไม่ stratify
- **Test lock:** เมื่อใช้ `--base` / `--reuse-test` หรือเขียนทับ split เดิม ถ้า test set จะเปลี่ยน ระบบจะปฏิเสธจนกว่าจะใส่ `--allow-test-change`
  - SHA256 ของทุก list เก็บใน `split.json`
- **COCO import:** object ที่มี polygon หลายส่วนจะเก็บเฉพาะส่วนที่ใหญ่ที่สุด (format เก็บได้ 1 polygon ต่อ object) และแจ้งจำนวนไว้ในผล import ส่วน RLE จะเก็บแค่ bbox
- **LabelMe import:** รองรับเฉพาะ `rectangle` และ `polygon` shape แบบอื่นจะถูกข้ามและแจ้งจำนวนไว้

## Validate: รหัสปัญหา

| ERROR (ต้องแก้) | WARNING |
|---|---|
| `DATASET_JSON`, `LABEL_FORMAT`, `LABEL_PATH_MISMATCH`, `LABEL_WITHOUT_IMAGE`, `DUPLICATE_STEM`, `IMAGE_UNREADABLE`, `SIZE_MISMATCH`, `UNKNOWN_CLASS`, `UNKNOWN_IMAGE_CLASS`, `BBOX_EMPTY`, `BBOX_OUT_OF_IMAGE`, `POLYGON_OUT_OF_IMAGE`, `POLYGON_DEGENERATE`, `MASK_FORMAT`, `MASK_SIZE`, `MASK_VALUE`, `MASK_UNREADABLE` | `IMAGE_WITHOUT_LABEL`, `EXIF_ROTATION`, `BBOX_TINY`, `NO_CLASSIFICATION`, `NO_POLYGON`, `MASK_MISSING`, `DUPLICATE_IMAGE`, `NEAR_DUPLICATE`, `CLASS_UNUSED`, `CLASS_IMBALANCE` |

Exit code ของ `validate`: `0` = ไม่มี error, `1` = มี error (ใช้ `--strict` ถ้าต้องการให้ warning นับเป็น fail ด้วย)

## License ของ dependency

numpy (BSD-3-Clause), Pillow (MIT-CMU/HPND), pydantic (MIT). ไม่มี pre-trained weights และไม่มี dataset สาธารณะใด ๆ ใน repo นี้

## ชุดติดตั้งสำหรับลูกค้า

ไฟล์สร้างชุดติดตั้งย้ายไปอยู่นอก source แล้วที่ `..\AiTawan_Installer\trainer`: `build_trainer.bat` สร้างโฟลเดอร์ชุดติดตั้ง (Setup.exe + `packs\` ที่มี runtime Python/PyTorch/CUDA และ model pack แยกเป็น `.7z`) รายละเอียด เหตุผล และด่านกฎหมาย: `docs\distribution.md` ในโฟลเดอร์นั้น · คู่มือลูกค้า: `docs\INSTALL_TRAINER_TH.md` (+ PDF)
