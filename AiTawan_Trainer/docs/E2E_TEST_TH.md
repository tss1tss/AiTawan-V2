# ทดสอบ AiTawan Trainer แบบครบวงจร (รันจาก source บนเครื่อง dev)

ลำดับการทดสอบ: เตรียมโฟลเดอร์ภาพ → ดูภาพแต่ละ class → split → train → export ระหว่าง train → ดูผล test → inference

Object detection อยู่ที่หัวข้อ 9

ยังไม่ต้อง build `.exe` รันจาก `.venv` ของ `E:\dev\AiTawan_V2.0.0.0\AiTawan_Trainer` ได้เลย (สร้าง `.venv` ด้วย `setup_venv.bat`)

## 0. ติดตั้ง / อัปเดต

```bat
cd /d E:\dev\AiTawan_V2.0.0.0\AiTawan_Trainer
.venv\Scripts\activate
pip install -e .[dev,gui]
pytest -q
```

`pytest` จะเปิด GUI จริงแบบ offscreen แล้วลองทุกหน้า ควรผ่านทั้งหมด (มี 1 test ที่ข้ามได้ถ้าไม่มี GPU)

## 1. เตรียมภาพ (หน้าที่ของผู้ใช้)

จัดภาพเข้าโฟลเดอร์ย่อยตามชื่อ class:

```
D:\images\
    apple\   *.jpg   (มีโฟลเดอร์ย่อยข้างในได้)
    banana\  *.jpg
```

- ชื่อโฟลเดอร์ย่อย = ชื่อ class
- **ภาพไม่ถูกคัดลอก** โปรแกรมอ่านจากโฟลเดอร์นี้โดยตรง
- ภาพที่วางไว้ที่ `D:\images\` โดยตรง (ไม่อยู่ใน class ใด) จะขึ้นเป็น error สีแดงและไม่ถูกนำไป train
- รองรับ `.jpg .jpeg .png .bmp .tif .tiff`

## 2. เปิดโปรแกรม

```bat
aitawan-trainer-gui
```

ครั้งถัดไปโปรแกรมจะเปิด project ล่าสุดพร้อมค่าที่ตั้งไว้ให้เอง

## 3. แท็บ Project

1. **โฟลเดอร์ภาพ** = `D:\images`
2. **โฟลเดอร์ project** จะเสนอ `D:\images-aitawan` ให้อัตโนมัติ (เก็บ split / run / model เท่านั้น)
3. กด **สร้าง project** ระบบจะสแกนเบื้องหลัง (มีแถบความคืบหน้าและปุ่มยกเลิก) หน้าจอไม่ค้าง
4. ดูตาราง class และรายการ **ปัญหา**: สีแดง = ต้องแก้ · สีเหลือง = ควรตรวจ
5. (แนะนำ) กด **ตรวจไฟล์ภาพเสีย** ไฟล์ที่เปิดไม่ได้จะถูกตัดออกจาก split

เมื่อเพิ่ม ลบ หรือย้ายภาพในโฟลเดอร์ ให้กด **สแกนใหม่**

## 4. แท็บ Label (ดูภาพของแต่ละ class)

- คลิก class ทางซ้าย: แสดงเฉพาะภาพของ class นั้น (ไม่มี class อื่นปน) เลื่อนดูได้ทั้งหมด
- ค้นหาชื่อไฟล์ได้ · `A`/`D` = ภาพก่อนหน้า/ถัดไป
- ภาพอยู่ผิด class: กด **เปิดตำแหน่งไฟล์ใน Explorer** ย้ายไฟล์ไปโฟลเดอร์ที่ถูก แล้วกด **สแกนใหม่**
- ทดสอบกับภาพหลักแสน: ภาพย่อจะโหลดเฉพาะส่วนที่เห็นบนจอ

## 5. แท็บ Split

- ค่าเริ่มต้น 70/15/15 · กด **สร้าง split**
- เพิ่มภาพภายหลัง: สแกนใหม่ → สร้าง split ใหม่โดยเลือก **ต่อจาก split** เดิม ภาพเดิมอยู่ subset เดิม (test เดิมยังเป็น test)

## 6. แท็บ Train

**ส่วน New run** (เลื่อนดูได้ ปุ่มล่างสุดแสดงตลอดแม้ย่อหน้าต่าง · ลากเส้นแบ่งระหว่าง Runs กับ New run ได้)

1. เลือก Split / Model / Preset
2. **Augmentation**: ไม่ใช้ / เบา / มาตรฐาน / แรง
   - กด **ดูตัวอย่าง** เพื่อเห็นภาพจริงหลัง augmentation
3. ติ๊ก **Advanced config** เมื่อต้องการแก้ hyperparameter หรือ augmentation ละเอียด
   - เช่น batch, lr, หมุน, ครอป, สี, เบลอ, noise
   - รวมถึง "สำรอง checkpoint ทุก (epoch)" ซึ่งค่าเริ่มต้นคือ 2
4. กด **ตรวจ VRAM** แล้วกด **เริ่ม train**

**ระหว่าง train** (ด้านขวาของหน้า Train)

- ป้ายสถานะสี: รอเริ่ม / กำลังเตรียม / กำลัง train / หยุดชั่วคราว / เสร็จแล้ว / ล้มเหลว
- บรรทัดใหญ่บอกว่ากำลังทำอะไร เช่น "กำลังเตรียม: อ่านรายชื่อภาพ…" หรือ "กำลัง train · epoch 3 จาก 30"
- แถบความคืบหน้า 2 แถบ: ใน epoch นี้ (step x / y) และทั้งหมด (%)
- ช่องตัวเลขที่อัปเดตตลอด: Loss ล่าสุด, Loss เฉลี่ย epoch นี้, Learning rate, val ล่าสุด, Best, ความเร็ว (ภาพ/วินาที), เวลาที่ใช้, เวลาที่เหลือ และ VRAM
- บันทึกการทำงานแสดง loss ทุกประมาณ 10 วินาที และ loss เฉลี่ยทุกครั้งที่จบ epoch
- **Export model…**: เลือกโฟลเดอร์ปลายทางเองได้
  - ระหว่าง train จะใช้ weights ปัจจุบัน และ train ต่อไม่หยุด
  - หลัง train จะใช้ best model
  - ได้โฟลเดอร์ `<run>_<ชื่อ>\` ที่มี `model.pt` และ `model.json`
- **Backup ทุก 2 epoch**: `runs\<id>\checkpoints\backup\` (เก็บ 3 อันล่าสุด)
  - ถ้า `last.pt` เสีย ปุ่ม **Resume** จะใช้ `last.prev.pt` หรือ backup ให้เอง
- กด Stop ระหว่าง "กำลังเตรียม" ได้ (ยกเลิก process)

### ทดสอบ error VRAM ไม่พอ

GTX 1650 → ViT-B/16, batch 64, fp32 → **ตรวจ VRAM** → ข้อความสีแดงพร้อมทางแก้ → **ใช้ค่าที่แนะนำ**

### ทดสอบไฟดับ

1. ระหว่าง train เปิด Task Manager แล้ว End task ของ `python.exe` ที่เป็น trainer
   - ดูได้จากคอลัมน์ Command line ที่มีคำว่า `aitawan_trainer start`
2. รอประมาณ 1 นาที (ระบบตรวจจาก heartbeat) → run ขึ้นสถานะ **หยุดไม่ปกติ** (สีแดง) → กด **Resume**

## 7. แท็บ Results

- ผลบน test (วัดครั้งเดียวด้วย best.pt), ตารางราย class, confusion matrix
- คลิกช่องใน confusion matrix เพื่อดูภาพที่ทายผิด → **ดูในหน้า Label** / **เปิดตำแหน่งไฟล์**

## 8. แท็บ Predict

- **Model**: best ของแต่ละ run, export ใน project, หรือกด **เลือก model จากไฟล์…** (`model.json` ที่ไหนก็ได้)
- **เพิ่มภาพ… / เพิ่มโฟลเดอร์…**: ภาพจากที่ไหนก็ได้
  - **คลิกภาพ = predict ภาพนั้นทันที** แสดงภาพใหญ่ คำตอบ และ top-5 เป็นแถบ %
  - ปุ่ม ‹ › ใช้เลื่อนดูทีละภาพ
- **Predict ทั้งหมด** มีแถบความคืบหน้าและปุ่มหยุด · **บันทึกผลเป็น CSV…** เลือกที่เก็บเองได้
- model โหลดครั้งเดียว (ครั้งแรกประมาณ 10–30 วินาที) ภาพต่อ ๆ ไปเร็ว
- ถ้ามี run กำลัง train จะใช้ CPU ให้เองเพื่อไม่แย่ง VRAM
- หน้า Results มี **บันทึกผล test เป็น CSV…**
- ทุกหน้าต่างเลือกไฟล์จะจำโฟลเดอร์ล่าสุดไว้

## Autosave

- ค่าในฟอร์ม Split และ New run, class/ภาพที่เปิดอยู่ และแท็บล่าสุด บันทึกลง `<project>\.studio\ui_state.json` อัตโนมัติ
- ถ้าโปรแกรมปิดไม่ปกติ เปิดใหม่จะได้ค่าเดิม
- error ที่ไม่คาดคิดจะไม่ปิดโปรแกรม และถูกบันทึกที่ `%LOCALAPPDATA%\AiTawan\trainer\logs\gui-errors.log`
- ถ้าโปรแกรมปิดตัวเอง ดูที่ `gui-crash.log` ในโฟลเดอร์เดียวกัน

## 9. Object detection (ครบวงจร)

### 9.1 ตรวจว่า model detection ทำงานบนเครื่องนี้

```bat
pytest -q
aitawan-train selftest --task detect
aitawan-train selftest --task detect --arch all --epochs 1
```

- บรรทัดแรก: test ทั้งหมด (รวม `tests\test_detect_torch.py` ที่ train model detection ทุกตัวกับข้อมูลเล็กๆ)
- บรรทัดที่ 2: สร้าง project ภาพสังเคราะห์ (วงกลม/สี่เหลี่ยม/สามเหลี่ยม) แล้ว train YOLOv4-tiny 40 epoch ควรได้ mAP50 สูงขึ้นชัดเจน
- บรรทัดที่ 3: ลองทุก model 1 epoch เพื่อดูว่าไม่ error และ VRAM พอ (ยังไม่ต้องดูค่า mAP)

### 9.2 สร้าง project

1. แท็บ Project → งาน = **Object detection**
2. เลือกโฟลเดอร์ภาพ (มีโฟลเดอร์ย่อยได้ ภาพไม่ถูกคัดลอก) ใส่ชื่อ class คั่นด้วยจุลภาค (ห้ามมีช่องว่างในชื่อ) เพิ่มทีหลังได้
3. annotation เก็บที่ `<project>\annotations\<ชื่อภาพ>.txt` **1 ไฟล์ต่อ 1 ภาพ** แก้ด้วย Notepad ได้:

```
# aitawan-det/1 1920x1080
box scratch 100 200 340 420
poly dent 10 20 30 40 50 60 70 80
```

- ไม่มีไฟล์ = ยังไม่ label (ไม่ถูกใช้ train)
- มีแต่บรรทัดแรก = ภาพนี้ไม่มีวัตถุ (ใช้ train เป็นภาพพื้นหลัง)
- มี label แบบ YOLO อยู่แล้ว ใช้ปุ่ม **นำเข้า label แบบ YOLO…** (ไฟล์ .txt ชื่อเดียวกับภาพ + `classes.txt`) ระหว่างนำเข้า หน้า Label จะแก้ไขไม่ได้ชั่วคราว
- ส่งออกเป็น YOLO หรือ COCO JSON ได้จากแท็บ Project

### 9.3 แท็บ Label (วาด box / polygon)

| ปุ่ม | ทำอะไร |
|---|---|
| B | วาด box (ลาก) |
| P | วาด polygon: คลิกทีละจุด · ดับเบิลคลิก / Enter / คลิกขวา / คลิกจุดแรก = ปิดรูป · Backspace = ลบจุดล่าสุด |
| V | เลือก/แก้ไข: ลากย้าย, ลากมุม box, ลากจุด polygon, ดับเบิลคลิกเส้น = เพิ่มจุด, คลิกขวาที่จุด = ลบจุด |
| คลิก class | class ที่จะวาดต่อไป (ไม่เปลี่ยน object ที่เลือกอยู่) |
| 1-9 / ดับเบิลคลิก class | เลือก class และเปลี่ยน class ของ object ที่เลือกอยู่ |
| Del · Ctrl+Z · Ctrl+Y | ลบ object · undo · redo |
| Ctrl+C / Ctrl+V · Ctrl+Shift+V | คัดลอก/วาง object · วาง object ทั้งหมดจากภาพก่อนหน้า |
| N | ยืนยันว่า "ภาพนี้ไม่มีวัตถุ" |
| A / D (← / →) | ภาพก่อน / ถัดไป |
| ล้อเมาส์ · ปุ่มกลางหรือ Space+ลาก · F | ซูม · เลื่อน · พอดีจอ |
| Esc | ยกเลิก polygon ที่วาดค้าง / เลิกเลือก |

- **วาด polygon ตามขอบวัตถุ** ถ้าจะใช้ augmentation หมุนภาพ: ตอน train โปรแกรมหมุนจุดของ polygon แล้วคำนวณ box ใหม่ให้พอดีวัตถุ (box ธรรมดาเมื่อหมุนจะหลวมขึ้น)
- บันทึกอัตโนมัติ 1 วินาทีหลังแก้ไข และเมื่อเปลี่ยนภาพ/แท็บ/ปิดโปรแกรม ถ้าบันทึกไม่ได้ จะขึ้นสีแดงและไม่ยอมเปลี่ยนภาพ
- ถ้าไฟล์ annotation ของภาพไหนอ่านไม่ได้ (เช่นแก้ด้วยมือผิดรูปแบบ) จะขึ้นสีแดง และโปรแกรม**ไม่เขียนทับไฟล์นั้น** ให้แก้ไฟล์ หรือกด "ล้าง label"
- ตัวกรองรายการภาพ: ทั้งหมด / ยังไม่ label / label แล้ว และค้นหาชื่อไฟล์

**ลองทดสอบ:** วาด box 2 อัน, polygon 1 อัน → ลากย้าย → Ctrl+Z → กด D แล้วกลับมา → เปิดไฟล์ .txt ดูว่าตรงกับที่เห็น

### 9.4 Split / Train / Results / Predict

- **Split**: แบ่งเฉพาะภาพที่ label แล้ว (รวมภาพ "ไม่มีวัตถุ") โดยพยายามให้ทุก class มีใน train/val/test
- **Train**: เมื่อ project เป็น detection รายการ model จะเปลี่ยนเป็น

| Model | ขนาด input เริ่มต้น | หมายเหตุ |
|---|---|---|
| YOLOv4-tiny, YOLOv3-tiny | 416 | เร็ว เหมาะกับ GTX 1650 แนะนำเริ่มที่นี่ |
| YOLOv3, YOLOv4 | 416 | ใหญ่ ต้องการภาพและเวลามาก batch เล็ก |
| SSDlite320 MobileNetV3 | 320 (คงที่) | เล็กมาก |
| FCOS / RetinaNet / Faster R-CNN (ResNet-50 FPN) | 512 | ช้า batch 4 |

  - YOLO ทั้ง 4 ตัวเขียนใหม่จาก paper (ไม่ใช้โค้ด Darknet/Ultralytics และไม่มี pretrained) anchor คำนวณจาก box ของ dataset (k-means) ตอนเริ่ม train
  - ทุก model train จากศูนย์ จึงต้องการภาพ label มากพอ (แนะนำหลายร้อยภาพขึ้นไป) และ epoch มาก (preset: 50/150/300)
  - augmentation preset ของ detection มี mosaic, scale, translate เพิ่ม ดูตัวอย่างได้ที่ปุ่มตัวอย่าง
  - ค่าวัดหลัก mAP@0.5 (เลือก mAP@0.5:0.95 ได้ใน Advanced)
- **Results**: mAP50, mAP50-95, precision/recall ที่ confidence ที่ดีที่สุด, ตารางต่อ class, gallery ภาพ test ที่ผิด (เส้นประสีเขียว = ground truth, สีของ class = ที่ model ทาย) ปรับ confidence ได้
- **Predict**: เลือก model export → browse ภาพ → เห็น box บนภาพ ปรับ confidence ได้ · CSV มี 1 แถวต่อ object (class, conf, x1 y1 x2 y2)

### 9.5 Export / Import label เป็น 1 ไฟล์

แท็บ Project (project detection) → **Export label (1 ไฟล์)…** / **Import label (1 ไฟล์)…**

- `.txt` (aitawan-labels) แก้ด้วย Notepad ได้ เก็บทั้ง box และ polygon:

```
# aitawan-labels/1
classes scratch dent
image 1920x1080 line1/0001.jpg
box scratch 100 200 340 420
poly dent 10 20 30 40 50 60
image 640x480 line1/0002.jpg        <- ไม่มีบรรทัด box/poly = ภาพนี้ไม่มีวัตถุ
```

- `.json` = COCO (polygon เดียว → poly, หลายชิ้น/RLE → box)
- Import: จับคู่ภาพด้วย path เทียบกับโฟลเดอร์ภาพ ภาพที่ไม่พบ / ขนาดไม่ตรง / บรรทัดผิด จะถูกข้ามทั้งภาพและแจ้งเป็นสีแดง (ไม่เดา) class ใหม่ถูกเพิ่มให้เอง ถามก่อนว่าจะเขียนทับ label เดิมไหม
- ในโปรแกรมยังเก็บ 1 ไฟล์ต่อ 1 ภาพเหมือนเดิม (ปลอดภัยเวลาไฟดับ) ไฟล์เดียวใช้สำหรับส่งออก/สำรอง/นำเข้า
- YOLO (โฟลเดอร์ .txt) ย้ายไปอยู่ในปุ่ม **YOLO ▾**

**ลองทดสอบ:** Export .txt → สร้าง project ใหม่ที่โฟลเดอร์ภาพเดียวกัน → Import → label ต้องเหมือนเดิม

## 10. ส่ง model ไป AiTawan Platform (.aimodel)

```bat
pip install -e .[onnx]
pytest tests\test_aimodel_torch.py -v
```

1. แท็บ Predict → เลือก model → **ส่งออกไป AiTawan Platform…**
2. ตั้งชื่อ, เลือก backend ที่จะใส่ในไฟล์ (ONNX / PyTorch TorchScript), เลือกที่บันทึก → ส่งออก
3. โปรแกรมเทียบผลของ ONNX / TorchScript กับ model จริงก่อนบันทึกเสมอ ถ้าไม่ตรงจะไม่สร้างไฟล์และแจ้งสีแดง
4. ไฟล์ `.aimodel` ถูกเข้ารหัส เปิดได้ใน AiTawan Platform เท่านั้น (กล่อง Classification Model / Object Detection Model)

ใช้ได้กับ: classification ทุกตัว, YOLOv3, v3-tiny, v4, v4-tiny · FCOS / RetinaNet / Faster R-CNN / SSDlite ยังส่งออกไม่ได้

CLI: `aitawan-train aimodel <โฟลเดอร์ export> --out D:\models\line1.aimodel --title "line 1"`

## ยังไม่มีในรอบนี้

- **Segmentation** (instance): รอบถัดไป ทั้งการ train และกล่องใน AiTawan Platform
- DINOv2 สำหรับ classification
- ข้อจำกัดที่รู้แล้วของ detection:
  - FCOS / RetinaNet / Faster R-CNN ใช้ BatchNorm กับ batch เล็ก (4) จาก train จากศูนย์ อาจเรียนรู้ช้าหรือไม่เสถียร แนะนำ YOLO ก่อน
  - การ์ด GTX 16xx ถ้า loss เป็น NaN ให้เปลี่ยน precision เป็น fp32 (โปรแกรมจะแนะนำเอง)
  - การสร้าง split ของ detection ทำใน GUI thread: dataset ใหญ่มากอาจค้างไปครู่หนึ่ง
  - นำเข้า YOLO แบบโฟลเดอร์แบน: ถ้าภาพในโฟลเดอร์ย่อยต่างกันมีชื่อไฟล์ซ้ำกัน ทุกภาพที่ชื่อตรงจะได้ label ไฟล์เดียวกัน (ใช้โครงสร้างโฟลเดอร์เดียวกับภาพจะไม่มีปัญหานี้)

## ถ้าเจอปัญหา ส่งสิ่งเหล่านี้กลับมา

- ภาพหน้าจอ
- output ของ `pytest -q`
- `%LOCALAPPDATA%\AiTawan\trainer\logs\gui-errors.log`
- `runs\<id>\logs\console.txt`
- `runs\<id>\status.json`
