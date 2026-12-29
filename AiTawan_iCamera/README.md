# AiTawan iCamera 1.0.0.0

iCamera เป็นโปรแกรมแยกของ AiTawan สำหรับกล้องอุตสาหกรรม (ตอนนี้รองรับ Hikrobot GigE / USB3 ผ่าน MVS SDK)
ผู้ใช้เปิดโปรแกรมเอง แล้วใช้มันเปิดกล้อง ตั้งค่า และดูภาพสด
ระหว่างที่ iCamera เปิดอยู่ กล่อง **iCamera** ใน AiTawan Platform ขอภาพจากกล้องที่เปิดไว้ได้ โดยเลือกจาก serial อย่างเดียว

```
iCamera.exe  (ถือกล้อง + ค่าทั้งหมด)  <-- ZMQ 127.0.0.1:5590 (คำขอ JSON) --  กล่อง iCamera ใน Platform
             เขียนภาพลง shared memory  ----------------------------------->  อ่านภาพ แล้วใส่ msg.img
```

## สิ่งที่ต้องมีในเครื่อง (ไม่ได้รวมอยู่ใน iCamera)

- **Hikrobot MVS Runtime** 64-bit (มี `MvCameraControl.dll`) ผู้ใช้ต้องติดตั้งเองจากไฟล์ติดตั้งของ Hikrobot
- **MvImport** (Python wrapper ของ Hikrobot) ตอนนี้ยังต้องมาจาก MVS ตัวเต็ม
  (`C:\Program Files (x86)\MVS\Development\Samples\Python\MvImport`)
  เมื่อ Hikrobot อนุญาตให้แจกจ่ายเป็นลายลักษณ์อักษรแล้ว ตัวติดตั้งจะใส่ให้ใน `<โฟลเดอร์โปรแกรม>\MvImport`
  (`ISCC.exe /DMvImportDir=...`)
- iCamera หา MvImport ตามลำดับ: `--mvimport <โฟลเดอร์>` → ตัวแปร `AITAWAN_MVIMPORT` → `<โฟลเดอร์ของ exe>\MvImport`
  → MVS ใน Program Files และไม่แก้ไฟล์ของ Hikrobot
- ห้ามคัดลอก MvImport หรือ DLL ของ Hikrobot เข้ามาในโฟลเดอร์ซอร์สนี้ (build จะหยุดถ้าเจอ)

## รันจากซอร์ส / ทดสอบ

```bat
cd E:\dev\AiTawan_V2.0.0.0\AiTawan_iCamera
python run_icamera.py                 :: เปิดหน้าต่าง (พอร์ตอื่น: --port 5591)
python -m pytest -q                   :: ใช้กล้องปลอม ไม่ต้องมีกล้องหรือ MVS
```

test_plugin.py ใช้ซอร์สของ Platform ที่ `..\AiTawan_Platform\src` (หรือ `AITAWAN_PLATFORM_SRC`)

## วิธีใช้

1. เปิด iCamera กด **Enum** เลือกกล้อง กด **Open** แล้วกล้องเริ่มถ่ายทันที (เปิดได้หลายตัว; ตัวที่เปิดแล้วจะมี ●)
2. ตั้งค่าในแท็บ Basic settings ได้แก่ Pixel format, Trigger, Exposure, Gain, ROI และ Transform
   **Save to camera** เก็บค่าลงในกล้อง (UserSet1) ซึ่งกล้องจะโหลดเองตอนเปิดเครื่อง
3. ตั้ง **Camera ID** ให้กล้อง (เช่น `CAM1`) แล้วกด Set ID โดยไม่ต้องเปิดกล้องก่อน
   ID จะบันทึกไว้ที่ `C:\ProgramData\AiTawan\icamera\camera_ids.json` (ใช้ร่วมกันทุกผู้ใช้ในเครื่อง)
4. ใน Platform ใส่กล่อง **iCamera** แล้วใส่ Camera ID หรือ serial (ถ้าเปิดกล้องตัวเดียวเว้นว่างได้) แล้วต่อกับ Trigger
   ถ้ากล้องเสียแล้วเปลี่ยนตัวใหม่ ให้ตั้ง ID เดิมให้กล้องตัวใหม่ โดยไม่ต้องแก้ flow

1 ข้อความเข้ากล่อง = 1 ภาพ ภาพที่ได้ขึ้นกับ Trigger ที่ตั้งไว้ใน iCamera:

| Trigger ใน iCamera | กล่องได้ภาพอะไร |
|---|---|
| off (free-run) | ภาพถัดไปที่กล้องถ่ายหลังจากได้รับข้อความ |
| on + Software | iCamera สั่ง trigger 1 ครั้ง แล้วส่งภาพนั้นกลับมา |
| on + Line0–2 | รอสัญญาณ hardware ครั้งถัดไป (ถ้าตั้ง Timeout = 0 จะรอจนกว่าจะ Stop Flow) |

Flip และ Invert มีผลกับภาพที่ส่งเข้า Platform ด้วย (ได้ภาพเดียวกับที่เห็นในหน้าต่าง)

## Platform link (protocol 1) - รายละเอียดใน `src/icamera/server.py`

- `hello`, `list`, `grab {camera (ID หรือ serial), wait_ms, after}` เป็น JSON ผ่าน ZMQ (iCamera = ROUTER, กล่อง = REQ)
  คำขอแต่ละรายการทำงานบน worker thread แยกกัน กล้องที่กำลังรอ hardware trigger จึงไม่บล็อกกล้องตัวอื่น
- ภาพอยู่ใน shared memory โดยแต่ละกล้องมี 4 บล็อกหมุนเวียน มี header + seqlock (`frame_ring.py`)
  ฝั่งกล่องตรวจ seq ซ้ำหลังคัดลอกภาพ ถ้าบล็อกถูกเขียนทับระหว่างนั้นจะขอภาพใหม่
- พอร์ตตั้งค่าเริ่มต้นเป็น 5590 (Platform ใช้ 5555/5556) เปลี่ยนได้ด้วย `--port` หรือ `AITAWAN_ICAMERA_PORT`
  และต้องตั้งพอร์ตเดียวกันในกล่อง

## ตรวจกับกล้องจริง (ยังไม่ได้ตรวจ)

1. Enum → Open → เห็นภาพสด, FPS ขึ้น; ปิด MVS client ก่อน (กล้องเปิดได้ทีละโปรแกรม)
2. สี: กล้อง Bayer ถ่ายวัตถุสีแดง/น้ำเงิน แล้วสีไม่สลับกัน (ทั้งในหน้าต่างและใน Debug ของ Platform)
3. Trigger on + Software: กด Execute Trigger ได้ภาพทีละภาพ; ใน Platform ส่ง 1 ข้อความได้ 1 ภาพ และ `seq` เพิ่มขึ้น
4. Trigger off: Trigger → iCamera → Debug ต่อวนกลับ ภาพต้องลื่น
5. Line0: ถ้าไม่มีสัญญาณกล่องต้องรอ (Timeout 0) และ Stop Flow แล้วต้องหยุดภายใน 0.5 วินาที
6. ROI / Pixel format ระหว่างที่กำลังถ่าย: ค่าต้องเปลี่ยนจริง และภาพยังมาต่อเนื่อง
7. ถอดสายแล้วข้อความแดงต้องขึ้น ปุ่ม Start กดได้; Close → Enum → Open ต้องใช้ได้อีกครั้ง
8. Save to camera: ปิดไฟกล้องแล้วเปิดใหม่ ค่ายังต้องอยู่
9. เปิด iCamera 2 ตัวพร้อมกัน: ตัวที่สองต้องเตือนว่าพอร์ตถูกใช้แล้ว
