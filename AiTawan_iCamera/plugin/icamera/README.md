# iCamera box (AiTawan Platform plugin)

ตัวติดตั้ง **AiTawan iCamera** จะติดตั้งกล่องนี้ให้เองที่ `<plugin folder>\icamera` (ค่าเริ่มต้น `C:\AiTawan-Plugins`)
ตัวที่ติดตั้งให้ลูกค้าเป็นแบบ compile แล้ว (`*.cp312-win_amd64.pyd`) ไม่มีซอร์สโค้ด
ตอนพัฒนาใช้ไฟล์ `.py` ในโฟลเดอร์นี้ได้เหมือนเดิม

กล่อง **iCamera** ขอภาพจากโปรแกรม iCamera ซึ่งผู้ใช้ต้องเปิดไว้และเปิดกล้องไว้แล้ว
1 ข้อความเข้า = 1 ภาพออก (`msg.img` เป็น BGR) และ `msg.payload["camera"]` มี id, serial, model, frame_num, ขนาด, pixel_format, seq

| ค่า | ความหมาย |
|---|---|
| Camera (ID or serial) | **Camera ID** ที่ตั้งใน iCamera (เช่น `CAM1`, แนะนำ) หรือ serial ของกล้อง; เว้นว่างได้ถ้าเปิดกล้องตัวเดียว |
| Timeout (ms) | ถ้าไม่ได้ภาพภายในเวลานี้จะขึ้น error; 0 = รอจนกว่าจะ Stop Flow (ใช้กับ hardware trigger) |
| iCamera port | ต้องตรงกับ iCamera (ค่าเริ่มต้น 5590) |

ค่าของกล้องทั้งหมด (trigger, exposure, ROI, ...) ตั้งใน iCamera ไม่ได้ตั้งในกล่องนี้
ถ้าขึ้นว่า "iCamera is not running" ให้เปิด iCamera แล้วเปิดกล้องก่อน

**ทำไมใช้ Camera ID:** flow จะอ้างถึง `CAM1` แทน serial
ถ้ากล้องเสียแล้วเปลี่ยนตัวใหม่ ก็แค่ตั้ง ID `CAM1` ให้กล้องตัวใหม่ใน iCamera โดยไม่ต้องแก้ flow เลย
(ถ้า ID ซ้ำกับ serial ของกล้องอื่น ระบบจะใช้ ID ก่อน)
