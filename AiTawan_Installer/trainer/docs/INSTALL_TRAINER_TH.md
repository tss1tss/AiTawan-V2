# คู่มือติดตั้ง AiTawan Trainer

AiTawan Trainer คือโปรแกรมสำหรับเตรียมข้อมูลและ train AI บนเครื่องของคุณเองแบบ offline ทั้งหมด ข้อมูลและภาพไม่ถูกส่งออกนอกเครื่อง

## 1. สิ่งที่เครื่องต้องมี

| รายการ | ขั้นต่ำ | แนะนำ |
|---|---|---|
| ระบบปฏิบัติการ | Windows 10 หรือ 11 แบบ 64-bit | Windows 11 |
| การ์ดจอ | NVIDIA ที่มี VRAM 8 GB เช่น RTX 3060 Ti | VRAM 12 GB ขึ้นไป |
| NVIDIA driver | ตามที่ระบุใน `media.json` (ชุด CUDA 12.x ต้องใช้ 525 ขึ้นไป) | driver รุ่นล่าสุดจากเว็บไซต์ NVIDIA |
| หน่วยความจำ (RAM) | 16 GB | 32 GB |
| พื้นที่ดิสก์ | ว่าง 30 GB (โปรแกรม ~10 GB + ข้อมูล/checkpoint) | SSD |
| สิทธิ์ | ผู้ดูแลระบบ (Administrator) ตอนติดตั้ง | |

**ไม่ต้องติดตั้งเอง:** Python, CUDA Toolkit และ cuDNN มาในชุดติดตั้งแล้ว

## 2. ตรวจชุดติดตั้ง

โฟลเดอร์ที่ได้รับต้องมี `AiTawan-Trainer-Setup-<เวอร์ชัน>.exe` และโฟลเดอร์ `packs` อยู่ข้างกัน **ห้ามแยกไฟล์ออกจากกัน**

ถ้าต้องการตรวจว่าไฟล์ครบและไม่เสีย (แนะนำเมื่อคัดลอกผ่าน USB หรือเครือข่าย) เปิด PowerShell ในโฟลเดอร์นั้นแล้วรัน

```powershell
Get-FileHash .\packs\*.7z -Algorithm SHA256
```

ค่าที่ได้ต้องตรงกับบรรทัดที่ชื่อไฟล์เดียวกันใน `SHA256SUMS.txt`

ถ้าในโฟลเดอร์มีไฟล์ `INTERNAL-NOT-FOR-DISTRIBUTION.txt` แปลว่าเป็นชุดทดสอบภายใน **ห้ามใช้กับเครื่องลูกค้า**

## 3. ขั้นตอนติดตั้ง

1. ดับเบิลคลิก `AiTawan-Trainer-Setup-<เวอร์ชัน>.exe` แล้วกด **Yes** ในหน้าต่างขอสิทธิ์ผู้ดูแลระบบ
2. เลือกโฟลเดอร์ติดตั้ง (ค่าเริ่มต้น `C:\Program Files\AiTawan Trainer`)
3. เลือกชุดโมเดล
    - **Standard:** DINOv2 small+base (จำเป็น)
    - **Full:** เพิ่ม DINOv2 large (ใช้พื้นที่เพิ่ม ~1.2 GB)
4. กด **Install** แล้วรอ ขั้นแตกไฟล์และตรวจความถูกต้องอาจใช้ **10–20 นาที** ขึ้นกับความเร็วดิสก์
5. เมื่อเสร็จ โปรแกรมจะตรวจเครื่องให้อัตโนมัติ
    - ไม่มีข้อความเตือน = พร้อมใช้งาน
    - มีข้อความ "this PC is not ready" = ติดตั้งสำเร็จ แต่ต้องแก้บางอย่างก่อน (ดูหัวข้อ 5)

## 4. ตรวจหลังติดตั้ง

เปิด **Start > AiTawan Trainer > AiTawan Trainer Doctor** ทุกบรรทัดควรเป็น `[ OK ]`

```text
[ OK ] Windows 64-bit: Windows-11-10.0.26100-SP0
[ OK ] Runtime (Python + PyTorch): py31210-torch...-cu126-r1 · OK - 18234 files verified
[ OK ] Visual C++ Runtime: v14.44...
[ OK ] NVIDIA driver: NVIDIA GeForce RTX 3060 Ti · driver 5xx.xx
[ OK ] CUDA: NVIDIA GeForce RTX 3060 Ti · compute 8.6 · test OK
[ OK ] VRAM: 8.0 GB
[ OK ] Model Pack: 2 model(s): dinov2-vitb14, dinov2-vits14
Result: READY (0 fail, 0 warning)
```

ทดลองคำสั่ง: เปิด **AiTawan Trainer Command Prompt** แล้วพิมพ์ `aitawan-dataset --help`

## 5. แก้ปัญหาที่พบบ่อย

| อาการ | วิธีแก้ |
|---|---|
| `[FAIL] NVIDIA driver ... ต้องการ ≥ 525` | ดาวน์โหลด driver ใหม่จากเว็บไซต์ NVIDIA ให้ตรงรุ่นการ์ด ติดตั้งแล้วรีสตาร์ทเครื่อง จากนั้นเปิด Doctor อีกครั้ง |
| `[FAIL] CUDA: torch.cuda.is_available() = False` | ตรวจว่าเครื่องมีการ์ด NVIDIA และ driver ผ่านแล้ว รีสตาร์ทเครื่อง ถ้าเป็นโน้ตบุ๊กให้เสียบสายชาร์จและตั้งให้ใช้การ์ด NVIDIA |
| `[FAIL] Runtime ... modified / missing` | ไฟล์เสีย (ดิสก์หรือ antivirus) ให้รัน Setup เดิมอีกครั้ง (Repair) |
| ติดตั้งแล้วขึ้น "files are missing from the installation media" | คัดลอกโฟลเดอร์ชุดติดตั้งมาไม่ครบ ให้คัดลอกใหม่ทั้งโฟลเดอร์รวม `packs` |
| `[WARN] VRAM` | ใช้ได้ แต่ระบบจะลดขนาด batch ให้อัตโนมัติ และ train ช้าลง |

**ติดต่อฝ่ายสนับสนุน:** แนบไฟล์ `C:\ProgramData\AiTawan\trainer\install-report.txt` และผลของ Doctor

## 6. สำหรับฝ่าย IT: ติดตั้งแบบเงียบ

```bat
AiTawan-Trainer-Setup-<เวอร์ชัน>.exe /VERYSILENT /SUPPRESSMSGBOXES /NORESTART /LOG="C:\Temp\aitawan-trainer.log"
```

- **เลือกชุดโมเดล:** `/COMPONENTS="main,mp1"` = Standard, `/COMPONENTS="main,mp1,mp2"` = Full
- **ใช้ไฟล์ packs จาก file server:** `/PACKSDIR="\\server\share\AiTawan\packs"`
- **ผลการตรวจเครื่อง:** `C:\ProgramData\AiTawan\trainer\install-report.json` (ค่า `"ready": true` = พร้อมใช้)

## 7. อัปเดตและถอนการติดตั้ง

- **อัปเดต:** รัน Setup เวอร์ชันใหม่ทับได้เลย ถ้าชุด runtime เป็นรุ่นเดิม ระบบจะไม่แตกไฟล์ใหม่ จึงเสร็จเร็ว
- **ถอนการติดตั้ง:** Settings > Apps > AiTawan Trainer > Uninstall
    - ระบบจะถามว่าจะลบโมเดลใน `C:\ProgramData\AiTawan\models` ด้วยไหม (ถ้าจะติดตั้งใหม่ ให้ตอบ No)
    - **โฟลเดอร์ project และข้อมูลของคุณจะไม่ถูกลบ**
