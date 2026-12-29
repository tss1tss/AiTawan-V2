# คู่มือการติดตั้ง AiTawan Platform

เวอร์ชันเอกสาร: 1.0 · ใช้กับ AiTawan Platform 1.0.x

---

## 1. สิ่งที่ได้รับ

| ไฟล์ | คืออะไร |
|---|---|
| `AiTawan-Platform-Setup-1.0.1.0.exe` | ไฟล์ติดตั้งโปรแกรม |
| `AiTawan-Platform-Setup-1.0.1.0.exe.sha256` | รหัสตรวจสอบว่าไฟล์ติดตั้งดาวน์โหลดมาครบและไม่ถูกแก้ไข |
| `INSTALL_TH` (เอกสารนี้) | คู่มือการติดตั้ง |

## 2. ความต้องการของระบบ

| รายการ | ขั้นต่ำ | แนะนำ |
|---|---|---|
| ระบบปฏิบัติการ | Windows 10 (1809) 64-bit / Windows Server 2019 | Windows 11 64-bit |
| CPU | 4 cores | 8 cores ขึ้นไป (งานภาพ/AI) |
| หน่วยความจำ (RAM) | 8 GB | 16 GB ขึ้นไป |
| พื้นที่ดิสก์ | 2 GB | 4 GB + พื้นที่สำหรับปลั๊กอิน/โมเดล |
| หน้าจอ | 1366 × 768 | 1920 × 1080 ขึ้นไป |
| สิทธิ์ผู้ใช้ | ต้องใช้สิทธิ์ **Administrator** ตอนติดตั้ง (ตอนใช้งานไม่ต้อง) | |
| อื่น ๆ | ไม่ต้องติดตั้ง Python หรือโปรแกรมอื่นเพิ่ม | กล้อง USB/Webcam หากใช้โหนด Camera Input |

> โปรแกรมใช้พอร์ตภายในเครื่อง **5555** และ **5556** (127.0.0.1 เท่านั้น ไม่เปิดออกเครือข่าย) Windows Firewall จึงไม่ถามสิทธิ์

### ใช้ GPU กับกล่อง AI model (ไม่บังคับ)

กล่อง **Classification Model** / **Object Detection Model** เลือก backend ได้

- **ONNX Runtime (CPU)**: ใช้ได้ทันที ไม่ต้องติดตั้งอะไรเพิ่ม
- **ONNX Runtime (CUDA)**: ใช้การ์ด NVIDIA เร็วกว่ามาก ต้องติดตั้งเองก่อน 3 อย่าง
  1. NVIDIA driver รุ่นล่าสุดของการ์ด
  2. **CUDA Toolkit 12.x** (developer.nvidia.com/cuda-downloads เลือกเวอร์ชัน 12)
  3. **cuDNN 9 สำหรับ CUDA 12** (developer.nvidia.com/cudnn)

  ไม่ต้องแก้ PATH เอง โปรแกรมหาโฟลเดอร์ของ CUDA และ cuDNN ให้ ตรวจได้ด้วยคำสั่ง
  `"C:\Program Files\AiTawan-Platform\AiTawan-Platform.exe" --self-test` (บรรทัด *AI model nodes* ต้องแสดงโฟลเดอร์ CUDA/cuDNN)
- **PyTorch (CPU/CUDA)**: ใช้ไม่ได้กับโปรแกรมที่ติดตั้งจากตัวติดตั้งนี้ ให้ใช้ ONNX Runtime

ทดสอบไฟล์โมเดลโดยไม่ต้องสร้าง flow:
`AiTawan-Platform.exe --check-model D:\models\line1.aimodel --backend "ONNX Runtime (CUDA)"`
ผลอยู่ที่ `%LOCALAPPDATA%\AiTawan\logs\checkmodel-report.json`

## 3. ตรวจสอบไฟล์ติดตั้ง (แนะนำ)

เปิด PowerShell ในโฟลเดอร์ที่ดาวน์โหลดไฟล์มา แล้วพิมพ์

```powershell
Get-FileHash .\AiTawan-Platform-Setup-1.0.1.0.exe -Algorithm SHA256
```

ค่าที่ได้ต้อง **ตรงกับ** ตัวเลขในไฟล์ `.sha256` ถ้าไม่ตรง ห้ามติดตั้ง ให้ดาวน์โหลดใหม่หรือติดต่อผู้ส่งไฟล์

## 4. ขั้นตอนการติดตั้ง

1. **ดับเบิลคลิก** `AiTawan-Platform-Setup-1.0.1.0.exe`
2. ถ้า Windows ขึ้นหน้าต่าง **"Do you want to allow this app to make changes"** ให้กด **Yes**
3. ถ้าขึ้นหน้าจอสีน้ำเงิน **"Windows protected your PC"** (SmartScreen)
   - ให้ตรวจสอบก่อนว่าไฟล์มาจากแหล่งที่เชื่อถือได้ และ SHA256 ตรงกัน (ข้อ 3)
   - กด **More info** แล้วกด **Run anyway**
4. **Select Destination Location**: ปกติใช้ค่าเริ่มต้น `C:\Program Files\AiTawan-Platform` แล้วกด **Next**
5. **Plugin Folder**: โฟลเดอร์ที่ใช้เก็บปลั๊กอิน (ค่าเริ่มต้น `C:\AiTawan-Plugins`)
   - เปลี่ยนได้ เช่น `D:\AiTawan-Plugins` ถ้าต้องการเก็บไว้ในไดรฟ์ข้อมูล
   - ผู้ใช้ทุกคนในเครื่องจะเพิ่มปลั๊กอินในโฟลเดอร์นี้ได้
6. **Select Additional Tasks**
   - ☐ *Create a desktop shortcut*: สร้างไอคอนบน Desktop
   - ☐ *Install the example plugin "RGB to Grayscale"*: ปลั๊กอินตัวอย่าง (แนะนำสำหรับการติดตั้งครั้งแรก)
7. กด **Install** แล้วรอจนเสร็จ ช่วงท้ายโปรแกรมติดตั้งจะ **ตรวจสอบความสมบูรณ์ของการติดตั้งอัตโนมัติ** (Checking the installation…)
8. อ่านหน้า **Quick Start** แล้วกด **Finish** (ติ๊ก *Launch AiTawan Platform* ไว้ถ้าต้องการเปิดโปรแกรมทันที)

### หลังติดตั้งจะมีอะไรในเครื่อง

| ตำแหน่ง | ใช้ทำอะไร |
|---|---|
| `C:\Program Files\AiTawan-Platform\` | ตัวโปรแกรม (ห้ามแก้ไขไฟล์ในนี้) |
| `C:\AiTawan-Plugins\` (หรือที่เลือกไว้) | ปลั๊กอิน |
| `C:\ProgramData\AiTawan\config.json` | ค่าตั้งของเครื่อง (โฟลเดอร์ปลั๊กอิน, พอร์ต) |
| `%LOCALAPPDATA%\AiTawan\logs\` | ไฟล์ log ของผู้ใช้แต่ละคน |
| Start Menu > **AiTawan Platform** | เปิดโปรแกรม, Engine แบบไม่มีหน้าจอ, เปิดหน้าต่างเชื่อม Engine ที่รันอยู่, โฟลเดอร์ปลั๊กอิน, Quick Start, Uninstall |

## 5. ตรวจสอบว่าติดตั้งสำเร็จ

1. เปิด **Start Menu > AiTawan Platform**
2. ต้องเห็นหน้าต่างโปรแกรม แถบซ้ายมีแท็บ **Original** (โหนดมาตรฐาน) และ **Plugins**
3. ถ้าติดตั้งปลั๊กอินตัวอย่าง แท็บ Plugins ต้องมี **RGB to Grayscale**
4. **Help > About AiTawan Platform** ต้องแสดงเวอร์ชัน 1.0.1.0

(สำหรับฝ่าย IT) ตรวจสอบแบบ command line ได้ด้วยคำสั่งนี้ ค่า `0` แปลว่าผ่าน

```powershell
& "C:\Program Files\AiTawan-Platform\AiTawan-Platform.exe" --self-test; $LASTEXITCODE
```

ผลการตรวจละเอียดอยู่ในไฟล์ `%LOCALAPPDATA%\AiTawan\logs\selftest-report.txt`

## 6. ปลั๊กอิน (กล่องที่ผู้ใช้สร้างเอง)

### 6.1 สร้างกล่องใหม่ด้วย Node Builder

1. แถบซ้ายแท็บ **Plugins** กด **+ New box** (หรือเมนู **Plugins > New box…**)
2. **1. Box**: เลือกแบบเริ่มต้น (ประมวลผลภาพ / ประมวลผลข้อมูล / แยกเส้นทางหลาย output / ว่างเปล่า) ตั้งชื่อกล่อง กลุ่ม จำนวน input / output และไอคอน
3. **2. Settings (dialog)**: เพิ่มช่องตั้งค่าของกล่อง ด้านขวาแสดงหน้าต่างตั้งค่าจริงของกล่องทันที
4. กด **Create box** (ต้องปิด flow เป็น **Off** ก่อน) กล่องจะขึ้นในแท็บ Plugins ทันที ไม่ต้องปิดโปรแกรม
5. เขียนการทำงานของกล่องในไฟล์ `nodes.py` (คลิกขวาที่กล่อง > **Open its folder**) แล้วกด **⟳ Reload**

### 6.2 จัดการปลั๊กอิน (คลิกขวาที่กล่องในแท็บ Plugins)

| คำสั่ง | ผล |
|---|---|
| **Edit box…** | แก้ชื่อ / จำนวน port / ช่องตั้งค่า (โค้ดใน `nodes.py` ไม่หาย) ใช้ได้กับกล่องที่สร้างด้วย Node Builder |
| **Switch off / Switch on** | ปิด / เปิดใช้งาน ไฟล์ยังอยู่ |
| **Delete** | ย้ายโฟลเดอร์ไปถังขยะ (Recycle Bin) กู้คืนได้ |
| **⟳ Reload** | อ่านโฟลเดอร์ปลั๊กอินใหม่ (ใช้หลังคัดลอก / แก้ไฟล์) ต้องปิด flow เป็น Off ก่อน |

### 6.3 ติดตั้งปลั๊กอินที่ได้รับมา

1. เปิดโฟลเดอร์ปลั๊กอิน: **Start Menu > AiTawan Platform > Plugin Folder** (หรือในโปรแกรม **Plugins > Open plugin folder**)
2. คัดลอก **ทั้งโฟลเดอร์** ของปลั๊กอินมาวาง ต้องเป็นโฟลเดอร์ที่มีไฟล์ `plugin.json` อยู่ข้างใน เช่น

        C:\AiTawan-Plugins\
          └─ rgb_to_grayscale\
               ├─ plugin.json
               ├─ nodes.py
               └─ icons\RgbToGrayscaleNode.svg

3. กด **⟳ Reload** ในแท็บ Plugins (หรือเปิดโปรแกรมใหม่) ปลั๊กอินจะอยู่ในแท็บ **Plugins**
4. ถ้าปลั๊กอินโหลดไม่ได้หรือถูกปิดไว้ จะแสดงใต้หัวข้อ **"⚠ Off or not loaded"** ให้เอาเมาส์ชี้ค้างเพื่อดูสาเหตุ

> ⚠ ปลั๊กอินคือโปรแกรมที่ทำงานในเครื่องด้วยสิทธิ์เดียวกับ AiTawan **ติดตั้งเฉพาะปลั๊กอินจากแหล่งที่เชื่อถือได้เท่านั้น**

## 7. การอัปเดตเป็นเวอร์ชันใหม่

1. ปิดโปรแกรม (ถ้ายังเปิดอยู่ ตัวติดตั้งจะขอให้ปิดให้)
2. รันไฟล์ติดตั้งเวอร์ชันใหม่ แล้วทำตามขั้นตอนเดิม
3. **ปลั๊กอิน ค่าตั้ง และไฟล์ flow (`.aiflow`) จะไม่ถูกลบ** ตัวติดตั้งจะแทนที่เฉพาะไฟล์โปรแกรม

## 8. การถอนการติดตั้ง

**Settings > Apps > Installed apps > AiTawan Platform > Uninstall** (หรือ Start Menu > AiTawan Platform > Uninstall)

ตัวถอนการติดตั้งจะถามว่า **"Also delete your plugins and AiTawan Platform settings?"**

- **No** (ค่าเริ่มต้น): เก็บปลั๊กอินและค่าตั้งไว้ แนะนำถ้าจะติดตั้งใหม่
- **Yes**: ลบโฟลเดอร์ปลั๊กอินและ `C:\ProgramData\AiTawan` ทั้งหมด

ไฟล์ flow (`.aiflow`) ที่บันทึกไว้ในโฟลเดอร์ของผู้ใช้จะไม่ถูกลบ

## 9. การใช้งานแบบไม่มีหน้าจอ (Headless / เครื่องหน้างาน)

- **เริ่ม:** Start Menu > **AiTawan Engine (headless)** จะรันเฉพาะ Engine โดยไม่เปิดหน้าต่าง เหมาะกับเครื่องที่ต้องทำงานตลอดเวลา
- **ดูหรือแก้ไขระหว่างทำงาน:** Start Menu > **AiTawan Platform (connect to running Engine)** จะเปิดหน้าต่างมาเชื่อมกับ Engine ที่รันอยู่ (ไอคอน AiTawan Platform ปกติจะเปิดไม่ได้ขณะ Engine headless ทำงาน เพราะพอร์ตถูกใช้อยู่)
- **หยุด:** ปิด `AiTawan-Platform.exe` ใน Task Manager
- **Log:** `%LOCALAPPDATA%\AiTawan\logs\aitawan-engine.log`

## 10. การติดตั้งหลายเครื่องพร้อมกัน (สำหรับฝ่าย IT)

ติดตั้งแบบเงียบ ไม่มีหน้าต่างถาม:

```powershell
AiTawan-Platform-Setup-1.0.1.0.exe /VERYSILENT /SUPPRESSMSGBOXES /NORESTART `
    /PLUGINDIR="D:\AiTawan-Plugins" /TASKS="exampleplugin" /LOG="C:\Temp\aitawan-setup.log"
```

| พารามิเตอร์ | ความหมาย |
|---|---|
| `/VERYSILENT /SUPPRESSMSGBOXES` | ไม่แสดงหน้าต่างใด ๆ |
| `/PLUGINDIR="..."` | กำหนดโฟลเดอร์ปลั๊กอิน (ค่าเริ่มต้น `C:\AiTawan-Plugins`) |
| `/TASKS="desktopicon,exampleplugin"` | เลือกงานเสริม (ไม่ใส่ = ไม่สร้างไอคอน/ไม่ลงปลั๊กอินตัวอย่าง) |
| `/DIR="..."` | เปลี่ยนตำแหน่งติดตั้งโปรแกรม |
| `/LOG="..."` | บันทึก log การติดตั้ง |

ถอนการติดตั้งแบบเงียบ: `"C:\Program Files\AiTawan-Platform\unins000.exe" /VERYSILENT` (ไม่ลบปลั๊กอินและค่าตั้ง)

## 11. แก้ปัญหาเบื้องต้น

| อาการ | สาเหตุ / วิธีแก้ |
|---|---|
| ขึ้น **"Windows protected your PC"** | ตรวจ SHA256 (ข้อ 3) แล้วกด More info > Run anyway |
| Antivirus กักกันไฟล์ | เพิ่ม `C:\Program Files\AiTawan-Platform\` เป็นข้อยกเว้น แล้วติดตั้งใหม่ และแจ้งทีมสนับสนุน |
| เปิดแล้วขึ้น **"AiTawan Platform is already running"** | มีโปรแกรมเปิดอยู่แล้ว ดูที่ taskbar หรือปิด `AiTawan-Platform.exe` ใน Task Manager |
| ขึ้น **"network port(s) … already in use"** | มีโปรแกรมอื่นใช้พอร์ต 5555/5556 ให้ปิดโปรแกรมนั้น หรือแก้ `C:\ProgramData\AiTawan\config.json` เป็น `"rep_port": 5655, "pub_port": 5656` |
| ปลั๊กอินไม่ขึ้นในแท็บ Plugins | ตรวจว่าวางทั้งโฟลเดอร์ (มี `plugin.json`) ในโฟลเดอร์ปลั๊กอินที่ถูกต้อง (Help > About) แล้วกด **⟳ Reload** และดูหัวข้อ "⚠ Off or not loaded" |
| โหนด Camera Input เป็นสีแดง "Cannot open camera" | ต่อกล้องแล้วหรือยัง / มีโปรแกรมอื่นใช้กล้องอยู่ไหม (Teams, Zoom) / ลองเปลี่ยน Camera Device Index ในการตั้งค่าโหนด |
| ติดตั้งเสร็จแต่ขึ้นข้อความ "installation check reported a problem" | ส่งไฟล์ `%LOCALAPPDATA%\AiTawan\logs\selftest-report.txt` ให้ทีมสนับสนุน |

## 12. การแจ้งปัญหา

กรุณาส่งข้อมูลต่อไปนี้ให้ทีมสนับสนุน

1. เวอร์ชันโปรแกรม (**Help > About**)
2. ไฟล์ทั้งหมดในโฟลเดอร์ log (**Help > Open Log Folder**) ได้แก่ `aitawan-ui.log`, `aitawan-engine.log`, `selftest-report.txt`
3. ไฟล์ flow (`.aiflow`) ที่เกิดปัญหา (ถ้ามี)
4. ขั้นตอนที่ทำก่อนเกิดปัญหา และภาพหน้าจอ
