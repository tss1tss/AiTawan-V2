# AiTawan Trainer: การแจกจ่ายและการติดตั้งให้ลูกค้า

> ที่อยู่: `E:\dev\AiTawan_V2.0.0.0\AiTawan_Installer\trainer` (เฉพาะไฟล์สร้างตัวติดตั้ง) · source code อยู่ที่ `..\..\AiTawan_Trainer` (เปลี่ยนได้ด้วย `AITAWAN_TRAINER_SRC`) · path ในเอกสารนี้เทียบกับโฟลเดอร์ trainer นี้

**สถานะ:** โค้ดสำหรับ build และ installer พร้อมแล้ว มี test อัตโนมัติ แต่ **ยังไม่เคย build บน Windows จริง** (ดูหัวข้อ 8) · **ต่อยอดจาก:** `trainer-design.md` หัวข้อ 6–7 และ `engine-gui-design.md`

---

## 1. คำตอบสั้น: PyTorch + CUDA หนักไหม และควรแยกไหม

- **หนักมาก:**
  - wheel ของ PyTorch CUDA สำหรับ Windows ไฟล์เดียวมีขนาดหลาย GB (ตัวอย่างที่เห็น: torch 2.7 cu128 ≈ 3.3 GB)
  - เมื่อติดตั้งแล้วรวมไลบรารีอื่นคาดว่าใช้ **5–7 GB**
  - ตัวเลขจริงจะได้จาก build แรก เพราะสคริปต์พิมพ์ขนาดทุกครั้ง
- **แนวคิดที่เสนอมาถูกทางแล้ว:** ไม่ใส่ PyTorch เข้าไปใน `Setup.exe` แต่ **บีบอัดเป็นไฟล์ `.7z` แยก (runtime pack)** แล้วให้ installer หลักตรวจและแตกไฟล์ให้
  - ผมปรับจากแนวคิดเดิมเล็กน้อย: ไม่ต้องมี "installer ของ PyTorch" อีกตัว เพราะ Inno Setup 6.5 **แตก `.7z` เองได้** (`extractarchive`) และ **ตรวจ SHA256 ก่อนแตก** (`Hash:`) ลูกค้าจึงเห็นแค่ Setup ตัวเดียว
- **ไม่ต้อง build (freeze) PyTorch ด้วย Nuitka/PyInstaller เลย:** runtime คือ Python แบบ embeddable ของ python.org ที่ติดตั้ง PyTorch ไว้แล้ว จึงไม่ต้องไปเสี่ยงกับการ freeze PyTorch + CUDA ซึ่งเป็นเรื่องที่ยังไม่แน่ใจ (engine-gui-design หัวข้อ 9 ข้อ 1)

---

## 2. ชุดติดตั้งที่ส่งให้ลูกค้า (media)

```
AiTawan-Trainer-0.1.0\                       ← USB / file server / ไฟล์ zip ก้อนเดียว
├── AiTawan-Trainer-Setup-0.1.0.exe          ← ~ไม่กี่สิบ MB: โปรแกรม + ตัวติดตั้ง
├── packs\
│   ├── runtime-py31210-torch<ver>-cu126-r1.7z  ← Python + PyTorch + CUDA libs (หลาย GB)
│   ├── models-dinov2-small-base-v1.7z       ← จำเป็น (~0.4 GB)
│   ├── models-dinov2-large-v1.7z            ← ทางเลือก (~1.2 GB)
│   └── vc_redist.x64.exe                    ← Microsoft Visual C++ Runtime
├── QUICKSTART_TH.txt  INSTALL_TRAINER_TH.pdf
├── SHA256SUMS.txt                           ← ตรวจไฟล์ทั้งชุดก่อนติดตั้งได้
└── media.json                               ← เวอร์ชัน, runtime id, hash, เลขอนุมัติด้านกฎหมาย
```

- **AiTawan Platform ยังเป็น installer ตัวเดิม** (~200 MB, ไม่มี PyTorch) เครื่องหน้างานที่แค่รัน inference ลงแค่ platform
- **ส่งพร้อมกันได้:** ถ้าจะส่งทั้ง 2 ตัวในก้อนเดียว วางโฟลเดอร์ทั้งสองไว้ข้างกัน

---

## 3. ทำไมแยก runtime pack และทางเลือกที่พิจารณา

**เหตุผลที่แยก**

| เหตุผล | ผล |
|---|---|
| runtime เปลี่ยนไม่บ่อย แต่โปรแกรมเราอัปเดตบ่อย | อัปเดตโปรแกรมส่งแค่ Setup ไม่กี่สิบ MB ถ้า runtime id เดิม installer **ข้ามการแตก runtime** |
| Setup เล็ก build เร็ว | ไม่ต้องบีบ PyTorch หลาย GB ใหม่ทุกครั้งที่แก้โค้ด |
| ตรวจสอบได้ 2 ชั้น | ก่อนแตก: SHA256 ของไฟล์ `.7z` (Inno `Hash:`) · หลังแตก: SHA256 **ของทุกไฟล์** เทียบ `runtime-manifest.json` |
| ใช้หน่วยความจำคุมได้ | บีบแบบ solid block ไม่เกิน 64 MB เพราะ Inno Setup แตก solid block ทั้งก้อนใน RAM |
| Model pack เลือกได้ | pack ของ DINOv2-L (~1.2 GB) ไม่ต้องลงถ้าไม่ใช้ |

**ทางเลือกอื่นที่พิจารณา**

| ทางเลือก | ข้อดี | ข้อเสีย | สรุป |
|---|---|---|---|
| **A. Runtime pack แยก + Setup ตัวเดียวแตกให้** (ที่ทำ) | ลูกค้าติดตั้งง่าย, offline, ตรวจ hash ได้, อัปเดตเล็ก | ต้องดูแล pipeline ของ pack | ✔ **ใช้** |
| B. ใส่ทุกอย่างใน Setup.exe ก้อนเดียว | ไฟล์เดียว | ใหญ่หลาย GB, build ช้า, อัปเดตทุกครั้งต้องส่งหลาย GB, Setup.exe จำกัดขนาดใกล้ 4 GB | ✘ |
| C. ส่ง wheel แล้วรัน `pip install` ที่เครื่องลูกค้า | ใช้ pip ตรง ๆ | ต้องมี pip/venv, ติดตั้งช้า, ถ้า pip ทำงานต่างจากตอน build อาจติดตั้งไม่เหมือนกันทุกเครื่อง | ✘ (ใช้ pip เฉพาะตอน build บนเครื่องทีม) |
| D. ให้ลูกค้าโหลด PyTorch จากอินเทอร์เน็ต | installer เล็กสุด | ขัดกับข้อกำหนด offline และเวอร์ชันเปลี่ยนตามวันที่โหลด | ✘ |
| E. Freeze ทั้ง trainer + PyTorch ด้วย Nuitka/PyInstaller | ได้ exe | ยังไม่แน่ใจว่าใช้กับ PyTorch + CUDA ได้เสถียร และได้ไฟล์ใหญ่พอกัน | ✘ (ตามข้อตัดสินใจ #5) |
| F. conda-pack | จัดการ dependency ง่าย | ต้องใช้ conda และต้องตรวจเงื่อนไข license ของ channel | ✘ ไม่จำเป็น |

---

## 4. สิ่งที่เกิดขึ้นตอนลูกค้ากด Setup

1. **ตรวจก่อนเริ่ม:** ต้องเป็น Windows 10/11 64-bit และสิทธิ์ admin ถ้าโปรแกรม trainer เปิดอยู่จะเตือนให้ปิด (`AppMutex`)
2. **เลือกโฟลเดอร์และ component:** โปรแกรม + runtime (บังคับ), DINOv2 small+base (บังคับ), DINOv2 large (ทางเลือก)
3. **ตรวจว่า media ครบก่อนเขียนอะไรลงเครื่อง:** ถ้าขาดไฟล์ใน `packs\` จะหยุดพร้อมรายชื่อไฟล์ที่ขาด
4. **ติดตั้ง Visual C++ Runtime** เฉพาะเครื่องที่ยังไม่มี
5. **Runtime:**
   - ถ้า runtime id ในเครื่องต่างจากชุดติดตั้ง จะลบ runtime เก่าทั้งโฟลเดอร์ก่อน
   - ตรวจ SHA256 ของ `.7z` แล้วแตกไปที่ `{app}\runtime`
   - ถ้า runtime id เดิม จะข้ามขั้นนี้ไป
6. **Model pack:** แตกลง `C:\ProgramData\AiTawan\models` แต่ละ pack เพิ่มไฟล์ `catalog.d\<pack>.json` ของตัวเอง ถ้าเคยติดตั้ง pack นั้นแล้วจะข้าม
7. **หลังติดตั้ง** รัน `runtime\python.exe -m aitawan_setup post-install`:
   - ตรวจ SHA256 ของทุกไฟล์ใน runtime (ใช้เวลาหลักนาที)
   - รัน Doctor: driver ≥ ที่ CUDA ต้องการ, `torch.cuda` ใช้ได้, VRAM, model pack, พื้นที่ดิสก์
   - เขียนรายงานที่ `C:\ProgramData\AiTawan\trainer\install-report.txt`
8. **แจ้งผล:**
   - พร้อมใช้: จบเงียบ ๆ
   - เครื่องยังไม่พร้อม (เช่น driver เก่า): ติดตั้งสำเร็จ แต่บอกว่าต้องทำอะไรต่อ
   - runtime เสีย: ให้ติดตั้งใหม่

**โฟลเดอร์หลังติดตั้ง**
```
C:\Program Files\AiTawan Trainer\
├── app\        aitawan_dataset, aitawan_setup (และ aitawan_trainer ตั้งแต่ P1)
├── runtime\    python.exe, python312._pth (ชี้ไป ..\app), Lib\site-packages\torch ...
│               runtime-id.txt, runtime-manifest.json, THIRD-PARTY-NOTICES.txt
├── bin\        aitawan-dataset.cmd, aitawan-doctor.cmd, aitawan-setup.cmd, aitawan-env.cmd
└── assets\
C:\ProgramData\AiTawan\models\   catalog.d\  pretrained\dinov2\  LICENSES\
C:\ProgramData\AiTawan\trainer\  install-report.txt / .json
```

- **runtime แยกจาก Python อื่นในเครื่อง:** เพราะใช้ไฟล์ `._pth` Python จะไม่สนใจ `PYTHONPATH`, registry และ Python ตัวอื่นที่ติดตั้งไว้
- **cache ของ .pyc:** ไปอยู่ที่ `%LOCALAPPDATA%\AiTawan\trainer\pycache` ผ่าน `-X pycache_prefix` เพราะผู้ใช้ทั่วไปเขียนใน Program Files ไม่ได้
- **ตัวกันการโหลดจากอินเทอร์เน็ต:** คำสั่งทุกตัวตั้ง `HF_HUB_OFFLINE=1` และ `TORCH_HOME` ให้ชี้ไปที่ model store

**สถานการณ์อัปเดต**

| สถานการณ์ | สิ่งที่ Setup ทำ | ขนาดที่ต้องส่ง |
|---|---|---|
| แก้โค้ดโปรแกรมอย่างเดียว | แทน `app\` ทั้งโฟลเดอร์, ข้าม runtime และ model pack ที่มีแล้ว | Setup + `.7z` ที่เครื่องมีอยู่แล้ว (สร้าง media แบบ "app only" ได้ในอนาคต) |
| อัปเดต PyTorch/CUDA | runtime id ใหม่ → ลบ runtime เก่า → แตกตัวใหม่ | Setup + runtime pack |
| เพิ่ม model pack | แตกเฉพาะ pack ใหม่ | Setup + pack นั้น |
| Repair | รัน Setup ซ้ำ ถ้า manifest หรือ `python.exe` หายจะแตก runtime ใหม่ | ชุดเต็ม |

**ติดตั้งแบบเงียบ (ฝ่าย IT):**
```bat
AiTawan-Trainer-Setup-0.1.0.exe /VERYSILENT /SUPPRESSMSGBOXES /NORESTART /COMPONENTS="main,mp1" /LOG="C:\Temp\aitawan-trainer.log"
:: pack อยู่ที่อื่น (เช่น file server):
AiTawan-Trainer-Setup-0.1.0.exe /VERYSILENT /PACKSDIR="\\server\share\AiTawan\packs"
```
ผลการตรวจเครื่องดูได้ที่ `install-report.json`

**ถอนการติดตั้ง:**
- ลบ `app\` และ `runtime\`
- **ถาม** ก่อนลบ model store (ค่าเริ่มต้น = เก็บไว้) ถ้าเป็นการถอนแบบเงียบจะเก็บไว้เสมอ
- **ไม่แตะโฟลเดอร์ project ของลูกค้าเลย**

---

## 5. ฝั่งทีม: การ build

**เครื่อง build (Windows 10/11 x64):**
- Python 3.12 + pip
- 7-Zip
- Inno Setup **6.5 ขึ้นไป** (หาเองใน `Program Files\Inno Setup 6`, `%LOCALAPPDATA%\Programs\Inno Setup 6` หรือ PATH; ถ้าติดตั้งที่อื่นให้ `set ISCC=C:\path\to\ISCC.exe`)
- อินเทอร์เน็ต (เฉพาะขั้น `lock` และตอนดาวน์โหลดครั้งแรก)
- (ถ้ามี) NVIDIA GPU สำหรับ `verify --gpu`

```bat
:: 0) ครั้งแรก / เปลี่ยนเวอร์ชัน PyTorch: แก้ runtime\runtime.json (torch / torchvision / cuda)
python runtime\build_runtime.py lock
::    -> requirements.lock.txt + runtime.lock.json (มี SHA256 ทุก wheel) ตรวจแล้ว commit เข้า git

:: 1) สร้างชุดติดตั้ง (ทดสอบภายใน)
build_trainer.bat
:: 2) ชุดสำหรับลูกค้า (ต้องมีเลขอ้างอิงการอนุมัติด้านกฎหมาย - หัวข้อ 6)
build_trainer.bat release LEGAL-2026-014
```

| ขั้น | สคริปต์ | ผลลัพธ์ |
|---|---|---|
| lock | `build_runtime.py lock` | ดาวน์โหลด wheel ของ Windows (ใช้ `--platform win_amd64` จึงรันจากเครื่องไหนก็ได้), ล็อกเวอร์ชันและ SHA256 |
| build | `build_runtime.py build` | แตก embeddable Python, แก้ `._pth`, `pip install --target --require-hashes --no-deps` แบบ offline, ตัดไฟล์ที่ไม่ใช้ตอนรัน (`torch\include`, `torch\lib\*.lib`), เขียน `THIRD-PARTY-NOTICES.txt` และ manifest |
| verify | `build_runtime.py verify [--gpu]` | ใช้ **python ของ runtime เอง** ตรวจว่าแยกจากระบบจริง, ทุก package เวอร์ชันตรง lock, import ได้, `torch` คำนวณได้ (+CUDA) |
| pack | `build_runtime.py pack` | `.7z` + `.sha256` + `build\runtime-pack.iss.inc` |
| models | `build_model_packs.py fetch/build` | ดาวน์โหลด DINOv2 จาก URL ทางการ + LICENSE → pack พร้อม catalog fragment (**pack ที่ไม่มีไฟล์ license จะ build ไม่ผ่าน**) |
| setup | `build_trainer.py` → ISCC | `AiTawan-Trainer-Setup-<ver>.exe` |
| media | `build_trainer.py` | โฟลเดอร์ media + `SHA256SUMS.txt` + `media.json` |

**Build ครั้งต่อไปเร็ว:** runtime และ model pack build ใหม่เฉพาะเมื่อ lock เปลี่ยน หรือเมื่อสั่ง `--rebuild-runtime` / `--rebuild-models`

**เลือก CUDA build**

| | cu126 (ค่าเริ่มต้นใน `runtime.json`) | cu13x |
|---|---|---|
| NVIDIA driver ขั้นต่ำ | **≥ 525** | **≥ 580** |
| RTX 3060 Ti | รองรับ | รองรับ |
| เหตุผล | เครื่องลูกค้าที่ driver ไม่ใหม่มากก็ใช้ได้ | ต้องให้ลูกค้าอัปเดต driver |

Doctor อ่านเวอร์ชัน CUDA จาก manifest แล้วตรวจ driver ขั้นต่ำให้อัตโนมัติ ส่วนเวอร์ชัน PyTorch ที่จะใช้ ทีมเลือกเองใน `runtime.json` ตอนนี้ตั้งไว้ torch 2.14.0 + torchvision 0.29.0 (cu126) ตามที่ทดสอบบนเครื่อง dev แล้ว (สคริปต์จะไม่ยอมทำงานถ้าเป็น `SET_ME`)

**ก่อนปล่อยทุกเวอร์ชัน (บน VM หรือเครื่องสะอาด)**

| กรณี | คาดหวัง |
|---|---|
| Windows 11 ใหม่ ไม่มี VC++ และไม่มี Python | ติดตั้ง VC++ ให้เอง, Doctor ผ่าน (ยกเว้น GPU บน VM) |
| RTX 3060 Ti + driver ≥ 525 | Doctor ผ่านทุกข้อ, `torch.cuda` OK |
| driver เก่ากว่า 525 | ติดตั้งสำเร็จแต่แจ้งให้อัปเดต driver |
| media ขาดไฟล์ใน packs | หยุดก่อนเขียนอะไรลงเครื่อง พร้อมรายชื่อไฟล์ที่ขาด |
| `.7z` เสีย (แก้ 1 byte) | Setup ปฏิเสธจาก hash |
| ติดตั้งทับเวอร์ชันเดิม (app-only) | ไม่แตก runtime ใหม่ (เร็ว) |
| ถอนการติดตั้ง | ถามก่อนลบ models, project ไม่ถูกแตะ |
| ติดตั้งแบบเงียบ | ได้ `install-report.json` |

---

## 6. ด่านกฎหมาย (ตาม trainer-design หัวข้อ 7)

- **runtime pack มีไฟล์ของ NVIDIA** (CUDA runtime, cuBLAS, cuDNN ฯลฯ ที่มากับ wheel ของ PyTorch) ซึ่งการแจกจ่ายต่ออยู่ภายใต้ license ของ NVIDIA
- **ต้องให้ฝ่ายกฎหมายยืนยันก่อนส่งให้ลูกค้าครั้งแรก**
- **บังคับในเครื่องมือแล้ว:**
  - `build_trainer.bat release` จะไม่ทำงานถ้าไม่มีเลขอ้างอิงการอนุมัติ และเลขนั้นถูกบันทึกลงใน `media.json`
  - ชุดที่ build โดยไม่มีเลขอนุมัติ ชื่อโฟลเดอร์จะลงท้ายด้วย `-INTERNAL-TEST` และมีไฟล์ `INTERNAL-NOT-FOR-DISTRIBUTION.txt`
- **ถ้าคำตอบคือแจกจ่ายไม่ได้ (แผนสำรอง, ต้องให้ฝ่ายกฎหมายเห็นชอบเช่นกัน):**
  - ลูกค้าใช้เครื่องของตัวเองที่ต่ออินเทอร์เน็ตได้ รันสคริปต์ build runtime ของเราเพื่อดาวน์โหลดไฟล์จาก PyTorch/NVIDIA โดยตรง แล้วนำ `.7z` มาใส่ในโฟลเดอร์ `packs\`
  - installer ไม่ต้องแก้อะไรเลย
- **Visual C++ Runtime** (`vc_redist.x64.exe`) เป็นไฟล์ที่ Microsoft แจกให้นำไปติดตั้งพร้อมโปรแกรม ให้ตรวจรวมในรอบเดียวกันด้วย
- **ไฟล์ license ที่ส่งไปพร้อมกัน:** `THIRD-PARTY-NOTICES.txt` (สร้างอัตโนมัติจากทุก package ใน runtime) และ `LICENSES\` ใน model store

---

## 7. ขนาดโดยประมาณ (ยืนยันจาก build แรก)

| ส่วน | บีบอัด (media) | หลังติดตั้ง |
|---|---|---|
| Setup.exe (โปรแกรมของเรา) | < 50 MB | < 50 MB |
| runtime pack | ~2.5–3.5 GB | ~5–7 GB |
| DINOv2 small+base | ~0.4 GB | ~0.4 GB |
| DINOv2 large (ทางเลือก) | ~1.2 GB | ~1.2 GB |
| VC++ Runtime | ~25 MB | — |
| **รวม media** | **~3–5 GB** (ใส่ USB 8 GB ได้) | **~6–9 GB** + พื้นที่สำหรับ project/checkpoint |

weights ของ DINOv2 บีบอัดได้น้อยมาก (เป็นตัวเลขทศนิยม) ขนาดใน media จึงใกล้กับขนาดจริง

---

## 8. สถานะและสิ่งที่ยังต้องทำ

**ทำแล้วใน repo `aitawan-ml`**
- `runtime/`: `runtime.json`, `build_runtime.py`, `verify_runtime.py`
- `models/`: `packs.json` (URL ทางการของ DINOv2), `build_model_packs.py`
- `AiTawan-Trainer.iss`, `build_trainer.py`, `build_trainer.bat`, `bin/*.cmd`, `QUICKSTART_TH.txt`
- `aitawan_setup/`: manifest, model store (`catalog.d`), Doctor, post-install
- test 18 ข้อสำหรับส่วน build ในนี้มีการ build runtime จริงจาก wheel จำลองด้วย `pip install --target` แบบข้ามแพลตฟอร์ม และ test ของ `aitawan_setup` อีก 14 ข้อ

**ยังไม่ได้ทดสอบ (ทำไม่ได้จากที่นี่: ไม่มี Windows และอินเทอร์เน็ตไปที่ PyPI / PyTorch / python.org ถูกปิด)**
1. `lock` + `build` + `verify --gpu` กับ PyTorch จริงบนเครื่อง build
2. compile `AiTawan-Trainer.iss` ด้วย Inno Setup 6.5 (ใช้ `extractarchive`, `Hash:`, `ArchiveExtraction` ที่มีตั้งแต่ 6.5.0)
3. เวลาแตก runtime หลาย GB และ RAM ที่ใช้จริงตอนแตก
4. ตาราง "ก่อนปล่อยทุกเวอร์ชัน" ในหัวข้อ 5

**เรื่องที่ยังเปิด**
- **ปกป้องโค้ดของเรา:** ตอนนี้ `app\` เป็นไฟล์ `.py` ทางเลือกคือ compile เฉพาะ package ของเราด้วย Nuitka แบบ `--module` เป็น `.pyd` (PyTorch ไม่ต้อง compile) ต้องลองกับโค้ด P1 ก่อนตัดสินใจ
- **Mutex `AiTawan-Trainer-Running`:** installer ใช้ป้องกันการติดตั้งทับขณะโปรแกรมเปิด GUI/trainer ต้องสร้าง mutex นี้ (งาน P1)
- **ภาษาของหน้าติดตั้ง:** ตอนนี้เป็นอังกฤษ Inno Setup มีไฟล์ภาษาไทยจากชุมชน (ไม่ใช่ชุดทางการ) ต้องตรวจก่อนใช้ ส่วน `QUICKSTART_TH.txt` เป็นไทยแล้ว
- **Code signing:** `build_trainer.py` เซ็น Setup.exe ด้วยค่าชุดเดียวกับ platform (`AITAWAN_SIGN_CERT`, `AITAWAN_SIGN_PASSWORD`, `AITAWAN_TIMESTAMP_URL`) ถ้าไม่ตั้งค่า จะ build ได้แต่ Setup จะไม่ถูกเซ็น (Windows SmartScreen จะเตือน)
