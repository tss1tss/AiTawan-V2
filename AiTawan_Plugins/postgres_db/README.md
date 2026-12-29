# PostgreSQL boxes (plugin `postgres_db`)

กล่อง 4 ตัวในกลุ่ม **Database**: **PostgreSQL Insert / Update / Delete / Query**
ต้องใช้ AiTawan Platform ที่มี SDK 1.2 ขึ้นไป (1.0.1.0 + งาน Database)

## 1. ติดตั้ง (ครั้งเดียวต่อเครื่อง)

1. ลูกค้าติดตั้ง PostgreSQL server เอง (หรือใช้ server ที่มีอยู่แล้ว)
2. คัดลอกโฟลเดอร์นี้ไปที่ `C:\AiTawan-Plugins\postgres_db`
3. ติดตั้ง driver **psycopg 3** ลงในโฟลเดอร์ `lib` ของ plugin (โปรแกรม AiTawan มองไม่เห็น `pip install` ปกติของเครื่อง):

   ```bat
   py -3.12 -m pip install --target "C:\AiTawan-Plugins\postgres_db\lib" "psycopg[binary]"
   ```

   ต้องเป็น Python **3.12 64-bit** เท่ากับ platform; `[binary]` มี libpq มาด้วย ไม่ต้องตั้ง PATH
   ถ้ายังไม่ติดตั้ง กล่องจะขึ้นสีแดงพร้อมคำสั่งนี้ (path จริงของเครื่องนั้น)
4. Platform: แท็บ Plugins → **⟳ Reload** (หรือเปิดโปรแกรมใหม่)

## 2. สร้าง Connection

เมนู **Tools → Database Connections…** → **New** → ตั้งชื่อ (เช่น `line1_pg`), Host, Port, Database, User,
Password → **Test connection** → **Save**

* flow เก็บแค่ **ชื่อ** connection: ย้าย flow ไปเครื่องอื่นให้สร้างชื่อเดียวกันที่เครื่องนั้น
* เก็บที่ `C:\ProgramData\AiTawan\db\connections.json`, password เข้ารหัส (Windows DPAPI ผูกกับเครื่อง)
* แก้ connection แล้วมีผลเมื่อ flow **Off → On** ครั้งถัดไป

## 3. กล่อง

ทุกกล่อง: **output 1 = สำเร็จ**, **output 2 = ผิดพลาด**; ผลอยู่ที่ `msg.payload["postgres"]` (เปลี่ยนได้ที่ *Output key*)
ข้อมูลมาจาก `msg.payload` ทั้งก้อน (ปกติให้ *Data from* ว่างไว้) หรือคีย์ที่ตั้งใน *Data from*:
ถ้าเป็น dict (เช่น `row`, `detect.summary`) = แถวทั้งแถว; ถ้าเป็นค่าเดียว (เช่น `result` = `"NG"`) = เขียนลง column
ชื่อเดียวกับคีย์ (`result`). ข้อมูลที่ไม่ตรงกับ settings (ไม่มีคีย์, mapping ผิด) ไป **output 2** พร้อมเหตุผล
**คีย์ที่ตรงกับชื่อ column เท่านั้นที่ถูกเขียน** (ระบบอ่านรายชื่อ column จากตารางจริง) คีย์อื่น เช่น `timestamp`
ถูกข้าม (หรือให้ error ได้ที่ *Other keys*). dict เขียนได้เฉพาะ column `json` / `jsonb`; list เขียนได้ลง `json` / `jsonb` หรือ column แบบ array
(เช่น `text[]`, `integer[]`). **อย่าใช้ชนิด `"char"` / `"char"[]`** (ชนิด 1 ไบต์ของ PostgreSQL เก็บแค่ตัวอักษรแรก
เช่น `alice` → `a` โดยไม่แจ้ง error) กล่องจะปฏิเสธข้อความยาวกว่า 1 ตัวอักษรให้ ใช้ `text[]` หรือ `varchar(n)[]` แทน

### การจับคู่ payload กับ column

**แบบอัตโนมัติ (ช่อง Column mapping ว่าง):** คีย์ที่ชื่อตรงกับ column ถูกเขียน ใช้กับ payload แบบแบน เช่น
`{"line": "L1", "result": "OK", "score": 0.9}` → column `line`, `result`, `score`

**แบบกำหนดเอง (ช่อง Column mapping):** บรรทัดละ 1 column รูปแบบ `column = path ใน payload`
ใช้เมื่อชื่อไม่ตรง หรือค่าอยู่ลึกข้างใน (เช่นผลจาก Object Detection Model):

```
line         = line
defect_count = detect.count
top_class    = detect.objects[0].class
top_conf     = detect.objects[0].conf
detail       = detect               (dict ทั้งก้อน → column jsonb)
created      = timestamp
# บรรทัดที่ขึ้นต้นด้วย # และบรรทัดว่างไม่นับ
```

* path เริ่มจาก *Data from* (ว่าง = `msg.payload`), ใช้ `.` เข้าไปใน dict และ `[0]` หรือ `.0` สำหรับ list
* มี mapping แล้ว **เขียนเฉพาะ column ที่ระบุ**; ชื่อ column ที่ไม่มีในตาราง → error (กันพิมพ์ผิด)
* path ที่ไม่มีใน message นั้น (เช่นไม่พบวัตถุ `objects[0]`) → column นั้นไม่ถูกส่ง ใช้ค่า DEFAULT / NULL ของตาราง;
  ถ้าไม่มีสัก path → output 2
* Update / Delete ใช้ mapping เดียวกัน: *Key columns* คือชื่อ column หลัง mapping (เช่น `id = job.id`)

| กล่อง | ทำอะไร | ผลใน output 1 |
|---|---|---|
| **Insert** | เพิ่มแถว (เลือก upsert ได้: *On conflict* + *Conflict columns*) | `rows`, `returning` (ค่าของ *Return columns* เช่น `id`) |
| **Update** | `UPDATE … SET <column อื่นในข้อมูล> WHERE <Key columns>` | `rows` = จำนวนแถวที่แก้ (0 = ไม่พบ; ส่งไป output 2 ได้ด้วย *No row found*) |
| **Delete** | `DELETE … WHERE <Key columns>` ทุก key ต้องมีค่า → ลบทั้งตารางไม่ได้ | `rows` |
| **Query** | รัน SQL ของคุณ ค่าใส่ด้วย `%(ชื่อ)s` เช่น `SELECT * FROM inspection WHERE line = %(line)s` | `rows` (list ของ dict), `columns`, `truncated` |

### Insert: โหมด `queue` (ค่าเริ่มต้น) กับ `wait`

Engine รันกล่องทีละกล่อง กล่องที่รอ database จะทำให้ทั้ง flow ช้า

* **queue**: กล่องแค่ใส่แถวลงคิว (ไม่รอ) แล้ว thread เบื้องหลังเขียนเป็นชุดเมื่อครบ *Batch size* หรือแถวแรกรอครบ
  *Flush after (s)* → output 1 ได้ **สรุป 1 ข้อความต่อชุด** (`rows`, `returning`, `waiting`, `dropped_total`,
  `written_total`); แถวที่ database ไม่รับ (ชนิดผิด, NOT NULL, ซ้ำ key) ไป output 2 ทีละแถว (`row`, `error`)
  แถวอื่นในชุดยังถูกเขียน
* **wait**: เขียนทันทีทีละข้อความ แล้วส่งข้อความเดิม + ผลต่อไป (ใช้เมื่อขั้นต่อไปต้องใช้ `id` ที่เพิ่งได้)
* database ติดต่อไม่ได้ → แถวรอในคิว (ไม่เกิน *Queue limit*, เกินแล้วทิ้งตาม *When full*) ลองใหม่ทุก 5 วินาที กล่องเป็นสีแดงพร้อมเหตุผล
* **Stop Flow** → เขียนแถวที่ค้างทั้งหมดก่อนปิด (ใน thread ของมันเอง ปุ่ม Off ไม่ค้าง) ถ้า database ไม่ตอบภายใน 10 วินาที
  จะบันทึก log ว่าทิ้งไปกี่แถว; ตอนปิดโปรแกรม platform รอ Engine ~2 วินาที
* *Ignore sequential duplicates*: แถวที่เหมือนแถวล่าสุดที่เขียน (ไม่เทียบ `timestamp` และคีย์ใน *Keys not compared*)
  จะถูกข้าม เว้นแต่ผ่านไป *Allow duplicate every (s)* แล้ว → แถวเหมือนกันเขียนได้สูงสุด 60 / ค่านั้น แถวต่อนาที

## 4. ความปลอดภัย

* ค่าทุกค่าส่งเป็น parameter (`%s`) ไม่ต่อเป็นข้อความ SQL
* ชื่อตาราง / column ใส่ quote และต้องเป็น column ที่มีจริงในตาราง → payload ใส่ SQL เข้ามาไม่ได้
* Query box รัน SQL ที่ผู้ออกแบบ flow เขียน (เหมือน Python Script box) ให้ user ของ connection มีสิทธิ์เท่าที่จำเป็น
* Statement timeout (ค่าเริ่มต้น 30 s ตั้งใน connection) กันคำสั่งค้าง

## 5. ทดสอบ / ส่งลูกค้า

```bat
cd C:\AiTawan-Plugins\postgres_db
python -m pytest -q tests                      :: ไม่ต้องมี server (driver จำลอง)

set AITAWAN_PG_TEST=host=127.0.0.1;port=5432;database=postgres;user=postgres;password=xxx
python -m pytest -q tests                      :: + ทดสอบกับ server จริง (สร้าง/ลบตาราง aitawan_test_*)

python E:\dev\AiTawan_V2.0.0.0\AiTawan_Installer\plugins\build_plugin.py . --check
python E:\dev\AiTawan_V2.0.0.0\AiTawan_Installer\plugins\build_plugin.py .
```

release ไม่มี `lib\` ของเรา (ลูกค้าติดตั้ง driver เอง ข้อ 1.3) → เราไม่แจกจ่าย psycopg (LGPL-3.0)

## 6. ไฟล์

| ไฟล์ | หน้าที่ |
|---|---|
| `nodes.py` | กล่องทั้ง 4 (settings, ข้อความ, error) + ลงทะเบียนปุ่ม Test connection |
| `writer.py` | thread เขียนเบื้องหลังของ Insert (batch, retry, flush ตอน Stop) |
| `buffer.py` | กันข้อมูลซ้ำ + คิวจำกัดขนาด (ไม่ขึ้นกับ database, ใช้ซ้ำกับ MongoDB ได้) |
| `sqlgen.py` | สร้าง SQL (pure function) |
| `ops.py` | คำสั่งบน connection: อ่าน column, insert, update, delete, query |
| `pool.py` | 1 pool ต่อ connection ใช้ร่วมกันทุกกล่อง (สูงสุด 4 connection) |
| `driver.py` | โหลด psycopg จาก `lib\` + ข้อความวิธีติดตั้ง |
