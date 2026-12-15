# Deploy ThaiSook บนเครื่องใหม่

API (FastAPI + uvicorn) รันเป็น systemd service ฟังที่ `127.0.0.1:10232` แล้วให้ nginx หรือ tunnel ส่ง HTTPS จากภายนอกเข้ามา LINE ส่ง webhook มาที่ `<URL สาธารณะ>/line/webhook`

## ความต้องการของเครื่อง

- Ubuntu 22.04+ และ CPU ก็พอ ไม่ต้องมี GPU
- **RAM 8 GB ขึ้นไป** (ตัว service ใช้ประมาณ 4.2 GB) CPU 4 core ขึ้นไป ดิสก์ว่าง 15 GB
- ออกอินเทอร์เน็ตไปที่ `huggingface.co`, `pypi.org`, `download.pytorch.org`, LLM endpoint (`LLM_BINDING_HOST` ใน `.env`) และ `api.line.me` ได้
- ทางเข้า HTTPS สาธารณะที่ LINE ต่อถึง (ใบรับรองต้องถูกต้อง ใช้ self-signed ไม่ได้)

ตัวอย่างข้างล่างใช้ user `ubuntu` และโฟลเดอร์ `/home/ubuntu/thaisook` ถ้าต่างจากนี้ ให้แก้ใน `thaisook.service` ด้วย

## 1. Clone และติดตั้ง

```bash
sudo apt-get update && sudo apt-get install -y git curl
curl -LsSf https://astral.sh/uv/install.sh | sh && source ~/.local/bin/env

git clone https://github.com/Pond500/thaisook.git ~/thaisook
cd ~/thaisook
uv venv --python 3.13 .venv

# torch รุ่น CPU ก่อน: ถ้าปล่อยให้ requirements ดึงเอง จะได้รุ่น CUDA ขนาดหลาย GB ที่ไม่ได้ใช้
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python -r rag/requirements.txt
```

## 2. ดาวน์โหลด model (ประมาณ 6.5 GB ทำครั้งเดียว)

```bash
.venv/bin/python -c "
from sentence_transformers import SentenceTransformer, CrossEncoder
SentenceTransformer('BAAI/bge-m3'); CrossEncoder('BAAI/bge-reranker-v2-m3'); print('ok')"
```

ถ้าเครื่องออก HuggingFace ไม่ได้ ให้คัดลอก `~/.cache/huggingface/hub/models--BAAI--bge-m3` และ `models--BAAI--bge-reranker-v2-m3` จากเครื่องเดิมมาวางที่ path เดียวกัน

## 3. ไฟล์ `.env` (มี secret ห้าม commit)

คัดลอก `rag/.env` จากเครื่องเดิมด้วย `scp` หรือสร้างจาก `rag/.env.example` แล้วแก้ค่าเหล่านี้:

| ค่า | ใส่อะไร |
|---|---|
| `LLM_BINDING_API_KEY` | key ของ LLM endpoint |
| `LINE_CHANNEL_SECRET`, `LINE_CHANNEL_ACCESS_TOKEN` | จาก LINE Developers Console |
| `PUBLIC_BASE_URL` | URL สาธารณะของเครื่องนี้ (https ไม่มี `/` ท้าย) ใช้สร้างลิงก์เอกสารในการ์ด LINE |
| `API_KEYS` | key ที่แอปส่งใน header `X-API-Key` เมื่อเรียก `/chat`, `/search`, `/sessions` สร้างด้วย `python3 -c "import secrets; print(secrets.token_urlsafe(32))"` ถ้าว่าง endpoint เหล่านี้ตอบ 503 |
| `ENABLE_API_DOCS` | `true` เพื่อเปิด `/docs` ค่าเริ่มต้นปิด เพราะ API เปิดสู่อินเทอร์เน็ต |

```bash
chmod 600 rag/.env
```

## 4. ติดตั้ง systemd service

```bash
sudo cp deploy/thaisook.service /etc/systemd/system/thaisook.service
sudo systemctl daemon-reload
sudo systemctl enable --now thaisook
journalctl -u thaisook -f          # รอจนเห็น "Doc registry: ... source files indexed"
curl -s localhost:10232/health     # {"status":"ok","index_size":327,...} (380 chunks ลบไฟล์ใน rag/excluded_sources.txt)
```

`start.sh` / `stop.sh` เป็นของเครื่องเก่า (nohup + ngrok) บนเครื่องใหม่ไม่ต้องใช้

## 5. ทางเข้า HTTPS

**แบบที่ 1: nginx บนเครื่องนี้ ใต้ path `/thaisook/`** ใช้ `deploy/nginx-thaisook.conf`:

```bash
sudo cp deploy/nginx-thaisook.conf /etc/nginx/snippets/thaisook.conf
# ใส่ "include /etc/nginx/snippets/thaisook.conf;" ใน server block ที่ listen 443 ssl
sudo nginx -t && sudo systemctl reload nginx
```

แบบนี้ `PUBLIC_BASE_URL=https://<host>/thaisook` และ webhook คือ `https://<host>/thaisook/line/webhook`

**แบบที่ 2: ให้ทั้งโดเมนชี้มาที่ API** ใช้ `proxy_pass http://127.0.0.1:10232;` ที่ `location /` แบบนี้ `PUBLIC_BASE_URL=https://<domain>`

**แบบที่ 3: Cloudflare tunnel** ไม่ต้องเปิด port ขาเข้า ดู `cloudflared-thaisook.yml`

## 6. ตรวจก่อนสลับ LINE

```bash
./run_tests.sh                                   # ต้องได้ 24/24
curl -s -o /dev/null -w "%{http_code}\n" -X POST <PUBLIC_BASE_URL>/line/webhook -d '{}'   # 400 = ตรวจลายเซ็นอยู่ ถูกต้อง
curl -sL -o /dev/null -w "%{http_code} %{content_type}\n" <PUBLIC_BASE_URL>/doc/8a601369 # 200 application/pdf
```

## 7. สลับ LINE มาเครื่องนี้

1. LINE Developers Console → Messaging API → Webhook URL = `<PUBLIC_BASE_URL>/line/webhook` → **Verify**
2. ทดสอบแชทจากมือถือ: การ์ดคำตอบ, ปุ่มเปิดเอกสาร, ปุ่มถามต่อ, Rich Menu
3. Rich Menu อยู่ฝั่ง LINE ไม่ต้องติดตั้งใหม่ บทสนทนาเดิมจะหาย เพราะเก็บใน memory ของเครื่องเก่า

**ย้อนกลับ:** เปลี่ยน Webhook URL กลับไปเป็นของเครื่องเก่า ให้เปิดเครื่องเก่าทิ้งไว้สักระยะก่อนปิด

## งานประจำ

| งาน | คำสั่ง |
|---|---|
| อัปเดตโค้ด | `git pull && sudo systemctl restart thaisook` |
| อัปเดต index (หลังรัน pipeline แล้ว) | `vectors.jsonl` ใหม่ → `sudo systemctl restart thaisook` (index โหลดตอน start เท่านั้น) |
| ดู log ระบบ | `journalctl -u thaisook -f` |
| log คำถามผู้ใช้ | `rag/logs/rag_requests.jsonl` มีข้อความจริงของผู้ใช้ จำกัดสิทธิ์การเข้าถึง |
