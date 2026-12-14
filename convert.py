#!/usr/bin/env python3
"""
PDF & Image → Text Pipeline
แปลงไฟล์ PDF และรูปภาพ (JPG/PNG) เป็นข้อความ พร้อมใช้งาน RAG
ใช้ Google Gemini ผ่าน OpenRouter API
"""

import os
import sys
import base64
import json
import re
import time
import argparse
import tempfile
from pathlib import Path

import httpx
from tqdm import tqdm

# ─── CONFIG ────────────────────────────────────────────────────────────────────
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")  # ห้ามใส่ key ในโค้ด: export ก่อนรัน
MODEL              = "google/gemini-2.5-pro-preview-03-25"
API_URL            = "https://openrouter.ai/api/v1/chat/completions"

# Input/Output root (เปลี่ยนได้จาก CLI)
INPUT_ROOT  = Path(__file__).parent / "data"
OUTPUT_ROOT = Path(__file__).parent / "output"

# ขนาด DPI เวลาแปลง PDF หน้า → รูปภาพ
PDF_DPI = 200

# หน่วงเวลาระหว่าง API call (วินาที) ป้องกัน rate-limit
API_DELAY = 2.0

# ──────────────────────────────────────────────────────────────────────────────

# ── Prompts ───────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """คุณคือผู้เชี่ยวชาญด้านการสกัดข้อมูลจากเอกสารภาษาไทย เชี่ยวชาญด้านกฎหมาย สิทธิประโยชน์ และสวัสดิการภาครัฐ
งานของคุณคือแปลงเนื้อหาในภาพ/เอกสารเป็นข้อความที่มีโครงสร้างชัดเจน เหมาะสำหรับนำไปใช้ใน Retrieval-Augmented Generation (RAG)"""

def build_document_prompt(filename: str, page_info: str = "") -> str:
    """สร้าง prompt สำหรับแปลงเอกสาร — ออกแบบเพื่อ RAG"""
    return f"""กรุณาสกัดข้อมูลทั้งหมดจากภาพเอกสารนี้ให้ครบถ้วนและมีโครงสร้าง

**ชื่อไฟล์:** {filename}{page_info}

## วิธีการสกัดข้อมูล

1. **คัดลอกข้อความทั้งหมด** ตามลำดับที่ปรากฏในเอกสาร อย่าตัดทอนหรือสรุปย่อ
2. **รักษาโครงสร้าง** ได้แก่:
   - หัวข้อหลัก / หัวข้อรอง → ใช้ Markdown `#` / `##` / `###`
   - รายการ bullet/numbered → ใช้ `-` หรือ `1.`
   - ตาราง → ใช้ Markdown table หรือแสดงเป็น `key: value`
   - มาตรา / ข้อ / หมวด → คงรูปแบบเดิมไว้
3. **ข้อมูลสำคัญที่ต้องเน้น:**
   - ชื่อกฎหมาย / พระราชบัญญัติ / พระราชกฤษฎีกา (พร้อมปี พ.ศ.)
   - สิทธิประโยชน์ที่ผู้สูงอายุได้รับ (ระบุเงื่อนไข อายุ จำนวนเงิน)
   - หน่วยงานรับผิดชอบ / ขั้นตอนการยื่นขอ
   - วันที่มีผลบังคับใช้ / กำหนดเวลา
4. **ถ้าเห็นตัวเลข วันที่ ชื่อบุคคล หรือองค์กร** ให้คัดลอกมาให้ครบถ้วนและถูกต้อง
5. **ถ้าข้อความไม่ชัดเจน** ให้ใส่ `[อ่านไม่ออก]` แทน อย่าเดาเอง
6. **อย่าเพิ่มคำอธิบาย หรือความคิดเห็นส่วนตัว** — ให้ output เป็นเนื้อหาจากเอกสารล้วนๆ

## รูปแบบ Output

```
# [ชื่อเอกสาร / หัวข้อหลักที่ปรากฏในหน้า]

[เนื้อหาที่สกัดได้ตามโครงสร้างจริง]

---
**หมายเหตุการสกัด:** [จำนวนหน้าที่ประมวลผล, ความชัดเจนของภาพ, สิ่งที่อาจขาดหาย]
```"""


def build_image_prompt(filename: str) -> str:
    """สร้าง prompt สำหรับรูปภาพ (infographic / flowchart / table)"""
    return f"""กรุณาสกัดข้อมูลทั้งหมดจากภาพนี้

**ชื่อไฟล์:** {filename}

## วิธีการสกัดข้อมูล

1. **อ่านข้อความทุกตัวอักษร** ในภาพ — ทั้งหัวข้อ เนื้อหา caption และ label ต่างๆ
2. **ถ้าเป็น Flowchart / ผังงาน:**
   - อธิบายลำดับขั้นตอนเป็นรายการเรียงตามลูกศรหรือทิศทาง
   - ระบุจุดเริ่มต้น → ขั้นตอนกลาง → จุดสิ้นสุด
3. **ถ้าเป็น Infographic / ตาราง:**
   - แปลงเป็น Markdown table หรือ `ประเภท: รายละเอียด`
4. **ถ้าเป็น checklist / สิทธิประโยชน์:**
   - แสดงเป็น bullet list พร้อมรายละเอียดเงื่อนไขแต่ละข้อ
5. **คงคำศัพท์ภาษาไทยราชการ** ไว้ตามต้นฉบับ อย่าแปล

## รูปแบบ Output

```
# [หัวข้อหลักของภาพ]

## ประเภทเนื้อหา: [Flowchart / Infographic / ตาราง / อื่นๆ]

[เนื้อหาที่สกัดได้]

---
**หมายเหตุการสกัด:** [รายละเอียดความชัดเจนของภาพ สิ่งที่อาจขาดหาย]
```"""

# ─── Utilities ────────────────────────────────────────────────────────────────

def encode_image_to_base64(image_path: Path) -> str:
    """แปลงไฟล์ภาพเป็น base64 string"""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def get_mime_type(path: Path) -> str:
    suffix = path.suffix.lower()
    return {
        ".jpg":  "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png":  "image/png",
        ".gif":  "image/gif",
        ".webp": "image/webp",
    }.get(suffix, "image/jpeg")


def strip_code_fences(text: str) -> str:
    """ลบ Markdown code fence ที่ Gemini บางครั้งใส่มาครอบ output"""
    import re
    # ลบ ````plaintext หรือ ```plaintext ที่ขึ้นต้นบรรทัด
    text = re.sub(r"^`{3,}(?:plaintext|markdown|text)?\s*\n", "", text, flags=re.MULTILINE)
    # ลบ ```` หรือ ``` ที่ปิดบล็อกท้ายบรรทัด (ทั้งท้ายไฟล์และกลางไฟล์)
    text = re.sub(r"\n`{3,}\s*$", "", text, flags=re.MULTILINE)
    # ลบ ``` โดดๆ ที่ขึ้นต้นบรรทัด
    text = re.sub(r"^```\s*\n", "", text, flags=re.MULTILINE)
    text = re.sub(r"\n```\s*$", "\n", text, flags=re.MULTILINE)
    # ลบ ``` ที่ติดท้ายบรรทัดเนื้อหา (inline closing fence)
    text = re.sub(r"`{3,}\s*$", "", text, flags=re.MULTILINE)
    return text.strip()


def call_gemini(messages: list, retries: int = 3) -> str:
    """เรียก OpenRouter API พร้อม retry logic"""
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type":  "application/json",
        "HTTP-Referer":  "https://github.com/ThaiSook",
        "X-Title":       "ThaiSook-RAG-Pipeline",
    }
    payload = {
        "model":       MODEL,
        "messages":    messages,
        "temperature": 0.1,   # ต่ำ = แม่นยำ ไม่สร้างข้อมูลเอง
        "max_tokens":  8192,
    }

    for attempt in range(1, retries + 1):
        try:
            with httpx.Client(timeout=120.0) as client:
                resp = client.post(API_URL, headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()
                return data["choices"][0]["message"]["content"]
        except httpx.HTTPStatusError as e:
            print(f"  ⚠️  HTTP {e.response.status_code} (attempt {attempt}/{retries})")
            if e.response.status_code == 429:
                wait = 30 * attempt
                print(f"  ⏳ Rate-limit — รอ {wait}s...")
                time.sleep(wait)
            elif attempt == retries:
                raise
            else:
                time.sleep(5 * attempt)
        except Exception as e:
            print(f"  ⚠️  Error attempt {attempt}/{retries}: {e}")
            if attempt == retries:
                raise
            time.sleep(5 * attempt)


# ─── PDF Processing ───────────────────────────────────────────────────────────

def pdf_pages_to_images(pdf_path: Path, dpi: int = PDF_DPI) -> list[tuple[int, Path]]:
    """
    แปลงทุกหน้า PDF เป็น PNG ชั่วคราว
    คืนค่า list ของ (page_number, temp_image_path)
    """
    try:
        import fitz  # PyMuPDF
        pages = []
        doc = fitz.open(str(pdf_path))
        tmp_dir = Path(tempfile.mkdtemp())
        for i, page in enumerate(doc, start=1):
            mat = fitz.Matrix(dpi / 72, dpi / 72)
            pix = page.get_pixmap(matrix=mat, alpha=False)
            out_path = tmp_dir / f"page_{i:04d}.png"
            pix.save(str(out_path))
            pages.append((i, out_path))
        doc.close()
        return pages
    except ImportError:
        # Fallback: pdf2image (ต้องการ poppler)
        from pdf2image import convert_from_path
        pages = []
        tmp_dir = Path(tempfile.mkdtemp())
        imgs = convert_from_path(str(pdf_path), dpi=dpi)
        for i, img in enumerate(imgs, start=1):
            out_path = tmp_dir / f"page_{i:04d}.png"
            img.save(str(out_path), "PNG")
            pages.append((i, out_path))
        return pages


def process_pdf(pdf_path: Path) -> str:
    """แปลง PDF ทั้งไฟล์เป็น text ทีละหน้า แล้วรวมกัน"""
    filename = pdf_path.name
    print(f"  📄 แปลง PDF: {filename}")

    pages = pdf_pages_to_images(pdf_path)
    total = len(pages)
    all_text = []

    for page_num, img_path in tqdm(pages, desc="    หน้า", unit="หน้า", leave=False):
        page_info = f" (หน้า {page_num}/{total})"
        b64 = encode_image_to_base64(img_path)
        mime = "image/png"

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime};base64,{b64}"},
                    },
                    {
                        "type": "text",
                        "text": build_document_prompt(filename, page_info),
                    },
                ],
            },
        ]

        text = call_gemini(messages)
        text = strip_code_fences(text)
        all_text.append(f"<!-- หน้า {page_num}/{total} -->\n{text}")

        # ลบไฟล์ชั่วคราว
        img_path.unlink(missing_ok=True)
        time.sleep(API_DELAY)

    # ลบ temp dir
    if pages:
        try:
            pages[0][1].parent.rmdir()
        except Exception:
            pass

    return f"\n\n{'='*60}\n\n".join(all_text)


# ─── Image Processing ─────────────────────────────────────────────────────────

def process_image(img_path: Path) -> str:
    """แปลงไฟล์ภาพ (JPG/PNG) เป็น text"""
    filename = img_path.name
    print(f"  🖼️  แปลงรูปภาพ: {filename}")

    b64   = encode_image_to_base64(img_path)
    mime  = get_mime_type(img_path)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime};base64,{b64}"},
                },
                {
                    "type": "text",
                    "text": build_image_prompt(filename),
                },
            ],
        },
    ]

    return strip_code_fences(call_gemini(messages))


# ─── Pipeline ─────────────────────────────────────────────────────────────────

SUPPORTED_EXTENSIONS = {".pdf", ".jpg", ".jpeg", ".png", ".gif", ".webp"}


def get_output_path(input_path: Path, input_root: Path, output_root: Path) -> Path:
    """คำนวณ path ของ output file โดยรักษาโครงสร้าง folder เดิม"""
    rel = input_path.relative_to(input_root)
    out = output_root / rel.parent / (rel.stem + ".txt")
    return out


def collect_files(input_root: Path) -> list[Path]:
    """รวบรวมไฟล์ PDF และรูปภาพทั้งหมดใน input_root"""
    files = []
    for p in sorted(input_root.rglob("*")):
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS:
            files.append(p)
        elif p.is_file() and p.suffix == "" and not p.name.startswith("."):
            # ไฟล์ไม่มีนามสกุล — ตรวจสอบจาก magic bytes
            try:
                with open(p, "rb") as f:
                    header = f.read(8)
                if header[:4] == b"%PDF":
                    files.append(p)
                elif header[:3] in (b"\xff\xd8\xff",):
                    files.append(p)
                elif header[:8] == b"\x89PNG\r\n\x1a\n":
                    files.append(p)
            except Exception:
                pass
    return files


def detect_file_type(path: Path) -> str:
    """ตรวจจาก magic bytes ว่าเป็น pdf, jpeg, png หรือ unknown"""
    try:
        with open(path, "rb") as f:
            header = f.read(8)
        if header[:4] == b"%PDF":
            return "pdf"
        if header[:3] == b"\xff\xd8\xff":
            return "jpeg"
        if header[:8] == b"\x89PNG\r\n\x1a\n":
            return "png"
    except Exception:
        pass
    return "unknown"


def run_pipeline(input_root: Path, output_root: Path, skip_existing: bool = True):
    """Pipeline หลัก: วน process ทุกไฟล์"""
    files = collect_files(input_root)

    if not files:
        print("❌ ไม่พบไฟล์ PDF หรือรูปภาพใน", input_root)
        return

    print(f"\n🚀 พบไฟล์ทั้งหมด {len(files)} ไฟล์")
    print(f"   Input  : {input_root}")
    print(f"   Output : {output_root}\n")

    success = 0
    failed  = []

    for i, file_path in enumerate(files, start=1):
        out_path = get_output_path(file_path, input_root, output_root)
        rel_path = file_path.relative_to(input_root)

        print(f"\n[{i}/{len(files)}] {rel_path}")

        # ข้ามถ้ามีไฟล์ผลลัพธ์แล้ว
        if skip_existing and out_path.exists():
            print("  ✅ มีไฟล์แล้ว — ข้าม")
            success += 1
            continue

        # สร้าง output dir
        out_path.parent.mkdir(parents=True, exist_ok=True)

        # ตรวจประเภทไฟล์
        ext       = file_path.suffix.lower()
        file_type = detect_file_type(file_path) if ext == "" else ext.lstrip(".")

        try:
            if file_type == "pdf" or ext == ".pdf":
                text = process_pdf(file_path)
            elif file_type in ("jpeg", "png") or ext in (".jpg", ".jpeg", ".png", ".gif", ".webp"):
                text = process_image(file_path)
            else:
                print(f"  ⚠️  ไม่รองรับประเภทไฟล์: {file_type}")
                continue

            # เพิ่ม metadata header เพื่อช่วย RAG
            metadata = (
                f"---\n"
                f"source_file: {rel_path}\n"
                f"source_folder: {rel_path.parent}\n"
                f"file_type: {file_type}\n"
                f"converted_by: google/gemini-2.5-pro-preview-03-25 via OpenRouter\n"
                f"---\n\n"
            )

            out_path.write_text(metadata + text, encoding="utf-8")
            print(f"  ✅ บันทึกแล้ว → {out_path.relative_to(output_root.parent)}")
            success += 1

        except Exception as e:
            print(f"  ❌ Error: {e}")
            failed.append((str(rel_path), str(e)))

        time.sleep(API_DELAY)

    # สรุปผล
    print(f"\n{'='*60}")
    print(f"✅ สำเร็จ : {success}/{len(files)} ไฟล์")
    if failed:
        print(f"❌ ล้มเหลว: {len(failed)} ไฟล์")
        for name, err in failed:
            print(f"   - {name}: {err}")
    print(f"📂 Output อยู่ที่: {output_root}")


# ─── Entry Point ──────────────────────────────────────────────────────────────

def main():
    global PDF_DPI, API_DELAY  # declare before any use in this function

    parser = argparse.ArgumentParser(
        description="แปลง PDF/Image → Text สำหรับ RAG โดยใช้ Gemini ผ่าน OpenRouter"
    )
    parser.add_argument(
        "--input",  "-i",
        type=Path,
        default=INPUT_ROOT,
        help=f"โฟลเดอร์ต้นทาง (default: {INPUT_ROOT})",
    )
    parser.add_argument(
        "--output", "-o",
        type=Path,
        default=OUTPUT_ROOT,
        help=f"โฟลเดอร์ปลายทาง (default: {OUTPUT_ROOT})",
    )
    parser.add_argument(
        "--no-skip",
        action="store_true",
        help="แปลงใหม่แม้มีไฟล์ output อยู่แล้ว",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=PDF_DPI,
        help=f"DPI สำหรับแปลง PDF → ภาพ (default: {PDF_DPI})",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=API_DELAY,
        help=f"หน่วงเวลาระหว่าง API call (วินาที, default: {API_DELAY})",
    )

    args = parser.parse_args()

    # อัปเดต global config จาก args
    PDF_DPI   = args.dpi
    API_DELAY = args.delay

    run_pipeline(
        input_root    = args.input,
        output_root   = args.output,
        skip_existing = not args.no_skip,
    )


if __name__ == "__main__":
    main()
