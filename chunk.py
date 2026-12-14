#!/usr/bin/env python3
"""
chunk.py
────────
แปลงไฟล์ .txt จาก output/ เป็น chunks.jsonl พร้อม metadata
สำหรับนำไปทำ vector embedding ในขั้นตอนถัดไป

Logic:
  1. Parse  — แยกแต่ละ .txt ตาม page separator (===...===)
  2. Clean  — ตัด "หมายเหตุการสกัด" ออก เก็บไว้ใน metadata
  3. Merge  — รวมหน้าที่มี content < MIN_CHARS เข้ากับหน้าก่อนหน้า
  4. Drop   — ทิ้งหน้า noise (ปก / จบ / ขอบคุณ)
  5. Split  — ตัดหน้าที่ใหญ่เกิน MAX_CHARS ที่ heading หรือ paragraph
  6. Overlap— เติม ~OVERLAP_CHARS ท้าย chunk ก่อนหน้าเป็น prefix
  7. Title  — ใช้ LLM สกัด title ของแต่ละ chunk (batch ต่อไฟล์)
  8. Export — บันทึก chunks.jsonl
"""

import os
import re
import json
import time
import hashlib
import argparse
from pathlib import Path

import httpx
from tqdm import tqdm

# ─── Config ───────────────────────────────────────────────────────────────────
OUTPUT_ROOT  = Path(__file__).parent / "output"
CHUNKS_FILE  = Path(__file__).parent / "chunks.jsonl"

OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")  # ห้ามใส่ key ในโค้ด: export ก่อนรัน
MODEL              = "google/gemini-2.5-pro-preview-03-25"
API_URL            = "https://openrouter.ai/api/v1/chat/completions"

MIN_CHARS     = 150    # หน้าที่สั้นกว่านี้จะถูก merge กับหน้าก่อนหน้า
MAX_CHARS     = 1200   # chunk ที่ยาวกว่านี้จะถูก split
OVERLAP_CHARS = 150    # จำนวน chars ที่ overlap ระหว่าง chunk
API_DELAY     = 1.5    # วินาทีระหว่าง LLM call

# keyword ที่บ่งบอก "noise page" → drop ทิ้ง
NOISE_PATTERNS = re.compile(
    r"(จบการนำเสนอ|ขอบคุณ|ตัวอย่างพินัยกรรม|^\[ภาพ|^ภาพ[^\n]{0,30}$)",
    re.IGNORECASE | re.MULTILINE,
)
# ──────────────────────────────────────────────────────────────────────────────


# ─── LLM helper ───────────────────────────────────────────────────────────────

def call_llm(prompt: str, retries: int = 3) -> str:
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/ThaiSook",
        "X-Title": "ThaiSook-Chunker",
    }
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 1024,
    }
    for attempt in range(1, retries + 1):
        try:
            with httpx.Client(timeout=120.0) as client:
                resp = client.post(API_URL, headers=headers, json=payload)
                resp.raise_for_status()
                return resp.json()["choices"][0]["message"]["content"].strip()
        except Exception as e:
            print(f"  ⚠️  LLM attempt {attempt}/{retries}: {e}")
            if attempt == retries:
                return ""
            time.sleep(8 * attempt)
    return ""


def extract_titles_batch(chunks_text: list[str]) -> list[str]:
    """
    ส่ง chunk ทั้งหมดของ 1 ไฟล์ไปให้ LLM สกัด title พร้อมกันใน 1 call
    ประหยัด latency แทนที่จะเรียก N ครั้ง
    """
    if not chunks_text:
        return []

    # สร้าง numbered list ของ snippets
    items = []
    for i, text in enumerate(chunks_text, 1):
        snippet = text[:500].replace("\n", " ").strip()
        items.append(f"{i}. {snippet}")

    prompt = (
        "จากข้อความต่อไปนี้ กรุณาสกัด 'หัวข้อ' ของแต่ละข้อ\n\n"
        "กฎ:\n"
        "- ตอบเป็นภาษาไทย กระชับ ไม่เกิน 15 คำต่อหัวข้อ\n"
        "- ตอบเป็น numbered list เท่ากับจำนวนข้อที่ให้ เช่น:\n"
        "  1. มาตรา ๑๑ สิทธิผู้สูงอายุด้านการแพทย์\n"
        "  2. คุณสมบัติผู้สูงอายุที่ขอรับบริการ\n"
        "- ถ้าเป็นมาตรา/ข้อ ให้ระบุหมายเลขมาตรา/ข้อด้วย\n"
        "- ห้ามมีคำอธิบายนอกเหนือจาก numbered list\n\n"
        "ข้อความ:\n" + "\n\n".join(items)
    )

    raw = call_llm(prompt)
    if not raw:
        return ["ไม่ระบุหัวข้อ"] * len(chunks_text)

    # parse numbered list กลับ
    titles = []
    for line in raw.splitlines():
        m = re.match(r"^\s*\d+[\.\)]\s*(.+)", line)
        if m:
            title = re.sub(r'^["\'"»«\*`]+|["\'"»«\*`]+$', "", m.group(1)).strip()
            titles.append(title or "ไม่ระบุหัวข้อ")

    # ถ้า parse ได้ไม่ครบ — pad ด้วย fallback
    while len(titles) < len(chunks_text):
        titles.append("ไม่ระบุหัวข้อ")

    return titles[:len(chunks_text)]


# ─── Parsing ──────────────────────────────────────────────────────────────────

PAGE_SEP     = re.compile(r"={60}")
PAGE_MARKER  = re.compile(r"<!--\s*หน้า\s*(\d+)/(\d+)\s*-->")
NOTE_PATTERN = re.compile(r"\n---\n\*\*หมายเหตุการสกัด:\*\*.*", re.DOTALL)
HEADING_RE   = re.compile(r"^#{1,3} .+", re.MULTILINE)
ARTICLE_RE   = re.compile(r"^[\-\*]?\s*\*?\*?(มาตรา|ข้อ)\s*[๐-๙0-9]{1,3}", re.MULTILINE)
PARA_SEP_RE  = re.compile(r"\n{2,}")


def parse_yaml_frontmatter(text: str) -> tuple[dict, str]:
    """แยก YAML front-matter ออกจาก text หลัก"""
    meta = {}
    body = text
    if text.startswith("---"):
        end = text.find("\n---\n", 4)
        if end != -1:
            yaml_block = text[4:end]
            body = text[end + 5:].lstrip("\n")
            for line in yaml_block.splitlines():
                if ":" in line:
                    k, _, v = line.partition(":")
                    meta[k.strip()] = v.strip()
    return meta, body


def extract_note(page_text: str) -> tuple[str, str]:
    """แยก 'หมายเหตุการสกัด' ออกจาก content"""
    note = ""
    m = NOTE_PATTERN.search(page_text)
    if m:
        note = m.group().strip().lstrip("\n---").strip()
        note = re.sub(r"^\*\*หมายเหตุการสกัด:\*\*\s*", "", note).strip()
        page_text = page_text[: m.start()].strip()
    return page_text, note


def parse_file(txt_path: Path) -> list[dict]:
    """
    แยกไฟล์ .txt เป็นรายการ page block แต่ละอันมี:
      page_num, total_pages, content, note, raw_meta
    """
    raw = txt_path.read_text(encoding="utf-8")
    raw_meta, body = parse_yaml_frontmatter(raw)

    # ถ้าเป็นไฟล์ JPG (ไม่มี page separator) → treat ทั้งไฟล์เป็น 1 block
    if "<!-- หน้า" not in body:
        content, note = extract_note(body)
        return [{
            "page_num":    1,
            "total_pages": 1,
            "content":     content.strip(),
            "note":        note,
            "raw_meta":    raw_meta,
        }]

    blocks = []
    parts = PAGE_SEP.split(body)
    for part in parts:
        part = part.strip()
        if not part:
            continue
        m = PAGE_MARKER.search(part)
        if not m:
            continue
        page_num    = int(m.group(1))
        total_pages = int(m.group(2))
        # ลบ page marker ออกจาก content
        content_raw = part[m.end():].strip()
        content, note = extract_note(content_raw)
        blocks.append({
            "page_num":    page_num,
            "total_pages": total_pages,
            "content":     content.strip(),
            "note":        note,
            "raw_meta":    raw_meta,
        })
    return blocks


# ─── Chunking Logic ───────────────────────────────────────────────────────────

def is_noise(content: str) -> bool:
    """ตรวจว่าเป็นหน้า noise ที่ควร drop หรือไม่"""
    clean = content.strip()
    if not clean:
        return True
    if NOISE_PATTERNS.search(clean):
        return True
    # หน้าที่มีแค่ heading เดียวและไม่มีเนื้อหา
    lines = [l for l in clean.splitlines() if l.strip()]
    if len(lines) <= 2 and all(l.startswith("#") for l in lines):
        return True
    return False


def split_large_content(content: str, max_chars: int, _depth: int = 0) -> list[str]:
    """
    ตัด content ที่ใหญ่เกิน max_chars
    ลำดับความสำคัญ: ## heading > paragraph > sliding window
    _depth ป้องกัน infinite recursion
    """
    if len(content) <= max_chars or _depth >= 3:
        return [content] if content.strip() else []

    chunks = []

    # ลองตัดที่ ## heading ก่อน
    sections = re.split(r"(?=^#{2,3} )", content, flags=re.MULTILINE)
    if len(sections) > 1:
        current = ""
        for sec in sections:
            if len(current) + len(sec) > max_chars and current:
                chunks.append(current.strip())
                current = sec
            else:
                current += ("\n\n" if current else "") + sec
        if current.strip():
            chunks.append(current.strip())
        # recursive แต่เพิ่ม depth
        result = []
        for c in chunks:
            result.extend(split_large_content(c, max_chars, _depth + 1))
        return result

    # ลองตัดที่ paragraph (บรรทัดว่าง 2 บรรทัด)
    paragraphs = PARA_SEP_RE.split(content)
    if len(paragraphs) > 1:
        current = ""
        for para in paragraphs:
            if len(current) + len(para) > max_chars and current:
                chunks.append(current.strip())
                current = para
            else:
                current += ("\n\n" if current else "") + para
        if current.strip():
            chunks.append(current.strip())
        return [c for c in chunks if c.strip()]

    # Fallback: hard cut ตาม max_chars ที่ขอบบรรทัด
    lines = content.splitlines(keepends=True)
    current = ""
    for line in lines:
        if len(current) + len(line) > max_chars and current:
            chunks.append(current.strip())
            current = line
        else:
            current += line
    if current.strip():
        chunks.append(current.strip())
    return [c for c in chunks if c.strip()] or [content]


def build_chunks(blocks: list[dict], overlap_chars: int = OVERLAP_CHARS) -> list[dict]:
    """
    รับ page blocks แล้วทำ merge/drop/split → คืน chunk list
    แต่ละ chunk มี: content, page_range, note_combined, raw_meta
    """
    # Step 1: Drop noise
    filtered = []
    for b in blocks:
        if is_noise(b["content"]):
            continue
        filtered.append(b)

    if not filtered:
        return []

    # Step 2: Merge sparse (content < MIN_CHARS) เข้ากับ block ก่อนหน้า
    merged = [filtered[0]]
    for b in filtered[1:]:
        if len(merged[-1]["content"]) < MIN_CHARS:
            # merge ก่อนหน้าเข้ากับปัจจุบัน
            prev = merged[-1]
            combined_content = prev["content"] + "\n\n" + b["content"]
            merged[-1] = {
                "page_num":    prev["page_num"],
                "total_pages": b["total_pages"],
                "page_end":    b["page_num"],
                "content":     combined_content,
                "note":        (prev["note"] + " | " + b["note"]).strip(" |"),
                "raw_meta":    prev["raw_meta"],
            }
        else:
            merged.append(b)

    # Step 3: Split large blocks
    split_blocks = []
    for b in merged:
        parts = split_large_content(b["content"], MAX_CHARS)
        page_end = b.get("page_end", b["page_num"])
        for i, part in enumerate(parts):
            split_blocks.append({
                "page_num":    b["page_num"],
                "page_end":    page_end,
                "total_pages": b["total_pages"],
                "content":     part,
                "note":        b["note"] if i == 0 else "",
                "split_index": i,
                "split_total": len(parts),
                "raw_meta":    b["raw_meta"],
            })

    # Step 4: เพิ่ม overlap (ดึง tail ของ chunk ก่อนหน้ามา prepend)
    chunks = []
    for i, b in enumerate(split_blocks):
        overlap_prefix = ""
        if i > 0 and overlap_chars > 0:
            prev_content = split_blocks[i - 1]["content"]
            tail = prev_content[-overlap_chars:].strip()
            # หาขอบคำ ไม่ตัดกลางประโยค
            newline_pos = tail.find("\n")
            if newline_pos > 20:
                tail = tail[newline_pos:].strip()
            if tail:
                overlap_prefix = f"[...ต่อเนื่องจากก่อนหน้า] {tail}\n\n"
        chunks.append({**b, "overlap_prefix": overlap_prefix})

    return chunks


def make_chunk_id(source_file: str, page_num: int, split_index: int) -> str:
    """สร้าง chunk_id ที่ unique และ reproducible"""
    raw = f"{source_file}|{page_num}|{split_index}"
    return hashlib.md5(raw.encode()).hexdigest()[:12]


# ─── Pipeline ─────────────────────────────────────────────────────────────────

def process_file(txt_path: Path, output_root: Path, use_llm: bool = True) -> list[dict]:
    """แปลง 1 ไฟล์ .txt → list of chunk dicts"""
    blocks = parse_file(txt_path)
    if not blocks:
        return []

    raw_meta     = blocks[0]["raw_meta"]
    source_file  = raw_meta.get("source_file", str(txt_path.relative_to(output_root)))
    source_folder= raw_meta.get("source_folder", str(txt_path.parent.relative_to(output_root)))
    file_type    = raw_meta.get("file_type", "unknown")
    total_pages  = blocks[-1]["total_pages"] if blocks else 0

    # ดึง document-level title จาก H1 แรกของไฟล์
    doc_title = ""
    for b in blocks:
        h1_match = re.search(r"^# (.+)", b["content"], re.MULTILINE)
        if h1_match:
            doc_title = h1_match.group(1).strip()
            break

    chunks_raw = build_chunks(blocks)
    result     = []

    # ── LLM title extraction (1 call ต่อ 1 ไฟล์ แทน N calls) ──────────────────
    if use_llm and chunks_raw:
        full_texts = [c["overlap_prefix"] + c["content"] for c in chunks_raw]
        # แบ่งส่ง batch ละ 20 chunks ป้องกัน prompt ยาวเกิน
        all_titles: list[str] = []
        TITLE_BATCH = 20
        for i in range(0, len(full_texts), TITLE_BATCH):
            batch_texts = full_texts[i: i + TITLE_BATCH]
            titles = extract_titles_batch(batch_texts)
            all_titles.extend(titles)
            if i + TITLE_BATCH < len(full_texts):
                time.sleep(API_DELAY)
    else:
        all_titles = []

    for idx, c in enumerate(chunks_raw):
        full_text    = c["overlap_prefix"] + c["content"]
        page_start   = c["page_num"]
        page_end     = c.get("page_end", page_start)
        page_range   = f"{page_start}" if page_start == page_end else f"{page_start}-{page_end}"
        split_index  = c.get("split_index", 0)
        split_total  = c.get("split_total", 1)
        chunk_id     = make_chunk_id(source_file, page_start, split_index)

        # สกัด section heading ที่ใกล้ที่สุดใน chunk นี้
        heading_match = HEADING_RE.search(c["content"])
        section_heading = heading_match.group(0).lstrip("#").strip() if heading_match else ""

        # LLM title extraction
        if use_llm and all_titles:
            title = all_titles[idx] if idx < len(all_titles) else "ไม่ระบุหัวข้อ"
        else:
            title = section_heading or doc_title or "ไม่ระบุหัวข้อ"

        chunk_dict = {
            "chunk_id": chunk_id,
            "text": full_text,
            "metadata": {
                # ── ที่ผู้ใช้ขอ ──────────────────────────────
                "txt_path":       str(txt_path),           # 1. path ของไฟล์ .txt
                "page_range":     page_range,              # 2. เลขหน้า
                "title":          title,                   # 3. title จาก LLM
                # ── เพิ่มเติมเพื่อ retrieval ──────────────────
                "source_file":    source_file,             # relative path ของ source
                "source_folder":  source_folder,           # โฟลเดอร์หมวดหมู่
                "file_type":      file_type,               # pdf / jpg
                "doc_title":      doc_title,               # H1 แรกของเอกสาร
                "section_heading":section_heading,         # heading ที่ใกล้สุดใน chunk
                "total_pages":    total_pages,             # จำนวนหน้าทั้งหมด
                "chunk_index":    idx,                     # ลำดับ chunk ในเอกสาร
                "total_chunks":   len(chunks_raw),         # chunk ทั้งหมดในเอกสาร
                "split_index":    split_index,             # ลำดับ sub-split ภายในหน้า
                "split_total":    split_total,             # จำนวน sub-split ทั้งหมดของหน้านี้
                "has_overlap":    bool(c["overlap_prefix"]),  # มี overlap prefix ไหม
                "char_count":     len(full_text),          # ขนาด chunk
                "extraction_note":c.get("note", ""),       # หมายเหตุการสกัดจาก Gemini
            },
        }
        result.append(chunk_dict)

    return result


def run_chunking(
    output_root: Path,
    chunks_file: Path,
    use_llm: bool = True,
    overwrite: bool = False,
):
    txt_files = sorted(output_root.rglob("*.txt"))
    if not txt_files:
        print(f"❌ ไม่พบ .txt ใน {output_root}")
        return

    # ถ้ามีไฟล์เก่า load chunk_id ที่ทำแล้วเพื่อ skip
    done_ids: set[str] = set()
    if chunks_file.exists() and not overwrite:
        with open(chunks_file, encoding="utf-8") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    done_ids.add(obj.get("chunk_id", ""))
                except Exception:
                    pass

    print(f"\n🚀 ประมวลผล {len(txt_files)} ไฟล์ → {chunks_file}")
    print(f"   LLM title extraction: {'เปิด' if use_llm else 'ปิด (ใช้ heading แทน)'}\n")

    total_chunks = 0
    mode = "w" if overwrite else "a"

    with open(chunks_file, mode, encoding="utf-8") as out:
        for txt_path in tqdm(txt_files, desc="ไฟล์", unit="ไฟล์"):
            chunks = process_file(txt_path, output_root, use_llm=use_llm)
            written = 0
            for c in chunks:
                if c["chunk_id"] in done_ids:
                    continue
                out.write(json.dumps(c, ensure_ascii=False) + "\n")
                done_ids.add(c["chunk_id"])
                written += 1
            total_chunks += written
            tqdm.write(f"  ✅ {txt_path.name} → {written} chunks")

    print(f"\n✅ รวม {total_chunks} chunks บันทึกแล้ว → {chunks_file}")


# ─── Entry point ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="แปลง .txt output → chunks.jsonl พร้อม metadata"
    )
    parser.add_argument("--input",  "-i", type=Path, default=OUTPUT_ROOT,
                        help=f"โฟลเดอร์ output (default: {OUTPUT_ROOT})")
    parser.add_argument("--output", "-o", type=Path, default=CHUNKS_FILE,
                        help=f"ไฟล์ chunks.jsonl (default: {CHUNKS_FILE})")
    parser.add_argument("--no-llm", action="store_true",
                        help="ปิด LLM title extraction (ใช้ heading แทน เร็วกว่า)")
    parser.add_argument("--overwrite", action="store_true",
                        help="เขียนทับไฟล์เดิม (default: append ข้าม chunk ที่มีแล้ว)")
    args = parser.parse_args()

    run_chunking(
        output_root = args.input,
        chunks_file = args.output,
        use_llm     = not args.no_llm,
        overwrite   = args.overwrite,
    )


if __name__ == "__main__":
    main()
