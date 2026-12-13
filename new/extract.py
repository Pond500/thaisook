"""
extract.py — แยกคู่มือรายการบริการสิทธิสวัสดิการ (.txt) เป็น chunk ต่อบริการ → new/chunks.jsonl

การหาหัวข้อบริการ:
  ในไฟล์มีบรรทัดที่ขึ้นต้นด้วยเลขแบบ "X.Y" ปนกันหลายแบบ ทั้งหัวข้อบริการจริง
  (บางบรรทัดมี ###, ** หรือจุดท้ายเลข เช่น "### 6.2. ...") และรายการย่อยในเนื้อหา
  (เช่น "1.1 บัตรประจำตัวประชาชน", "4.1 กรณีจัดประชุม ...") ซึ่งใช้รูปแบบเลขเดียวกัน
  สารบัญใน OCR ก็เสีย ใช้อ้างอิงไม่ได้

  วิธีที่ใช้: เก็บทุกบรรทัดที่ "ดูเหมือน" หัวข้อเป็น candidate แล้วเลือกลำดับย่อยที่ยาวที่สุด
  (DP) ซึ่งเลขเดินตามลำดับบริการจริงเท่านั้น คือ ซ้ำหัวข้อเดิม (หัวกระดาษแต่ละหน้า),
  ไปหัวข้อถัดไปในกรมเดียวกัน (X.Y → X.Y+1) หรือขึ้นกรมใหม่ (X.* → X+1.1)
  รายการย่อยที่เลขถอยหลังหรือกระโดดจะไม่อยู่ในลำดับนี้ และถูกเก็บเป็นเนื้อหาตามปกติ
"""
import re
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE_NAME = "คู่มือรายการบริการสิทธิสวัสดิการเพื่อการตรวจสอบสิทธิและสวัสดิการ"
INPUT_FILE = ROOT / f"{SOURCE_NAME}.txt"
OUTPUT_FILE = Path(__file__).resolve().parent / "chunks.jsonl"

# บริการบางรายการยาวหลายสิบหน้า ถ้าไม่ตัดย่อย reranker (CPU) จะช้ามาก
# และ context ของ LLM จะเกิน token budget → ตัดเป็น sub-chunk ตามขอบเขตบรรทัด
MAX_CHUNK_CHARS = 2000
MIN_CONTENT_CHARS = 50

DEPT_MAP = {
    1: "สำนักงานปลัดกระทรวงการพัฒนาสังคมและความมั่นคงของมนุษย์ (สป.พม.)",
    2: "กรมพัฒนาสังคมและสวัสดิการ",
    3: "กรมกิจการเด็กและเยาวชน",
    4: "กรมกิจการสตรีและสถาบันครอบครัว",
    5: "กรมส่งเสริมและพัฒนาคุณภาพชีวิตคนพิการ",
    6: "กรมกิจการผู้สูงอายุ",
    7: "สถาบันพัฒนาองค์กรชุมชน (องค์การมหาชน)",
    8: "การเคหะแห่งชาติ",
    9: "สำนักงานธนานุเคราะห์",
}

# หัวข้อที่เป็นไปได้: ไม่ย่อหน้า, อาจมี ### หรือ ** นำหน้า, เลข X.Y (อาจมี \ หรือจุดท้าย)
HEADING_RE = re.compile(r"^(?:#{1,6}\s*|\*\*\s*)?([1-9])\\?\.(\d{1,2})\.?\s+(.+?)\s*(?:\*\*)?\s*$")
PAGE_RE = re.compile(r"^\[\s*PAGE\s+(\d+)\s*\]$")
# เนื้อหาหลังบรรทัดนี้เป็นภาคผนวก (TPMAP ฯลฯ) ไม่ใช่บริการ → ตัดทิ้ง
APPENDIX_MARKER = "ภาคผนวก"


def _split_content_lines(lines_with_pages: list[tuple[str, str]], max_chars: int) -> list[list[tuple[str, str]]]:
    """แบ่ง (page, line) ตามขอบเขตบรรทัด ให้แต่ละ sub-chunk ไม่เกิน max_chars ตัวอักษร"""
    groups: list[list[tuple[str, str]]] = []
    current: list[tuple[str, str]] = []
    current_len = 0
    for page, line in lines_with_pages:
        line_len = len(line) + 1  # +1 สำหรับ \n ตอน join
        if current and current_len + line_len > max_chars:
            groups.append(current)
            current = []
            current_len = 0
        current.append((page, line))
        current_len += line_len
    if current:
        groups.append(current)
    return groups


def _can_follow(prev: tuple[int, int] | None, cur: tuple[int, int]) -> bool:
    if prev is None:
        return cur == (1, 1)
    (pm, pn), (cm, cn) = prev, cur
    return (cm == pm and cn in (pn, pn + 1)) or (cm == pm + 1 and cn == 1)


def _select_headings(candidates: list[tuple[int, tuple[int, int]]]) -> set[int]:
    """เลือก candidate ที่เป็นลำดับหัวข้อบริการยาวที่สุด คืน set ของ line index"""
    n = len(candidates)
    best = [0] * n
    back = [-1] * n
    for i, (_, num) in enumerate(candidates):
        if _can_follow(None, num):
            best[i] = 1
        for j in range(i):
            if best[j] and best[j] + 1 > best[i] and _can_follow(candidates[j][1], num):
                best[i], back[i] = best[j] + 1, j
    if not n or not max(best):
        return set()
    i = max(range(n), key=lambda k: best[k])
    chosen = set()
    while i != -1:
        chosen.add(candidates[i][0])
        i = back[i]
    return chosen


def main():
    raw_text = INPUT_FILE.read_text(encoding="utf-8")

    # ลบส่วน [VISUAL DESCRIPTION: ...] และ [QR CODE CONTENT: ...]
    raw_text = re.sub(r"\[VISUAL DESCRIPTION:.*?\]", "", raw_text, flags=re.DOTALL)
    raw_text = re.sub(r"\[QR CODE CONTENT:.*?\]", "", raw_text, flags=re.DOTALL)
    lines = raw_text.split("\n")
    if APPENDIX_MARKER in lines:
        lines = lines[: lines.index(APPENDIX_MARKER)]

    # ── รอบที่ 1: หา candidate หัวข้อ แล้วเลือกลำดับที่ถูกต้อง ──
    candidates: list[tuple[int, tuple[int, int]]] = []
    for idx, line in enumerate(lines):
        if line[:1].isspace():  # บรรทัดย่อหน้า = รายการย่อย ไม่ใช่หัวข้อ
            continue
        m = HEADING_RE.match(line.rstrip())
        # "**3.1 ข้อย่อย** รายละเอียด..." = รายการย่อยตัวหนา ไม่ใช่หัวข้อ
        if m and "**" not in m.group(3):
            candidates.append((idx, (int(m.group(1)), int(m.group(2)))))
    heading_lines = _select_headings(candidates)

    # ── รอบที่ 2: เก็บเนื้อหาตามหัวข้อที่เลือก ──
    services: dict[str, dict] = {}
    current_id = None
    current_page = "1"
    for idx, line in enumerate(lines):
        stripped = line.strip()

        page_match = PAGE_RE.match(stripped)
        if page_match:
            current_page = page_match.group(1)
            continue
        if stripped.startswith("======") or stripped == "***":
            continue

        if idx in heading_lines:
            m = HEADING_RE.match(line.rstrip())
            major, minor = int(m.group(1)), int(m.group(2))
            current_id = f"{major}.{minor}"
            if current_id not in services:
                name = m.group(3).replace("**", "").strip()
                services[current_id] = {
                    "department": DEPT_MAP[major],
                    "service_name": f"{current_id} {name}",
                    "content": [],
                }
            # หัวข้อซ้ำ (หัวกระดาษ) ไม่ใส่ลงเนื้อหา
            continue

        if current_id and stripped:
            services[current_id]["content"].append((current_page, stripped))

    # ── เขียน JSONL ──
    total_written = 0
    with open(OUTPUT_FILE, "w", encoding="utf-8") as out:
        for service_id, data in services.items():
            content_text = "\n".join(line for _, line in data["content"])
            if len(content_text) < MIN_CONTENT_CHARS:
                continue

            header = f"[กรม]: {data['department']}\n[ชื่อบริการ]: {data['service_name']}\n\nเนื้อหา:\n"
            groups = _split_content_lines(data["content"], MAX_CHUNK_CHARS)
            multi = len(groups) > 1

            for part, group in enumerate(groups, start=1):
                group_text = "\n".join(line for _, line in group)
                group_pages = sorted({p for p, _ in group}, key=int)
                page_str = f"{group_pages[0]}-{group_pages[-1]}" if len(group_pages) > 1 else group_pages[0]

                doc = {
                    "chunk_id": f"manual-{service_id}-{part}" if multi else f"manual-{service_id}",
                    "text": header + group_text,
                    "metadata": {
                        "source": SOURCE_NAME,
                        "doc_title": SOURCE_NAME,
                        "department": data["department"],
                        "service_id": service_id,
                        "title": data["service_name"],
                        "page_range": page_str,
                        "split_index": part,
                        "split_total": len(groups),
                    },
                }
                out.write(json.dumps(doc, ensure_ascii=False) + "\n")
                total_written += 1

    print(f"Extraction completed: {len(services)} services → {total_written} chunks → {OUTPUT_FILE}")
    for sid, data in services.items():
        print(f"  {data['service_name'][:70]}")


if __name__ == "__main__":
    main()
