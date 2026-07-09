import re
import json
import os

INPUT_FILE = "/home/search/Thoughtmind/ThaiSook/คู่มือรายการบริการสิทธิสวัสดิการเพื่อการตรวจสอบสิทธิและสวัสดิการ.txt"
OUTPUT_FILE = "/home/search/Thoughtmind/ThaiSook/new/chunks.jsonl"

# บริการบางรายการยาวเป็นสิบๆ หน้า (พบสูงสุด ~92,000 ตัวอักษร / ~100 หน้า) ถ้าไม่ตัดย่อย
# จะทำให้ reranker (CPU, O(n^2) attention) ช้ามาก และดัน context ของ LLM จนเกิน token budget
# เลยตัดเนื้อหาที่ยาวเกิน MAX_CHUNK_CHARS ออกเป็น sub-chunk ตามขอบเขตย่อหน้า
MAX_CHUNK_CHARS = 2000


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

def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        raw_text = f.read()

    # ลบส่วน [VISUAL DESCRIPTION: ...] และ [QR CODE CONTENT: ...]
    raw_text = re.sub(r'\[VISUAL DESCRIPTION:.*?\]', '', raw_text, flags=re.DOTALL)
    raw_text = re.sub(r'\[QR CODE CONTENT:.*?\]', '', raw_text, flags=re.DOTALL)
    
    lines = raw_text.split('\n')
    
    services = {}
    current_key = None
    current_page = "1"
    
    # regex จับ "1.1 ชื่อบริการ" (เอาเฉพาะหัวข้อหลัก 1.x ถึง 6.x)
    service_pattern = re.compile(r'^([1-6]\.\d{1,2})\s+(.+)$')
    page_pattern = re.compile(r'^\[\s*PAGE\s+(\d+)\s*\]$')
    
    # Dictionary บอกชื่อกรมจากตัวเลขนำหน้า
    dept_map = {
        "1": "สำนักงานปลัดกระทรวงการพัฒนาสังคมและความมั่นคงของมนุษย์ (สป.พม.)",
        "2": "กรมพัฒนาสังคมและสวัสดิการ",
        "3": "กรมกิจการเด็กและเยาวชน",
        "4": "กรมกิจการสตรีและสถาบันครอบครัว",
        "5": "กรมส่งเสริมและพัฒนาคุณภาพชีวิตคนพิการ",
        "6": "กรมกิจการผู้สูงอายุ",
    }
    
    for line in lines:
        stripped = line.strip()
        
        # ค้นหาเลขหน้า
        page_match = page_pattern.match(stripped)
        if page_match:
            current_page = page_match.group(1)
            continue
            
        # ข้ามเส้นคั่น
        if stripped.startswith("======") or stripped == "***":
            continue
            
        # เช็คหัวข้อบริการ
        match = service_pattern.match(stripped)
        if match:
            # ตรวจสอบว่าเป็นหัวข้อบริการหลักหรือไม่ หรือแค่ข้อความย่อยในเนื้อหา
            # หัวข้อหลักส่วนใหญ่จะไม่มีคำว่า "ช่วยเหลือ" นำหน้าทันทีแบบแปลกๆ
            # แต่อนุโลมให้ดึงมาเป็น key ไปเลย
            header_num = match.group(1)
            header_text = match.group(2).strip()
            key = f"{header_num} {header_text}"
            
            # ถ้าเป็นหัวข้อใหม่ เปิด list เก็บข้อมูล
            if key not in services:
                dept_code = header_num.split('.')[0]
                services[key] = {
                    "department": dept_map.get(dept_code, "กระทรวง พม."),
                    "service_name": key,
                    "pages": set(),
                    "content": []
                }
            
            current_key = key
            services[current_key]["pages"].add(current_page)
            # ไม่เอาบรรทัดหัวข้อซ้ำๆ ไปใส่ใน content อีก เพื่อลดความซ้ำซ้อน
            continue
            
        # ถ้ามีเนื้อหา แล้วอยู่ในโครงการใดโครงการหนึ่ง
        if current_key and stripped:
            services[current_key]["content"].append((current_page, stripped))
            services[current_key]["pages"].add(current_page)

    # ----------------------------------------------------
    # เขียนลงไฟล์ JSONL
    # ----------------------------------------------------
    total_written = 0
    with open(OUTPUT_FILE, "w", encoding="utf-8") as out:
        for key, data in services.items():
            content_text = "\n".join(line for _, line in data["content"])

            # ข้ามพวกที่เป็นแค่หัวข้อย่อยผิดๆ (เนื้อหาน้อยกว่า 50 ตัวอักษร)
            if len(content_text) < 50:
                continue

            base_chunk_id = key.split(" ")[0]
            header = f"[กรม]: {data['department']}\n[ชื่อบริการ]: {data['service_name']}\n\nเนื้อหา:\n"

            # เนื้อหายาวเกิน MAX_CHUNK_CHARS → แบ่งเป็น sub-chunk ตามขอบเขตบรรทัด
            groups = _split_content_lines(data["content"], MAX_CHUNK_CHARS)
            multi = len(groups) > 1

            for idx, group in enumerate(groups, start=1):
                group_text = "\n".join(line for _, line in group)
                group_pages = sorted({p for p, _ in group}, key=lambda x: int(x))
                page_str = f"{group_pages[0]}-{group_pages[-1]}" if len(group_pages) > 1 else group_pages[0]

                chunk_body = header + group_text
                doc = {
                    "chunk_id": f"{base_chunk_id}-{idx}" if multi else base_chunk_id,
                    "text": chunk_body,
                    "metadata": {
                        "source": "คู่มือรายการบริการสิทธิสวัสดิการเพื่อการตรวจสอบสิทธิและสวัสดิการ",
                        "department": data['department'],
                        "page_range": page_str
                    }
                }
                out.write(json.dumps(doc, ensure_ascii=False) + "\n")
                total_written += 1
            
    print(f"Extraction Completed. Extracted {total_written} services.")

if __name__ == "__main__":
    main()
