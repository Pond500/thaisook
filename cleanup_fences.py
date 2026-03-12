#!/usr/bin/env python3
"""
cleanup_fences.py
ลบ Markdown code fence (``` / ````plaintext) ออกจากไฟล์ output ที่แปลงแล้ว
รันครั้งเดียวหลังจาก pipeline เสร็จ
"""

import re
import sys
from pathlib import Path

OUTPUT_ROOT = Path(__file__).parent / "output"


def strip_code_fences(text: str) -> str:
    # ลบ ````plaintext หรือ ```plaintext ที่ขึ้นต้นบรรทัด
    text = re.sub(r"^`{3,}(?:plaintext|markdown|text)?\s*\n", "", text, flags=re.MULTILINE)
    # ลบ ```` หรือ ``` ที่ปิดบล็อกท้ายบรรทัด (ทั้งท้ายไฟล์และกลางไฟล์)
    text = re.sub(r"\n`{3,}\s*$", "", text, flags=re.MULTILINE)
    # ลบ ``` โดดๆ ที่ขึ้นต้นบรรทัด
    text = re.sub(r"^```\s*\n", "", text, flags=re.MULTILINE)
    text = re.sub(r"\n```\s*$", "\n", text, flags=re.MULTILINE)
    # ลบ ``` ที่ติดท้ายบรรทัดเนื้อหา (inline closing fence)
    text = re.sub(r"`{3,}\s*$", "", text, flags=re.MULTILINE)
    return text.strip() + "\n"


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else OUTPUT_ROOT
    files = sorted(root.rglob("*.txt"))

    if not files:
        print(f"ไม่พบไฟล์ .txt ใน {root}")
        return

    fixed = 0
    for fp in files:
        original = fp.read_text(encoding="utf-8")
        cleaned  = strip_code_fences(original)
        if cleaned != original:
            fp.write_text(cleaned, encoding="utf-8")
            print(f"  ✅ แก้ไขแล้ว: {fp.relative_to(root.parent)}")
            fixed += 1
        else:
            print(f"  ─  ไม่มีการเปลี่ยนแปลง: {fp.name}")

    print(f"\n✅ แก้ไขทั้งหมด {fixed}/{len(files)} ไฟล์")


if __name__ == "__main__":
    main()
