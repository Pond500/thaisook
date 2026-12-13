#!/usr/bin/env python3
"""
merge_index.py — รวม vectors หลายชุดเป็น vectors.jsonl ที่ RAG API โหลด

แหล่งข้อมูล (ค่า default):
  vectors_pdf.jsonl   ← PDF/รูปเรื่องผู้สูงอายุใน data/ (convert.py → chunk.py → embed.py -o vectors_pdf.jsonl)
  new/vectors.jsonl   ← คู่มือรายการบริการ พม. (new/extract.py → new/embed.py)

การใช้งาน:
  python3 merge_index.py                         # รวม default → vectors.jsonl
  python3 merge_index.py a.jsonl b.jsonl -o out.jsonl

หลังรวมเสร็จต้อง restart API (./stop.sh && ./start.sh) เพราะ index โหลดครั้งเดียวตอน startup
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_INPUTS = [ROOT / "vectors_pdf.jsonl", ROOT / "new" / "vectors.jsonl"]
DEFAULT_OUTPUT = ROOT / "vectors.jsonl"


def main():
    parser = argparse.ArgumentParser(description="รวม vectors.jsonl หลายชุดเป็น index เดียว")
    parser.add_argument("inputs", nargs="*", type=Path, default=DEFAULT_INPUTS)
    parser.add_argument("--output", "-o", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    seen: set[str] = set()
    dim = None
    records = []
    for path in args.inputs:
        count = 0
        with open(path, encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                if not line.strip():
                    continue
                rec = json.loads(line)
                cid = rec["chunk_id"]
                if cid in seen:
                    raise SystemExit(f"❌ chunk_id ซ้ำ: {cid} ({path}:{line_no})")
                vec_dim = len(rec["dense_vector"])
                if dim is None:
                    dim = vec_dim
                elif vec_dim != dim:
                    raise SystemExit(f"❌ dense_vector ขนาดไม่ตรง ({vec_dim} ≠ {dim}) ที่ {path}:{line_no}")
                seen.add(cid)
                records.append(line if line.endswith("\n") else line + "\n")
                count += 1
        print(f"  {count:5d} records ← {path}")

    tmp = args.output.with_suffix(".jsonl.tmp")
    tmp.write_text("".join(records), encoding="utf-8")
    tmp.replace(args.output)
    print(f"✅ รวม {len(records)} records (dim={dim}) → {args.output}")


if __name__ == "__main__":
    main()
