#!/usr/bin/env python3
"""
embed.py
────────
รับ chunks.jsonl → สร้าง dense vector (BGE-M3) + BM25 sparse index
บันทึกเป็น vectors.jsonl (1 บรรทัด = 1 chunk + vectors ครบชุด)

Output format (vectors.jsonl):
{
  "chunk_id":    "abc123",
  "text":        "...",
  "metadata":    {...},
  "dense_vector": [0.12, -0.34, ...],   # 1024-dim float32 จาก BGE-M3
  "sparse_vector": {"token": weight, ...}  # BM25 sparse weights
}

การใช้งาน:
  python3 embed.py                       # รันทั้งหมด
  python3 embed.py --batch-size 16       # ปรับ batch size ตาม VRAM
  python3 embed.py --no-sparse           # ข้าม BM25 (เร็วกว่า)
  python3 embed.py --overwrite           # เขียนทับทั้งหมด
"""

import json
import argparse
import re
from pathlib import Path
from typing import Generator

from tqdm import tqdm

# ─── Config ───────────────────────────────────────────────────────────────────
CHUNKS_FILE  = Path(__file__).parent / "chunks.jsonl"
VECTORS_FILE = Path(__file__).parent / "vectors.jsonl"

BGE_MODEL_NAME = "BAAI/bge-m3"
BATCH_SIZE     = 8      # ปรับตาม RAM/VRAM ที่มี (CPU: 4-8, GPU: 16-32)
MAX_SEQ_LEN    = 512    # BGE-M3 รองรับสูงสุด 8192 แต่ 512 เพียงพอสำหรับ chunk ขนาดนี้
# ──────────────────────────────────────────────────────────────────────────────


# ─── Text Tokenizer สำหรับ BM25 ───────────────────────────────────────────────

# รายการ stopwords ภาษาไทยที่ไม่มีประโยชน์ต่อการ retrieve
THAI_STOPWORDS = {
    "และ", "หรือ", "ใน", "ของ", "ที่", "การ", "ให้", "มี", "เป็น", "ได้", "แก่",
    "ตาม", "โดย", "แห่ง", "ว่า", "จาก", "ต้อง", "นั้น", "ซึ่ง", "เพื่อ", "กับ",
    "แต่", "กรณี", "อาจ", "เมื่อ", "ไม่", "ทั้ง", "ด้วย", "อยู่", "จะ", "นี้",
    "ดัง", "ต่อ", "ไป", "มา", "ไว้", "รับ", "ใช้", "อัน", "หาก", "เช่น",
    "คือ", "รวม", "ถือ", "พร้อม", "ทุก", "เพียง", "เพราะ", "ทำ", "เฉพาะ",
}


def tokenize_thai(text: str) -> list[str]:
    """
    Tokenizer อย่างง่ายสำหรับ BM25 (ไม่ต้องการ word segmenter)
    - ตัดด้วย whitespace + เครื่องหมายวรรคตอน
    - กรอง stopwords และ token สั้นมาก
    - keep เลขอารบิก, เลขไทย, ตัวอักษรไทย/อังกฤษ
    """
    text = text.lower()
    # แทน HTML comment ด้วย space
    text = re.sub(r"<!--.*?-->", " ", text)
    # ตัดเครื่องหมายพิเศษออก คงไว้แค่ตัวอักษร ตัวเลข ช่องว่าง
    text = re.sub(r"[^\u0E00-\u0E7Fa-z0-9\s]", " ", text)
    tokens = text.split()
    # กรอง stopwords และ token สั้น (< 2 ตัวอักษรยกเว้นตัวเลข)
    tokens = [
        t for t in tokens
        if t not in THAI_STOPWORDS
        and (len(t) >= 2 or t.isdigit())
    ]
    return tokens


# ─── Dense Embedding (BGE-M3) ─────────────────────────────────────────────────

def load_bge_model(model_name: str = BGE_MODEL_NAME):
    """โหลด BGE-M3 model (download อัตโนมัติครั้งแรก ~2GB)"""
    from sentence_transformers import SentenceTransformer
    print(f"⏳ กำลังโหลดโมเดล {model_name} ...")
    model = SentenceTransformer(model_name, trust_remote_code=True)
    print(f"✅ โหลดโมเดลสำเร็จ")
    return model


def embed_batch(model, texts: list[str], max_seq_len: int = MAX_SEQ_LEN) -> list[list[float]]:
    """
    Encode texts → dense vectors (normalize=True สำหรับ cosine similarity)
    """
    model.max_seq_length = max_seq_len
    vectors = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False,
        batch_size=len(texts),
    )
    return [v.tolist() for v in vectors]


# ─── BM25 Sparse Index ────────────────────────────────────────────────────────

def build_bm25_sparse_vectors(all_chunks: list[dict]) -> list[dict[str, float]]:
    """
    สร้าง BM25 sparse vector สำหรับแต่ละ chunk
    คืนค่า list ของ dict {token: bm25_score} สำหรับทุก chunk
    """
    from rank_bm25 import BM25Okapi

    print("⏳ สร้าง BM25 index จาก corpus ทั้งหมด...")
    tokenized_corpus = [tokenize_thai(c["text"]) for c in all_chunks]

    # กรองออก chunk ที่ tokenize แล้วไม่มี token เลย
    non_empty = [t for t in tokenized_corpus if t]
    if not non_empty:
        return [{} for _ in all_chunks]

    bm25 = BM25Okapi(tokenized_corpus)

    sparse_vectors = []
    for i, tokens in enumerate(tokenized_corpus):
        if not tokens:
            sparse_vectors.append({})
            continue
        # คำนวณ BM25 score ของแต่ละ token ใน chunk นั้นต่อ corpus
        token_scores: dict[str, float] = {}
        for token in set(tokens):
            # ใช้ get_scores กับ query=[token] → ได้ score ของทุก doc
            # แล้วเอาค่าของ doc ที่ i มา
            scores = bm25.get_scores([token])
            score = float(scores[i])
            if score > 0:
                token_scores[token] = round(score, 6)
        sparse_vectors.append(token_scores)

    print(f"✅ BM25 index สร้างแล้ว — vocab size: {len(bm25.idf):,} tokens")
    return sparse_vectors


# ─── I/O Helpers ─────────────────────────────────────────────────────────────

def load_chunks(chunks_file: Path) -> list[dict]:
    chunks = []
    with open(chunks_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


def load_done_ids(vectors_file: Path) -> set[str]:
    done = set()
    if not vectors_file.exists():
        return done
    with open(vectors_file, encoding="utf-8") as f:
        for line in f:
            try:
                done.add(json.loads(line)["chunk_id"])
            except Exception:
                pass
    return done


def iter_batches(items: list, batch_size: int) -> Generator[list, None, None]:
    for i in range(0, len(items), batch_size):
        yield items[i: i + batch_size]


# ─── Pipeline ─────────────────────────────────────────────────────────────────

def run_embedding(
    chunks_file: Path,
    vectors_file: Path,
    batch_size: int = BATCH_SIZE,
    use_sparse: bool = True,
    overwrite: bool = False,
):
    # Load chunks
    all_chunks = load_chunks(chunks_file)
    if not all_chunks:
        print(f"❌ ไม่พบ chunk ใน {chunks_file}")
        return

    # Skip chunks ที่ทำแล้ว
    done_ids = set() if overwrite else load_done_ids(vectors_file)
    pending  = [c for c in all_chunks if c["chunk_id"] not in done_ids]

    print(f"\n🚀 BGE-M3 Embedding Pipeline")
    print(f"   Total chunks : {len(all_chunks):,}")
    print(f"   Done already : {len(done_ids):,}")
    print(f"   To process   : {len(pending):,}")
    print(f"   Sparse (BM25): {'เปิด' if use_sparse else 'ปิด'}\n")

    if not pending:
        print("✅ ทุก chunk ทำแล้ว ไม่ต้องทำซ้ำ")
        return

    # Load BGE-M3
    model = load_bge_model()

    # สร้าง BM25 จาก corpus ทั้งหมด (รวม done แล้ว เพื่อให้ IDF ถูกต้อง)
    sparse_map: dict[str, dict[str, float]] = {}
    if use_sparse:
        all_sparse = build_bm25_sparse_vectors(all_chunks)
        sparse_map = {c["chunk_id"]: sv for c, sv in zip(all_chunks, all_sparse)}

    # Embed และบันทึก
    mode = "w" if overwrite else "a"
    written = 0

    with open(vectors_file, mode, encoding="utf-8") as out:
        batches = list(iter_batches(pending, batch_size))
        for batch in tqdm(batches, desc="Embedding", unit="batch"):
            texts   = [c["text"] for c in batch]
            vectors = embed_batch(model, texts)

            for chunk, dense_vec in zip(batch, vectors):
                cid = chunk["chunk_id"]
                record = {
                    "chunk_id":      cid,
                    "text":          chunk["text"],
                    "metadata":      chunk["metadata"],
                    "dense_vector":  dense_vec,
                    "sparse_vector": sparse_map.get(cid, {}),
                }
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                written += 1

    print(f"\n✅ บันทึกแล้ว {written:,} records → {vectors_file}")
    print(f"   Dense dim  : 1024 (BGE-M3)")
    print(f"   Sparse     : BM25 Okapi (ภาษาไทย tokenizer)")


# ─── Summary helper ───────────────────────────────────────────────────────────

def print_summary(vectors_file: Path):
    """แสดงสรุปสถิติของ vectors.jsonl"""
    records = []
    with open(vectors_file, encoding="utf-8") as f:
        for line in f:
            try:
                records.append(json.loads(line))
            except Exception:
                pass

    if not records:
        return

    dense_dims  = len(records[0].get("dense_vector", []))
    sparse_lens = [len(r.get("sparse_vector", {})) for r in records]
    char_counts = [r["metadata"].get("char_count", 0) for r in records]
    folders     = {}
    for r in records:
        f = r["metadata"].get("source_folder", "?")
        folders[f] = folders.get(f, 0) + 1

    print(f"\n{'='*55}")
    print(f" 📊 สรุป vectors.jsonl")
    print(f"{'='*55}")
    print(f"  Total records  : {len(records):,}")
    print(f"  Dense dim      : {dense_dims}")
    print(f"  Sparse avg tok : {sum(sparse_lens)//len(sparse_lens):,}")
    print(f"  Chunk avg chars: {sum(char_counts)//len(char_counts):,}")
    print(f"\n  Chunks ต่อโฟลเดอร์:")
    for folder, count in sorted(folders.items(), key=lambda x: -x[1]):
        short = folder.split("/")[-1] if "/" in folder else folder
        print(f"    {count:3d}  {short}")
    print(f"{'='*55}")


# ─── Entry point ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Embed chunks.jsonl → vectors.jsonl ด้วย BGE-M3 + BM25"
    )
    parser.add_argument("--input",  "-i", type=Path, default=CHUNKS_FILE,
                        help=f"ไฟล์ chunks.jsonl (default: {CHUNKS_FILE})")
    parser.add_argument("--output", "-o", type=Path, default=VECTORS_FILE,
                        help=f"ไฟล์ vectors.jsonl (default: {VECTORS_FILE})")
    parser.add_argument("--batch-size", "-b", type=int, default=BATCH_SIZE,
                        help=f"Batch size สำหรับ embedding (default: {BATCH_SIZE})")
    parser.add_argument("--no-sparse", action="store_true",
                        help="ข้าม BM25 sparse vector")
    parser.add_argument("--overwrite", action="store_true",
                        help="เขียนทับไฟล์เดิม")
    parser.add_argument("--summary", action="store_true",
                        help="แสดงสรุปสถิติจาก vectors.jsonl ที่มีอยู่")
    args = parser.parse_args()

    if args.summary:
        print_summary(args.output)
        return

    run_embedding(
        chunks_file  = args.input,
        vectors_file = args.output,
        batch_size   = args.batch_size,
        use_sparse   = not args.no_sparse,
        overwrite    = args.overwrite,
    )


if __name__ == "__main__":
    main()
