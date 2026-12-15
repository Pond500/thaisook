"""
retriever.py — Hybrid retrieval pipeline
  1. Load vectors.jsonl → in-memory index (dense numpy array + BM25)
  2. Dense search (cosine similarity, top-K)
  3. Sparse search (BM25, top-K)
  4. RRF fusion → top_k_rrf
  5. BGE-Reranker-v2-m3 → score → filter by threshold → top_k_final
"""
from __future__ import annotations

import json
import re
import logging
from pathlib import Path
from typing import Any

import numpy as np
from pythainlp.tokenize import word_tokenize
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder

from .config import (
    VECTORS_FILE,
    EXCLUDED_SOURCES_FILE,
    EMBED_MODEL,
    RERANKER_MODEL,
    TOP_K_DENSE,
    TOP_K_SPARSE,
    TOP_K_RRF,
    TOP_K_FINAL,
    RRF_K,
    RERANK_THRESHOLD,
)

logger = logging.getLogger(__name__)

# ─── Thai tokenizer สำหรับ BM25 ──────────────────────────────────────────────
# ภาษาไทยไม่เว้นวรรคระหว่างคำ ถ้า split ด้วยช่องว่าง ทั้งประโยคจะกลายเป็น token เดียว
# และ BM25 จะไม่ match อะไรเลย → ใช้ pythainlp (newmm) ตัดคำ
# หมายเหตุ: BM25 index สร้างจาก text ตอนโหลด ไม่ได้ใช้ sparse_vector ใน vectors.jsonl

_STOPWORDS = {
    "และ","ของ","ใน","ที่","ได้","ให้","มี","เป็น","การ","จาก","แต่","โดย",
    "ว่า","หรือ","กับ","ก็","แล้ว","ด้วย","ไป","มา","ซึ่ง","จะ","ถ้า","แห่ง",
    "ต้อง","นั้น","นี้","อยู่","เพื่อ","ความ","ไม่","ตาม","อื่น","บาง","ทุก",
    "เมื่อ","แก่","อาจ","ทั้ง","ต่อ","ไว้","อัน","หาก","เช่น","คือ","ละ",
    "อะไร","ไหม","บ้าง","อย่างไร","ยังไง","เท่าไหร่","เท่าไร","ครับ","ค่ะ","คะ","นะ",
}
_NON_WORD = re.compile(r"[^\u0E00-\u0E7Fa-z0-9]")


def _tokenize(text: str) -> list[str]:
    text = _NON_WORD.sub(" ", text.lower())
    tokens = [
        t for t in word_tokenize(text, engine="newmm", keep_whitespace=False)
        if (len(t) >= 2 or t.isdigit()) and t not in _STOPWORDS
    ]
    return tokens or ["_empty_"]


# ─── Index ───────────────────────────────────────────────────────────────────

def _drop_excluded_sources(records: list[dict], path: Path) -> list[dict]:
    """ตัด chunk ของไฟล์ที่ระบุใน path ออก (เทียบ metadata.source_file ตรงตัว)"""
    if not path.is_file():
        return records
    excluded = {
        s for s in (l.strip() for l in path.read_text(encoding="utf-8").splitlines())
        if s and not s.startswith("#")
    }
    if not excluded:
        return records
    kept = [r for r in records if r.get("metadata", {}).get("source_file") not in excluded]
    found = {r.get("metadata", {}).get("source_file") for r in records} & excluded
    for missing in sorted(excluded - found):
        logger.warning(f"⚠️ {path.name}: ไม่พบไฟล์นี้ใน index (สะกดผิด?) — {missing}")
    logger.info(f"🚫 ข้ามเอกสาร {len(found)} ไฟล์ ({len(records) - len(kept)} chunks) ตาม {path.name}")
    return kept


class InMemoryIndex:
    """เก็บ vectors และ metadata ใน RAM"""

    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []
        self.dense_matrix: np.ndarray | None = None   # shape (N, 1024)
        self.bm25: BM25Okapi | None = None
        self._loaded = False

    def load(self, path: Path | None = None) -> None:
        if self._loaded:
            return
        path = path or VECTORS_FILE
        logger.info(f"⏳ กำลังโหลด vectors จาก {path} ...")

        records: list[dict] = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))

        records = _drop_excluded_sources(records, EXCLUDED_SOURCES_FILE)
        self.records = records
        # dense matrix
        self.dense_matrix = np.array(
            [r["dense_vector"] for r in records], dtype=np.float32
        )
        # BM25 — ใช้ text จาก chunk
        corpus_tokens = [_tokenize(r["text"]) for r in records]
        self.bm25 = BM25Okapi(corpus_tokens)
        self._loaded = True
        logger.info(f"✅ โหลดแล้ว {len(records)} records")

    @property
    def size(self) -> int:
        return len(self.records)


# Singleton index
_index = InMemoryIndex()


def get_index() -> InMemoryIndex:
    _index.load()
    return _index


# ─── Models (lazy load) ──────────────────────────────────────────────────────

_embed_model: SentenceTransformer | None = None
_reranker: CrossEncoder | None = None


def _get_embed_model() -> SentenceTransformer:
    global _embed_model
    if _embed_model is None:
        logger.info(f"⏳ โหลด embed model: {EMBED_MODEL}")
        _embed_model = SentenceTransformer(EMBED_MODEL, trust_remote_code=True)
        _embed_model.max_seq_length = 512
    return _embed_model


def _get_reranker() -> CrossEncoder:
    global _reranker
    if _reranker is None:
        logger.info(f"⏳ โหลด reranker: {RERANKER_MODEL}")
        _reranker = CrossEncoder(RERANKER_MODEL, trust_remote_code=True)
    return _reranker


# ─── Search steps ────────────────────────────────────────────────────────────

def _dense_search(query_vec: np.ndarray, index: InMemoryIndex, top_k: int) -> list[int]:
    """คืน index ของ records เรียงตาม cosine similarity"""
    scores = index.dense_matrix @ query_vec          # dot product (vectors normalize แล้ว)
    top_k = min(top_k, len(scores))
    top_idx = np.argpartition(scores, -top_k)[-top_k:]
    top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
    return top_idx.tolist()


def _sparse_search(query: str, index: InMemoryIndex, top_k: int) -> list[int]:
    """คืน index ของ records เรียงตาม BM25 score (เฉพาะ score > 0)"""
    tokens = _tokenize(query)
    scores = index.bm25.get_scores(tokens)
    top_k = min(top_k, len(scores))
    top_idx = np.argpartition(scores, -top_k)[-top_k:]
    top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
    # ไม่ส่ง doc ที่ไม่ match เลยเข้า RRF — ไม่งั้นจะได้ doc สุ่มแย่งที่ผลจาก dense
    return [int(i) for i in top_idx if scores[i] > 0]


def _rrf_fusion(
    ranked_lists: list[list[int]],
    top_k: int,
    k: int = RRF_K,
) -> list[int]:
    """Reciprocal Rank Fusion — รวมหลาย ranked list"""
    scores: dict[int, float] = {}
    for ranked in ranked_lists:
        for rank, doc_id in enumerate(ranked):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
    sorted_ids = sorted(scores, key=lambda x: scores[x], reverse=True)
    return sorted_ids[:top_k]


def _rerank(
    query: str,
    candidates: list[int],
    index: InMemoryIndex,
    top_k: int,
    threshold: float,
) -> list[dict[str, Any]]:
    """
    CrossEncoder rerank → filter threshold → top_k
    คืน list ของ record พร้อม rerank_score
    """
    reranker = _get_reranker()
    pairs = [(query, index.records[i]["text"]) for i in candidates]
    scores = reranker.predict(pairs, convert_to_numpy=True)

    ranked = sorted(
        zip(candidates, scores),
        key=lambda x: x[1],
        reverse=True,
    )

    results = []
    for doc_id, score in ranked:
        if score < threshold:
            continue
        rec = dict(index.records[doc_id])
        rec["rerank_score"] = float(score)
        results.append(rec)
        if len(results) >= top_k:
            break

    return results


# ─── Public API ──────────────────────────────────────────────────────────────

def hybrid_search(
    query: str,
    top_k_dense: int = TOP_K_DENSE,
    top_k_sparse: int = TOP_K_SPARSE,
    top_k_rrf: int = TOP_K_RRF,
    top_k_final: int = TOP_K_FINAL,
    rerank_threshold: float = RERANK_THRESHOLD,
    extra_queries: list[str] | None = None,
    rerank_query: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """
    Full hybrid retrieval pipeline:
      dense(20) + sparse(20) → RRF(10) → rerank → filter(threshold) → top_k_final(5)

    extra_queries: คำค้นเพิ่ม (เช่น คำค้นที่ LLM เขียนใหม่) ดึง candidate ของทุกคำค้นมารวมใน RRF
      จำนวนที่ส่งเข้า reranker ยังเท่าเดิม (top_k_rrf) จึงไม่ช้าลง
    rerank_query: ข้อความที่ใช้ให้คะแนนตอน rerank (ค่าเริ่มต้น = query)
      ใช้คำค้นที่เขียนใหม่ได้ดีกว่าคำถามภาษาพูด เพราะ reranker ให้คะแนนต่ำมากเมื่อคำไม่ตรงกับเอกสาร
      เช่น "ถูกสามีทำร้าย" กับเอกสาร "ความรุนแรงในครอบครัว"

    Returns:
        (results, stats) where stats = {dense_hits, sparse_hits, rrf_hits,
                                        reranked, threshold_filtered}
    """
    index = get_index()
    queries = [query] + [q for q in (extra_queries or []) if q and q != query]

    # 1. Embed queries (ครั้งเดียวทั้งชุด)
    embed_model = _get_embed_model()
    query_vecs = embed_model.encode(
        queries,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype(np.float32)

    # 2. Dense + Sparse search ของทุกคำค้น
    ranked_lists: list[list[int]] = []
    dense_ids: list[int] = []
    sparse_ids: list[int] = []
    for q, vec in zip(queries, query_vecs):
        d = _dense_search(vec, index, top_k_dense)
        s = _sparse_search(q, index, top_k_sparse)
        ranked_lists += [d, s]
        dense_ids += d
        sparse_ids += s

    # 3. RRF fusion
    rrf_ids = _rrf_fusion(ranked_lists, top_k=top_k_rrf)

    # 4. Rerank + threshold + top_k_final
    results = _rerank(rerank_query or query, rrf_ids, index, top_k=top_k_final, threshold=rerank_threshold)

    stats = {
        "queries":            len(queries),
        "dense_hits":         len(set(dense_ids)),
        "sparse_hits":        len(set(sparse_ids)),
        "rrf_hits":           len(rrf_ids),
        "reranked":           len(results),
        "threshold_filtered": len(rrf_ids) - len(results),
    }
    logger.debug(f"hybrid_search stats: {stats}")
    return results, stats
