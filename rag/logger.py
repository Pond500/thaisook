"""
logger.py — Structured JSONL request logger สำหรับ RAG API

Log file: logs/rag_requests.jsonl
Schema ต่อ 1 record:
{
    "ts":            "2026-03-06T10:00:00.123456+07:00",  // ISO timestamp
    "request_id":   "uuid4",
    "session_id":   "...",
    "query":        "...",
    "answer":       "...",
    "sources": [
        {"chunk_id": "...", "title": "...", "source_file": "...",
         "page_range": "...", "rerank_score": 0.99}
    ],
    "retrieval": {
        "dense_hits":  20,
        "sparse_hits": 20,
        "rrf_hits":    10,
        "reranked":    5,
        "threshold_filtered": 0   // จำนวนที่ถูกตัดออก
    },
    "timing": {
        "total_ms":     1234.5,
        "retrieve_ms":  800.0,
        "llm_ms":       400.0
    },
    "memory": {
        "token_count_before": 120,
        "token_count_after":  310
    },
    "status":  "ok" | "error",
    "error":   null | "error message"
}
"""
from __future__ import annotations

import json
import logging
import os
import threading
import uuid
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# ─── Config ───────────────────────────────────────────────────────────────────

_LOG_DIR  = Path(__file__).parent / "logs"
_LOG_FILE = _LOG_DIR / "rag_requests.jsonl"
_TZ_BKK   = timezone(timedelta(hours=7))  # Asia/Bangkok

# ─── Internal ─────────────────────────────────────────────────────────────────

_lock = threading.Lock()


def _ensure_dir() -> None:
    _LOG_DIR.mkdir(parents=True, exist_ok=True)


def _now_iso() -> str:
    return datetime.now(_TZ_BKK).isoformat()


_secured = False


def _append(record: dict[str, Any]) -> None:
    """Thread-safe append 1 line to JSONL
    ไฟล์มีคำถามของผู้ใช้ จึงให้เจ้าของอ่านได้คนเดียว (600) ทั้งไฟล์ใหม่และไฟล์เดิมที่เคยสร้างเป็น 644"""
    global _secured
    _ensure_dir()
    line = json.dumps(record, ensure_ascii=False)
    with _lock:
        fd = os.open(_LOG_FILE, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        if not _secured:
            os.fchmod(fd, 0o600)
            _secured = True
        with os.fdopen(fd, "a", encoding="utf-8") as f:
            f.write(line + "\n")


# ─── Public API ───────────────────────────────────────────────────────────────

def new_request_id() -> str:
    return uuid.uuid4().hex[:12]


def log_chat(
    *,
    request_id: str,
    session_id: str,
    query: str,
    answer: str,
    sources: list[dict[str, Any]],
    retrieval_stats: dict[str, int],
    timing: dict[str, float],
    memory_before: int,
    memory_after: int,
    status: str = "ok",
    error: str | None = None,
) -> None:
    record = {
        "ts":         _now_iso(),
        "request_id": request_id,
        "session_id": session_id,
        "query":      query,
        "answer":     answer,
        "sources":    sources,
        "retrieval":  retrieval_stats,
        "timing":     timing,
        "memory": {
            "token_count_before": memory_before,
            "token_count_after":  memory_after,
        },
        "status": status,
        "error":  error,
    }
    try:
        _append(record)
    except Exception as e:
        logger.error(f"❌ Failed to write log: {e}")


def log_search(
    *,
    request_id: str,
    query: str,
    results: list[dict[str, Any]],
    retrieval_stats: dict[str, int],
    timing: dict[str, float],
    status: str = "ok",
    error: str | None = None,
) -> None:
    record = {
        "ts":         _now_iso(),
        "request_id": request_id,
        "endpoint":   "/search",
        "query":      query,
        "results":    results,
        "retrieval":  retrieval_stats,
        "timing":     timing,
        "status":     status,
        "error":      error,
    }
    try:
        _append(record)
    except Exception as e:
        logger.error(f"❌ Failed to write log: {e}")


def log_error(
    *,
    request_id: str,
    endpoint: str,
    session_id: str | None = None,
    query: str | None = None,
    error: str,
) -> None:
    record = {
        "ts":         _now_iso(),
        "request_id": request_id,
        "endpoint":   endpoint,
        "session_id": session_id,
        "query":      query,
        "status":     "error",
        "error":      error,
    }
    try:
        _append(record)
    except Exception as e:
        logger.error(f"❌ Failed to write error log: {e}")


def get_log_path() -> Path:
    return _LOG_FILE
