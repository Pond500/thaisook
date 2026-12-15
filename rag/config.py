"""
config.py — อ่านค่า config จาก .env (หรือ environment variables)
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# โหลด .env จากโฟลเดอร์เดียวกับไฟล์นี้
_env_path = Path(__file__).parent / ".env"
load_dotenv(_env_path)


def _get(key: str, default: str) -> str:
    return os.environ.get(key, default)


# ─── LLM ────────────────────────────────────────────────────────────────────
LLM_MODEL: str          = _get("LLM_MODEL",          "ptm-oss-120b")
LLM_BINDING_HOST: str   = _get("LLM_BINDING_HOST",   "https://tokenmind.abdul.in.th/v1")
LLM_BINDING_API_KEY: str= _get("LLM_BINDING_API_KEY","")
LLM_TEMPERATURE: float  = float(_get("LLM_TEMPERATURE", "0.1"))
LLM_MAX_TOKENS: int     = int(_get("LLM_MAX_TOKENS",    "2048"))

# ─── Retrieval ───────────────────────────────────────────────────────────────
VECTORS_FILE: Path      = Path(__file__).parent / _get("VECTORS_FILE", "../vectors.jsonl")
# รายชื่อ source_file ที่ไม่ใส่ใน index ตอนโหลด (บรรทัดละไฟล์, # = comment) ใช้กับเอกสารเก่า
# ที่ตัวเลขขัดกับระเบียบฉบับใหม่ ไม่ต้อง embed ใหม่ และย้อนกลับได้โดยลบบรรทัดแล้ว restart
EXCLUDED_SOURCES_FILE: Path = Path(__file__).parent / _get("EXCLUDED_SOURCES_FILE", "excluded_sources.txt")
TOP_K_DENSE: int        = int(_get("TOP_K_DENSE",  "20"))
TOP_K_SPARSE: int       = int(_get("TOP_K_SPARSE", "20"))
TOP_K_RRF: int          = int(_get("TOP_K_RRF",    "10"))
TOP_K_FINAL: int        = int(_get("TOP_K_FINAL",  "5"))
RRF_K: int              = int(_get("RRF_K",        "60"))
RERANK_THRESHOLD: float = float(_get("RERANK_THRESHOLD", "0.3"))

# ─── Models ──────────────────────────────────────────────────────────────────
RERANKER_MODEL: str     = _get("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
EMBED_MODEL: str        = _get("EMBED_MODEL",    "BAAI/bge-m3")

# ─── Memory ──────────────────────────────────────────────────────────────────
MEMORY_MAX_TOKEN: int   = int(_get("MEMORY_MAX_TOKEN", "5000"))

# ─── Source document URL ─────────────────────────────────────────────────────
DATA_DIR: Path          = Path(__file__).parent / _get("DATA_DIR", "../data")
PDF_PUBLIC_BASE_URL: str= _get("PDF_PUBLIC_BASE_URL", "http://localhost:10232/files")

# ─── LINE bot ────────────────────────────────────────────────────────────────
LINE_CHANNEL_SECRET: str       = _get("LINE_CHANNEL_SECRET", "")
LINE_CHANNEL_ACCESS_TOKEN: str = _get("LINE_CHANNEL_ACCESS_TOKEN", "")
# URL สาธารณะของ API (https) — ใช้สร้างลิงก์เอกสารในการ์ด LINE เพราะ webhook ผ่าน tunnel
# ทำให้ request.base_url เป็น http:// ซึ่ง LINE เปิดไม่ได้บางเครื่อง
PUBLIC_BASE_URL: str           = _get("PUBLIC_BASE_URL", "http://localhost:10232").rstrip("/")

# ─── API access ──────────────────────────────────────────────────────────────
# key สำหรับ /chat, /search, /sessions (ส่งใน header X-API-Key) คั่นหลาย key ด้วย ,
# ไม่ตั้ง = endpoint เหล่านี้ตอบ 503 (ไม่เปิดให้เรียกโดยไม่มี key)
API_KEYS: list[str] = [k.strip() for k in _get("API_KEYS", "").split(",") if k.strip()]
# เปิด /docs, /redoc, /openapi.json (ปิดไว้เป็นค่าเริ่มต้น เพราะ API เปิดสู่อินเทอร์เน็ต)
ENABLE_API_DOCS: bool = _get("ENABLE_API_DOCS", "false").strip().lower() in ("1", "true", "yes")
