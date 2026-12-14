"""
main.py — FastAPI RAG API สำหรับ ThaiSook

Endpoints:
  POST /chat                    — RAG chat (multi-turn, session memory)
  POST /search                  — Hybrid search อย่างเดียว (ไม่ผ่าน LLM)
  GET  /sessions/{session_id}   — ดู chat history ของ session
  DELETE /sessions/{session_id} — ล้าง memory ของ session
  GET  /health                  — health check + stats
  POST /line/webhook            — LINE Messaging API webhook (ดู line_bot.py)

/chat, /search, /sessions ต้องส่ง header X-API-Key (ตั้ง API_KEYS ใน rag/.env)
/docs, /redoc, /openapi.json ปิดไว้ เว้นแต่ตั้ง ENABLE_API_DOCS=true
"""
from __future__ import annotations

import hashlib
import hmac
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fastapi import Depends, FastAPI, HTTPException, Request, Security, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.security import APIKeyHeader
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .chain import run_chat
from .line_bot import router as line_router
from .memory import session_store
from .retriever import get_index, hybrid_search, _get_embed_model, _get_reranker
from .config import (
    TOP_K_DENSE, TOP_K_SPARSE, TOP_K_RRF, TOP_K_FINAL, RERANK_THRESHOLD, DATA_DIR,
    PUBLIC_BASE_URL, API_KEYS, ENABLE_API_DOCS,
)
from .logger import new_request_id, log_search, log_error

# ─── Short-link registry ────────────────────────────────────────────────────

_doc_registry: dict[str, str] = {}
_DOC_SUFFIXES = {".pdf", ".jpg", ".jpeg", ".png"}  # short_id (8-char sha1) → rel_path


def _short_id(rel_path: str) -> str:
    """Deterministic 8-char hash of a file's relative path."""
    return hashlib.sha1(rel_path.encode()).hexdigest()[:8]


def _build_doc_registry(data_dir: Path) -> dict[str, str]:
    registry: dict[str, str] = {}
    for f in data_dir.rglob("*"):
        if f.suffix.lower() not in _DOC_SUFFIXES or not f.is_file():
            continue
        rel = str(f.relative_to(data_dir))
        registry[_short_id(rel)] = rel
    return registry


# ─── Logging ─────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ─── Lifespan: preload index + models at startup ──────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    global _doc_registry
    logger.info("🚀 ThaiSook RAG API กำลัง startup...")
    # Preload vectors index (lazy load ครั้งแรก)
    idx = get_index()
    logger.info(f"✅ Index พร้อมแล้ว — {idx.size} records")
    # โหลด embed model + reranker ตั้งแต่ startup ไม่งั้นคำถามแรกจะช้า ~40 วินาที
    _get_embed_model()
    _get_reranker()
    logger.info("✅ Embed model + reranker พร้อมแล้ว")
    # Build short-link registry
    _doc_registry = _build_doc_registry(Path(DATA_DIR))
    logger.info(f"✅ Doc registry: {len(_doc_registry)} source files indexed")
    if API_KEYS:
        logger.info(f"🔑 API key: {len(API_KEYS)} key(s) — /chat /search /sessions ต้องส่ง X-API-Key")
    else:
        logger.error("🔒 ไม่ได้ตั้ง API_KEYS — /chat /search /sessions จะตอบ 503 จนกว่าจะตั้งใน rag/.env")
    yield
    logger.info("👋 ThaiSook RAG API shutdown")


# ─── App ─────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="ThaiSook RAG API",
    description="Hybrid RAG (BGE-M3 + BM25 + RRF + BGE-Reranker) สำหรับสิทธิประโยชน์ผู้สูงอายุ",
    version="1.0.0",
    lifespan=lifespan,
    # API เปิดสู่อินเทอร์เน็ตผ่าน Tailscale Funnel: ปิดหน้าเอกสาร API ไว้ เว้นแต่ตั้ง ENABLE_API_DOCS=true
    docs_url="/docs" if ENABLE_API_DOCS else None,
    redoc_url="/redoc" if ENABLE_API_DOCS else None,
    openapi_url="/openapi.json" if ENABLE_API_DOCS else None,
)

# ─── API key ─────────────────────────────────────────────────────────────────
# /chat, /search, /sessions ต้องมี key; /health, /doc, /files และ /line/webhook (ตรวจ signature ของ LINE เอง) ไม่ต้อง

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(api_key: str | None = Security(_api_key_header)) -> None:
    if not API_KEYS:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="API ยังไม่ได้ตั้งค่า key",
        )
    # เทียบทุก key ด้วย compare_digest เพื่อไม่ให้เวลาตอบบอกใบ้ว่า key ถูกไปกี่ตัวอักษร
    supplied = (api_key or "").encode()
    if not any(hmac.compare_digest(supplied, k.encode()) for k in API_KEYS):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="ต้องส่ง X-API-Key ที่ถูกต้อง",
        )


_auth = [Depends(require_api_key)]

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(line_router)

app.mount("/files", StaticFiles(directory=str(DATA_DIR), check_dir=True), name="files")

# ─── Schemas ─────────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    session_id: str = Field(..., description="Session ID สำหรับ multi-turn memory")
    query: str      = Field(..., min_length=1, description="คำถามหรือข้อความจากผู้ใช้")

class SourceDoc(BaseModel):
    chunk_id: str
    title: str
    source_file: str
    source_url: str = ""
    page_range: str
    rerank_score: float

class Reference(BaseModel):
    title: str
    page: str = ""
    url: str = ""

class ChatResponse(BaseModel):
    session_id: str
    answer: str = Field(..., description="ข้อความเต็ม (คำตอบ + บล็อกอ่านเพิ่มเติม) สำหรับ client ที่แสดงแค่ข้อความ")
    sources: list[SourceDoc]
    elapsed_ms: float
    answer_type: str = Field("rag", description="greeting | no_context | no_info | rag")
    summary: str = Field("", description="ย่อหน้าแรก: คำตอบตรง ๆ")
    body: str = Field("", description="รายละเอียด/ขั้นตอน (ไม่รวมอ้างอิง)")
    references: list[Reference] = Field(default_factory=list, description="เอกสารอ่านเพิ่มเติม ≤ 2 รายการ")
    suggestions: list[str] = Field(default_factory=list, description="คำถามต่อที่แนะนำ ≤ 3 ข้อ")

class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k_dense:  int   = Field(TOP_K_DENSE,  ge=1, le=50)
    top_k_sparse: int   = Field(TOP_K_SPARSE, ge=1, le=50)
    top_k_rrf:    int   = Field(TOP_K_RRF,    ge=1, le=30)
    top_k_final:  int   = Field(TOP_K_FINAL,  ge=1, le=20)
    threshold:    float = Field(RERANK_THRESHOLD, ge=0.0, le=1.0)

class SearchResultItem(BaseModel):
    chunk_id: str
    title: str
    source_file: str
    source_url: str = ""
    page_range: str
    rerank_score: float
    text: str

class SearchResponse(BaseModel):
    query: str
    results: list[SearchResultItem]
    total: int
    elapsed_ms: float

class MessageItem(BaseModel):
    role: str
    content: str

class SessionHistoryResponse(BaseModel):
    session_id: str
    message_count: int
    messages: list[MessageItem]

class HealthResponse(BaseModel):
    status: str
    index_size: int
    active_sessions: int
    version: str


# ─── Endpoints ───────────────────────────────────────────────────────────────

# def (ไม่ใช่ async def): run_chat / hybrid_search เป็นงาน sync ที่ใช้เวลา 10+ วินาที
# FastAPI จะรัน def ใน threadpool ถ้าเป็น async def จะบล็อก event loop ทั้งเซิร์ฟเวอร์
# ระหว่างนั้น /health และ /line/webhook จะค้างตาม
@app.post(
    "/chat",
    response_model=ChatResponse,
    dependencies=_auth,
    summary="RAG Chat (multi-turn)",
    description="""
ส่ง `session_id` และ `query` เพื่อสนทนากับระบบ RAG

- Memory เก็บ in-memory สูงสุด **5,000 tokens** ต่อ session
- Retrieval: dense(20) + sparse(20) → RRF(10) → rerank → top 5
- ตอบกลับเป็น **ภาษาไทย** พร้อม source documents
""",
    tags=["Chat"],
)
def chat(req: ChatRequest, request: Request) -> ChatResponse:
    t0 = time.perf_counter()
    try:
        result = run_chat(
            session_store=session_store,
            session_id=req.session_id,
            query=req.query,
            # ใช้ PUBLIC_BASE_URL เหมือน LINE: request.base_url ไม่รู้ prefix ของ reverse proxy
            # (เช่น /thaisook บน Tailscale Funnel) ลิงก์ที่ได้จะไปตกที่ service อื่น
            public_base_url=f"{PUBLIC_BASE_URL}/doc",
        )
    except Exception as e:
        logger.exception(f"❌ /chat error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"เกิดข้อผิดพลาด: {str(e)}",
        )
    elapsed = (time.perf_counter() - t0) * 1000
    return ChatResponse(
        session_id=result["session_id"],
        answer=result["answer"],
        sources=[SourceDoc(**s) for s in result["sources"]],
        elapsed_ms=round(elapsed, 2),
        answer_type=result["answer_type"],
        summary=result["summary"],
        body=result["body"],
        references=[Reference(**r) for r in result["references"]],
        suggestions=result["suggestions"],
    )


@app.post(
    "/search",
    response_model=SearchResponse,
    dependencies=_auth,
    summary="Hybrid Search (ไม่ผ่าน LLM)",
    description="ค้นหาด้วย hybrid retrieval + reranker แต่ไม่ส่งต่อ LLM — ใช้สำหรับ debug หรือ inspection",
    tags=["Search"],
)
def search(req: SearchRequest) -> SearchResponse:
    request_id = new_request_id()
    t0 = time.perf_counter()
    try:
        results, retrieval_stats = hybrid_search(
            query=req.query,
            top_k_dense=req.top_k_dense,
            top_k_sparse=req.top_k_sparse,
            top_k_rrf=req.top_k_rrf,
            top_k_final=req.top_k_final,
            rerank_threshold=req.threshold,
        )
    except Exception as e:
        elapsed = (time.perf_counter() - t0) * 1000
        log_error(request_id=request_id, endpoint="/search", query=req.query, error=str(e))
        logger.exception(f"❌ /search error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )
    elapsed = (time.perf_counter() - t0) * 1000
    items = [
        SearchResultItem(
            chunk_id=r.get("chunk_id", ""),
            title=r.get("metadata", {}).get("title", r.get("chunk_id", "")),
            source_file=r.get("metadata", {}).get("source_file", ""),
            source_url=(
                f"/doc/{_short_id(r.get('metadata', {}).get('source_file', '').strip().replace('\\\\', '/').lstrip('/'))}"
                if r.get("metadata", {}).get("source_file", "").strip() else ""
            ),
            page_range=r.get("metadata", {}).get("page_range", ""),
            rerank_score=round(r.get("rerank_score", 0.0), 4),
            text=r.get("text", ""),
        )
        for r in results
    ]
    log_search(
        request_id=request_id,
        query=req.query,
        results=[
            {
                "chunk_id":     it.chunk_id,
                "title":        it.title,
                "source_file":  it.source_file,
                "page_range":   it.page_range,
                "rerank_score": it.rerank_score,
            }
            for it in items
        ],
        retrieval_stats=retrieval_stats,
        timing={"total_ms": round(elapsed, 1)},
    )
    return SearchResponse(
        query=req.query,
        results=items,
        total=len(items),
        elapsed_ms=round(elapsed, 2),
    )


@app.get(
    "/doc/{short_id}",
    summary="Short-link redirect ไปยัง PDF ต้นฉบับ",
    tags=["Files"],
    include_in_schema=False,
)
async def get_doc(short_id: str) -> RedirectResponse:
    rel = _doc_registry.get(short_id)
    if not rel:
        raise HTTPException(status_code=404, detail="ไม่พบเอกสาร")
    # relative redirect: /doc/<id> → ../files/... ใช้ได้ทั้งตอนรันตรง และอยู่หลัง nginx ใต้ /thaisook/
    return RedirectResponse(url=f"../files/{quote(rel, safe='/')}")


@app.get(
    "/sessions/{session_id}",
    response_model=SessionHistoryResponse,
    dependencies=_auth,
    summary="ดู Chat History",
    tags=["Sessions"],
)
async def get_session(session_id: str) -> SessionHistoryResponse:
    history = session_store.get_history(session_id)
    if history is None:
        raise HTTPException(status_code=404, detail=f"ไม่พบ session: {session_id}")
    return SessionHistoryResponse(
        session_id=session_id,
        message_count=len(history),
        messages=[MessageItem(**m) for m in history],
    )


@app.delete(
    "/sessions/{session_id}",
    dependencies=_auth,
    summary="ล้าง Memory ของ Session",
    tags=["Sessions"],
)
async def delete_session(session_id: str) -> dict[str, Any]:
    deleted = session_store.delete(session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"ไม่พบ session: {session_id}")
    return {"message": f"ลบ session '{session_id}' เรียบร้อยแล้ว"}


@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Health Check",
    tags=["System"],
)
async def health() -> HealthResponse:
    idx = get_index()
    return HealthResponse(
        status="ok",
        index_size=idx.size,
        active_sessions=len(session_store.list_sessions()),
        version="1.0.0",
    )
