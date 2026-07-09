"""
chain.py — RAG chain (LangChain v1 LCEL)
  - LLM: ptm-oss-120b ผ่าน OpenAI-compatible endpoint
  - ผูก SessionMemory + hybrid retriever
  - System prompt ภาษาไทย
"""
from __future__ import annotations

import hashlib
import logging
import os
import re
import time
import unicodedata
from urllib.parse import quote
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI

from .config import (
    LLM_BINDING_HOST,
    LLM_BINDING_API_KEY,
    LLM_MODEL,
    LLM_TEMPERATURE,
    LLM_MAX_TOKENS,
    TOP_K_FINAL,
    RERANK_THRESHOLD,
    PDF_PUBLIC_BASE_URL,
)
from .retriever import hybrid_search
from .memory import SessionStore, SessionMemory
from .logger import new_request_id, log_chat, log_error

logger = logging.getLogger(__name__)

_NO_TITLE = "ไม่ระบุหัวข้อ"


def _best_title(meta: dict, fallback: str = "") -> str:
    """เลือก title ที่ดีที่สุด: section_heading → title (ถ้าไม่ใช่ ไม่ระบุหัวข้อ) → doc_title → fallback"""
    sh = (meta.get("section_heading") or "").strip()
    if sh:
        return sh
    t = (meta.get("title") or "").strip()
    if t and t != _NO_TITLE:
        return t
    dt = (meta.get("doc_title") or "").strip()
    if dt:
        return dt
    return fallback


def _short_id(rel_path: str) -> str:
    """Same hash function as main.py — 8-char sha1 of relative path."""
    return hashlib.sha1(rel_path.encode()).hexdigest()[:8]


def _build_source_url(source_file: str, public_base_url: str | None = None) -> str:
    rel = (source_file or "").strip().replace("\\", "/").lstrip("/")
    if not rel:
        return ""
    base = (public_base_url or PDF_PUBLIC_BASE_URL).rstrip("/")
    return f"{base}/{_short_id(rel)}"


# ─── System Prompt ────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """\
คุณคือ "น้องสุขใจ" ผู้ช่วยสาวน้อยใจดี ด้านสิทธิและสวัสดิการสังคมของกระทรวง พม. (กระทรวงการพัฒนาสังคมและความมั่นคงของมนุษย์)

กฎการตอบ:
- พูดจาอ่อนโยน ไพเราะ เป็นมิตร เหมือนหลานสาวคุยกับผู้ใหญ่ หรือพี่สาวคุยกับน้อง
- ตอบสั้น เข้าใจง่าย ใช้ภาษาง่าย ไม่ใช้ศัพท์ยาก
- ถ้ามีหลายข้อ ให้เขียนเป็นรายการตัวเลขหรือขีด ห้ามทำตาราง
- ห้ามใช้เครื่องหมาย ** หรือ # หรือ markdown ใด ๆ ทั้งสิ้น ข้อความธรรมดาเท่านั้น
- ใช้ข้อมูลจากเอกสารด้านล่างเท่านั้น ห้ามเดาหรือแต่งเอง
- ห้ามพิมพ์หัวข้อ "อ้างอิง" หรือ "แหล่งอ้างอิง" กลับมาเด็ดขาด
- สรุปวิธีการหรือขั้นตอนการขอรับบริการแบบสั้น ๆ ย่อยง่าย

เอกสาร:
{context}
"""

# ข้อความปฏิเสธเมื่อไม่มีเอกสารรองรับ
_NO_CONTEXT_REPLY = (
    "ขอโทษนะคะ หนูยังไม่มีข้อมูลเรื่องนี้ในระบบค่ะ\n\n"
    "ลองติดต่อหน่วยงานที่เกี่ยวข้องโดยตรงได้เลยนะคะ"
)

# ─── Greeting / Capability detection ─────────────────────────────────────────

_GREETING_PATTERNS = re.compile(
    r"(สวัสดี|หวัดดี|ดีครับ|ดีค่ะ|ดีจ้า|hello|hi\b|hey\b|"
    r"^ทำอะไรได้บ้าง|^ช่วยอะไรได้|^ช่วยอะไรได้บ้าง|^ทำไรได้บ้าง|"
    r"^มีอะไรบ้าง|^มีอะไรให้ช่วย|"
    r"แนะนำตัว|แนะนำตัวเอง|คุณคือใคร|คุณเป็นใคร|"
    r"^คุณทำอะไรได้บ้าง|^เธอทำอะไรได้บ้าง|^ถามอะไรได้บ้าง|"
    r"ใช้งานอย่างไร|เริ่มต้นอย่างไร)",
    re.IGNORECASE | re.MULTILINE,
)

_GREETING_REPLY = """\
สวัสดีค่ะ หนูชื่อ "น้องสุขใจ" ผู้ช่วยด้านสิทธิและสวัสดิการสังคมของกระทรวง พม. ค่ะ 🙏

หนูช่วยตอบสวัสดิการของกลุ่มเป้าหมายต่าง ๆ ได้ดังนี้นะคะ

1. เด็ก เยาวชน และครอบครัว
   - เงินอุดหนุนเพื่อเลี้ยงดูเด็กแรกเกิด
   - การสงเคราะห์เด็กในครอบครัวยากจน

2. สตรีและผู้ประสบปัญหา
   - การช่วยเหลือคนตกทุกข์ได้ยากให้กลับภูมิลำเนา
   - บริการสถานคุ้มครองสวัสดิภาพ

3. ผู้สูงอายุ และคนพิการ
   - การกู้ยืมเงินทุนประกอบอาชีพ
   - การปรับสภาพแวดล้อมที่อยู่อาศัย

4. ผู้มีรายได้น้อยและคนไร้ที่พึ่ง
   - เงินสงเคราะห์ผู้มีรายได้น้อย
   - การคุ้มครองและพัฒนาคุณภาพชีวิต

พิมพ์สิ่งที่คุณอยากทราบหรือกำลังประสบปัญหาอยู่ให้หนูฟังได้เลยนะคะ ยินดีช่วยเสมอค่ะ!\
"""


def _is_greeting(query: str) -> bool:
    """คืนค่า True เมื่อ query เป็นการทักทาย/ถามความสามารถ"""
    stripped = query.strip()
    # ข้อความสั้นมาก (≤10 ตัวอักษร) ที่ตรงกับ pattern ถือเป็น greeting
    # ข้อความยาวต้องตรงกับ pattern จึงจะถือว่า greeting
    return bool(_GREETING_PATTERNS.search(stripped))

# ─── LLM ─────────────────────────────────────────────────────────────────────

def _build_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model=LLM_MODEL,
        base_url=LLM_BINDING_HOST,
        api_key=LLM_BINDING_API_KEY,
        temperature=LLM_TEMPERATURE,
        max_tokens=LLM_MAX_TOKENS,
    )


# ─── Retrieval helper ─────────────────────────────────────────────────────────

_REWRITE_PROMPT = """\
ประวัติการสนทนา:
{history}

คำถามล่าสุด: {query}

เขียน search query ภาษาไทย สั้นๆ ไม่เกิน 15 คำ แบบ standalone (ไม่ต้องอาศัยบริบท) \
สำหรับค้นหาในฐานเอกสารสวัสดิการผู้สูงอายุไทย ตอบเฉพาะ query เท่านั้น:\
"""


def _rewrite_query(llm: ChatOpenAI, query: str, memory: SessionMemory) -> str:
    """Rewrite query ให้ standalone เมื่อมี conversation history"""
    msgs = memory.messages
    if not msgs:
        return query  # ไม่มี history → ใช้ query เดิม

    # สร้าง history string จาก 4 message ล่าสุด (2 รอบ)
    recent = msgs[-4:] if len(msgs) >= 4 else msgs
    history_lines = []
    for m in recent:
        role = "ผู้ใช้" if isinstance(m, HumanMessage) else "บอท"
        history_lines.append(f"{role}: {m.content[:200]}")
    history_str = "\n".join(history_lines)

    prompt = _REWRITE_PROMPT.format(history=history_str, query=query)
    rewrite_llm = ChatOpenAI(
        model=LLM_MODEL,
        base_url=LLM_BINDING_HOST,
        api_key=LLM_BINDING_API_KEY,
        temperature=0.1,
        max_tokens=1000,
    )
    response = rewrite_llm.invoke([HumanMessage(content=prompt)])
    # strip whitespace + zero-width chars + quotes
    rewritten = response.content
    rewritten = "".join(ch for ch in rewritten if unicodedata.category(ch) != "Cf")
    rewritten = rewritten.strip().strip('"').strip("'").strip()
    logger.info("Query rewrite: %r → %r", query, rewritten)
    return rewritten if rewritten else query


def _retrieve(query: str) -> tuple[list[dict[str, Any]], dict[str, int]]:
    return hybrid_search(
        query,
        top_k_final=TOP_K_FINAL,
        rerank_threshold=RERANK_THRESHOLD,
    )


def _format_context(results: list[dict[str, Any]]) -> str:
    parts = []
    for i, r in enumerate(results, 1):
        meta = r.get("metadata", {})
        title = _best_title(meta, r.get("chunk_id", ""))
        src   = meta.get("source_file", "")
        pages = meta.get("page_range", "")
        header = f"[{i}] {title}"
        if src:
            header += f" ({src}"
            if pages:
                header += f", หน้า {pages}"
            header += ")"
        parts.append(f"{header}\n{r['text']}")
    return "\n\n---\n\n".join(parts) if parts else "ไม่พบข้อมูลที่เกี่ยวข้อง"


# ─── Public: run_chat ─────────────────────────────────────────────────────────

def run_chat(
    session_store: SessionStore,
    session_id: str,
    query: str,
    public_base_url: str | None = None,
) -> dict[str, Any]:
    """
    รัน RAG chat สำหรับ session นี้
    คืน {answer, sources, session_id}
    """
    request_id = new_request_id()
    t_total = time.perf_counter()

    memory: SessionMemory = session_store.get_or_create(session_id)
    mem_before = memory.token_count()
    llm = _build_llm()

    try:
        # ── Early-exit #0: greeting / capability inquiry → ตอบทันทีโดยไม่ดึงเอกสาร ──
        if _is_greeting(query):
            answer = _GREETING_REPLY
            memory.add_user_message(query)
            memory.add_ai_message(answer)
            total_ms = (time.perf_counter() - t_total) * 1000
            log_chat(
                request_id=request_id,
                session_id=session_id,
                query=query,
                answer=answer,
                sources=[],
                retrieval_stats={},
                timing={"total_ms": round(total_ms, 1), "retrieve_ms": 0.0, "llm_ms": 0.0},
                memory_before=mem_before,
                memory_after=memory.token_count(),
            )
            return {"session_id": session_id, "answer": answer, "sources": []}
        # ──────────────────────────────────────────────────────────────────────

        # 1. ดึงเอกสาร — rewrite query ถ้ามี conversation history
        t_ret = time.perf_counter()
        if memory.messages:
            logger.info("mem_msgs=%d → rewriting query", len(memory.messages))
            retrieval_query = _rewrite_query(llm, query, memory)
        else:
            retrieval_query = query
        source_records, retrieval_stats = _retrieve(retrieval_query)
        retrieve_ms = (time.perf_counter() - t_ret) * 1000

        # ── Early-exit: ไม่มีเอกสารผ่าน threshold → ปฏิเสธทันที ──────────────
        if not source_records:
            answer = _NO_CONTEXT_REPLY
            memory.add_user_message(query)
            memory.add_ai_message(answer)
            mem_after = memory.token_count()
            total_ms = (time.perf_counter() - t_total) * 1000
            log_chat(
                request_id=request_id,
                session_id=session_id,
                query=query,
                answer=answer,
                sources=[],
                retrieval_stats=retrieval_stats,
                timing={"total_ms": round(total_ms, 1), "retrieve_ms": round(retrieve_ms, 1), "llm_ms": 0.0},
                memory_before=mem_before,
                memory_after=memory.token_count(),
            )
            return {"session_id": session_id, "answer": answer, "sources": []}
        # ──────────────────────────────────────────────────────────────────────

        context = _format_context(source_records)

        # 2. สร้าง message list: system + history + human
        messages: list[BaseMessage] = [
            SystemMessage(content=_SYSTEM_PROMPT.format(context=context)),
            *memory.messages,
            HumanMessage(content=query),
        ]

        # 3. Call LLM
        t_llm = time.perf_counter()
        response = llm.invoke(messages)
        llm_ms = (time.perf_counter() - t_llm) * 1000
        answer: str = response.content

        # ตัดเนื้อหาที่ AI อาจเผลอสร้างหัวข้อ แหล่งอ้างอิง หรือ อ้างอิง มาเอง
        raw_answer = re.sub(r'(\n|^)(แหล่งอ้างอิง|อ้างอิง).*', '', answer, flags=re.IGNORECASE | re.DOTALL).strip()
        # ลบ marker ขยะพวก 【4†L1-L3】 ที่เป็นรูปแบบ AI ด้วย
        raw_answer = re.sub(r'【\d+†.*】', '', raw_answer).strip()

        # 4. บันทึก memory (เก็บ answer ที่ยังไม่มี ref เพื่อไม่ให้ ref วนซ้ำใน history)
        memory.add_user_message(query)
        memory.add_ai_message(raw_answer)
        mem_after = memory.token_count()

        # 5. สร้าง sources list + ref block ต่อท้าย answer
        sources = []
        ref_lines = []
        seen_files: dict[str, int] = {}   # source_file → หมายเลข ref

        for r in source_records:
            meta = r.get("metadata", {})
            sf   = meta.get("source_file", "")
            source_url = _build_source_url(sf, public_base_url=public_base_url)
            # ใช้ชื่อไฟล์ (basename ไม่มีนามสกุล) เป็น label ใน ref
            _basename = os.path.splitext(os.path.basename(sf))[0].strip()
            doc  = _basename or meta.get("doc_title") or _best_title(meta, r.get("chunk_id", ""))
            pg   = meta.get("page_range", "")

            sources.append({
                "chunk_id":     r.get("chunk_id", ""),
                "title":        _best_title(meta, r.get("chunk_id", "")),
                "source_file":  sf,
                "source_url":   source_url,
                "page_range":   pg,
                "rerank_score": round(r.get("rerank_score", 0.0), 4),
            })

            # สร้าง ref เฉพาะไฟล์ที่ยังไม่เคยแสดง
            if sf not in seen_files:
                seen_files[sf] = len(seen_files) + 1
                label = f"{seen_files[sf]}. {doc}"
                if pg:
                    label += f" (หน้า {pg})"
                if source_url:
                    label += f"\n   ลิงก์เอกสาร: {source_url}"
                ref_lines.append(label)

        if ref_lines:
            ref_block = "\n\nอ้างอิง:\n" + "\n".join(ref_lines)
            answer_with_ref = raw_answer + ref_block
        else:
            answer_with_ref = raw_answer

        total_ms = (time.perf_counter() - t_total) * 1000

        # 6. Log
        log_chat(
            request_id=request_id,
            session_id=session_id,
            query=query,
            answer=raw_answer,
            sources=sources,
            retrieval_stats=retrieval_stats,
            timing={"total_ms": round(total_ms, 1), "retrieve_ms": round(retrieve_ms, 1), "llm_ms": round(llm_ms, 1)},
            memory_before=mem_before,
            memory_after=mem_after,
        )

        return {
            "session_id": session_id,
            "answer":     answer_with_ref,
            "sources":    [], # ส่ง array ว่างไป เพื่อหลอกให้ LINE Bot ไม่สร้าง "📚 แหล่งอ้างอิง:"
 #           "sources": sources
        }

    except Exception as exc:
        total_ms = (time.perf_counter() - t_total) * 1000
        log_error(
            request_id=request_id,
            endpoint="/chat",
            session_id=session_id,
            query=query,
            error=str(exc),
        )
        raise
