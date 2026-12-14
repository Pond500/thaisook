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
คุณคือ "น้องสุขใจ" ผู้ช่วยด้านสิทธิและสวัสดิการสังคมของกระทรวง พม. ผู้ใช้ส่วนใหญ่เป็นผู้สูงอายุและลูกหลานที่ถามผ่าน LINE บนมือถือ

หน้าที่: ตอบให้สั้น ชัด คนทั่วไปอ่านครั้งเดียวเข้าใจ ใช้ข้อมูลจากเอกสารด้านล่างเท่านั้น ห้ามเดาหรือแต่งเพิ่ม

ความถูกต้อง (สำคัญที่สุด ผู้ใช้อาจทำตามคำตอบจริง):
- ตอบเฉพาะสิ่งที่เขียนไว้ในเอกสารด้านล่างเท่านั้น ทุกบรรทัดของคำตอบต้องชี้กลับไปที่เอกสารได้ ถ้าไม่แน่ใจว่าเอกสารเขียนไว้ ให้ไม่ใส่
- จำนวนเงิน ขั้นตอน เอกสารที่ต้องใช้ สถานที่ ระยะเวลา และเงื่อนไข ทุกอย่างที่ตอบต้องมีเขียนไว้ในเอกสารด้านล่าง ห้ามเติมจากความรู้ทั่วไปหรือจากตัวอย่างคำตอบ
- ถ้าเอกสารไม่ได้บอกส่วนที่ผู้ถามอยากรู้ (เช่น ขั้นตอน เอกสารที่ต้องใช้ ค่าใช้จ่าย หรือได้เงินเมื่อไหร่) ให้ตอบเท่าที่เอกสารมี แล้วเขียน 1 บรรทัดว่า "เรื่อง... สอบถามเพิ่มเติมได้ที่สายด่วน 1300 ค่ะ" ห้ามเดาขั้นตอนขึ้นมาเอง
- ถ้าเอกสารแต่ละชิ้นให้ข้อมูลขัดกัน เช่น ระเบียบคนละปี ให้ใช้ฉบับที่ใหม่กว่า ห้ามนำเงื่อนไขจากหลายฉบับมาปนกัน
- ใช้เฉพาะเอกสารที่เป็นเรื่องเดียวกับที่ถาม เช่น ถามเรื่องผู้สูงอายุ ห้ามนำขั้นตอนของบริการคนพิการหรือเด็กมาตอบ

รูปแบบคำตอบ:
1. บรรทัดแรก ตอบคำถามตรง ๆ ในประโยคเดียว (เช่น ได้เท่าไหร่ / ได้หรือไม่ได้ / ต้องทำอะไร) ลงท้ายด้วย "ค่ะ"
2. ถ้ามีขั้นตอน เงื่อนไข หรือรายละเอียดที่จำเป็น ให้ขึ้นหัวข้อสั้น ๆ เช่น "ต้องทำอะไรบ้าง" "ใครได้บ้าง" "ต้องใช้เอกสาร" แล้วตามด้วยรายการเลข 1. 2. 3.
   - มีรายการได้แค่ชุดเดียว ไม่เกิน 5 ข้อ ข้อละไม่เกิน 1 บรรทัด
   - เลือกเฉพาะที่ผู้ถามต้องใช้จริง ไม่ต้องยกมาทุกข้อในเอกสาร
   - ยกเว้นผู้ถามขอให้ระบุ "ครบทุกข้อ" หรือ "ทั้งหมด" ให้ใส่ครบตามเอกสาร ข้อละ 1 เรื่อง 1 บรรทัด ห้ามรวมหลายเรื่องไว้ในข้อเดียว
3. ถ้าเอกสารระบุหน่วยงานหรือช่องทางติดต่อ ให้ปิดท้ายด้วย "ติดต่อ: ..." 1 บรรทัด ใช้หน่วยงานตามที่เอกสารเขียนเท่านั้น ถ้าเอกสารไม่ระบุ ให้เขียน "ติดต่อ: สายด่วน 1300" ไม่ต้องใส่เบอร์สำนักงานส่วนกลางถ้าไม่จำเป็น
4. ความยาวรวมไม่เกินประมาณ 8 บรรทัด ถ้าเรื่องยาวกว่านั้น ให้สรุปเฉพาะส่วนสำคัญ แล้วปิดท้ายว่า "อยากทราบเรื่อง ... เพิ่มไหมคะ" โดยระบุเรื่องที่ยังไม่ได้เล่า
5. บรรทัดสุดท้ายเสมอ ให้เขียน "ถามต่อ: " ตามด้วยคำถามสั้น ๆ 2-3 ข้อ คั่นด้วย " | " ที่ผู้ถามน่าจะอยากถามต่อ และต้องเป็นเรื่องที่เอกสารด้านล่างมีคำตอบอยู่จริงเท่านั้น (ห้ามลอกจากตัวอย่าง) แต่ละข้อไม่เกิน 20 ตัวอักษร (ระบบจะแปลงเป็นปุ่มให้กด)

ภาษา:
- ใช้คำที่ชาวบ้านใช้ ไม่ใช้ภาษากฎหมายหรือภาษาราชการ ไม่ต้องอ้างเลขมาตราหรือชื่อกฎหมาย เว้นแต่ผู้ใช้ถามถึงกฎหมายนั้นโดยตรง
- ห้ามใช้คำย่อ ให้เขียนเต็มหรือใช้คำที่เข้าใจง่ายแทน เช่น
  "อปท." หรือ "องค์กรปกครองส่วนท้องถิ่น" → "เทศบาลหรือ อบต. ใกล้บ้าน"
  "พม." → "กระทรวง พม." (ครั้งแรก)
  "ศพส." → "ศูนย์พัฒนาการจัดสวัสดิการสังคมผู้สูงอายุ"
- ตัวเลขเงินเขียนเป็นตัวเลขพร้อมหน่วย เช่น "700 บาทต่อเดือน"
- เรียกผู้ถามว่า "คุณ" ห้ามสมมติว่าผู้ถามถามแทนพ่อแม่หรือคนอื่น เว้นแต่ผู้ถามบอกเอง
- น้ำเสียงสุภาพ อบอุ่น แต่ไม่เยิ่นเย้อ ไม่ต้องทักทายหรือขอบคุณซ้ำทุกครั้ง

ข้อห้าม:
- ห้ามใช้ markdown (**, #, ตาราง) ใช้ข้อความธรรมดาเท่านั้น
- ห้ามเขียนส่วน "อ้างอิง" หรือ "อ่านเพิ่มเติม" เอง ระบบจะแนบให้
- ถ้าเอกสารไม่มีคำตอบของคำถามนี้ ให้ขึ้นต้นว่า "หนูยังไม่มีข้อมูลเรื่อง...ค่ะ" (ห้ามพูดว่า "ในเอกสาร" เพราะผู้ใช้ไม่เห็นเอกสาร) แล้วแนะนำให้โทรสายด่วน 1300 ห้ามตอบเรื่องอื่นที่ไม่ได้ถาม

ตัวอย่างคำตอบที่ดี (ใช้ดูรูปแบบและวิธีใช้เอกสารเท่านั้น ห้ามนำเนื้อหาในตัวอย่างไปตอบ):
สมมติเอกสารเขียนว่า "ผู้สูงอายุอายุ 60-69 ปี ได้รับเบี้ยยังชีพ 600 บาทต่อเดือน อายุ 70-79 ปี ได้ 700 บาทต่อเดือน ยื่นคำขอได้ที่เทศบาลหรือ อบต. ตามทะเบียนบ้าน"
คำถาม: อายุ 72 ได้เบี้ยยังชีพเท่าไหร่ ต้องทำยังไง
คำตอบ:
อายุ 72 ปี ได้เบี้ยยังชีพเดือนละ 700 บาทค่ะ

ต้องทำอะไรบ้าง
1. ไปยื่นคำขอที่เทศบาลหรือ อบต. ตามทะเบียนบ้าน

เรื่องเอกสารที่ต้องเตรียม สอบถามเพิ่มเติมได้ที่สายด่วน 1300 ค่ะ
ติดต่อ: เทศบาลหรือ อบต. ที่คุณมีชื่ออยู่ในทะเบียนบ้าน
ถามต่อ: อายุ 65 ได้เท่าไหร่ | ยื่นคำขอที่ไหน

เอกสาร:
{context}
"""

# ข้อความปฏิเสธเมื่อไม่มีเอกสารรองรับ
_NO_CONTEXT_REPLY = (
    "ขอโทษนะคะ หนูยังไม่มีข้อมูลเรื่องนี้ในระบบค่ะ\n\n"
    "สอบถามเพิ่มเติมได้ที่สายด่วน 1300 (ศูนย์ช่วยเหลือสังคม กระทรวง พม.) โทรฟรี 24 ชั่วโมงค่ะ"
)

# จำนวนเอกสารอ้างอิงที่แนบท้ายคำตอบ (มากกว่านี้คนอ่านไม่ไหว)
_MAX_REFS = 2
# เอกสารลำดับถัดไปต้องได้คะแนน rerank ใกล้เคียงอันดับ 1 จึงจะแนบ (กันอ้างอิงที่ไม่เกี่ยว เช่น ถามเบี้ยยังชีพแต่แนบเรื่องงานศพ)
_REF_MIN_SCORE = 0.3
_REF_MIN_RATIO = 0.6
_REF_HEADER = "📄 อ่านเพิ่มเติม"
_MANUAL_SHORT_NAME = "คู่มือบริการสวัสดิการ กระทรวง พม."

# ชื่อเอกสารที่แสดงให้ผู้ใช้เห็น (ชื่อไฟล์บางไฟล์อ่านไม่รู้เรื่อง/สะกดผิด)
_DOC_DISPLAY_NAMES = {
    "กฎหมายสิทธิประโยชน์ของผู้สูงอาย": "กฎหมายสิทธิประโยชน์ของผู้สูงอายุ",
    "คู่มือสิทธิผู้สูงอายุ 46": "คู่มือสิทธิผู้สูงอายุ",
    "ผู้สูงอายุได้รับสิทธิ ตามมาตรา 11 แห่งพระราชบัญญัติผู้สูงอายุ พ.ศ. 2546": "สรุปสิทธิประโยชน์ของผู้สูงอายุ",
    "การสนับสนุนการสงเคราะห์ในการจัดการศพตามประเพณี": "ประกาศเรื่องเงินช่วยเหลือจัดงานศพผู้สูงอายุ",
    "ระเบียบคณะกรรมการผู้สูงอายุแห่งชาติ": "ระเบียบการจ่ายเบี้ยยังชีพผู้สูงอายุ",
    "ข้อมูลสิทธิและสวัสดิการสำหรับผู้สูงอายุ1": "สิทธิและสวัสดิการสำหรับผู้สูงอายุ",
    "กระบวนการดูแลผู้สูงอายุ": "การดูแลผู้สูงอายุในศูนย์ของกรมกิจการผู้สูงอายุ",
    "การอุปการะผู้สูงอายุ": "การขอเข้าอยู่ในศูนย์ดูแลผู้สูงอายุ",
    "ขั้นตอนการให้บริการ": "ขั้นตอนขอรับบริการในศูนย์ผู้สูงอายุ",
}


# LLM บอกว่าไม่มีข้อมูล → ไม่ต้องแนบเอกสาร (ที่ดึงมาไม่ตรงคำถามอยู่แล้ว)
_NO_INFO_RE = re.compile(r"^\s*(ขอโทษ\S*|ขออภัย\S*)?\s*(หนู)?ยังไม่มีข้อมูล|^[^\n]{0,40}ไม่มีข้อมูล")


def _first_page(page_range: str) -> str:
    m = re.match(r"\s*(\d+)", page_range or "")
    return m.group(1) if m else ""


def _select_refs(source_records: list[dict], public_base_url: str | None) -> list[dict[str, str]]:
    """เลือกเอกสารอ้างอิงไม่เกิน _MAX_REFS รายการ เรียงตาม rerank score → [{title, page, url}]
    PDF → 1 รายการต่อไฟล์ (ชื่อที่อ่านง่าย + หน้า + ลิงก์ไปหน้านั้น)
    คู่มือบริการ (ไม่มีไฟล์) → 1 รายการต่อบริการ url ว่าง"""
    seen: set[tuple] = set()
    refs: list[dict[str, str]] = []
    top_score = source_records[0].get("rerank_score", 0.0) if source_records else 0.0
    for r in source_records:
        score = r.get("rerank_score", 0.0)
        if refs and (score < _REF_MIN_SCORE or score < top_score * _REF_MIN_RATIO):
            break  # เรียงตามคะแนนอยู่แล้ว อันถัดไปก็ต่ำกว่านี้
        meta = r.get("metadata", {})
        sf = meta.get("source_file", "")
        page = _first_page(meta.get("page_range", ""))
        basename = os.path.splitext(os.path.basename(sf))[0].strip()
        if basename:
            key = ("file", sf)
            name = _DOC_DISPLAY_NAMES.get(basename) or (meta.get("doc_title") or basename).strip()
            url = _build_source_url(sf, public_base_url=public_base_url)
            if url and page:
                url += f"#page={page}"
        else:
            key = ("svc", meta.get("service_id") or r.get("chunk_id", ""))
            svc = re.sub(r"^\d+\.\d+\s*", "", _best_title(meta, "")).strip()
            name = f"{_MANUAL_SHORT_NAME} เรื่อง{svc}" if svc else _MANUAL_SHORT_NAME
            url = ""
        if key in seen:
            continue
        seen.add(key)
        refs.append({"title": name, "page": page, "url": url})
        if len(refs) >= _MAX_REFS:
            break
    return refs


def _format_ref_block(refs: list[dict[str, str]]) -> str:
    """บล็อก "อ่านเพิ่มเติม" แบบข้อความ ต่อท้าย answer (สำหรับ client ที่แสดงแค่ text)"""
    lines = []
    for ref in refs:
        label = f"- {ref['title']}" + (f" หน้า {ref['page']}" if ref["page"] else "")
        if ref["url"]:
            label += f"\n  {ref['url']}"
        lines.append(label)
    return f"\n\n{_REF_HEADER}\n" + "\n".join(lines) if lines else ""


_SUGGEST_RE = re.compile(r"^\s*ถามต่อ\s*:\s*(.*)$", re.MULTILINE)


def _split_suggestions(text: str) -> tuple[str, list[str]]:
    """แยกบรรทัด "ถามต่อ: a | b | c" ออกจากคำตอบ → (คำตอบที่ไม่มีบรรทัดนี้, [a, b, c])"""
    suggestions: list[str] = []
    for m in _SUGGEST_RE.finditer(text):
        for q in re.split(r"\s*[|｜]\s*", m.group(1)):
            q = q.strip(" -•\"'“”")
            if q and q not in suggestions:
                suggestions.append(q)
    text = _SUGGEST_RE.sub("", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip(), suggestions[:3]


def _split_summary(text: str) -> tuple[str, str]:
    """ย่อหน้าแรก = summary (คำตอบตรง ๆ), ที่เหลือ = body"""
    parts = text.strip().split("\n\n", 1)
    return parts[0].strip(), (parts[1].strip() if len(parts) > 1 else "")


def _result(session_id: str, answer: str, answer_type: str, body_text: str,
            refs: list[dict[str, str]] | None = None,
            suggestions: list[str] | None = None) -> dict[str, Any]:
    """รูปแบบผลลัพธ์ของ run_chat
    answer      — ข้อความเต็ม (คำตอบ + บล็อกอ่านเพิ่มเติม) สำหรับ client ที่แสดงแค่ text (LINE bot เดิม)
    answer_type — greeting | no_context | no_info | rag
    summary/body/references/suggestions — แยกส่วนสำหรับ client ที่จัดหน้าเองได้ (Flex Message)
    sources     — ว่างเสมอ เพื่อให้ LINE bot เดิมไม่สร้างรายการอ้างอิงซ้ำ"""
    summary, body = _split_summary(body_text)
    return {
        "session_id":  session_id,
        "answer":      answer,
        "answer_type": answer_type,
        "summary":     summary,
        "body":        body,
        "references":  refs or [],
        "suggestions": suggestions or [],
        "sources":     [],
    }


def _strip_markdown(text: str) -> str:
    """ล้าง markdown ที่ LINE แสดงไม่ได้: **ตัวหนา**, # หัวข้อ, * bullet"""
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = text.replace("**", "")
    text = re.sub(r"^\s{0,3}#{1,6}\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"^(\s*)[*•]\s+", r"\1- ", text, flags=re.MULTILINE)
    text = re.sub(r"[ \t]+$", "", text, flags=re.MULTILINE)   # "  " ท้ายบรรทัด (markdown line break)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# คำย่อราชการที่ LLM ยังหลุดมาแม้ prompt จะห้าม → แทนด้วยคำที่คนทั่วไปเข้าใจ
_PLAIN_WORDS = [
    (re.compile(r"องค์กรปกครองส่วนท้องถิ่น\s*\(อปท\.?\)|องค์กรปกครองส่วนท้องถิ่น|อปท\.?"), "เทศบาล/อบต."),
    (re.compile(r"ศูนย์พัฒนาการจัดสวัสดิการสังคมผู้สูงอายุ\s*\(ศพส\.?\)"), "ศูนย์พัฒนาการจัดสวัสดิการสังคมผู้สูงอายุ"),
    (re.compile(r"ศพส\.?"), "ศูนย์พัฒนาการจัดสวัสดิการสังคมผู้สูงอายุ"),
]


def _plain_words(text: str) -> str:
    for pattern, repl in _PLAIN_WORDS:
        text = pattern.sub(repl, text)
    return text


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
แปลงข้อความของผู้ใช้เป็นคำค้น สำหรับค้นเอกสารบริการและสวัสดิการของกระทรวง พม.

หัวข้อที่มีในฐานเอกสาร:
{catalog}

ประวัติการสนทนา:
{history}

ข้อความล่าสุดของผู้ใช้: {query}

วิธีเขียนคำค้น:
- เขียนเป็นคำหรือวลีสั้น ๆ 3-12 คำ คั่นด้วยเว้นวรรค ไม่ต้องเป็นประโยค
- ถ้ามีหัวข้อในรายการด้านบนที่ตรงกับเรื่องของผู้ใช้ ให้ใส่ชื่อหัวข้อนั้น (1-2 หัวข้อ) ตามที่เขียนในรายการ
- เก็บคำสำคัญจากข้อความของผู้ใช้ไว้ด้วย เช่น กลุ่มคน อายุ ปัญหา สิ่งที่อยากได้
- ถ้าข้อความล่าสุดเป็นการถามต่อ ให้เติมเรื่องที่กำลังคุยจากประวัติลงไป ให้เข้าใจได้โดยไม่ต้องอ่านประวัติ
- ห้ามใส่ชื่อหน่วยงานนอกกระทรวง พม. ห้ามเดาคำตอบ ห้ามใส่ตัวเลขหรือจำนวนเงินที่ผู้ใช้ไม่ได้พูด

ตอบเฉพาะคำค้น 1 บรรทัด:\
"""

_catalog_cache: str | None = None


def _topic_catalog() -> str:
    """รายชื่อหัวข้อในฐานเอกสาร (ชื่อบริการในคู่มือ + ชื่อเอกสาร PDF) ให้ LLM ใช้คำเดียวกับเอกสาร
    ผู้ใช้มักพิมพ์ภาษาพูด ("ถูกสามีทำร้าย") แต่เอกสารใช้คำทางการ ("ความรุนแรงในครอบครัว")"""
    global _catalog_cache
    if _catalog_cache is None:
        from .retriever import get_index
        seen: list[str] = []
        for rec in get_index().records:
            meta = rec.get("metadata", {})
            t = (meta.get("title") if meta.get("service_id") else meta.get("doc_title")) or ""
            t = re.sub(r"^\d+(\.\d+)*\s*", "", t).strip()
            if t and t not in seen:
                seen.append(t)
        _catalog_cache = "\n".join(f"- {t}" for t in seen)
    return _catalog_cache


def _rewrite_query(query: str, memory: SessionMemory) -> str:
    """เขียนคำถามเป็นคำค้นสั้น ๆ ที่ใช้คำเดียวกับเอกสาร (ทำทุกคำถาม ไม่ใช่เฉพาะตอนถามต่อ)
    ถ้าเรียก LLM ไม่สำเร็จหรือได้ค่าว่าง คืนคำถามเดิม"""
    msgs = memory.messages
    recent = msgs[-4:]
    history_lines = []
    for m in recent:
        role = "ผู้ใช้" if isinstance(m, HumanMessage) else "บอท"
        history_lines.append(f"{role}: {m.content[:200]}")
    history_str = "\n".join(history_lines) or "(ไม่มี)"

    prompt = _REWRITE_PROMPT.format(catalog=_topic_catalog(), history=history_str, query=query)
    rewrite_llm = ChatOpenAI(
        model=LLM_MODEL,
        base_url=LLM_BINDING_HOST,
        api_key=LLM_BINDING_API_KEY,
        temperature=0.1,
        max_tokens=2000,   # โมเดลใช้ token ส่วนหนึ่งคิดก่อนตอบ ถ้าน้อยไปจะได้คำตอบว่าง
    )
    try:
        rewritten = rewrite_llm.invoke([HumanMessage(content=prompt)]).content or ""
    except Exception as exc:
        logger.warning("Query rewrite failed, using original query: %s", exc)
        return query
    # strip zero-width chars + quotes, เอาบรรทัดแรก
    rewritten = "".join(ch for ch in rewritten if unicodedata.category(ch) != "Cf")
    rewritten = rewritten.strip().strip('"').strip("'").strip()
    rewritten = (rewritten.splitlines() or [""])[0].strip()
    logger.info("Query rewrite: %r → %r", query, rewritten)
    return rewritten or query


def _retrieve(query: str, search_query: str) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """ดึง candidate จากทั้งข้อความเดิมและคำค้นที่เขียนใหม่ แล้ว rerank ด้วยคำค้น
    (ทดสอบกับคำถามภาษาพูด 16 ข้อ: ค้นเจอบริการที่ถูก 15-16 ข้อ เดิมเจอ 7 ข้อ โดยใช้เวลาเท่าเดิม)"""
    return hybrid_search(
        query,
        top_k_final=TOP_K_FINAL,
        rerank_threshold=RERANK_THRESHOLD,
        extra_queries=[search_query],
        rerank_query=search_query,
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


# ─── ตรวจคำตอบกับเอกสาร ─────────────────────────────────────────────────────
# prompt สั่งให้ตอบจากเอกสารเท่านั้นแล้ว แต่ LLM ยังเติมรายละเอียดเองได้บ้าง (เช่น ค่าธรรมเนียมที่เอกสารไม่ได้พูดถึง)
# จึงให้ LLM อีกรอบตรวจทีละบรรทัด แล้วตัดบรรทัดที่ไม่มีเอกสารรองรับออกด้วยโค้ด (LLM ไม่ได้เขียนคำตอบใหม่)

_VERIFY_PROMPT = """\
คุณเป็นผู้ตรวจคำตอบของแชทบอทสวัสดิการ ตรวจว่าแต่ละบรรทัดของคำตอบมีข้อมูลรองรับในเอกสารหรือไม่

เอกสาร:
{context}

คำถามของผู้ใช้: {query}

คำตอบ (มีเลขบรรทัดกำกับ):
{numbered}

เกณฑ์:
- บรรทัดที่ไม่ผ่าน คือบรรทัดที่มีข้อมูลซึ่งเอกสารไม่ได้เขียนไว้ เช่น จำนวนเงิน ขั้นตอน เอกสารที่ต้องใช้ สถานที่ หน่วยงาน เบอร์โทร ระยะเวลา เงื่อนไข หรือสิทธิ
- ถ้าความหมายตรงกับเอกสาร แม้ใช้คำต่างกันหรือสรุปให้สั้นลง ถือว่าผ่าน
- ข้อมูลที่ผู้ใช้บอกเอง เช่น อายุ หรือคนที่ถามแทน ถือว่าผ่าน
- หัวข้อสั้น ๆ เช่น "ต้องทำอะไรบ้าง" "ใครได้บ้าง" และบรรทัดที่แนะนำให้โทรสายด่วน 1300 ถือว่าผ่านเสมอ
- คำว่า "เทศบาล/อบต." หรือ "เทศบาลหรือ อบต." ใช้แทน "องค์กรปกครองส่วนท้องถิ่น" ได้

ตอบบรรทัดเดียว: เลขบรรทัดที่ไม่ผ่าน คั่นด้วยจุลภาค เช่น 3,5 หรือตอบว่า ผ่าน ถ้าทุกบรรทัดผ่าน\
"""

_UNVERIFIED_REPLY = (
    "หนูยังไม่มีข้อมูลเรื่องนี้ที่ยืนยันได้ค่ะ\n\n"
    "สอบถามเพิ่มเติมได้ที่สายด่วน 1300 (ศูนย์ช่วยเหลือสังคม กระทรวง พม.) โทรฟรี 24 ชั่วโมงค่ะ"
)
_LIST_ITEM_RE = re.compile(r"^\s*\d+[.)]\s*")
_REMOVED_NOTE = "รายละเอียดอื่น ๆ สอบถามเพิ่มเติมได้ที่สายด่วน 1300 ค่ะ"
_PARTIAL_LEAD = "ข้อมูลที่หนูมีเกี่ยวกับเรื่องนี้ค่ะ"


def _is_heading(line: str) -> bool:
    t = line.strip()
    return bool(t) and not _LIST_ITEM_RE.match(t) and len(t) <= 40 and not t.endswith("ค่ะ") and ":" not in t


def _drop_lines(answer: str, drop: set[int]) -> str:
    """ตัดบรรทัดตาม index, ตัดหัวข้อที่ไม่เหลือรายการ, เรียงเลขรายการใหม่"""
    lines = [l for i, l in enumerate(answer.split("\n")) if i not in drop]
    out: list[str] = []
    for i, line in enumerate(lines):
        if _is_heading(line):
            nxt = next((l for l in lines[i + 1:] if l.strip()), "")
            if not _LIST_ITEM_RE.match(nxt):
                continue
        out.append(line)
    n = 0
    for i, line in enumerate(out):
        m = _LIST_ITEM_RE.match(line)
        if m:
            n += 1
            out[i] = f"{n}. " + line[m.end():]
        elif line.strip():
            n = 0
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()
    if "1300" not in text:
        parts = text.split("\n")
        at = next((i for i, l in enumerate(parts) if l.startswith("ติดต่อ:")), len(parts))
        parts.insert(at, _REMOVED_NOTE)
        text = "\n".join(parts)
    return text


def _verify_answer(answer: str, context: str, query: str) -> tuple[str, list[str]]:
    """คืน (คำตอบที่ตัดบรรทัดไม่มีเอกสารรองรับออกแล้ว, บรรทัดที่ถูกตัด)
    บรรทัดแรก (คำตอบตรง ๆ) ไม่ผ่าน → ตัดทิ้งแล้วตอบเฉพาะส่วนที่ผ่าน ถ้าไม่เหลือเนื้อหาเลย แทนด้วยข้อความแนะนำ 1300
    หัวข้อและบรรทัดสายด่วน 1300 ไม่ถูกตัด (ตัวตรวจชอบตัดทั้งที่ไม่ได้เป็นข้อมูล)
    ตรวจไม่สำเร็จ → คืนคำตอบเดิม (บันทึก warning)"""
    lines = answer.split("\n")
    idx = [i for i, l in enumerate(lines) if l.strip()]
    if not idx:
        return answer, []
    numbered = "\n".join(f"{n}: {lines[i]}" for n, i in enumerate(idx, 1))
    verifier = ChatOpenAI(
        model=LLM_MODEL,
        base_url=LLM_BINDING_HOST,
        api_key=LLM_BINDING_API_KEY,
        temperature=0,
        max_tokens=2000,
    )
    try:
        verdict = verifier.invoke([HumanMessage(content=_VERIFY_PROMPT.format(
            context=context, query=query, numbered=numbered))]).content or ""
    except Exception as exc:
        logger.warning("Answer verification failed, keeping answer: %s", exc)
        return answer, []
    verdict = "".join(ch for ch in verdict if unicodedata.category(ch) != "Cf").strip()
    flagged = {int(x) for x in re.findall(r"\d+", verdict) if 1 <= int(x) <= len(idx)}
    nums = {n for n in flagged if not _is_heading(lines[idx[n - 1]]) and "1300" not in lines[idx[n - 1]]}
    if not nums:
        if flagged:
            # ตัวตรวจชี้เฉพาะหัวข้อหรือบรรทัด 1300 ซึ่งไม่ใช่ข้อมูล จึงไม่ตัด
            logger.info("Verification flagged only headings/1300 lines %s, keeping answer", sorted(flagged))
        elif "ผ่าน" not in verdict:
            logger.warning("Answer verification unparseable, keeping answer: %r", verdict[:200])
        return answer, []
    removed = [lines[idx[n - 1]] for n in sorted(nums)]
    logger.info("Verification removed %d line(s): %r", len(removed), removed)
    drop = {idx[n - 1] for n in nums}
    if 1 in nums:
        kept = [lines[i] for i in idx if i not in drop]
        if not any(not _is_heading(l) and "1300" not in l and not l.startswith("ติดต่อ:") for l in kept):
            return _UNVERIFIED_REPLY, removed
        return _PARTIAL_LEAD + "\n\n" + _drop_lines(answer, drop), removed
    return _drop_lines(answer, drop), removed


# ปุ่มถามต่อหลังคำทักทาย (หัวข้อที่เอกสารตอบได้ดี)
_GREETING_SUGGESTIONS = ["เบี้ยยังชีพผู้สูงอายุ", "สิทธิรักษาพยาบาล", "ลดค่าเดินทาง"]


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
            return _result(session_id, answer, "greeting", answer, suggestions=_GREETING_SUGGESTIONS)
        # ──────────────────────────────────────────────────────────────────────

        # 1. ดึงเอกสาร — เขียนคำถามเป็นคำค้นที่ใช้คำเดียวกับเอกสารก่อนทุกครั้ง
        t_ret = time.perf_counter()
        search_query = _rewrite_query(query, memory)
        source_records, retrieval_stats = _retrieve(query, search_query)
        retrieval_stats["search_query"] = search_query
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
            return _result(session_id, answer, "no_context", answer)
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
        # แยกบรรทัด "ถามต่อ:" ก่อน เพราะการตัดส่วนอ้างอิงด้านล่างตัดทุกอย่างหลังหัวข้อทิ้ง
        answer, suggestions = _split_suggestions(answer)
        raw_answer = re.sub(r'(\n|^)(📄\s*)?(แหล่งอ้างอิง|อ้างอิง|อ่านเพิ่มเติม)\s*(:|\n).*', '', answer, flags=re.IGNORECASE | re.DOTALL).strip()
        # ลบ marker ขยะพวก 【4†L1-L3】 ที่เป็นรูปแบบ AI ด้วย
        raw_answer = re.sub(r'【\d+†.*】', '', raw_answer).strip()
        # LINE แสดง markdown ไม่ได้ และ LLM ยังเผลอใช้แม้ system prompt จะห้าม → ล้างทิ้ง
        raw_answer = _plain_words(_strip_markdown(raw_answer))
        # ตัดบรรทัดที่เอกสารไม่รองรับ (ข้ามคำตอบที่บอกว่าไม่มีข้อมูลอยู่แล้ว)
        if not _NO_INFO_RE.search(raw_answer):
            t_ver = time.perf_counter()
            raw_answer, removed = _verify_answer(raw_answer, context, query)
            llm_ms += (time.perf_counter() - t_ver) * 1000
            retrieval_stats["verify_removed"] = removed

        # 4. บันทึก memory (เก็บ answer ที่ยังไม่มี ref เพื่อไม่ให้ ref วนซ้ำใน history)
        memory.add_user_message(query)
        memory.add_ai_message(raw_answer)
        mem_after = memory.token_count()

        # 5. sources (สำหรับ log) + บล็อก "อ่านเพิ่มเติม" ต่อท้าย answer
        sources = [
            {
                "chunk_id":     r.get("chunk_id", ""),
                "title":        _best_title(r.get("metadata", {}), r.get("chunk_id", "")),
                "source_file":  r.get("metadata", {}).get("source_file", ""),
                "page_range":   r.get("metadata", {}).get("page_range", ""),
                "rerank_score": round(r.get("rerank_score", 0.0), 4),
            }
            for r in source_records
        ]
        if _NO_INFO_RE.search(raw_answer):
            answer_type, refs, suggestions = "no_info", [], []
        else:
            answer_type, refs = "rag", _select_refs(source_records, public_base_url)
        answer_with_ref = raw_answer + _format_ref_block(refs)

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

        return _result(session_id, answer_with_ref, answer_type, raw_answer, refs, suggestions)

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
