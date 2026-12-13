"""
line_bot.py — LINE Messaging API webhook สำหรับ "น้องสุขใจ"

Flow ต่อข้อความ:
  1. ตรวจลายเซ็น X-Line-Signature (HMAC-SHA256 ด้วย channel secret)
  2. ตอบ 200 ให้ LINE ทันที แล้วประมวลผลใน background (RAG ใช้ 10–25 วินาที)
  3. แสดงจุด "กำลังพิมพ์" (loading animation) ระหว่างรอ
  4. run_chat → แปลงผลเป็นการ์ด Flex Message + ปุ่มถามต่อ (Quick Reply)
  5. ตอบด้วย reply API (ไม่เสียโควต้า) — ถ้าการ์ดถูกปฏิเสธ ส่งข้อความธรรมดาแทน
     ถ้า reply token ใช้ไม่ได้แล้ว ค่อย push (เสียโควต้า)

Session memory ใช้ key "line:<userId|groupId|roomId>"
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
from typing import Any

import httpx
from fastapi import APIRouter, BackgroundTasks, Header, HTTPException, Request

from .chain import run_chat
from .config import LINE_CHANNEL_ACCESS_TOKEN, LINE_CHANNEL_SECRET, PUBLIC_BASE_URL
from .memory import session_store

logger = logging.getLogger(__name__)
router = APIRouter(tags=["LINE"])

_API = "https://api.line.me/v2/bot"
_http = httpx.Client(timeout=15)

MAX_QUERY_CHARS = 500
HOTLINE = "1300"
RESET_WORDS = {"เริ่มใหม่", "เริ่มต้นใหม่", "ล้างประวัติ", "reset"}

_MSG_NON_TEXT = "ตอนนี้หนูอ่านได้แค่ข้อความตัวอักษรนะคะ พิมพ์คำถามมาได้เลยค่ะ 😊"
_MSG_RESET = "เริ่มคุยเรื่องใหม่ได้เลยค่ะ พิมพ์คำถาม หรือกดเมนูด้านล่างได้เลยนะคะ"
_MSG_ERROR = (
    "ขอโทษนะคะ ตอนนี้ระบบขัดข้องชั่วคราว ลองถามใหม่อีกครั้งในอีกสักครู่นะคะ\n\n"
    f"ถ้าเร่งด่วน โทรสายด่วน {HOTLINE} ได้ตลอด 24 ชั่วโมงค่ะ"
)

# สีหลักของการ์ด
_C_PRIMARY = "#1B6E4F"
_C_TEXT = "#222222"
_C_MUTED = "#777777"


# ─── LINE API helpers ────────────────────────────────────────────────────────

def _headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {LINE_CHANNEL_ACCESS_TOKEN}"}


def _post(path: str, body: dict) -> tuple[bool, str]:
    try:
        r = _http.post(f"{_API}{path}", headers=_headers(), json=body)
    except httpx.HTTPError as e:
        logger.warning("LINE %s network error: %s", path, e)
        return False, str(e)
    if 200 <= r.status_code < 300:  # loading/start ตอบ 202
        return True, ""
    logger.warning("LINE %s → %s %s", path, r.status_code, r.text[:500])
    return False, r.text


def _reply(reply_token: str, messages: list[dict]) -> tuple[bool, str]:
    return _post("/message/reply", {"replyToken": reply_token, "messages": messages})


def _push(to: str, messages: list[dict]) -> tuple[bool, str]:
    return _post("/message/push", {"to": to, "messages": messages})


def _start_loading(user_id: str) -> None:
    # ใช้ได้เฉพาะแชท 1:1 — หายเองเมื่อ bot ส่งข้อความ หรือครบเวลา
    _post("/chat/loading/start", {"chatId": user_id, "loadingSeconds": 60})


def _send(reply_token: str, to: str | None, messages: list[dict], fallback_text: str) -> None:
    """ส่งข้อความ โดยมีทางสำรอง: การ์ดถูกปฏิเสธ → ข้อความธรรมดา, reply token หมดอายุ → push"""
    ok, err = _reply(reply_token, messages)
    if ok:
        return
    text_only = [_text(fallback_text)]
    if "reply token" not in err.lower():
        ok, err = _reply(reply_token, text_only)  # request ที่ถูกปฏิเสธไม่ได้ใช้ token ไป
        if ok:
            return
    if to and not _push(to, messages)[0]:
        _push(to, text_only)


# ─── Message builders (pure functions) ───────────────────────────────────────

def _trunc(s: str, n: int) -> str:
    return s if len(s) <= n else s[: n - 1] + "…"


def _text(text: str) -> dict:
    return {"type": "text", "text": _trunc(text, 5000)}


def _quick_reply(suggestions: list[str]) -> dict | None:
    items = [
        {"type": "action", "action": {"type": "message", "label": _trunc(q, 20), "text": _trunc(q, 300)}}
        for q in suggestions[:13]
    ]
    return {"items": items} if items else None


def _footer(result: dict) -> list[dict]:
    contents: list[dict] = []
    refs = result.get("references") or []
    if refs:
        contents.append({"type": "text", "text": "📄 อ่านเพิ่มเติม", "size": "sm", "color": _C_MUTED})
    for ref in refs:
        page = f"หน้า {ref['page']}" if ref.get("page") else ""
        url = ref.get("url", "")
        if url.startswith("https://"):
            # ชื่อเอกสารเป็นข้อความ (ยาวได้) + ปุ่มสั้น ๆ (label ของ action จำกัด 20 ตัวอักษร)
            contents.append({"type": "text", "text": ref["title"], "size": "sm", "color": _C_TEXT, "wrap": True, "margin": "md"})
            contents.append({
                "type": "button", "style": "secondary", "height": "sm",
                "action": {"type": "uri", "label": _trunc(f"เปิดเอกสาร {page}".strip(), 20), "uri": url},
            })
        else:  # คู่มือบริการ ไม่มีไฟล์ให้เปิด → แสดงเป็นข้อความ
            contents.append({"type": "text", "text": f"{ref['title']} {page}".strip(), "size": "sm", "color": _C_MUTED, "wrap": True, "margin": "md"})
    if result.get("answer_type") in ("no_context", "no_info"):
        contents.append({
            "type": "button", "style": "primary", "color": _C_PRIMARY, "height": "sm",
            "action": {"type": "uri", "label": f"📞 โทรสายด่วน {HOTLINE}", "uri": f"tel:{HOTLINE}"},
        })
    return contents


def build_messages(result: dict) -> list[dict]:
    """ผลจาก run_chat → ข้อความ LINE (การ์ด Flex 1 ใบ + Quick Reply)"""
    summary = result.get("summary") or result.get("answer", "")
    body = result.get("body", "")

    body_contents: list[dict] = [
        {"type": "text", "text": summary, "weight": "bold", "size": "lg", "color": _C_PRIMARY, "wrap": True},
    ]
    if body:
        body_contents += [
            {"type": "separator", "margin": "lg"},
            {"type": "text", "text": body, "size": "md", "color": _C_TEXT, "wrap": True, "margin": "lg"},
        ]
    bubble: dict[str, Any] = {
        "type": "bubble",
        "size": "giga",
        "body": {"type": "box", "layout": "vertical", "contents": body_contents},
    }
    footer = _footer(result)
    if footer:
        bubble["footer"] = {"type": "box", "layout": "vertical", "spacing": "sm", "contents": footer}

    msg: dict[str, Any] = {"type": "flex", "altText": _trunc(summary, 400), "contents": bubble}
    qr = _quick_reply(result.get("suggestions") or [])
    if qr:
        msg["quickReply"] = qr
    return [msg]


# ─── Event handling ──────────────────────────────────────────────────────────

def _chat_target(source: dict) -> str | None:
    return source.get("groupId") or source.get("roomId") or source.get("userId")


def _answer(reply_token: str, source: dict, query: str) -> None:
    to = _chat_target(source)
    session_id = f"line:{to}"
    if query.strip().lower() in RESET_WORDS:
        session_store.delete(session_id)
        _reply(reply_token, [_text(_MSG_RESET)])
        return
    if source.get("type") == "user" and source.get("userId"):
        _start_loading(source["userId"])
    try:
        result = run_chat(
            session_store=session_store,
            session_id=session_id,
            query=query[:MAX_QUERY_CHARS],
            public_base_url=f"{PUBLIC_BASE_URL}/doc",
        )
    except Exception:
        logger.exception("LINE run_chat error")
        _send(reply_token, to, [_text(_MSG_ERROR)], _MSG_ERROR)
        return
    _send(reply_token, to, build_messages(result), result["answer"])


def handle_event(event: dict) -> None:
    if event.get("deliveryContext", {}).get("isRedelivery"):
        return  # LINE ส่งซ้ำ (เราตอบไปแล้ว) — ไม่ตอบซ้ำ
    reply_token = event.get("replyToken")
    if not reply_token:
        return
    source = event.get("source", {})
    etype = event.get("type")

    if etype == "follow":  # เพิ่มเพื่อน / เลิกบล็อก → ทักทาย
        _answer(reply_token, source, "สวัสดี")
    elif etype == "message":
        message = event.get("message", {})
        if message.get("type") == "text":
            _answer(reply_token, source, message.get("text", ""))
        else:
            _reply(reply_token, [_text(_MSG_NON_TEXT)])


# ─── Webhook endpoint ────────────────────────────────────────────────────────

def _valid_signature(body: bytes, signature: str | None) -> bool:
    if not signature:
        return False
    digest = hmac.new(LINE_CHANNEL_SECRET.encode(), body, hashlib.sha256).digest()
    return hmac.compare_digest(base64.b64encode(digest).decode(), signature)


@router.post("/line/webhook", summary="LINE Messaging API webhook")
async def line_webhook(
    request: Request,
    background: BackgroundTasks,
    x_line_signature: str | None = Header(default=None),
) -> dict[str, str]:
    if not LINE_CHANNEL_SECRET or not LINE_CHANNEL_ACCESS_TOKEN:
        raise HTTPException(status_code=503, detail="LINE bot ยังไม่ได้ตั้งค่า token")
    body = await request.body()
    if not _valid_signature(body, x_line_signature):
        raise HTTPException(status_code=400, detail="invalid signature")
    for event in json.loads(body).get("events", []):
        # handle_event เป็นฟังก์ชัน sync → FastAPI รันใน threadpool ไม่บล็อก event loop
        background.add_task(handle_event, event)
    return {"status": "ok"}
