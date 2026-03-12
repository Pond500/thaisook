"""
memory.py — In-memory session store (LangChain v1 compatible)
  - ผูก session_id กับ InMemoryChatMessageHistory
  - Token trimming: ตัด message เก่าออกเมื่อเกิน max_token (4 chars ≈ 1 token)
  - ไม่ persist (หายเมื่อ restart)
"""
from __future__ import annotations

import threading
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.chat_history import InMemoryChatMessageHistory

from .config import MEMORY_MAX_TOKEN


def _count_tokens_approx(messages: list[BaseMessage]) -> int:
    """นับ token แบบประมาณ (4 chars ≈ 1 token)"""
    return sum(len(msg.content) // 4 + 1 for msg in messages)


def _trim_to_token_limit(
    messages: list[BaseMessage],
    max_tokens: int,
) -> list[BaseMessage]:
    """ตัด message เก่าออกจากหัวทีละคู่ (human+ai) จนกว่า token <= max_tokens"""
    while len(messages) > 2 and _count_tokens_approx(messages) > max_tokens:
        messages = messages[2:]
    return messages


class SessionMemory:
    """Memory สำหรับ 1 session"""

    def __init__(self, max_token: int = MEMORY_MAX_TOKEN) -> None:
        self.history = InMemoryChatMessageHistory()
        self.max_token = max_token

    def add_user_message(self, content: str) -> None:
        self.history.add_user_message(content)
        self._trim()

    def add_ai_message(self, content: str) -> None:
        self.history.add_ai_message(content)
        self._trim()

    def _trim(self) -> None:
        msgs = list(self.history.messages)
        trimmed = _trim_to_token_limit(msgs, self.max_token)
        if len(trimmed) < len(msgs):
            self.history.clear()
            for msg in trimmed:
                if isinstance(msg, HumanMessage):
                    self.history.add_user_message(msg.content)
                elif isinstance(msg, AIMessage):
                    self.history.add_ai_message(msg.content)

    @property
    def messages(self) -> list[BaseMessage]:
        return self.history.messages

    def get_history_dicts(self) -> list[dict[str, str]]:
        result = []
        for msg in self.messages:
            role = "user" if isinstance(msg, HumanMessage) else "assistant"
            result.append({"role": role, "content": msg.content})
        return result

    def token_count(self) -> int:
        return _count_tokens_approx(self.messages)


class SessionStore:
    """Thread-safe in-memory store: session_id → SessionMemory"""

    def __init__(self) -> None:
        self._store: dict[str, SessionMemory] = {}
        self._lock = threading.Lock()

    def get_or_create(self, session_id: str) -> SessionMemory:
        with self._lock:
            if session_id not in self._store:
                self._store[session_id] = SessionMemory()
            return self._store[session_id]

    def get(self, session_id: str) -> SessionMemory | None:
        with self._lock:
            return self._store.get(session_id)

    def delete(self, session_id: str) -> bool:
        with self._lock:
            if session_id in self._store:
                del self._store[session_id]
                return True
            return False

    def list_sessions(self) -> list[str]:
        with self._lock:
            return list(self._store.keys())

    def get_history(self, session_id: str) -> list[dict[str, Any]] | None:
        mem = self.get(session_id)
        if mem is None:
            return None
        return mem.get_history_dicts()


# Singleton
session_store = SessionStore()
