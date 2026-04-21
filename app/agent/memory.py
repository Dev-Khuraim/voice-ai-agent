"""Per-session conversation memory with a rolling window."""
import time
from dataclasses import dataclass, field
from typing import Literal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from app.config import get_settings

_SYSTEM_PROMPT = """\
You are a helpful, concise voice assistant. You respond in spoken English — short,
natural sentences suitable for text-to-speech. Avoid markdown, bullet points, and
long lists. When you use a tool, briefly explain what you found before giving the answer.
Keep responses under 3 sentences unless the user explicitly asks for more detail.
"""


@dataclass
class Session:
    session_id: str
    messages: list[BaseMessage] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    last_active: float = field(default_factory=time.time)

    def __post_init__(self):
        self.messages = [SystemMessage(content=_SYSTEM_PROMPT)]

    def add_human(self, text: str) -> None:
        self.messages.append(HumanMessage(content=text))
        self._trim()
        self.last_active = time.time()

    def add_ai(self, text: str) -> None:
        self.messages.append(AIMessage(content=text))
        self.last_active = time.time()

    def _trim(self) -> None:
        s = get_settings()
        # Keep system message + last N turns (each turn = 2 messages)
        max_msgs = 1 + s.max_history_turns * 2
        if len(self.messages) > max_msgs:
            self.messages = [self.messages[0]] + self.messages[-(max_msgs - 1):]

    @property
    def is_expired(self) -> bool:
        return time.time() - self.last_active > get_settings().session_timeout_seconds


class SessionStore:
    def __init__(self):
        self._sessions: dict[str, Session] = {}

    def get_or_create(self, session_id: str) -> Session:
        self._purge_expired()
        if session_id not in self._sessions:
            self._sessions[session_id] = Session(session_id=session_id)
        return self._sessions[session_id]

    def delete(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    def _purge_expired(self) -> None:
        expired = [sid for sid, s in self._sessions.items() if s.is_expired]
        for sid in expired:
            del self._sessions[sid]

    @property
    def active_count(self) -> int:
        return len(self._sessions)


# Global singleton
session_store = SessionStore()
