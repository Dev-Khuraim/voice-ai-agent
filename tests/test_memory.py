"""Tests for session memory and rolling-window trimming."""
import time

import pytest

from app.agent.memory import Session, SessionStore


def test_session_starts_with_system_message():
    s = Session(session_id="test")
    assert len(s.messages) == 1
    assert s.messages[0].__class__.__name__ == "SystemMessage"


def test_add_human_appends_message():
    s = Session(session_id="test")
    s.add_human("Hello")
    assert len(s.messages) == 2
    assert s.messages[-1].__class__.__name__ == "HumanMessage"
    assert s.messages[-1].content == "Hello"


def test_add_ai_appends_message():
    s = Session(session_id="test")
    s.add_human("Hi")
    s.add_ai("Hello!")
    assert s.messages[-1].__class__.__name__ == "AIMessage"


def test_trim_keeps_system_message(monkeypatch):
    monkeypatch.setenv("MAX_HISTORY_TURNS", "2")
    from app.config import get_settings
    get_settings.cache_clear()

    s = Session(session_id="test")
    for i in range(10):
        s.add_human(f"question {i}")
        s.add_ai(f"answer {i}")

    assert s.messages[0].__class__.__name__ == "SystemMessage"

    get_settings.cache_clear()


def test_session_not_expired_initially():
    s = Session(session_id="test")
    assert not s.is_expired


def test_session_store_creates_new():
    store = SessionStore()
    s = store.get_or_create("abc")
    assert s.session_id == "abc"


def test_session_store_returns_same_session():
    store = SessionStore()
    s1 = store.get_or_create("xyz")
    s1.add_human("test")
    s2 = store.get_or_create("xyz")
    assert len(s2.messages) == 2


def test_session_store_delete():
    store = SessionStore()
    store.get_or_create("to-delete")
    assert store.active_count == 1
    store.delete("to-delete")
    assert store.active_count == 0


def test_session_store_active_count():
    store = SessionStore()
    store.get_or_create("s1")
    store.get_or_create("s2")
    store.get_or_create("s3")
    assert store.active_count == 3
