"""
WebSocket protocol tests — verifies message routing and error handling
without making real STT/LLM/TTS calls.
"""
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(autouse=True)
def clear_settings():
    from app.config import get_settings
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_http_health():
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_ws_ping_pong():
    with TestClient(app).websocket_connect("/ws") as ws:
        # Consume the "connected" message
        msg = json.loads(ws.receive_text())
        assert msg["type"] == "connected"
        assert "session_id" in msg

        ws.send_text(json.dumps({"type": "ping"}))
        pong = json.loads(ws.receive_text())
        assert pong["type"] == "pong"


def test_ws_unknown_type():
    with TestClient(app).websocket_connect("/ws") as ws:
        ws.receive_text()  # connected
        ws.send_text(json.dumps({"type": "unknown_msg"}))
        error = json.loads(ws.receive_text())
        assert error["type"] == "error"


def test_ws_text_triggers_agent(monkeypatch):
    mock_result = MagicMock()
    mock_result.response_text = "The answer is 42."
    mock_result.tool_calls_made = []

    mock_synth = MagicMock()
    mock_synth.audio_bytes = b"fake-mp3-data"
    mock_synth.format = "mp3"

    with patch("app.ws.handler.run_agent", return_value=mock_result), \
         patch("app.ws.handler.synthesize", return_value=mock_synth):

        with TestClient(app).websocket_connect("/ws") as ws:
            ws.receive_text()  # connected
            ws.send_text(json.dumps({"type": "text", "text": "What is 6 times 7?"}))

            thinking = json.loads(ws.receive_text())
            assert thinking["type"] == "thinking"

            response = json.loads(ws.receive_text())
            assert response["type"] == "response"
            assert "42" in response["text"]

            audio = json.loads(ws.receive_text())
            assert audio["type"] == "audio"
            assert audio["format"] == "mp3"


def test_ws_empty_text_ignored():
    with TestClient(app).websocket_connect("/ws") as ws:
        ws.receive_text()  # connected
        ws.send_text(json.dumps({"type": "text", "text": "   "}))
        # No messages should be produced for empty text
        # Connection stays alive
        ws.send_text(json.dumps({"type": "ping"}))
        pong = json.loads(ws.receive_text())
        assert pong["type"] == "pong"
