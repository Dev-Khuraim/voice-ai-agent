"""
WebSocket handler — orchestrates the full voice pipeline per connection.

Protocol (JSON messages over WebSocket):

Client → Server:
  {"type": "audio",      "data": "<base64-encoded audio bytes>", "mime": "audio/webm"}
  {"type": "text",       "text": "typed message (bypass STT)"}
  {"type": "ping"}

Server → Client:
  {"type": "transcript", "text": "...",  "duration_s": 1.2}
  {"type": "thinking",   "tools": [...]}   (while agent runs)
  {"type": "response",   "text": "..."}
  {"type": "audio",      "data": "<base64 mp3>", "format": "mp3"}
  {"type": "error",      "message": "..."}
  {"type": "pong"}
"""
import base64
import json
import logging
import uuid

from fastapi import WebSocket, WebSocketDisconnect

from app.agent.graph import run_agent
from app.agent.memory import session_store
from app.stt.whisper import transcribe
from app.tts.synthesizer import synthesize

logger = logging.getLogger(__name__)


async def _send(ws: WebSocket, payload: dict) -> None:
    await ws.send_text(json.dumps(payload))


async def handle_connection(websocket: WebSocket, session_id: str | None = None) -> None:
    await websocket.accept()
    sid = session_id or str(uuid.uuid4())
    session = session_store.get_or_create(sid)

    await _send(websocket, {"type": "connected", "session_id": sid})
    logger.info("WebSocket connected: session=%s", sid)

    try:
        while True:
            raw = await websocket.receive_text()
            msg = json.loads(raw)
            msg_type = msg.get("type")

            # ── Ping ──────────────────────────────────────────────────────────
            if msg_type == "ping":
                await _send(websocket, {"type": "pong"})
                continue

            # ── Text input (bypass STT) ───────────────────────────────────────
            if msg_type == "text":
                user_text = msg.get("text", "").strip()
                if not user_text:
                    continue
                await _process_turn(websocket, session, user_text)
                continue

            # ── Audio input ───────────────────────────────────────────────────
            if msg_type == "audio":
                audio_b64 = msg.get("data", "")
                mime = msg.get("mime", "audio/webm")
                if not audio_b64:
                    continue

                audio_bytes = base64.b64decode(audio_b64)
                ext = mime.split("/")[-1].split(";")[0]
                filename = f"audio.{ext}"

                try:
                    transcript = transcribe(audio_bytes, filename)
                except Exception as exc:
                    await _send(websocket, {"type": "error", "message": f"Transcription failed: {exc}"})
                    continue

                if not transcript.text:
                    await _send(websocket, {"type": "error", "message": "Could not understand audio"})
                    continue

                await _send(websocket, {
                    "type": "transcript",
                    "text": transcript.text,
                    "duration_s": transcript.duration_seconds,
                })

                await _process_turn(websocket, session, transcript.text)
                continue

            await _send(websocket, {"type": "error", "message": f"Unknown message type: {msg_type}"})

    except WebSocketDisconnect:
        logger.info("WebSocket disconnected: session=%s", sid)
    except Exception as exc:
        logger.exception("WebSocket error session=%s: %s", sid, exc)
        try:
            await _send(websocket, {"type": "error", "message": str(exc)})
        except Exception:
            pass


async def _process_turn(websocket: WebSocket, session, user_text: str) -> None:
    await _send(websocket, {"type": "thinking", "tools": []})

    try:
        result = run_agent(session, user_text)
    except Exception as exc:
        await _send(websocket, {"type": "error", "message": f"Agent error: {exc}"})
        return

    await _send(websocket, {
        "type": "response",
        "text": result.response_text,
        "tools_used": result.tool_calls_made,
    })

    # TTS synthesis
    try:
        synth = synthesize(result.response_text)
        if synth.audio_bytes:
            audio_b64 = base64.b64encode(synth.audio_bytes).decode()
            await _send(websocket, {
                "type": "audio",
                "data": audio_b64,
                "format": synth.format,
            })
    except Exception as exc:
        logger.warning("TTS failed: %s", exc)
        await _send(websocket, {"type": "error", "message": f"TTS failed: {exc}"})
