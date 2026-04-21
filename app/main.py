import logging
from pathlib import Path

from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.routers.sessions import router as sessions_router
from app.ws.handler import handle_connection

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s — %(message)s")

app = FastAPI(
    title="Voice AI Agent",
    description="Real-time voice assistant: Whisper STT → LangGraph ReAct agent with tools → OpenAI TTS",
    version="1.0.0",
)

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

app.include_router(sessions_router, prefix="/api")

# Serve the frontend
_FRONTEND = Path(__file__).parent.parent / "frontend"
if _FRONTEND.exists():
    app.mount("/static", StaticFiles(directory=str(_FRONTEND)), name="static")


@app.get("/")
def index():
    index_path = _FRONTEND / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    return {"message": "Voice AI Agent API — connect via WebSocket at /ws"}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket, session_id: str | None = None):
    await handle_connection(websocket, session_id)


@app.get("/health")
def health():
    return {"status": "ok", "active_sessions": 0}
