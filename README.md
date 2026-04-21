# Voice AI Agent

A real-time voice assistant with WebSocket audio streaming, Whisper speech-to-text, a LangGraph ReAct agent with live tools, and OpenAI TTS for spoken responses — all served from a single FastAPI process with a plain HTML/JS frontend.

## Architecture

```
Browser (MediaRecorder API)
    │  base64-encoded audio/webm over WebSocket
    ▼
FastAPI WebSocket /ws
    │
    ├── STT: OpenAI Whisper API  (or local faster-whisper)
    │         → transcript text
    │
    ├── LangGraph ReAct Agent
    │     ├── Tool: calculate     (safe AST evaluator)
    │     ├── Tool: get_datetime  (timezone-aware)
    │     ├── Tool: get_weather   (wttr.in free API)
    │     └── Tool: search_web   (Tavily — optional)
    │         → response text
    │
    └── TTS: OpenAI tts-1
              → MP3 bytes → base64 → WebSocket → Audio()
```

**WebSocket message protocol:**

| Direction | Type | Payload |
|-----------|------|---------|
| Client → Server | `audio` | `{data: base64, mime: "audio/webm"}` |
| Client → Server | `text` | `{text: "..."}` (bypass STT) |
| Client → Server | `ping` | — |
| Server → Client | `connected` | `{session_id}` |
| Server → Client | `transcript` | `{text, duration_s}` |
| Server → Client | `thinking` | `{tools: []}` |
| Server → Client | `response` | `{text, tools_used: [...]}` |
| Server → Client | `audio` | `{data: base64, format: "mp3"}` |
| Server → Client | `error` | `{message}` |

**Session management:** Each WebSocket connection gets a UUID session with a rolling conversation window (default 20 turns). Sessions expire after 30 min of inactivity.

## Stack

| Component | Technology |
|-----------|-----------|
| API + WebSocket | FastAPI + Uvicorn |
| STT | OpenAI Whisper API / faster-whisper (local) |
| Agent | LangGraph `create_react_agent` |
| LLM | GPT-4o or Claude 3.5 Sonnet |
| Tools | calculate, datetime, weather (wttr.in), web search (Tavily) |
| TTS | OpenAI tts-1 |
| Frontend | Vanilla HTML/JS (MediaRecorder API, Web Audio API) |

## Quick start

### 1. Configure

```bash
cp .env.example .env
# Set OPENAI_API_KEY
# Optionally set TAVILY_API_KEY for web search
```

### 2. Run

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open `http://localhost:8000` in your browser.

Or with Docker:
```bash
docker compose up --build
```

### 3. Use it

- **Hold to speak** — hold the button, speak, release. Audio is transcribed by Whisper, processed by the agent, and spoken back.
- **Type a message** — use the text input to skip STT (useful for testing without a mic).

## Local Whisper (no API cost)

To run STT entirely locally without sending audio to OpenAI:

```bash
pip install faster-whisper
```

Set in `.env`:
```env
STT_PROVIDER=local
LOCAL_WHISPER_MODEL=base   # tiny, base, small, medium, large-v3
```

## Tools reference

| Tool | Description | Requires |
|------|-------------|---------|
| `calculate` | Safe math: `sqrt(144) + pi * 2` | — |
| `get_current_datetime` | Current time in any timezone | — |
| `get_weather` | Weather for any city | — (wttr.in free) |
| `search_web` | Web search for current events | `TAVILY_API_KEY` |

## Testing

```bash
pytest -v
```

Tests cover the calculator (safe AST evaluator), session memory (rolling window, expiry), and WebSocket protocol (ping/pong, text input, agent mocking) — no API calls required.
