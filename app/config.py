from functools import lru_cache

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # ── LLM ───────────────────────────────────────────────────────────────────
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    llm_provider: str = "openai"
    llm_model: str = "gpt-4o"

    # ── STT ───────────────────────────────────────────────────────────────────
    # "openai" uses Whisper API; "local" uses faster-whisper on CPU/GPU
    stt_provider: str = "openai"
    whisper_model: str = "whisper-1"           # OpenAI API model name
    local_whisper_model: str = "base"          # faster-whisper model size

    # ── TTS ───────────────────────────────────────────────────────────────────
    tts_provider: str = "openai"              # "openai" | "elevenlabs"
    tts_model: str = "tts-1"
    tts_voice: str = "alloy"                  # alloy, echo, fable, onyx, nova, shimmer
    tts_speed: float = 1.0
    # Set to a local OpenAI-compatible TTS server (e.g. kokoro-fastapi)
    # Leave empty to use OpenAI's API. Example: http://localhost:8880/v1
    tts_base_url: str = ""

    # ── Agent tools ───────────────────────────────────────────────────────────
    tavily_api_key: str = ""                  # optional — web search tool
    enable_web_search: bool = True
    enable_calculator: bool = True
    enable_weather: bool = True

    # ── Session ───────────────────────────────────────────────────────────────
    max_history_turns: int = 20               # conversation turns to keep
    session_timeout_seconds: int = 1800       # 30 min idle timeout

    model_config = {"env_file": ".env", "extra": "ignore"}


@lru_cache
def get_settings() -> Settings:
    return Settings()
