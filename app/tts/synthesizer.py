"""
Text-to-speech synthesis.

Returns raw MP3 bytes that are base64-encoded and sent back over WebSocket.
OpenAI TTS is the primary provider; ElevenLabs is an optional alternative.
"""
import logging
from dataclasses import dataclass

from app.config import get_settings

logger = logging.getLogger(__name__)


@dataclass
class SynthesisResult:
    audio_bytes: bytes
    format: str = "mp3"


def synthesize(text: str) -> SynthesisResult:
    s = get_settings()
    if not text.strip():
        return SynthesisResult(audio_bytes=b"")

    if s.tts_provider == "elevenlabs":
        return _synthesize_elevenlabs(text)
    return _synthesize_openai(text)


def _synthesize_openai(text: str) -> SynthesisResult:
    from openai import OpenAI

    s = get_settings()

    # If tts_base_url is set, point the client at the local server instead of OpenAI.
    # Any OpenAI-compatible TTS server works (e.g. kokoro-fastapi at http://localhost:8880/v1).
    # Local servers typically don't need a real API key — "local" is used as a placeholder.
    kwargs: dict = {}
    if s.tts_base_url:
        kwargs["base_url"] = s.tts_base_url
        kwargs["api_key"] = s.openai_api_key or "local"
    else:
        kwargs["api_key"] = s.openai_api_key

    client = OpenAI(**kwargs)

    response = client.audio.speech.create(
        model=s.tts_model,
        voice=s.tts_voice,
        input=text,
        speed=s.tts_speed,
        response_format="mp3",
    )

    audio_bytes = response.read()
    source = s.tts_base_url or "OpenAI"
    logger.info("TTS synthesized %d chars → %d bytes (source: %s)", len(text), len(audio_bytes), source)
    return SynthesisResult(audio_bytes=audio_bytes)


def _synthesize_elevenlabs(text: str) -> SynthesisResult:
    try:
        from elevenlabs import ElevenLabs
    except ImportError:
        raise ImportError("Install elevenlabs: pip install elevenlabs")

    s = get_settings()
    client = ElevenLabs(api_key=s.openai_api_key)  # reuses key field for simplicity
    audio = client.generate(text=text, voice="Rachel", model="eleven_monolingual_v1")
    audio_bytes = b"".join(audio)
    return SynthesisResult(audio_bytes=audio_bytes)
