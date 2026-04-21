"""
Speech-to-text via OpenAI Whisper API or local faster-whisper.

Audio arrives as raw bytes (webm/ogg/wav from browser MediaRecorder).
We pass it directly to Whisper — no pre-processing needed.
"""
import io
import logging
from dataclasses import dataclass

from app.config import get_settings

logger = logging.getLogger(__name__)


@dataclass
class TranscriptResult:
    text: str
    language: str
    duration_seconds: float


def transcribe(audio_bytes: bytes, filename: str = "audio.webm") -> TranscriptResult:
    s = get_settings()
    if s.stt_provider == "local":
        return _transcribe_local(audio_bytes)
    return _transcribe_openai(audio_bytes, filename)


def _transcribe_openai(audio_bytes: bytes, filename: str) -> TranscriptResult:
    from openai import OpenAI

    s = get_settings()
    client = OpenAI(api_key=s.openai_api_key)

    audio_file = io.BytesIO(audio_bytes)
    audio_file.name = filename

    response = client.audio.transcriptions.create(
        model=s.whisper_model,
        file=audio_file,
        response_format="verbose_json",
    )

    logger.info("Whisper transcribed: %.1fs → %d chars", response.duration or 0, len(response.text))
    return TranscriptResult(
        text=response.text.strip(),
        language=getattr(response, "language", "en"),
        duration_seconds=getattr(response, "duration", 0.0) or 0.0,
    )


def _transcribe_local(audio_bytes: bytes) -> TranscriptResult:
    """Transcribe using faster-whisper on the local machine (CPU/GPU)."""
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        raise ImportError("Install faster-whisper: pip install faster-whisper")

    import tempfile, os

    s = get_settings()
    model = WhisperModel(s.local_whisper_model, device="cpu", compute_type="int8")

    with tempfile.NamedTemporaryFile(suffix=".webm", delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    try:
        segments, info = model.transcribe(tmp_path, beam_size=5)
        text = " ".join(seg.text for seg in segments).strip()
        return TranscriptResult(text=text, language=info.language, duration_seconds=info.duration)
    finally:
        os.unlink(tmp_path)
