"""Synthesize speech with DashScope's Qwen TTS SDK or REST endpoint."""

import asyncio
import base64
import os
import threading
from typing import Any

import httpx


DEFAULT_QWEN_TTS_MODEL = "qwen-audio-3.1-tts-flash"
DEFAULT_QWEN_TTS_VOICE = "anxiaolan_v3.1"
DEFAULT_QWEN_SPEECH_RATE = 1.1

QWEN_TTS_MODELS = (
    "qwen-audio-3.1-tts-flash", "cosyvoice-v2", "cosyvoice-v1", "qwen3-tts-flash", "qwen-tts",
)
QWEN_TTS_VOICES = (
    "anxiaolan_v3.1", "longxiaochun_v2", "longwan_v2", "longxiaoxia_v2", "Cherry", "Serena", "Ethan",
)

_GENERATION_URL = "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation"
_SDK_LOCK = threading.Lock()


def resolve_qwen_tts_api_key(tts_cfg: dict[str, Any], llm_cfg: dict[str, Any] | None = None) -> str:
    """Find the configured TTS key or an available DashScope credential."""
    for candidate in (tts_cfg.get("qwen_api_key"), os.getenv("TTS_QWEN_API_KEY"), os.getenv("DASHSCOPE_API_KEY")):
        if candidate and candidate.strip():
            return candidate.strip()
    if llm_cfg and "dashscope.aliyuncs.com" in (llm_cfg.get("base_url") or "").casefold():
        return (llm_cfg.get("api_key") or "").strip()
    return ""


def _rest_audio(text: str, key: str, model: str, voice: str, timeout: float) -> tuple[bytes, str]:
    """Read inline audio or download it from the generation response."""
    response = httpx.post(
        _GENERATION_URL,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json={"model": model, "input": {"text": text, "voice": voice}},
        timeout=timeout,
    )
    response.raise_for_status()
    output = response.json().get("output") or {}
    audio = output.get("audio") or {}
    mime = ""
    if audio.get("data"):
        audio_bytes = base64.b64decode(audio["data"], validate=True)
    elif audio.get("url"):
        download = httpx.get(audio["url"], timeout=timeout)
        download.raise_for_status()
        audio_bytes = download.content
        mime = download.headers.get("content-type", "").partition(";")[0].strip().lower()
    else:
        raise RuntimeError("Qwen-TTS did not return audio")

    if not audio_bytes:
        raise RuntimeError("Qwen-TTS did not return audio")
    if audio_bytes.startswith(b"RIFF"):
        return audio_bytes, "audio/wav"
    return audio_bytes, mime if mime.startswith("audio/") else "audio/mpeg"


def synthesize_qwen_tts_sync(
    text: str,
    *,
    api_key: str,
    model: str = DEFAULT_QWEN_TTS_MODEL,
    voice: str = DEFAULT_QWEN_TTS_VOICE,
    speech_rate: float = DEFAULT_QWEN_SPEECH_RATE,
    timeout: float = 30.0,
) -> tuple[bytes, str]:
    """Generate audio bytes and return their MIME type."""
    if not text.strip():
        raise ValueError("Missing Qwen-TTS text")
    key = api_key.strip()
    if not key:
        raise ValueError("Missing Qwen-TTS API key")
    rate = min(2.0, max(0.5, speech_rate))

    try:
        import dashscope
        from dashscope.audio.tts_v2 import SpeechSynthesizer
    except ImportError:
        if model.startswith(("qwen-tts", "qwen3-tts")):
            return _rest_audio(text, key, model, voice, timeout)
        raise RuntimeError(f"Qwen-TTS 模型 {model} 需要安装 dashscope SDK（请运行 pip install dashscope）") from None

    with _SDK_LOCK:
        dashscope.api_key = key
        synthesizer = SpeechSynthesizer(model=model, voice=voice, speech_rate=rate)
        audio = synthesizer.call(text)

    if not isinstance(audio, (bytes, bytearray)) or not audio:
        raise RuntimeError("Qwen-TTS did not return audio")
    return bytes(audio), "audio/wav" if audio[:4] == b"RIFF" else "audio/mpeg"


async def synthesize_qwen_tts(
    text: str,
    *,
    api_key: str,
    model: str = DEFAULT_QWEN_TTS_MODEL,
    voice: str = DEFAULT_QWEN_TTS_VOICE,
    speech_rate: float = DEFAULT_QWEN_SPEECH_RATE,
    timeout: float = 30.0,
) -> tuple[bytes, str]:
    """Run blocking Qwen TTS synthesis in a worker thread."""
    return await asyncio.to_thread(
        synthesize_qwen_tts_sync,
        text,
        api_key=api_key,
        model=model,
        voice=voice,
        speech_rate=speech_rate,
        timeout=timeout,
    )
