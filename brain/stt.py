import base64
import re
from typing import Any

import httpx

MAX_AUDIO_BYTES = 20 * 1024 * 1024
DEFAULT_GEMINI_STT_MODEL = "gemini-2.5-flash"
DEFAULT_OPENAI_STT_MODEL = "whisper-1"


def _resolve_stt_provider(voice_cfg: dict, tts_cfg: dict, llm_cfg: dict) -> str:
    provider = voice_cfg.get("stt_provider")
    if provider in ("gemini", "openai"):
        return provider
    if voice_cfg.get("gemini_api_key") or tts_cfg.get("gemini_api_key"):
        return "gemini"
    return "openai"


async def transcribe_with_gemini(
    audio_bytes: bytes, mime_type: str, model: str, api_key: str, language: str = "zh"
) -> str:
    if not api_key or not api_key.strip():
        raise ValueError("Missing Gemini STT API key")
    model = (model or DEFAULT_GEMINI_STT_MODEL).removeprefix("models/").strip()
    if not re.fullmatch(r"[a-zA-Z0-9._-]+", model):
        raise ValueError("Invalid Gemini STT model name")

    prompt = (
        "Transcribe the speech in the audio verbatim. Return only the transcript, "
        "without any explanations. If there is no intelligible speech or only noise, "
        "return an empty string."
    )
    if language:
        prompt += f" Use this language hint when interpreting the speech: {language}."
    clean_mime = mime_type.split(";", 1)[0].strip() or "audio/wav"
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {"inlineData": {"mimeType": clean_mime, "data": base64.b64encode(audio_bytes).decode("ascii")}},
                ]
            }
        ],
    }
    async with httpx.AsyncClient(timeout=45.0) as client:
        response = await client.post(url, headers={"x-goog-api-key": api_key}, json=payload)
        response.raise_for_status()
        data = response.json()

    candidates = data.get("candidates") or []
    if not candidates:
        return ""
    parts = (candidates[0].get("content") or {}).get("parts") or []
    transcript = "".join(part.get("text") or "" for part in parts).strip()
    if transcript.casefold() in {
        "[silence]", "(silence)", "[no speech]", "(no speech)", "[noise]", "(noise)",
        "[无声]", "(无声)", "（无声）", "[静音]", "(静音)", "（静音）",
    }:
        return ""
    return transcript


async def transcribe_with_openai(
    audio_bytes: bytes,
    mime_type: str,
    filename: str,
    base_url: str,
    api_key: str,
    model: str,
    language: str = "zh",
) -> str:
    if not api_key or not api_key.strip():
        raise ValueError("Missing OpenAI STT API key")
    if not base_url or not base_url.strip():
        raise ValueError("Missing OpenAI STT base URL")

    clean_mime = mime_type.split(";", 1)[0].strip() or "audio/wav"
    data = {"model": model or DEFAULT_OPENAI_STT_MODEL}
    if language:
        data["language"] = language
    async with httpx.AsyncClient(timeout=45.0) as client:
        response = await client.post(
            f"{base_url.rstrip('/')}/audio/transcriptions",
            headers={"Authorization": f"Bearer {api_key}"},
            files={"file": (filename or "audio.wav", audio_bytes, clean_mime)},
            data=data,
        )
        response.raise_for_status()

    try:
        result = response.json()
    except ValueError:
        return response.text.strip()
    transcript = result.get("text") if isinstance(result, dict) else result
    return transcript.strip() if isinstance(transcript, str) else ""


async def transcribe_audio(
    audio_bytes: bytes,
    mime_type: str = "audio/wav",
    filename: str = "audio.wav",
    cfg: dict | None = None,
    language: str | None = None,
) -> dict[str, Any]:
    if not audio_bytes:
        raise ValueError("Audio is empty")
    if len(audio_bytes) > MAX_AUDIO_BYTES:
        raise ValueError("Audio exceeds the 20 MiB limit")
    if cfg is None:
        from brain.webui_store import load_config

        cfg = load_config()

    voice_cfg = cfg.get("voice") or {}
    tts_cfg = cfg.get("tts") or {}
    llm_cfg = cfg.get("llm") or {}
    provider = _resolve_stt_provider(voice_cfg, tts_cfg, llm_cfg)
    lang = (language if language is not None else voice_cfg.get("stt_language", "zh")).strip()
    if provider == "gemini":
        api_key = voice_cfg.get("gemini_api_key") or tts_cfg.get("gemini_api_key") or ""
        model = voice_cfg.get("gemini_model") or DEFAULT_GEMINI_STT_MODEL
        text = await transcribe_with_gemini(audio_bytes, mime_type, model, api_key, lang)
    else:
        api_key = voice_cfg.get("stt_api_key") or llm_cfg.get("api_key") or ""
        base_url = voice_cfg.get("stt_base_url") or llm_cfg.get("base_url") or ""
        model = voice_cfg.get("stt_model") or DEFAULT_OPENAI_STT_MODEL
        text = await transcribe_with_openai(
            audio_bytes, mime_type, filename, base_url, api_key, model, lang
        )
    return {"text": text, "provider": provider, "model": model}
