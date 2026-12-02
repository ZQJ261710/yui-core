import base64
import io
import re
import wave

import httpx


async def synthesize_gemini_audio(text: str, voice: str, model: str, api_key: str) -> tuple[bytes, str]:
    if not api_key:
        raise ValueError("Missing Gemini TTS API key")
    model = model.removeprefix("models/")
    if not re.fullmatch(r"[a-zA-Z0-9._-]+", model):
        raise ValueError("Invalid Gemini TTS model name")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {
        "contents": [{"parts": [{"text": text}]}],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}},
        },
    }
    async with httpx.AsyncClient(timeout=45.0) as client:
        response = await client.post(url, headers={"x-goog-api-key": api_key}, json=payload)
        response.raise_for_status()
        data = response.json()

    for candidate in data.get("candidates") or []:
        for part in candidate.get("content", {}).get("parts", []):
            inline = part.get("inlineData") or part.get("inline_data") or {}
            mime = (inline.get("mimeType") or inline.get("mime_type") or "").lower()
            if not mime.startswith("audio/") or not inline.get("data"):
                continue
            audio = base64.b64decode(inline["data"], validate=True)
            if not audio:
                continue
            media_type, _, params = mime.partition(";")
            if media_type in ("audio/l16", "audio/pcm"):
                return _pcm_to_wav(audio, params), "audio/wav"
            if media_type in ("audio/wav", "audio/x-wav", "audio/wave"):
                return audio, "audio/wav"
            if media_type in ("audio/mpeg", "audio/mp3"):
                return audio, "audio/mpeg"
    raise ValueError("Gemini did not return supported audio")


def _pcm_to_wav(audio: bytes, params: str) -> bytes:
    rate = re.search(r"\brate\s*=\s*(\d+)", params)
    channels = re.search(r"\bchannels\s*=\s*(\d+)", params)
    sample_rate = int(rate[1]) if rate else 24000
    channel_count = int(channels[1]) if channels else 1
    if not 1 <= channel_count <= 2 or not 1 <= sample_rate <= 192000 or len(audio) % (2 * channel_count):
        raise ValueError("Invalid Gemini PCM audio")
    stream = io.BytesIO()
    with wave.open(stream, "wb") as wav:
        wav.setnchannels(channel_count)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(audio)
    return stream.getvalue()
