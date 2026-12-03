import asyncio
import base64
import io
import os
import re
import shutil
import subprocess
import tempfile
import wave
from contextlib import suppress
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

MAX_AUDIO_BYTES = 20 * 1024 * 1024
DEFAULT_GEMINI_STT_MODEL = "gemini-2.5-flash"
DEFAULT_OPENAI_STT_MODEL = "whisper-1"
GEMINI_STT_TIMEOUT_SECONDS = 15.0
_GEMINI_STT_FALLBACK_MODELS = (
    "gemini-3.5-flash-lite",
    "gemini-3.5-transcribe",
    "gemini-3.5-flash",
    "gemini-3.6-flash",
    "gemini-2.5-flash",
)
_GEMINI_MODEL_FALLBACK_STATUSES = {404, 429, 500, 502, 503, 504}
_CHAT_ONLY_HOSTS = ("deepseek.com",)


def _is_chat_only_url(base_url: str) -> bool:
    try:
        host = (urlsplit(base_url.strip()).hostname or "").rstrip(".")
    except ValueError:
        return False
    return any(host == domain or host.endswith(f".{domain}") for domain in _CHAT_ONLY_HOSTS)


def _is_google_gemini_url(base_url: str) -> bool:
    try:
        host = (urlsplit(base_url.strip()).hostname or "").rstrip(".").lower()
    except ValueError:
        return False
    domain = "generativelanguage.googleapis.com"
    return host == domain or host.endswith(f".{domain}")


def _resolve_stt_provider(voice_cfg: dict, tts_cfg: dict, llm_cfg: dict) -> str:
    provider = voice_cfg.get("stt_provider")
    if provider in ("windows", "gemini", "openai"):
        return provider
    if voice_cfg.get("gemini_api_key") or tts_cfg.get("gemini_api_key"):
        return "gemini"
    if voice_cfg.get("stt_api_key"):
        return "openai"
    if llm_cfg.get("api_key"):
        base_url = llm_cfg.get("base_url") or ""
        if _is_google_gemini_url(base_url):
            return "gemini"
        if not _is_chat_only_url(base_url):
            return "openai"
    if os.name == "nt":
        return "windows"
    return "openai"


def _clean_transcript(text: str) -> str:
    transcript = text.strip()
    if transcript.casefold() in {
        "[silence]", "(silence)", "[no speech]", "(no speech)", "[noise]", "(noise)",
        "[无声]", "(无声)", "（无声）", "[静音]", "(静音)", "（静音）",
    }:
        return ""
    return transcript


async def _convert_to_wav(audio_bytes: bytes) -> bytes:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise ValueError("Windows 本机离线语音识别需要 ffmpeg 将音频转为 WAV")
    try:
        result = await asyncio.to_thread(
            subprocess.run,
            [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", "pipe:0",
             "-f", "wav", "-ac", "1", "-ar", "16000", "pipe:1"],
            input=audio_bytes,
            capture_output=True,
            timeout=30,
        )
    except subprocess.TimeoutExpired as exc:
        raise ValueError("ffmpeg 音频转码超时") from exc
    except OSError as exc:
        raise ValueError(f"无法启动 ffmpeg 进行音频转码：{exc}") from exc
    if result.returncode:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise ValueError(f"ffmpeg 音频转码失败：{detail or '无法转换为 WAV'}")

    # ffmpeg cannot write the final RIFF sizes to a pipe. Rewrite the WAV header.
    output = io.BytesIO()
    try:
        with wave.open(io.BytesIO(result.stdout), "rb") as source, wave.open(output, "wb") as target:
            target.setparams(source.getparams()._replace(nframes=0))
            target.writeframes(source.readframes(source.getnframes()))
    except (EOFError, wave.Error) as exc:
        raise ValueError("ffmpeg 音频转码失败：输出不是有效的 WAV") from exc
    return output.getvalue()


async def transcribe_with_windows_speech(
    audio_bytes: bytes, mime_type: str = "audio/wav", language: str = "zh"
) -> str:
    if os.name != "nt":
        raise ValueError("Windows 本机离线语音识别仅支持 Windows 系统")

    clean_mime = mime_type.split(";", 1)[0].strip().lower()
    if clean_mime not in ("audio/wav", "audio/x-wav", "audio/wave") or not audio_bytes.startswith(b"RIFF"):
        audio_bytes = await _convert_to_wav(audio_bytes)

    culture = language.strip()
    culture = {"zh": "zh-CN", "en": "en-US"}.get(culture.lower(), culture)
    if not re.fullmatch(r"[a-zA-Z0-9-]+", culture):
        culture = ""

    wav_file = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    wav_path = Path(wav_file.name)
    try:
        with wav_file:
            wav_file.write(audio_bytes)

        # Encode the path so PowerShell treats all of its characters as data.
        encoded_path = base64.b64encode(str(wav_path).encode("utf-8")).decode("ascii")
        ps_script = f"""
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$wavPath = [System.Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('{encoded_path}'))
$recognizers = [System.Speech.Recognition.SpeechRecognitionEngine]::InstalledRecognizers()
if ($recognizers.Count -eq 0) {{
    [Console]::Error.WriteLine('No installed System.Speech recognizers.')
    exit 3
}}
$recognizer = $recognizers | Where-Object {{ $_.Culture.Name -eq '{culture}' }} | Select-Object -First 1
if ($null -eq $recognizer) {{
    $recognizer = $recognizers[0]
}}
$rec = [System.Speech.Recognition.SpeechRecognitionEngine]::new($recognizer)
try {{
    $rec.LoadGrammar((New-Object System.Speech.Recognition.DictationGrammar))
    $rec.SetInputToWaveFile($wavPath)
    $parts = @()
    while ($true) {{
        try {{
            $res = $rec.Recognize()
        }} catch [System.InvalidOperationException] {{
            break
        }}
        if ($null -eq $res) {{ break }}
        if ($res.Text) {{ $parts += $res.Text }}
    }}
    [Console]::Out.Write(($parts -join ' '))
}} finally {{
    $rec.Dispose()
}}
"""
        result = await asyncio.to_thread(
            subprocess.run, ["powershell", "-NoProfile", "-Command", ps_script],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
        )
    except subprocess.TimeoutExpired as exc:
        raise ValueError("Windows 本机离线语音识别超时") from exc
    except OSError as exc:
        raise ValueError(f"无法运行 Windows 本机离线语音识别：{exc}") from exc
    finally:
        wav_path.unlink(missing_ok=True)

    if result.returncode == 3:
        raise ValueError("Windows 未安装 System.Speech 语音识别器")
    if result.returncode:
        detail = result.stderr.strip()
        raise ValueError(f"Windows 本机离线语音识别失败：{detail or result.returncode}")
    return _clean_transcript(result.stdout)


async def transcribe_with_gemini(
    audio_bytes: bytes, mime_type: str, model: str, api_key: str, language: str = "zh"
) -> str:
    if not api_key or not api_key.strip():
        raise ValueError("Missing Gemini STT API key")
    primary_model = (model or DEFAULT_GEMINI_STT_MODEL).removeprefix("models/").strip()
    if not re.fullmatch(r"[a-zA-Z0-9._-]+", primary_model):
        raise ValueError("Invalid Gemini STT model name")
    candidate_models = [primary_model] + [m for m in _GEMINI_STT_FALLBACK_MODELS if m != primary_model]

    prompt = (
        "Transcribe the speech in the audio verbatim. Return only the transcript, "
        "without any explanations. If there is no intelligible speech or only noise, "
        "return an empty string."
    )
    if language:
        prompt += f" Use this language hint when interpreting the speech: {language}."
    clean_mime = mime_type.split(";", 1)[0].strip() or "audio/wav"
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
    async with httpx.AsyncClient(timeout=GEMINI_STT_TIMEOUT_SECONDS) as client:
        for index, candidate_model in enumerate(candidate_models):
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{candidate_model}:generateContent"
            try:
                response = await client.post(url, headers={"x-goog-api-key": api_key}, json=payload)
                response.raise_for_status()
            except httpx.TimeoutException:
                if index == len(candidate_models) - 1:
                    raise
                continue
            except httpx.HTTPStatusError as exc:
                if (
                    exc.response.status_code not in _GEMINI_MODEL_FALLBACK_STATUSES
                    or index == len(candidate_models) - 1
                ):
                    raise
                continue
            break
        data = response.json()

    candidates = data.get("candidates") or []
    if not candidates:
        return ""
    parts = (candidates[0].get("content") or {}).get("parts") or []
    return _clean_transcript("".join(part.get("text") or "" for part in parts))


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
    configured_provider = (voice_cfg.get("stt_provider") or "auto").strip().lower()
    provider = _resolve_stt_provider(voice_cfg, tts_cfg, llm_cfg)
    lang = (language if language is not None else voice_cfg.get("stt_language", "zh")).strip()
    if provider in ("gemini", "openai"):
        try:
            if provider == "gemini":
                voice_key = voice_cfg.get("gemini_api_key")
                tts_key = tts_cfg.get("gemini_api_key")
                keys = [voice_key, tts_key]
                if (
                    (configured_provider == "auto" or not (voice_key or tts_key))
                    and _is_google_gemini_url(llm_cfg.get("base_url") or "")
                ):
                    keys.append(llm_cfg.get("api_key"))
                candidate_keys = []
                for key in keys:
                    key = (key or "").strip()
                    if key and key not in candidate_keys:
                        candidate_keys.append(key)
                if configured_provider != "auto":
                    candidate_keys = candidate_keys[:1]
                candidate_keys = candidate_keys or [""]

                model = voice_cfg.get("gemini_model") or DEFAULT_GEMINI_STT_MODEL
                for index, candidate_key in enumerate(candidate_keys):
                    try:
                        text = await transcribe_with_gemini(audio_bytes, mime_type, model, candidate_key, lang)
                    except Exception:
                        if index == len(candidate_keys) - 1:
                            raise
                        continue
                    break
            else:
                api_key = voice_cfg.get("stt_api_key") or llm_cfg.get("api_key") or ""
                base_url = voice_cfg.get("stt_base_url") or llm_cfg.get("base_url") or ""
                model = voice_cfg.get("stt_model") or DEFAULT_OPENAI_STT_MODEL
                text = await transcribe_with_openai(
                    audio_bytes, mime_type, filename, base_url, api_key, model, lang
                )
        except Exception as exc:
            if configured_provider != "auto" or os.name != "nt":
                raise
            with suppress(Exception):
                from brain.process_manager import process_manager

                process_manager.add_log(
                    "brain",
                    f"[STT WARN] {provider} 识别失败 ({type(exc).__name__})，已自动回退到 Windows 本机语音识别",
                )
        else:
            return {"text": text, "provider": provider, "model": model}

    text = await transcribe_with_windows_speech(audio_bytes, mime_type, lang)
    return {"text": text, "provider": "windows", "model": "windows-system-speech"}
