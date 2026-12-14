"""Optional cloud audio forwarding (/v1/audio/stt and /v1/audio/tts) with memory guards."""

from __future__ import annotations

import asyncio
import importlib
import logging
import shutil
from typing import Any, Optional

import httpx

from kernel.config import KernelConfig

_LOGGER = logging.getLogger(__name__)

_MIME_BY_FORMAT = {
    "mp3": "audio/mpeg",
    "opus": "audio/opus",
    "wav": "audio/wav",
}
_FFMPEG_ARGS_BY_FORMAT = {
    "opus": ("-f", "opus", "-c:a", "libopus"),
    "wav": ("-f", "wav", "-c:a", "pcm_s16le"),
}


class AudioServiceError(Exception):
    """Structured error carrying HTTP status code and detail."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = int(status_code)
        self.detail = detail


class AudioForwardService:
    """Lightweight cloud STT/TTS forwarder using httpx with strict size and switch guards."""

    def __init__(
        self,
        config: KernelConfig,
        *,
        http_client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        self._config = config
        self._injected_http = http_client
        self._owned_http: Optional[httpx.AsyncClient] = None

    def ensure_enabled(self) -> None:
        if not self._config.audio_enabled:
            raise AudioServiceError(
                503,
                "Cloud audio forwarding is disabled (set YUI_AUDIO_ENABLED=true to enable)",
            )

    def _http_client(self) -> httpx.AsyncClient:
        if self._injected_http is not None:
            return self._injected_http
        if self._owned_http is None:
            self._owned_http = httpx.AsyncClient(timeout=30.0)
        return self._owned_http

    async def aclose(self) -> None:
        if self._owned_http is not None:
            await self._owned_http.aclose()
            self._owned_http = None

    async def transcribe(
        self,
        audio_bytes: bytes,
        *,
        filename: str = "audio.mp3",
        content_type: str = "audio/mpeg",
        language: Optional[str] = None,
    ) -> dict[str, Any]:
        self.ensure_enabled()
        if not audio_bytes:
            raise AudioServiceError(400, "Uploaded audio is empty")
        if len(audio_bytes) > self._config.audio_max_upload_bytes:
            raise AudioServiceError(
                413,
                f"Uploaded audio exceeds {self._config.audio_max_upload_bytes} bytes limit",
            )

        api_key = (self._config.stt_api_key or "").strip()
        if not api_key:
            raise AudioServiceError(503, "STT upstream API key is not configured")

        base_url = (
            (self._config.stt_base_url or self._config.llm_base_url).strip().rstrip("/")
        )
        if not base_url:
            raise AudioServiceError(503, "STT upstream base URL is not configured")

        model = (self._config.stt_model or "whisper-1").strip()
        lang = (language or self._config.stt_language or "").strip()
        data: dict[str, str] = {"model": model}
        if lang:
            data["language"] = lang

        client = self._http_client()
        try:
            resp = await client.post(
                f"{base_url}/audio/transcriptions",
                headers={"Authorization": f"Bearer {api_key}"},
                data=data,
                files={
                    "file": (
                        filename or "audio.mp3",
                        audio_bytes,
                        content_type or "application/octet-stream",
                    )
                },
            )
            resp.raise_for_status()
            payload = resp.json()
        except AudioServiceError:
            raise
        except httpx.HTTPStatusError as exc:
            _LOGGER.warning("Upstream STT returned %s", exc.response.status_code)
            raise AudioServiceError(
                502, f"STT upstream HTTP {exc.response.status_code}"
            ) from exc
        except Exception as exc:
            _LOGGER.warning("Upstream STT request failed: %s", exc)
            raise AudioServiceError(502, f"STT upstream request failed: {exc}") from exc

        text = str(payload.get("text") or "").strip() if isinstance(payload, dict) else ""
        return {
            "ok": True,
            "text": text,
            "model": model,
            "language": lang,
        }

    async def synthesize(
        self,
        text: str,
        *,
        fmt: str = "mp3",
        voice: Optional[str] = None,
        provider: Optional[str] = None,
    ) -> tuple[bytes, str, str]:
        self.ensure_enabled()
        clean_text = (text or "").strip()
        if not clean_text:
            raise AudioServiceError(400, "TTS text must not be empty")
        if len(clean_text) > self._config.audio_max_tts_chars:
            raise AudioServiceError(
                413,
                f"TTS text exceeds {self._config.audio_max_tts_chars} character limit",
            )

        target_fmt = (fmt or "mp3").strip().lower()
        if target_fmt not in _MIME_BY_FORMAT:
            raise AudioServiceError(
                400, "Unsupported TTS format (expected one of: mp3, opus, wav)"
            )

        chosen_provider = (provider or self._config.tts_provider or "edge").strip().lower()
        chosen_voice = (
            voice or self._config.tts_voice or "zh-CN-XiaoyiNeural"
        ).strip()

        if chosen_provider in {"openai", "openai_compatible"}:
            audio_bytes = await self._synthesize_openai(
                clean_text, fmt=target_fmt, voice=chosen_voice
            )
            return audio_bytes, _MIME_BY_FORMAT[target_fmt], chosen_provider

        if chosen_provider == "edge":
            mp3_bytes = await self._synthesize_edge(clean_text, voice=chosen_voice)
            if target_fmt == "mp3":
                return mp3_bytes, _MIME_BY_FORMAT["mp3"], "edge"
            transcoded = await self._transcode_mp3(mp3_bytes, target_fmt=target_fmt)
            return transcoded, _MIME_BY_FORMAT[target_fmt], "edge"

        raise AudioServiceError(400, f"Unsupported TTS provider: {chosen_provider}")

    async def _synthesize_openai(self, text: str, *, fmt: str, voice: str) -> bytes:
        api_key = (self._config.tts_api_key or "").strip()
        if not api_key:
            raise AudioServiceError(503, "TTS upstream API key is not configured")

        base_url = (
            (self._config.tts_base_url or self._config.llm_base_url).strip().rstrip("/")
        )
        if not base_url:
            raise AudioServiceError(503, "TTS upstream base URL is not configured")

        model = (self._config.tts_model or "tts-1").strip()
        client = self._http_client()
        try:
            resp = await client.post(
                f"{base_url}/audio/speech",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model,
                    "input": text,
                    "voice": voice,
                    "response_format": fmt,
                },
            )
            resp.raise_for_status()
            return bytes(resp.content)
        except httpx.HTTPStatusError as exc:
            _LOGGER.warning("Upstream TTS returned %s", exc.response.status_code)
            raise AudioServiceError(
                502, f"TTS upstream HTTP {exc.response.status_code}"
            ) from exc
        except Exception as exc:
            _LOGGER.warning("Upstream TTS request failed: %s", exc)
            raise AudioServiceError(502, f"TTS upstream request failed: {exc}") from exc

    async def _synthesize_edge(self, text: str, *, voice: str) -> bytes:
        try:
            edge_tts = importlib.import_module("edge_tts")
        except ImportError as exc:
            raise AudioServiceError(
                503, "edge-tts package is not installed on this server"
            ) from exc

        try:
            communicate = edge_tts.Communicate(text, voice)
            chunks = bytearray()
            async for chunk in communicate.stream():
                if isinstance(chunk, dict) and chunk.get("type") == "audio":
                    data = chunk.get("data")
                    if isinstance(data, (bytes, bytearray)):
                        chunks.extend(data)
            if not chunks:
                raise AudioServiceError(502, "edge-tts produced empty audio stream")
            return bytes(chunks)
        except AudioServiceError:
            raise
        except Exception as exc:
            _LOGGER.warning("edge-tts synthesis failed: %s", exc)
            raise AudioServiceError(502, f"edge-tts synthesis failed: {exc}") from exc

    async def _transcode_mp3(self, mp3_bytes: bytes, *, target_fmt: str) -> bytes:
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            raise AudioServiceError(
                503,
                f"Requested format '{target_fmt}' requires ffmpeg when using edge provider",
            )
        codec_args = _FFMPEG_ARGS_BY_FORMAT[target_fmt]
        proc = await asyncio.create_subprocess_exec(
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "mp3",
            "-i",
            "pipe:0",
            *codec_args,
            "pipe:1",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(mp3_bytes), timeout=20.0)
        except TimeoutError as exc:
            proc.kill()
            await proc.wait()
            raise AudioServiceError(504, "ffmpeg audio transcoding timed out") from exc

        if proc.returncode != 0 or not stdout:
            err_msg = stderr.decode("utf-8", errors="replace").strip()[:200]
            raise AudioServiceError(502, f"ffmpeg transcode failed: {err_msg or proc.returncode}")
        return bytes(stdout)
