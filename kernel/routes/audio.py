"""Optional cloud STT/TTS forwarding routes with strict payload/memory guards."""

from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Request, Response

from kernel.schemas import TtsRequest
from kernel.services.audio import AudioServiceError

router = APIRouter(prefix="/v1/audio", tags=["audio"])


def _runtime(request: Request) -> Any:
    rt = getattr(request.app.state, "runtime", None)
    if rt is None:
        raise HTTPException(status_code=503, detail="Kernel runtime not initialized")
    return rt


async def _read_bounded_body(request: Request, max_bytes: int) -> bytes:
    buf = bytearray()
    async for chunk in request.stream():
        if len(buf) + len(chunk) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded audio exceeds {max_bytes} bytes limit",
            )
        buf.extend(chunk)
    return bytes(buf)


@router.post("/stt")
async def post_audio_stt(
    request: Request,
    language: Optional[str] = None,
) -> dict[str, Any]:
    rt = _runtime(request)
    try:
        rt.audio.ensure_enabled()
    except AudioServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    max_bytes = int(rt.config.audio_max_upload_bytes)
    content_length_raw = request.headers.get("content-length")
    content_type = (request.headers.get("content-type") or "").lower()
    multipart_overhead = 65536 if "multipart/form-data" in content_type else 0
    if content_length_raw:
        try:
            content_length = int(content_length_raw)
        except ValueError:
            content_length = 0
        if content_length > max_bytes + multipart_overhead:
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded audio exceeds {max_bytes} bytes limit",
            )

    filename = "audio.mp3"
    upload_mime = "audio/mpeg"
    lang_override = language

    if "multipart/form-data" in content_type:
        form = await request.form()
        try:
            upload = form.get("file") or form.get("audio")
            if upload is None or not hasattr(upload, "read"):
                raise HTTPException(status_code=400, detail="Missing multipart file field 'file'")
            filename = getattr(upload, "filename", None) or filename
            upload_mime = getattr(upload, "content_type", None) or upload_mime
            if not lang_override and isinstance(form.get("language"), str):
                lang_override = str(form.get("language")).strip() or None

            buf = bytearray()
            while True:
                chunk = await upload.read(65536)
                if not chunk:
                    break
                if len(buf) + len(chunk) > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Uploaded audio exceeds {max_bytes} bytes limit",
                    )
                buf.extend(chunk)
            audio_bytes = bytes(buf)
        finally:
            await form.close()
    else:
        audio_bytes = await _read_bounded_body(request, max_bytes)
        if content_type:
            upload_mime = content_type.split(";", 1)[0].strip()

    try:
        return await rt.audio.transcribe(
            audio_bytes,
            filename=filename,
            content_type=upload_mime,
            language=lang_override,
        )
    except AudioServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


@router.post("/tts")
async def post_audio_tts(req: TtsRequest, request: Request) -> Response:
    rt = _runtime(request)
    try:
        audio_bytes, media_type, provider = await rt.audio.synthesize(
            req.text,
            fmt=req.format,
            voice=req.voice,
            provider=req.provider,
        )
    except AudioServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    return Response(
        content=audio_bytes,
        media_type=media_type,
        headers={
            "X-Yui-Tts-Provider": provider,
            "Cache-Control": "no-store",
        },
    )
