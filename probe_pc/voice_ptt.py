"""Windows global push-to-talk client for the Yui Core voice API."""

import argparse
import io
import os
import queue
import re
import shutil
import subprocess
import threading
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from typing import Any

import requests


_HOTKEYS = {
    "right_alt": ("alt_r", ()),
    "f8": ("f8", ()),
    "f9": ("f9", ()),
    "scroll_lock": ("scroll_lock", ()),
    "pause": ("pause", ()),
    "ctrl_shift_space": ("space", ("ctrl", "shift")),
}
_MAX_SECONDS = 30
_MIN_SECONDS = 0.35
_PLAYBACK_LOCK = threading.Lock()
_CUE_FREQUENCIES = {
    "ready": [523.25, 659.25],
    "start": [659.25, 880.0],
    "stop": [659.25, 493.88],
    "error": [329.63],
}


def split_reply_sentences(text: str) -> list[str]:
    actions = re.compile(r"\*+[^*\n]+\*+|（[^（）]*）|\([^()]*\)")
    while (cleaned := actions.sub("", text)) != text:
        text = cleaned
    text = text.replace("*", "").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[^\S\n]+", " ", text)
    text = re.sub(r" *\n[ \n]*", "\n", text).strip()

    chunks: list[str] = []
    for raw in re.findall(r"[^。！？!?；;\n]+[。！？!?；;\n]*|[。！？!?；;\n]+", text):
        length = sum(character.isalnum() for character in raw)
        if chunks and (length < 8 or sum(character.isalnum() for character in chunks[-1]) < 8):
            chunks[-1] += raw
        else:
            chunks.append(raw.lstrip(" "))
    return chunks


def generate_tone(
    freqs: list[float], duration_ms: int = 65, sample_rate: int = 24000, volume: float = 0.16
) -> tuple[Any, int]:
    import numpy as np

    sample_count = sample_rate * duration_ms // 1000
    if not freqs or sample_count <= 0:
        return np.empty(0, dtype=np.float32), sample_rate

    times = np.arange(sample_count) / sample_rate
    envelope = np.ones(sample_count)
    fade_count = min(sample_rate * 5 // 1000, sample_count // 2)
    if fade_count:
        fade = np.sin(np.linspace(0, np.pi / 2, fade_count)) ** 2
        envelope[:fade_count] = fade
        envelope[-fade_count:] = fade[::-1]
    envelope[0] = envelope[-1] = 0
    tones = [volume * envelope * np.sin(2 * np.pi * freq * times) for freq in freqs]
    return np.concatenate(tones).astype(np.float32), sample_rate


def _play_cue(sounddevice: Any, kind: str) -> None:
    # Keep hotkey handling responsive while a spoken reply owns playback.
    if not _PLAYBACK_LOCK.acquire(blocking=False):
        return
    try:
        with suppress(Exception):
            samples, rate = generate_tone(_CUE_FREQUENCIES[kind])
            sounddevice.play(samples, samplerate=rate, blocking=True)
    finally:
        _PLAYBACK_LOCK.release()


def parse_hotkey_spec(spec: str) -> dict[str, Any]:
    normalized = re.sub(r"[\s_-]+", "_", spec.strip().lower())
    if normalized not in _HOTKEYS:
        raise ValueError(f"不支持的热键 {spec!r}。可用热键：{', '.join(_HOTKEYS)}")
    key_name, modifiers = _HOTKEYS[normalized]
    return {"spec": normalized, "key_name": key_name, "modifiers": modifiers}


def encode_pcm16_wav(frames: list[bytes], sample_rate: int = 16000) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(sample_rate)
        writer.writeframes(b"".join(frames))
    return buffer.getvalue()


def decode_audio_for_playback(audio_bytes: bytes, mime_type: str) -> tuple[Any, int]:
    import numpy as np

    mime = mime_type.split(";", 1)[0].strip().lower()
    if mime in ("audio/mpeg", "audio/mp3"):
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("播放 MP3 回复需要 ffmpeg，请安装并将其添加到 PATH")
        result = subprocess.run(
            [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", "pipe:0",
             "-f", "s16le", "-ac", "1", "-ar", "24000", "pipe:1"],
            input=audio_bytes,
            capture_output=True,
            check=True,
        )
        return np.frombuffer(result.stdout, dtype="<i2").astype(np.float32) / 32768.0, 24000

    if mime not in ("audio/wav", "audio/x-wav", "audio/wave"):
        raise ValueError(f"不支持的回复音频格式 {mime_type!r}")
    with wave.open(io.BytesIO(audio_bytes), "rb") as reader:
        rate = reader.getframerate()
        channels = reader.getnchannels()
        width = reader.getsampwidth()
        raw = reader.readframes(reader.getnframes())

    if channels not in (1, 2):
        raise ValueError(f"WAV 回复必须是单声道或立体声，收到 {channels} 声道")
    if width == 1:
        samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128) / 128
    elif width == 3:
        octets = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        values = octets[:, 0] | (octets[:, 1] << 8) | (octets[:, 2] << 16)
        midpoint = 1 << 23
        samples = ((values ^ midpoint) - midpoint).astype(np.float32) / np.float32(midpoint)
    else:
        scale = np.float32(1 << (width * 8 - 1))
        samples = np.frombuffer(raw, dtype=f"<i{width}").astype(np.float32) / scale
    if channels == 2:
        samples = samples.reshape(-1, channels)
    return samples, rate


def send_voice_clip(
    brain_url: str, wav_bytes: bytes, include_tts: bool = True, timeout: float = 60.0
) -> dict[str, Any]:
    response = requests.post(
        f"{brain_url.rstrip('/')}/api/voice/chat",
        files={"file": ("ptt.wav", wav_bytes, "audio/wav")},
        data={"source": "ptt", "include_tts": "true" if include_tts else "false"},
        timeout=timeout,
    )
    response.raise_for_status()
    return response.json()


def fetch_tts_audio(brain_url: str, text: str, timeout: float = 30.0) -> tuple[bytes, str]:
    response = requests.post(
        f"{brain_url.rstrip('/')}/api/tts/stream",
        json={"text": text},
        timeout=timeout,
    )
    response.raise_for_status()
    return response.content, response.headers.get("content-type", "audio/mpeg")


def _resolve_hotkey(keyboard: Any, spec: dict[str, Any]) -> tuple[Any, tuple[set[Any], ...]]:
    key = getattr(keyboard.Key, spec["key_name"])
    modifiers = tuple(
        {getattr(keyboard.Key, name + suffix) for suffix in ("", "_l", "_r")}
        for name in spec["modifiers"]
    )
    return key, modifiers


def run_ptt_loop(brain_url: str | None = None, hotkey: str | None = None) -> int:
    try:
        from pynput import keyboard
        import sounddevice
        import numpy  # Check the playback dependency before starting the listener.
    except (ImportError, OSError) as exc:
        print(
            f"[PTT ERROR] 无法加载语音依赖。请运行 python -m pip install pynput sounddevice numpy。{exc}",
            flush=True,
        )
        return 1

    brain_url = brain_url if brain_url is not None else os.getenv("BRAIN_BASE_URL", "http://127.0.0.1:8000")
    spec = parse_hotkey_spec(hotkey if hotkey is not None else os.getenv("VOICE_PTT_HOTKEY", "right_alt"))
    play_reply = os.getenv("VOICE_PTT_PLAY_REPLY", "1").strip().lower() in ("1", "true", "yes", "on")
    try:
        sample_rate = int(os.getenv("VOICE_PTT_SAMPLE_RATE", "16000"))
    except ValueError:
        sample_rate = 16000
    sample_rate = min(48000, max(8000, sample_rate))
    target, modifiers = _resolve_hotkey(keyboard, spec)

    # Keep PortAudio and network calls off the Windows keyboard hook thread.
    key_events: queue.SimpleQueue[tuple[bool, Any]] = queue.SimpleQueue()
    clips: queue.SimpleQueue[list[bytes] | None] = queue.SimpleQueue()

    def process_clips() -> None:
        while (clip := clips.get()) is not None:
            try:
                result = send_voice_clip(brain_url, encode_pcm16_wav(clip, sample_rate), include_tts=False)
                transcript = (result.get("transcript") or "").strip()
                if result.get("empty") or not transcript:
                    print("[PTT] 未识别到语音", flush=True)
                    _play_cue(sounddevice, "error")
                    continue
                reply = (result.get("reply") or "").strip()
                print(f"[PTT] 你: {transcript}", flush=True)
                print(f"[PTT] Yui: {reply}", flush=True)
                if play_reply and reply:
                    sentences = iter(split_reply_sentences(reply) or [reply])
                    with ThreadPoolExecutor(max_workers=2) as executor:
                        pending = executor.submit(fetch_tts_audio, brain_url, next(sentences))
                        while pending is not None:
                            audio, mime_type = pending.result()
                            following = next(sentences, None)
                            pending = (
                                executor.submit(fetch_tts_audio, brain_url, following)
                                if following is not None else None
                            )
                            samples, rate = decode_audio_for_playback(audio, mime_type)
                            with _PLAYBACK_LOCK:
                                sounddevice.play(samples, samplerate=rate, blocking=True)
            except Exception as exc:
                print(f"[PTT ERROR] 处理语音失败：{exc}", flush=True)
                _play_cue(sounddevice, "error")

    def open_stream(chunks: list[bytes]) -> Any:
        remaining_bytes = sample_rate * _MAX_SECONDS * 2

        def capture(indata: Any, _frames: int, _time_info: Any, _status: Any) -> None:
            nonlocal remaining_bytes
            if remaining_bytes:
                block = indata.tobytes()[:remaining_bytes]
                chunks.append(block)
                remaining_bytes -= len(block)

        stream = sounddevice.InputStream(samplerate=sample_rate, channels=1, dtype="int16", callback=capture)
        try:
            stream.start()
        except Exception:
            stream.close()
            raise
        return stream

    stream = None
    started_at = 0.0
    frames: list[bytes] = []

    def finish_recording(elapsed: float, *, discard: bool = False) -> None:
        nonlocal stream
        current_stream, stream = stream, None
        try:
            current_stream.close()
        except Exception as exc:
            print(f"[PTT ERROR] 关闭录音失败：{exc}", flush=True)
            _play_cue(sounddevice, "error")
            return
        if discard:
            return
        if not frames and elapsed >= _MIN_SECONDS:
            print("[PTT ERROR] 未采集到麦克风音频", flush=True)
            _play_cue(sounddevice, "error")
        elif min(elapsed, sum(map(len, frames)) / (sample_rate * 2)) < _MIN_SECONDS:
            print("[PTT] 按键时间过短，已跳过", flush=True)
            _play_cue(sounddevice, "error")
        else:
            _play_cue(sounddevice, "stop")
            print("[PTT] ⏳ 正在识别并生成回复…", flush=True)
            clips.put(frames)

    worker = threading.Thread(target=process_clips, name="ptt-voice-worker", daemon=True)
    worker.start()
    pressed: set[Any] = set()
    hotkey_active = False
    try:
        with keyboard.Listener(
            on_press=lambda key: key_events.put((True, key)),
            on_release=lambda key: key_events.put((False, key)),
        ) as listener:
            print(f"[PTT] 全局热键语音已就绪：按住 {spec['spec']} 说话，松开自动发送", flush=True)
            _play_cue(sounddevice, "ready")
            while listener.is_alive():
                wait = 0.25
                if stream is not None:
                    remaining = started_at + _MAX_SECONDS - time.monotonic()
                    if remaining <= 0:
                        print("[PTT] 已达到 30 秒录音上限", flush=True)
                        finish_recording(_MAX_SECONDS)
                    else:
                        wait = min(wait, remaining)
                try:
                    is_press, key = key_events.get(timeout=wait)
                except queue.Empty:
                    continue
                if is_press:
                    if key in pressed:
                        continue
                    pressed.add(key)
                else:
                    pressed.discard(key)
                was_active = hotkey_active
                hotkey_active = target in pressed and all(pressed & group for group in modifiers)
                if hotkey_active and not was_active:
                    frames = []
                    try:
                        _play_cue(sounddevice, "start")
                        stream = open_stream(frames)
                    except Exception as exc:
                        print(f"[PTT ERROR] 无法开始录音：{exc}", flush=True)
                        _play_cue(sounddevice, "error")
                    else:
                        started_at = time.monotonic()
                        print("[PTT] 🎙 正在录音…", flush=True)
                elif not hotkey_active and stream is not None:
                    finish_recording(time.monotonic() - started_at)
            listener.join()
    finally:
        if stream is not None:
            finish_recording(0, discard=True)
        clips.put(None)
    worker.join()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Yui Core Windows 全局按住说话客户端")
    parser.add_argument("--brain-url", help="覆盖 BRAIN_BASE_URL")
    parser.add_argument("--hotkey", help="覆盖 VOICE_PTT_HOTKEY")
    args = parser.parse_args()
    try:
        return run_ptt_loop(brain_url=args.brain_url, hotkey=args.hotkey)
    except KeyboardInterrupt:
        print("[PTT] 已停止", flush=True)
        return 0
    except Exception as exc:
        print(f"[PTT ERROR] {exc}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
