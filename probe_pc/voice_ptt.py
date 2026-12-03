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
from contextlib import nullcontext, suppress
from functools import cache
from typing import Any

import requests


_HOTKEYS = {
    "right_alt": ("alt_r", ()),
    "f8": ("f8", ()),
    "f9": ("f9", ()),
    "scroll_lock": ("scroll_lock", ()),
    "pause": ("pause", ()),
    "ctrl_shift_space": ("space", ("ctrl", "shift")),
    "right_ctrl": ("ctrl_r", ()),
    "caps_lock": ("caps_lock", ()),
    "mouse_x1": ("f13", ()),
    "mouse_x2": ("f14", ()),
}
_WIN32_HOTKEY_VKS = {
    "right_alt": ((0xA5,),),
    "f8": ((0x77,),),
    "f9": ((0x78,),),
    "scroll_lock": ((0x91,),),
    "pause": ((0x13,),),
    "ctrl_shift_space": ((0x11, 0xA2, 0xA3), (0x10, 0xA0, 0xA1), (0x20,)),
    "right_ctrl": ((0xA3,),),
    "caps_lock": ((0x14,),),
    "mouse_x1": ((0x05,),),
    "mouse_x2": ((0x06,),),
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
    # Reserve playback before starting the thread so overlapping cues are dropped.
    if not _PLAYBACK_LOCK.acquire(blocking=False):
        return

    def play() -> None:
        try:
            with suppress(Exception):
                samples, rate = generate_tone(_CUE_FREQUENCIES[kind])
                sounddevice.play(samples, samplerate=rate, blocking=True)
        finally:
            _PLAYBACK_LOCK.release()

    try:
        threading.Thread(target=play, name="ptt-audio-cue", daemon=True).start()
    except Exception:
        _PLAYBACK_LOCK.release()


def parse_hotkey_spec(spec: str) -> dict[str, Any]:
    normalized = re.sub(r"[\s_-]+", "_", spec.strip().lower())
    if normalized not in _HOTKEYS:
        raise ValueError(f"不支持的热键 {spec!r}。可用热键：{', '.join(_HOTKEYS)}")
    key_name, modifiers = _HOTKEYS[normalized]
    return {"spec": normalized, "key_name": key_name, "modifiers": modifiers}


@cache
def _win32_get_async_key_state() -> Any:
    import ctypes

    get_async_key_state = ctypes.windll.user32.GetAsyncKeyState
    get_async_key_state.argtypes = [ctypes.c_int]
    get_async_key_state.restype = ctypes.c_short
    return get_async_key_state


def is_win32_hotkey_active(spec: dict[str, Any], get_async_key_state: Any | None = None) -> bool:
    """Return whether each virtual-key group contains a currently held key."""
    groups = _WIN32_HOTKEY_VKS[spec["spec"]]
    if get_async_key_state is None:
        get_async_key_state = _win32_get_async_key_state()
    return all(any(int(get_async_key_state(vk)) & 0x8000 for vk in group) for group in groups)


def resample_pcm16_frames(frames: list[bytes], src_rate: int, dst_rate: int) -> list[bytes]:
    """Resample mono little-endian PCM16 frames with linear interpolation."""
    if not frames or src_rate <= 0 or dst_rate <= 0 or src_rate == dst_rate:
        return frames

    import numpy as np

    samples = np.frombuffer(b"".join(frames), dtype="<i2").astype(np.float32)
    if not samples.size:
        return frames
    out_len = max(1, int(round(len(samples) * dst_rate / src_rate)))
    positions = np.linspace(0.0, len(samples) - 1, out_len)
    resampled = np.interp(positions, np.arange(len(samples)), samples)
    return [resampled.clip(-32768, 32767).astype("<i2").tobytes()]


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
    if not response.ok:
        with suppress(ValueError):
            payload = response.json()
            if isinstance(payload, dict) and payload.get("detail") is not None:
                raise RuntimeError(f"HTTP {response.status_code}: {payload['detail']}")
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


def _resolve_hotkey(
    keyboard: Any, spec: dict[str, Any]
) -> tuple[set[Any], tuple[set[Any], ...], set[int]]:
    target = getattr(keyboard.Key, spec["key_name"], None)
    targets = {target} if target is not None else set()
    target_vks: set[int] = set()
    if spec["spec"] == "right_alt":
        alt_gr = getattr(keyboard.Key, "alt_gr", None)
        if alt_gr is not None:
            targets.add(alt_gr)
    if target is None or spec["spec"] == "right_alt":
        target_vks.update(_WIN32_HOTKEY_VKS[spec["spec"]][-1])
    modifiers = tuple(
        {getattr(keyboard.Key, name + suffix) for suffix in ("", "_l", "_r")}
        for name in spec["modifiers"]
    )
    return targets, modifiers, target_vks


def _key_matches_target(key: Any, targets: set[Any], target_vks: set[int]) -> bool:
    vk = getattr(getattr(key, "value", key), "vk", None)
    return vk in target_vks or key in targets


def run_ptt_loop(brain_url: str | None = None, hotkey: str | None = None) -> int:
    keyboard = None
    try:
        import sounddevice
        import numpy  # Check the audio dependency before waiting for a hotkey.

        if os.name != "nt":
            from pynput import keyboard
    except (ImportError, OSError) as exc:
        dependencies = "sounddevice numpy" if os.name == "nt" else "pynput sounddevice numpy"
        print(
            f"[PTT ERROR] 无法加载语音依赖。请运行 python -m pip install {dependencies}。{exc}",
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
    try:
        mic_name = sounddevice.query_devices(kind="input")["name"]
    except Exception:
        mic_name = "未知"

    # Keep recording and network calls off the pynput listener thread.
    key_events: queue.SimpleQueue[tuple[bool, Any]] = queue.SimpleQueue()
    listener_context = nullcontext()
    if keyboard is not None:
        targets, modifiers, target_vks = _resolve_hotkey(keyboard, spec)
        listener_context = keyboard.Listener(
            on_press=lambda key: key_events.put((True, key)),
            on_release=lambda key: key_events.put((False, key)),
        )

    clips: queue.SimpleQueue[tuple[list[bytes], int] | None] = queue.SimpleQueue()

    def process_clips() -> None:
        while (clip := clips.get()) is not None:
            clip_frames, capture_rate = clip
            try:
                pcm = resample_pcm16_frames(clip_frames, capture_rate, sample_rate)
                result = send_voice_clip(brain_url, encode_pcm16_wav(pcm, sample_rate), include_tts=False)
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

    def open_stream(chunks: list[bytes]) -> tuple[Any, int]:
        def start_stream(capture_rate: int) -> Any:
            remaining_bytes = capture_rate * _MAX_SECONDS * 2

            def capture(indata: Any, _frames: int, _time_info: Any, _status: Any) -> None:
                nonlocal remaining_bytes
                if remaining_bytes:
                    block = indata.tobytes()[:remaining_bytes]
                    chunks.append(block)
                    remaining_bytes -= len(block)

            stream = sounddevice.InputStream(
                samplerate=capture_rate, channels=1, dtype="int16", callback=capture,
            )
            try:
                stream.start()
            except Exception:
                with suppress(Exception):
                    stream.close()
                raise
            return stream

        try:
            return start_stream(sample_rate), sample_rate
        except sounddevice.PortAudioError as exc:
            last_error = exc

        device_rate = 0
        with suppress(Exception):
            device_rate = int(sounddevice.query_devices(kind="input")["default_samplerate"])
        fallback_rates = (device_rate,) if device_rate > 0 and device_rate != sample_rate else (44100, 48000)
        for capture_rate in fallback_rates:
            if capture_rate == sample_rate:
                continue
            chunks.clear()
            try:
                return start_stream(capture_rate), capture_rate
            except sounddevice.PortAudioError as exc:
                last_error = exc
        raise last_error

    stream = None
    active_capture_rate = sample_rate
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
        captured_sec = sum(map(len, frames)) / (active_capture_rate * 2)
        if not frames and elapsed >= _MIN_SECONDS:
            print("[PTT ERROR] 未采集到麦克风音频", flush=True)
            _play_cue(sounddevice, "error")
        elif min(elapsed, captured_sec) < _MIN_SECONDS:
            print("[PTT] 按键时间过短，已跳过", flush=True)
            _play_cue(sounddevice, "error")
        else:
            _play_cue(sounddevice, "stop")
            print(f"[PTT] ⏳ 已录音 {captured_sec:.1f}s，正在识别并生成回复…", flush=True)
            clips.put((frames, active_capture_rate))

    worker = threading.Thread(target=process_clips, name="ptt-voice-worker", daemon=True)
    worker.start()
    pressed: set[Any] = set()
    hotkey_active = False
    try:
        with listener_context as listener:
            backend = "Win32" if listener is None else "pynput"
            print(
                f"[PTT] 全局热键语音已就绪：按住 {spec['spec']} 说话，松开自动发送（{backend}，麦克风：{mic_name}）",
                flush=True,
            )
            _play_cue(sounddevice, "ready")
            while listener is None or listener.is_alive():
                wait = 0.025 if listener is None else 0.25
                if stream is not None:
                    remaining = started_at + _MAX_SECONDS - time.monotonic()
                    if remaining <= 0:
                        print("[PTT] 已达到 30 秒录音上限", flush=True)
                        finish_recording(_MAX_SECONDS)
                    else:
                        wait = min(wait, remaining)
                was_active = hotkey_active
                if listener is None:
                    time.sleep(wait)
                    hotkey_active = is_win32_hotkey_active(spec)
                else:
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
                    hotkey_active = all(pressed & group for group in modifiers) and any(
                        _key_matches_target(key, targets, target_vks) for key in pressed
                    )
                if hotkey_active and not was_active:
                    frames = []
                    try:
                        _play_cue(sounddevice, "start")
                        stream, active_capture_rate = open_stream(frames)
                    except Exception as exc:
                        print(f"[PTT ERROR] 无法开始录音：{exc}", flush=True)
                        _play_cue(sounddevice, "error")
                    else:
                        started_at = time.monotonic()
                        print("[PTT] 🎙 正在录音…", flush=True)
                elif not hotkey_active and stream is not None:
                    finish_recording(time.monotonic() - started_at)
            if listener is not None:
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
