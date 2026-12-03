import asyncio
import atexit
import base64
import ctypes
import ctypes.wintypes as wintypes
import io
import math
import os
import re
import struct
import subprocess
import sys
import time
import uuid
from contextlib import ExitStack, suppress
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Callable, Optional

import discord
import discord.opus as discord_opus
import discord.player as discord_player
import edge_tts
import httpx
from discord.enums import SpeakingState
from discord.ext import commands
from dotenv import load_dotenv

if not __package__:
    # The service manager also starts this file directly.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brain import qwen_tts
from brain.tts import synthesize_gemini_audio
from brain.webui_store import _normalize_qwen_speech_rate

load_dotenv()


def _env_flag(name: str, default: bool = True) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


DISCORD_BOT_TOKEN = os.getenv("DISCORD_BOT_TOKEN", "").strip()
TARGET_USER_ID = int(os.getenv("TARGET_USER_ID", "0"))
BRAIN_BASE_URL = os.getenv("BRAIN_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
DISCORD_PROACTIVE_TEXT = _env_flag("DISCORD_PROACTIVE_TEXT", True)
DISCORD_PROACTIVE_VOICE = _env_flag("DISCORD_PROACTIVE_VOICE", True)
PROACTIVE_SOURCES = {"proactive", "screen_watch", "reminder"}
SCREENSHOT_DIR = Path(__file__).resolve().parents[1] / "data" / "screenshots"
MAX_CHAT_IMAGES = 4
MAX_CHAT_IMAGE_BYTES = 10 * 1024 * 1024
_IMAGE_EXT_TO_MIME = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}
_AUDIO_EXTENSIONS = {".ogg", ".mp3", ".wav", ".m4a"}
_VOICE_MESSAGE_FLAG = 1 << 13
TTS_VOICE = os.getenv("TTS_VOICE", "").strip() or "zh-CN-XiaoyiNeural"
TTS_PROVIDER = os.getenv("TTS_PROVIDER", "edge").strip().lower()
if TTS_PROVIDER not in {"edge", "gemini", "qwen"}:
    TTS_PROVIDER = "edge"
TTS_GEMINI_VOICE = os.getenv("TTS_GEMINI_VOICE", "").strip() or "Aoede"
TTS_GEMINI_MODEL = os.getenv("TTS_GEMINI_MODEL", "").strip() or "gemini-2.5-flash-preview-tts"
TTS_GEMINI_API_KEY = os.getenv("TTS_GEMINI_API_KEY", "").strip() or os.getenv("LLM_API_KEY", "").strip()
TTS_QWEN_API_KEY = qwen_tts.resolve_qwen_tts_api_key({}, {
    "api_key": os.getenv("LLM_API_KEY", ""),
    "base_url": os.getenv("LLM_BASE_URL", ""),
})
TTS_QWEN_MODEL = os.getenv("TTS_QWEN_MODEL", "").strip() or qwen_tts.DEFAULT_QWEN_TTS_MODEL
TTS_QWEN_VOICE = os.getenv("TTS_QWEN_VOICE", "").strip() or qwen_tts.DEFAULT_QWEN_TTS_VOICE
TTS_QWEN_SPEECH_RATE = _normalize_qwen_speech_rate(os.getenv("TTS_QWEN_SPEECH_RATE"))

try:
    TTS_VOLUME = min(100, max(0, int(os.getenv("TTS_VOLUME", "100"))))
except ValueError:
    TTS_VOLUME = 100

try:
    TTS_MAX_SECONDS = float(os.getenv("TTS_MAX_SECONDS", "25"))
except ValueError:
    TTS_MAX_SECONDS = 25.0
TTS_MAX_SECONDS = max(5.0, TTS_MAX_SECONDS) if math.isfinite(TTS_MAX_SECONDS) else 25.0


def _parse_channel_ids(raw: str) -> tuple[int, ...]:
    parts = re.split(r"[,，\s]+", raw.strip())
    return tuple(dict.fromkeys(int(part) for part in parts if part.isdigit()))


CHAT_CHANNEL_IDS = _parse_channel_ids(os.getenv("DISCORD_CHAT_CHANNEL_IDS", ""))

TEMP_AUDIO_DIR = Path("temp_audio")
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

intents = discord.Intents.default()
intents.message_content = True
intents.voice_states = True

bot = commands.Bot(command_prefix="!", intents=intents)
speak_lock = asyncio.Lock()
_tts_queue: asyncio.Queue[tuple[discord.VoiceChannel, str]] = asyncio.Queue(maxsize=8)
_tts_worker_task: asyncio.Task[None] | None = None
_proactive_task: asyncio.Task[None] | None = None


class _PROCESS_POWER_THROTTLING_STATE(ctypes.Structure):
    _fields_ = [
        ("Version", wintypes.ULONG),
        ("ControlMask", wintypes.ULONG),
        ("StateMask", wintypes.ULONG),
    ]


def enable_windows_hi_res_timer() -> None:
    """提升 Windows 定时精度、禁用无窗口后台进程 EcoQoS/Timer 节流并提高进程优先级"""
    if os.name != "nt":
        return
    try:
        winmm = ctypes.windll.winmm
        winmm.timeBeginPeriod(1)
        atexit.register(winmm.timeEndPeriod, 1)
    except Exception:
        pass
    try:
        kernel32 = ctypes.windll.kernel32
        h_proc = kernel32.GetCurrentProcess()
        # ProcessPowerThrottling = 4; ControlMask = EXECUTION_SPEED(0x1) | IGNORE_TIMER_RESOLUTION(0x4)
        state = _PROCESS_POWER_THROTTLING_STATE(1, 0x1 | 0x4, 0)
        kernel32.SetProcessInformation(h_proc, 4, ctypes.byref(state), ctypes.sizeof(state))
        # ABOVE_NORMAL_PRIORITY_CLASS = 0x00008000
        kernel32.SetPriorityClass(h_proc, 0x00008000)
    except Exception:
        pass


def clean_text_for_tts(text: str) -> str:
    # 1. 保留 **加粗词** 或 ＊＊加粗词＊＊ 的正文
    text = re.sub(r"([*＊])\1(.*?)\1\1", r"\2", text)
    # 2. 剔除星号包裹的括号动作（兼容跨行及全角/半角）
    text = re.sub(r"[*＊]\s*[（(][\s\S]*?[）)]\s*[*＊]", "", text)
    # 3. 剔除单星号包裹的动作（兼容半角 * 和全角 ＊）
    text = re.sub(r"[*＊][^*＊\n]+?[*＊]", "", text)
    # 4. 剔除独立的全角/半角括号动作描写
    text = re.sub(r"（[\s\S]*?）", "", text)
    text = re.sub(r"\([\s\S]*?\)", "", text)
    # 5. 兜底清理所有半角/全角星号及残留 Markdown 符号
    text = re.sub(r"[*＊﹡✱★☆✦✧_~`#>]", "", text)
    # 6. 把破折号、省略号、换行整理成自然停顿
    text = re.sub(r"[—─]{2,}", "，", text)
    text = re.sub(r"[…\.]{3,}", "，", text)
    text = re.sub(r"\r?\n+", "。", text)
    # 7. 去掉中文之间残留的多余空格和重复标点
    text = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"([。！？!?])[，。]+", r"\1", text)
    text = re.sub(r"[，,]{2,}", "，", text)
    text = re.sub(r"[。]{2,}", "。", text)
    return text.lstrip(" ，。").strip()


async def synthesize_tts_to_file(clean_text: str, out_base: Path) -> Path:
    if TTS_PROVIDER == "gemini":
        try:
            audio, media_type = await synthesize_gemini_audio(
                clean_text,
                TTS_GEMINI_VOICE,
                TTS_GEMINI_MODEL,
                TTS_GEMINI_API_KEY,
            )
            if not audio:
                raise ValueError("Gemini returned empty audio")
            path = out_base.with_suffix(".wav" if media_type == "audio/wav" else ".mp3")
            path.write_bytes(audio)
            return path
        except Exception as exc:
            print(f"[TTS WARN] Gemini → Edge ({type(exc).__name__})")
    elif TTS_PROVIDER == "qwen":
        try:
            audio, media_type = await qwen_tts.synthesize_qwen_tts(
                clean_text,
                api_key=TTS_QWEN_API_KEY,
                model=TTS_QWEN_MODEL,
                voice=TTS_QWEN_VOICE,
                speech_rate=TTS_QWEN_SPEECH_RATE,
            )
            if not audio:
                raise ValueError("Qwen returned empty audio")
            path = out_base.with_suffix(".wav" if media_type == "audio/wav" else ".mp3")
            path.write_bytes(audio)
            return path
        except Exception as exc:
            print(f"[TTS WARN] Qwen -> Edge ({type(exc).__name__})")

    path = out_base.with_suffix(".mp3")
    communicate = edge_tts.Communicate(text=clean_text, voice=TTS_VOICE)
    await communicate.save(str(path))
    return path


async def decode_mp3_to_pcm(audio_path: Path) -> bytes:
    """Decode an MP3 or WAV to 48 kHz stereo PCM before playback."""
    volume_args = ["-filter:a", f"volume={TTS_VOLUME / 100:g}"] if TTS_VOLUME < 100 else []
    proc = await asyncio.create_subprocess_exec(
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(audio_path),
        *volume_args,
        "-f",
        "s16le",
        "-ar",
        "48000",
        "-ac",
        "2",
        "pipe:1",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        creationflags=CREATE_NO_WINDOW,
    )
    try:
        pcm_data, err = await proc.communicate()
    except asyncio.CancelledError:
        with suppress(ProcessLookupError):
            proc.kill()
        await proc.wait()
        raise
    if proc.returncode != 0 or not pcm_data:
        err_msg = err.decode("utf-8", errors="ignore").strip()
        raise RuntimeError(f"FFmpeg 解码失败 (code={proc.returncode}): {err_msg}")

    frame_bytes = 3840  # 20ms @ 48kHz 16-bit stereo
    rem = len(pcm_data) % frame_bytes
    if rem:
        pcm_data += b"\x00" * (frame_bytes - rem)

    # 首尾各补 200ms 静音，给 Discord 客户端抖动缓冲与 DAVE 解码预热时间
    pad = b"\x00" * (frame_bytes * 10)
    return pad + pcm_data + pad


class PreEncodedOpusSource(discord.AudioSource):
    """播放前一次性预编码为 Opus 包，推流线程零编码零 GIL 竞争"""

    def __init__(self, frames: list[bytes]):
        self._frames = frames
        self._pos = 0

    @classmethod
    def from_pcm(cls, pcm_bytes: bytes) -> "PreEncodedOpusSource":
        frame_bytes = 3840
        rem = len(pcm_bytes) % frame_bytes
        if rem:
            pcm_bytes += b"\x00" * (frame_bytes - rem)

        encoder = discord_opus.Encoder(
            application="voip",
            bitrate=64,
            fec=True,
            expected_packet_loss=0.25,
            signal_type="voice",
        )
        frames: list[bytes] = []
        mv = memoryview(pcm_bytes)
        for offset in range(0, len(pcm_bytes), frame_bytes):
            frames.append(encoder.encode(bytes(mv[offset : offset + frame_bytes]), encoder.SAMPLES_PER_FRAME))
        return cls(frames)

    def read(self) -> bytes:
        if self._pos >= len(self._frames):
            return b""
        frame = self._frames[self._pos]
        self._pos += 1
        return frame

    def is_opus(self) -> bool:
        return True


class SmoothAudioPlayer(discord_player.AudioPlayer):
    """混合 sleep + 2.5ms 精确自旋等待的高精度推流线程，修复 discord.py 首帧 39ms 延迟与连发抖动"""

    def _do_run(self) -> None:
        if os.name == "nt":
            try:
                k32 = ctypes.windll.kernel32
                k32.SetThreadPriority(k32.GetCurrentThread(), 2)  # THREAD_PRIORITY_HIGHEST
            except Exception:
                pass

        self.loops = 0
        self._start = time.perf_counter()
        client = self.client
        play_audio = client.send_audio_packet
        self._speak(SpeakingState.voice)

        prev_send: Optional[float] = None
        gaps_ms: list[float] = []

        while not self._end.is_set():
            if not self._resumed.is_set():
                self.send_silence()
                self._resumed.wait()
                self.loops = 0
                self._start = time.perf_counter()
                prev_send = None
                continue

            data = self.source.read()
            if not data:
                if self._current_error is None:
                    source_error = getattr(self.source, "_current_error", None)
                    if source_error:
                        self._current_error = source_error
                self.stop()
                break

            if not client.is_connected():
                connected = client.wait_until_connected(client.timeout)
                if self._end.is_set() or not connected:
                    return
                self._speak(SpeakingState.voice)
                self.loops = 0
                self._start = time.perf_counter()
                prev_send = None

            now_send = time.perf_counter()
            if prev_send is not None:
                gaps_ms.append((now_send - prev_send) * 1000.0)
            prev_send = now_send

            play_audio(data, encode=not self.source.is_opus())
            self.loops += 1

            target = self._start + self.DELAY * self.loops
            now = time.perf_counter()
            if now - target > 0.08:
                # 发生异常阻塞时重新锚定基准时间，避免短时间内突发连发多个语音包冲爆缓冲
                self._start = now - self.DELAY * self.loops
                continue

            remaining = target - now
            if remaining > 0.0025:
                time.sleep(remaining - 0.0025)
            while not self._end.is_set() and time.perf_counter() < target:
                pass

        if gaps_ms:
            avg_gap = sum(gaps_ms) / len(gaps_ms)
            max_gap = max(gaps_ms)
            over_30 = sum(1 for g in gaps_ms if g > 30.0)
            print(
                f"[PLAY STATS] frames={len(gaps_ms) + 1} | avg_gap={avg_gap:.2f}ms "
                f"| max_gap={max_gap:.2f}ms | over_30ms={over_30}"
            )

        if client.is_connected():
            self.send_silence()


async def play_smooth(
    vc: discord.VoiceClient,
    source: discord.AudioSource,
    *,
    after: Optional[Callable[[Optional[Exception]], None]] = None,
) -> None:
    if not vc.is_connected():
        raise discord.ClientException("Not connected to voice.")
    if vc.is_playing():
        raise discord.ClientException("Already playing audio.")
    if not isinstance(source, discord.AudioSource):
        raise TypeError("source must be an AudioSource")
    if not source.is_opus():
        vc.encoder = discord_opus.Encoder(
            application="voip",
            bitrate=64,
            fec=True,
            expected_packet_loss=0.25,
            signal_type="voice",
        )
    player = SmoothAudioPlayer(source, vc, after=after)
    # Register first so the watchdog can stop this player even during thread startup.
    vc._player = player
    await asyncio.to_thread(player.start)


class BeepSource(discord.AudioSource):
    """纯 Python 生成的 2 秒 440Hz 测试音"""

    def __init__(self, duration_sec: float = 2.0, freq: float = 440.0):
        sample_rate = 48000
        frame_samples = 960
        total_frames = int(duration_sec * 50)
        self._frames: list[bytes] = []
        idx = 0
        for _ in range(total_frames):
            buf = bytearray()
            for _ in range(frame_samples):
                val = int(12000 * math.sin(2.0 * math.pi * freq * idx / sample_rate))
                buf.extend(struct.pack("<hh", val, val))
                idx += 1
            self._frames.append(bytes(buf))
        self._pos = 0

    def read(self) -> bytes:
        if self._pos >= len(self._frames):
            return b""
        frame = self._frames[self._pos]
        self._pos += 1
        return frame

    def is_opus(self) -> bool:
        return False


def now_iso_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def find_user_voice_channel(user_id: int) -> Optional[discord.VoiceChannel]:
    for guild in bot.guilds:
        member = guild.get_member(user_id)
        if member and member.voice and member.voice.channel:
            return member.voice.channel
    return None


async def ensure_connected(channel: discord.VoiceChannel) -> discord.VoiceClient:
    vc = channel.guild.voice_client
    newly_connected = False
    if vc is None:
        vc = await channel.connect()
        newly_connected = True
    elif vc.channel != channel:
        await vc.move_to(channel)
        newly_connected = True

    if newly_connected:
        print("[VOICE] 刚连接频道，等待 DAVE 加密握手完成...")
        conn = getattr(vc, "_connection", None)
        for i in range(10):
            dave_sess = getattr(conn, "dave_session", None)
            if getattr(conn, "dave_protocol_version", 0) == 0:
                break
            if dave_sess and getattr(dave_sess, "ready", False):
                print(f"[VOICE] DAVE 加密就绪（耗时 {(i + 1) * 0.5:.1f}s）")
                break
            await asyncio.sleep(0.5)
    return vc


async def fetch_greeting(channel_name: str, force: bool = False) -> dict:
    payload = {
        "channel_name": channel_name,
        "timestamp": now_iso_utc(),
        "force": force,
    }
    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(f"{BRAIN_BASE_URL}/voice/greet", json=payload)
        resp.raise_for_status()
        return resp.json()


def is_voice_message_attachment(attachment: discord.Attachment) -> bool:
    filename = getattr(attachment, "filename", "") or ""
    content_type = getattr(attachment, "content_type", "") or ""
    return content_type.strip().lower().startswith("audio/") or Path(filename).suffix.lower() in _AUDIO_EXTENSIONS


def is_voice_message(message: discord.Message) -> bool:
    flags = getattr(getattr(message, "flags", None), "value", 0)
    return (isinstance(flags, int) and bool(flags & _VOICE_MESSAGE_FLAG)) or any(
        is_voice_message_attachment(attachment) for attachment in message.attachments or ()
    )


def get_smart_voice_reply(data: dict) -> tuple[str, bool]:
    voice_info = data.get("voice") or {}
    spoken_text = (voice_info.get("spoken_text") or "").strip() if voice_info.get("should_speak") else ""
    return spoken_text, voice_info.get("dual_output", True)


def _filter_discord_image_files(attachments: list[Any]) -> list[Path]:
    """Keep local raster images that Discord can display inline."""
    paths = []
    for attachment in attachments:
        if not isinstance(attachment, dict):
            continue
        path_value = attachment.get("path")
        if not isinstance(path_value, (str, Path)) or not path_value:
            continue
        path = Path(path_value)
        try:
            if path.suffix.lower() in _IMAGE_EXT_TO_MIME and path.is_file():
                paths.append(path)
        except (OSError, ValueError):
            continue
    return paths


async def extract_image_attachments(attachments) -> list[dict[str, str]]:
    images: list[dict[str, str]] = []
    for att in attachments or ():
        filename = getattr(att, "filename", "") or ""
        content_type = getattr(att, "content_type", "") or ""
        mime_type = content_type.split(";", 1)[0].strip().lower()
        if mime_type == "image/jpg":
            mime_type = "image/jpeg"
        if mime_type not in _IMAGE_EXT_TO_MIME.values():
            mime_type = _IMAGE_EXT_TO_MIME.get(Path(filename).suffix.lower(), "")
        if not mime_type or getattr(att, "size", 0) > MAX_CHAT_IMAGE_BYTES:
            continue

        try:
            raw = await att.read()
        except Exception as exc:
            print(f"[CHAT WARN] 读取图片附件 {filename!r} 失败: {exc}")
            continue
        if not raw or len(raw) > MAX_CHAT_IMAGE_BYTES:
            continue

        images.append({
            "data_b64": base64.b64encode(raw).decode("ascii"),
            "mime_type": mime_type,
            "filename": filename or "image.png",
        })
        if len(images) >= MAX_CHAT_IMAGES:
            break
    return images


async def fetch_chat_reply(
    message_text: str,
    channel_name: str = "",
    images: list[dict[str, str]] | None = None,
    *,
    input_is_voice: bool = False,
) -> dict:
    payload = {
        "message": message_text,
        "source": "discord",
        "channel_name": channel_name,
    }
    if images:
        payload["images"] = images
    if input_is_voice:
        payload["input_is_voice"] = True
    async with httpx.AsyncClient(timeout=120.0) as client:
        resp = await client.post(f"{BRAIN_BASE_URL}/chat", json=payload)
        resp.raise_for_status()
        return resp.json()


async def _play_with_watchdog(
    vc: discord.VoiceClient, source: discord.AudioSource, max_seconds: float,
) -> None:
    loop = asyncio.get_running_loop()
    finished: asyncio.Future[Exception | None] = loop.create_future()

    def complete(error: Exception | None) -> None:
        if not finished.done():
            finished.set_result(error)

    def after(error: Exception | None) -> None:
        with suppress(RuntimeError):
            loop.call_soon_threadsafe(complete, error)

    try:
        async with asyncio.timeout(max_seconds):
            await play_smooth(vc, source, after=after)
            error = await asyncio.shield(finished)
    except TimeoutError:
        print(f"[PLAY WARN] 播放超过 {max_seconds:g} 秒，已停止")
        vc.stop()
        with suppress(TimeoutError):
            await asyncio.wait_for(asyncio.shield(finished), timeout=0.3)
        return
    except (Exception, asyncio.CancelledError):
        vc.stop()
        raise
    finally:
        finished.cancel()
    if error is not None:
        raise error


def _user_left_channel(channel: discord.VoiceChannel) -> bool:
    member = channel.guild.get_member(TARGET_USER_ID)
    return member is not None and (member.voice is None or member.voice.channel != channel)


async def _play_tts_line(channel: discord.VoiceChannel, spoken_text: str) -> None:
    async with speak_lock:
        if _user_left_channel(channel):
            return
        TEMP_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
        out_path = TEMP_AUDIO_DIR / f"tts_{uuid.uuid4().hex}"
        try:
            audio_path = await asyncio.wait_for(synthesize_tts_to_file(spoken_text, out_path), timeout=90.0)
            print(f"[TTS] 生成完成: {audio_path} ({audio_path.stat().st_size} bytes)")

            pcm_bytes = await asyncio.wait_for(decode_mp3_to_pcm(audio_path), timeout=30.0)

            try:
                source: discord.AudioSource = await asyncio.to_thread(
                    PreEncodedOpusSource.from_pcm, pcm_bytes
                )
                print(f"[OPUS] 预编码完成: {len(source._frames)} 帧 (64kbps VOIP + FEC)")
            except Exception as exc:
                print(f"[OPUS WARN] 预编码失败，回退 PCM 实时编码: {exc}")
                source = discord.PCMAudio(io.BytesIO(pcm_bytes))

            if _user_left_channel(channel):
                return
            vc = await ensure_connected(channel)
            if _user_left_channel(channel):
                await vc.disconnect()
                return
            if vc.is_playing() or vc.is_paused():
                vc.stop()

            print("[PLAY] 开始高精度定时推流到 Discord...")
            await _play_with_watchdog(vc, source, TTS_MAX_SECONDS)
            await asyncio.sleep(0.3)
        finally:
            for suffix in (".mp3", ".wav"):
                with suppress(OSError):
                    out_path.with_suffix(suffix).unlink(missing_ok=True)


async def _tts_queue_worker(queue: asyncio.Queue[tuple[discord.VoiceChannel, str]]) -> None:
    while not queue.empty():
        channel, text = await queue.get()
        try:
            await _play_tts_line(channel, text)
        except Exception as exc:
            print(f"[SPEAK ERROR] {exc}")
        finally:
            queue.task_done()


def enqueue_tts_utterance(channel: discord.VoiceChannel, spoken_text: str) -> bool:
    """Queue cleaned text for playback and return whether it was accepted."""
    global _tts_queue, _tts_worker_task
    loop = asyncio.get_running_loop()
    if _tts_worker_task is not None and _tts_worker_task.get_loop() is not loop:
        _tts_queue = asyncio.Queue(maxsize=8)
        _tts_worker_task = None
    try:
        _tts_queue.put_nowait((channel, spoken_text))
    except asyncio.QueueFull:
        print("[TTS WARN] Playback queue is full, skipping utterance")
        return False
    if _tts_worker_task is None or _tts_worker_task.done():
        _tts_worker_task = loop.create_task(_tts_queue_worker(_tts_queue), name="discord-tts")
    return True


async def speak_in_channel(channel: discord.VoiceChannel, text: str) -> bool:
    spoken_text = clean_text_for_tts(text)
    print(f"[TTS CLEAN] {spoken_text!r}")
    if not spoken_text:
        print("[TTS] 过滤动作描写后无可朗读台词，跳过播放")
        return False
    return enqueue_tts_utterance(channel, spoken_text)


async def _resolve_proactive_text_channel() -> discord.abc.Messageable | None:
    for channel_id in CHAT_CHANNEL_IDS:
        try:
            channel = bot.get_channel(channel_id) or await bot.fetch_channel(channel_id)
        except (discord.HTTPException, discord.InvalidData) as exc:
            print(f"[PROACTIVE WARN] Channel {channel_id} lookup failed: {exc}")
            continue
        if not isinstance(channel, discord.abc.Messageable):
            continue
        if isinstance(channel, (discord.abc.GuildChannel, discord.Thread)):
            member = channel.guild.me
            if member is not None:
                permissions = channel.permissions_for(member)
                can_send = (
                    permissions.send_messages_in_threads
                    if isinstance(channel, discord.Thread)
                    else permissions.send_messages
                )
                if not permissions.view_channel or not can_send:
                    continue
        return channel

    if TARGET_USER_ID:
        return bot.get_user(TARGET_USER_ID) or await bot.fetch_user(TARGET_USER_ID)
    return None


async def deliver_proactive_message(msg: dict) -> bool:
    if msg.get("role") != "assistant" or msg.get("source") not in PROACTIVE_SOURCES:
        return False
    content = (msg.get("content") or "").strip()
    if not content:
        return False

    delivered = False
    if DISCORD_PROACTIVE_TEXT:
        files: list[discord.File] = []
        try:
            channel = await _resolve_proactive_text_channel()
            if channel is not None:
                attachments = (msg.get("meta") or {}).get("attachments") or []
                for path in _filter_discord_image_files(attachments):
                    try:
                        path = path.absolute()
                        if path.parent != SCREENSHOT_DIR:
                            continue
                        path = path.resolve()
                        if path.parent == SCREENSHOT_DIR and path.suffix.lower() in _IMAGE_EXT_TO_MIME:
                            files.append(discord.File(path))
                    except (OSError, RuntimeError, ValueError) as exc:
                        print(f"[PROACTIVE WARN] Screenshot attachment skipped: {exc}")
                if files:
                    await channel.send(content, files=files)
                else:
                    await channel.send(content)
                delivered = True
        except Exception as exc:
            print(f"[PROACTIVE WARN] Text delivery failed: {exc}")
        finally:
            for file in files:
                file.close()

    if DISCORD_PROACTIVE_VOICE:
        try:
            voice_ch = find_user_voice_channel(TARGET_USER_ID)
            if voice_ch is not None:
                queued = await speak_in_channel(voice_ch, content)
                delivered = delivered or queued
        except Exception as exc:
            print(f"[PROACTIVE WARN] Voice delivery failed: {exc}")
    return delivered


async def _proactive_poller() -> None:
    last_seen_id: int | None = None
    async with httpx.AsyncClient(timeout=15.0) as client:
        while True:
            try:
                params = {"limit": 1}
                if last_seen_id is not None:
                    params = {"after_id": last_seen_id, "limit": 20}
                response = await client.get(f"{BRAIN_BASE_URL}/chat/history", params=params)
                response.raise_for_status()
                messages = response.json()["messages"]
                if not isinstance(messages, list):
                    raise ValueError("Invalid chat history response")
                if last_seen_id is None:
                    last_seen_id = messages[0]["id"] if messages else 0
                else:
                    for msg in messages:
                        last_seen_id = msg["id"]
                        if msg.get("role") == "assistant" and msg.get("source") in PROACTIVE_SOURCES:
                            await deliver_proactive_message(msg)
            except Exception as exc:
                print(f"[PROACTIVE WARN] History poll failed: {exc}")
            await asyncio.sleep(4)


@bot.event
async def on_ready():
    global _proactive_task
    tts_voice = {"gemini": TTS_GEMINI_VOICE, "qwen": TTS_QWEN_VOICE}.get(TTS_PROVIDER, TTS_VOICE)
    print(
        f"[DISCORD] 已登录为 {bot.user} | discord.py={discord.__version__} "
        f"| 目标用户 ID={TARGET_USER_ID} | TTS={TTS_PROVIDER} "
        f"| 音色={tts_voice} "
        f"| 免@频道={sorted(CHAT_CHANNEL_IDS) or '无'}"
    )
    if _proactive_task is None or _proactive_task.done():
        _proactive_task = asyncio.create_task(_proactive_poller(), name="discord-proactive")


@bot.event
async def on_message(message: discord.Message):
    if message.author.bot or bot.user is None:
        return
    if message.author.id != TARGET_USER_ID:
        return

    raw_content = message.content.strip()
    if raw_content.startswith("!"):
        await bot.process_commands(message)
        return

    is_dm = isinstance(message.channel, discord.DMChannel)
    is_dedicated_channel = message.channel.id in CHAT_CHANNEL_IDS
    is_mentioned = bot.user in message.mentions
    ref = message.reference.resolved if message.reference else None
    is_reply_to_bot = isinstance(ref, discord.Message) and ref.author.id == bot.user.id

    if not (is_dm or is_dedicated_channel or is_mentioned or is_reply_to_bot):
        await bot.process_commands(message)
        return

    clean_text = re.sub(rf"<@!?{bot.user.id}>", "", raw_content).strip()
    input_is_voice = is_voice_message(message)
    images = await extract_image_attachments(message.attachments)
    if not images and isinstance(ref, discord.Message):
        images = await extract_image_attachments(ref.attachments)

    if not clean_text:
        if input_is_voice:
            clean_text = "（发来一条语音）"
        elif images:
            clean_text = "（发来一张图片）" if len(images) == 1 else f"（发来 {len(images)} 张图片）"
        elif is_mentioned:
            clean_text = "（轻轻戳了你一下）"
        else:
            return

    channel_name = "私信" if is_dm else getattr(message.channel, "name", "文字频道")
    image_note = f" (+{len(images)} 图)" if images else ""
    print(f"[CHAT IN] ({channel_name}) {clean_text}{image_note}")

    try:
        async with message.channel.typing():
            chat_options = {"input_is_voice": True} if input_is_voice else {}
            data = await fetch_chat_reply(
                clean_text, channel_name=channel_name, images=images or None, **chat_options,
            )
    except Exception as exc:
        err_detail = str(exc).strip() or type(exc).__name__
        print(f"[CHAT ERROR] {err_detail!r}")
        await message.channel.send(f"大脑连接出错了：{err_detail}")
        return

    reply = (data.get("reply") or "").strip()
    attachments = data.get("attachments") or []
    pending_actions = data.get("pending_actions") or []
    spoken_text, dual_output = get_smart_voice_reply(data)

    if not reply and not attachments and not spoken_text:
        return

    hints = "\n".join(
        f"> 🔐 待确认操作：`{p.get('summary', '')}`（直接回复 `确认` 执行，或回复 `取消` 拒绝）"
        for p in pending_actions
    )

    with ExitStack() as stack:
        files: list[discord.File] = []
        for path in _filter_discord_image_files(attachments):
            image_file = discord.File(path)
            stack.callback(image_file.close)
            files.append(image_file)

        display_text = reply
        if spoken_text:
            try:
                TEMP_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
                folder = stack.enter_context(TemporaryDirectory(dir=TEMP_AUDIO_DIR))
                audio_path = await asyncio.wait_for(
                    synthesize_tts_to_file(spoken_text, Path(folder) / "reply"), timeout=90.0,
                )
                voice_file = discord.File(audio_path)
                stack.callback(voice_file.close)
                files.append(voice_file)
                if not dual_output:
                    display_text = ""
            except Exception as exc:
                print(f"[TTS WARN] Discord reply audio failed ({type(exc).__name__})")

        if hints:
            display_text = f"{display_text}\n{hints}".strip()
        if not display_text and not files:
            return
        send_kwargs = {"files": files} if files else {}
        if is_dm or is_dedicated_channel:
            await message.channel.send(display_text or None, **send_kwargs)
        else:
            await message.reply(display_text or None, mention_author=False, **send_kwargs)
    print(f"[CHAT OUT] {reply}")

    if reply:
        voice_ch = find_user_voice_channel(TARGET_USER_ID)
        if voice_ch is not None:
            await speak_in_channel(voice_ch, reply)


@bot.event
async def on_voice_state_update(
    member: discord.Member,
    before: discord.VoiceState,
    after: discord.VoiceState,
):
    if member.id != TARGET_USER_ID:
        return

    if before.channel is None and after.channel is not None:
        channel = after.channel
        print(f"[VOICE] 检测到你进入频道：{channel.name}")
        try:
            data = await fetch_greeting(channel.name, force=False)
        except Exception as exc:
            print(f"[WARN] 请求 /voice/greet 失败: {exc}")
            return

        if data.get("should_speak") and data.get("text"):
            text = data["text"]
            print(f"[SPEAK] {text}")
            await speak_in_channel(channel, text)
        else:
            print(f"[SKIP] 未触发说话，原因: {data.get('reason')}")

    elif before.channel is not None and after.channel is None:
        vc = member.guild.voice_client
        if vc and vc.is_connected():
            await vc.disconnect()
            print("[VOICE] 你已离开频道，Bot 已断开连接")


@bot.command(name="beep")
async def test_beep(ctx: commands.Context):
    """不走 FFmpeg，直接发 2 秒滴声测试通道"""
    if ctx.author.id != TARGET_USER_ID:
        return
    if not ctx.author.voice or not ctx.author.voice.channel:
        await ctx.send("先进语音频道再发 `!beep`～")
        return

    channel = ctx.author.voice.channel
    async with speak_lock:
        vc = await ensure_connected(channel)
        if vc.is_playing():
            vc.stop()
        await ctx.send("🔊 正在发 2 秒测试音...")
        await _play_with_watchdog(vc, BeepSource(), max_seconds=5.0)


@bot.command(name="testgreet")
async def test_greet(ctx: commands.Context):
    """手动测试语音问候（绕过冷却）"""
    if ctx.author.id != TARGET_USER_ID:
        return
    if not ctx.author.voice or not ctx.author.voice.channel:
        await ctx.send("先随便进一个语音频道再发 `!testgreet`～")
        return

    channel = ctx.author.voice.channel
    try:
        data = await fetch_greeting(channel.name, force=True)
    except Exception as exc:
        await ctx.send(f"请求大脑失败：{exc}")
        return

    text = data.get("text", "").strip()
    if not text:
        await ctx.send("大脑返回了空文本。")
        return

    await ctx.send(f"🎙️ `{text}`")
    await speak_in_channel(channel, text)


@bot.command(name="clearchat")
async def clear_chat(ctx: commands.Context):
    """清空多轮聊天记录"""
    if ctx.author.id != TARGET_USER_ID:
        return
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(f"{BRAIN_BASE_URL}/chat/clear")
            resp.raise_for_status()
        await ctx.send("🧹 已清空聊天记忆，我们可以重新开始聊。")
    except Exception as exc:
        await ctx.send(f"清空失败：{exc}")


@bot.command(name="channelid")
async def show_channel_id(ctx: commands.Context):
    """查看当前文字频道 ID，方便填进 WebUI"""
    if ctx.author.id != TARGET_USER_ID:
        return
    await ctx.send(f"当前频道 ID：`{ctx.channel.id}`")


if __name__ == "__main__":
    if not DISCORD_BOT_TOKEN:
        raise SystemExit("请在 .env 中配置 DISCORD_BOT_TOKEN")
    if TARGET_USER_ID == 0:
        raise SystemExit("请在 .env 中配置 TARGET_USER_ID")
    enable_windows_hi_res_timer()
    bot.run(DISCORD_BOT_TOKEN)
