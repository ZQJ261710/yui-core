import asyncio
import atexit
import ctypes
import io
import math
import os
import re
import struct
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import discord
import edge_tts
import httpx
from discord.ext import commands
from dotenv import load_dotenv

load_dotenv()

DISCORD_BOT_TOKEN = os.getenv("DISCORD_BOT_TOKEN", "").strip()
TARGET_USER_ID = int(os.getenv("TARGET_USER_ID", "0"))
BRAIN_BASE_URL = os.getenv("BRAIN_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
TTS_VOICE = os.getenv("TTS_VOICE", "zh-CN-XiaoyiNeural")


def _parse_channel_ids(raw: str) -> set[int]:
    ids: set[int] = set()
    for part in re.split(r"[,，\s]+", raw.strip()):
        if part.isdigit():
            ids.add(int(part))
    return ids


CHAT_CHANNEL_IDS = _parse_channel_ids(os.getenv("DISCORD_CHAT_CHANNEL_IDS", ""))

TEMP_AUDIO_DIR = Path("temp_audio")
TEMP_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

intents = discord.Intents.default()
intents.message_content = True
intents.voice_states = True

bot = commands.Bot(command_prefix="!", intents=intents)
speak_lock = asyncio.Lock()


def enable_windows_hi_res_timer() -> None:
    """将 Windows 定时精度提到 1ms，避免 Discord 20ms 语音包发送抖动卡顿"""
    if os.name != "nt":
        return
    try:
        winmm = ctypes.windll.winmm
        winmm.timeBeginPeriod(1)
        atexit.register(winmm.timeEndPeriod, 1)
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


async def decode_mp3_to_pcm(audio_path: Path) -> bytes:
    """播放前一次性解码到内存 48kHz 立体声 PCM，避免边转码边推流卡顿"""
    proc = await asyncio.create_subprocess_exec(
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(audio_path),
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
    pcm_data, err = await proc.communicate()
    if proc.returncode != 0 or not pcm_data:
        err_msg = err.decode("utf-8", errors="ignore").strip()
        raise RuntimeError(f"FFmpeg 解码失败 (code={proc.returncode}): {err_msg}")

    frame_bytes = 3840  # 20ms @ 48kHz 16-bit stereo
    rem = len(pcm_data) % frame_bytes
    if rem:
        pcm_data += b"\x00" * (frame_bytes - rem)

    # 首尾各补 100ms 静音，防止开头吞字或结尾截断
    pad = b"\x00" * (frame_bytes * 5)
    return pad + pcm_data + pad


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


async def fetch_chat_reply(message_text: str, channel_name: str = "") -> str:
    payload = {
        "message": message_text,
        "source": "discord",
        "channel_name": channel_name,
    }
    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(f"{BRAIN_BASE_URL}/chat", json=payload)
        resp.raise_for_status()
        data = resp.json()
        return (data.get("reply") or "").strip()


async def speak_in_channel(channel: discord.VoiceChannel, text: str) -> None:
    spoken_text = clean_text_for_tts(text)
    print(f"[TTS CLEAN] {spoken_text!r}")
    if not spoken_text:
        print("[TTS] 过滤动作描写后无可朗读台词，跳过播放")
        return

    async with speak_lock:
        audio_path = TEMP_AUDIO_DIR / f"tts_{uuid.uuid4().hex}.mp3"
        try:
            communicate = edge_tts.Communicate(text=spoken_text, voice=TTS_VOICE)
            await communicate.save(str(audio_path))
            print(f"[TTS] 生成完成: {audio_path} ({audio_path.stat().st_size} bytes)")

            pcm_bytes = await decode_mp3_to_pcm(audio_path)

            vc = await ensure_connected(channel)
            if vc.is_playing():
                vc.stop()

            source = discord.PCMAudio(io.BytesIO(pcm_bytes))
            print("[PLAY] 开始从内存推流到 Discord...")
            vc.play(
                source,
                after=lambda e: print(f"[PLAY ERROR] {e}") if e else print("[PLAY] 播放结束"),
            )

            while vc.is_playing():
                await asyncio.sleep(0.2)
            await asyncio.sleep(0.3)
        except Exception as exc:
            print(f"[SPEAK ERROR] {exc}")
        finally:
            if audio_path.exists():
                try:
                    audio_path.unlink()
                except OSError:
                    pass


@bot.event
async def on_ready():
    print(
        f"[DISCORD] 已登录为 {bot.user} | discord.py={discord.__version__} "
        f"| 目标用户 ID={TARGET_USER_ID} | 音色={TTS_VOICE} "
        f"| 免@频道={sorted(CHAT_CHANNEL_IDS) or '无'}"
    )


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
    is_reply_to_bot = False
    if message.reference and message.reference.resolved:
        ref = message.reference.resolved
        if isinstance(ref, discord.Message) and ref.author.id == bot.user.id:
            is_reply_to_bot = True

    if not (is_dm or is_dedicated_channel or is_mentioned or is_reply_to_bot):
        await bot.process_commands(message)
        return

    clean_text = re.sub(rf"<@!?{bot.user.id}>", "", raw_content).strip()
    if not clean_text:
        if is_mentioned:
            clean_text = "（轻轻戳了你一下）"
        else:
            return

    channel_name = "私信" if is_dm else getattr(message.channel, "name", "文字频道")
    print(f"[CHAT IN] ({channel_name}) {clean_text}")

    try:
        async with message.channel.typing():
            reply = await fetch_chat_reply(clean_text, channel_name=channel_name)
    except Exception as exc:
        print(f"[CHAT ERROR] {exc}")
        await message.channel.send(f"大脑连接出错了：{exc}")
        return

    if not reply:
        return

    if is_dm or is_dedicated_channel:
        await message.channel.send(reply)
    else:
        await message.reply(reply, mention_author=False)
    print(f"[CHAT OUT] {reply}")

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
        vc.play(
            BeepSource(),
            after=lambda e: print(f"[BEEP ERROR] {e}") if e else print("[BEEP] 播放结束"),
        )
        while vc.is_playing():
            await asyncio.sleep(0.2)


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