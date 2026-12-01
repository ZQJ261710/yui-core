import asyncio
import logging
import math
import os
import struct
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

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

TEMP_AUDIO_DIR = Path("temp_audio")
TEMP_AUDIO_DIR.mkdir(parents=True, exist_ok=True)

intents = discord.Intents.default()
intents.message_content = True
intents.voice_states = True

bot = commands.Bot(command_prefix="!", intents=intents)
speak_lock = asyncio.Lock()


class BeepSource(discord.AudioSource):
    """纯 Python 生成的 2 秒 440Hz 测试音（不经过 FFmpeg 和 TTS）"""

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


def print_dave_diag(vc: discord.VoiceClient, tag: str = "DIAG-DAVE") -> None:
    conn = getattr(vc, "_connection", None)
    dave_sess = getattr(conn, "dave_session", None)
    print(
        f"[{tag}] dave_ver={getattr(conn, 'dave_protocol_version', None)} | "
        f"ready={getattr(dave_sess, 'ready', None) if dave_sess else None} | "
        f"status={getattr(dave_sess, 'status', None) if dave_sess else None} | "
        f"epoch={getattr(dave_sess, 'epoch', None) if dave_sess else None} | "
        f"passthrough={getattr(dave_sess, 'can_passthrough', None) if dave_sess else None} | "
        f"pending={getattr(conn, 'dave_pending_transitions', None)} | "
        f"opus_loaded={discord.opus.is_loaded()}"
    )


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
        print("[VOICE] 刚连接频道，等待 DAVE 加密握手完成（最多 5 秒）...")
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
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(f"{BRAIN_BASE_URL}/voice/greet", json=payload)
        resp.raise_for_status()
        return resp.json()


async def speak_in_channel(channel: discord.VoiceChannel, text: str) -> None:
    async with speak_lock:
        audio_path = TEMP_AUDIO_DIR / f"greet_{uuid.uuid4().hex}.mp3"
        try:
            communicate = edge_tts.Communicate(text=text, voice=TTS_VOICE)
            await communicate.save(str(audio_path))
            print(f"[TTS] 生成完成: {audio_path} ({audio_path.stat().st_size} bytes)")

            vc = await ensure_connected(channel)
            print_dave_diag(vc, "BEFORE-PLAY")

            if vc.is_playing():
                vc.stop()

            source = discord.FFmpegOpusAudio(
                str(audio_path),
                before_options="-nostdin",
                options="-vn",
                stderr=sys.stderr,
            )
            print("[PLAY] 开始推流到 Discord...")
            vc.play(
                source,
                after=lambda e: print(f"[PLAY ERROR] {e}") if e else print("[PLAY] 播放结束"),
            )

            while vc.is_playing():
                await asyncio.sleep(0.3)
            await asyncio.sleep(0.5)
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
        f"| 目标用户 ID={TARGET_USER_ID} | 音色={TTS_VOICE}"
    )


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
        print_dave_diag(vc, "BEFORE-BEEP")
        if vc.is_playing():
            vc.stop()
        await ctx.send("🔊 正在发 2 秒测试音...")
        vc.play(
            BeepSource(),
            after=lambda e: print(f"[BEEP ERROR] {e}") if e else print("[BEEP] 播放结束"),
        )
        while vc.is_playing():
            await asyncio.sleep(0.2)
        print_dave_diag(vc, "AFTER-BEEP")


@bot.command(name="testgreet")
async def test_greet(ctx: commands.Context):
    """手动测试语音问候（绕过 10 分钟冷却）"""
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
        await ctx.send("大脑返回了空文本，看下 uvicorn 日志。")
        return

    await ctx.send(f"🎙️ `{text}`")
    await speak_in_channel(channel, text)


if __name__ == "__main__":
    if not DISCORD_BOT_TOKEN:
        raise SystemExit("请在 .env 中配置 DISCORD_BOT_TOKEN")
    if TARGET_USER_ID == 0:
        raise SystemExit("请在 .env 中配置 TARGET_USER_ID")
    bot.run(DISCORD_BOT_TOKEN)