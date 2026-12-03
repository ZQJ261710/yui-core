import tempfile
import unittest
from pathlib import Path
from queue import Queue
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, patch

from brain import activity_digest, tunnel_manager
from voice_discord import bot


class TunnelManagerTests(unittest.TestCase):
    executable = "cloudflared.exe"
    public_url = "https://my-test.trycloudflare.com"

    def setUp(self):
        self.find = self.enterContext(patch.object(
            tunnel_manager, "find_cloudflared", return_value=self.executable,
        ))
        self.popen = self.enterContext(patch.object(tunnel_manager.subprocess, "Popen"))
        self.manager = tunnel_manager.TunnelManager()
        self.addCleanup(self.manager.stop)

    def mock_process(self):
        output = Queue()
        process = Mock(stdout=iter(output.get, None))
        process.poll.return_value = None
        process.terminate.side_effect = lambda: output.put(None)
        self.popen.return_value = process
        return process, output

    def test_extract_trycloudflare_url(self):
        self.assertEqual(
            tunnel_manager.extract_trycloudflare_url("INF | https://My-Test.trycloudflare.com |"),
            self.public_url,
        )
        self.assertIsNone(tunnel_manager.extract_trycloudflare_url("INF https://example.com"))

    def test_start_reuses_running_tunnel_and_stop_clears_status(self):
        process, output = self.mock_process()
        output.put(f"INF | {self.public_url} |\n")
        self.assertEqual(self.manager.get_status()["status"], "stopped")

        status = self.manager.start(port=8123, token="a b", timeout=2)

        self.assertTrue(status["running"])
        self.assertEqual(status["status"], "running")
        self.assertEqual(status["public_url"], self.public_url)
        self.assertEqual(status["magic_url"], f"{self.public_url}/m?t=a%20b")
        self.assertEqual(
            status["shortcut_ping_url"],
            f"{self.public_url}/api/ping?t=a%20b&device=Phone&status=active",
        )
        self.assertEqual(self.manager.get_status()["magic_url"], f"{self.public_url}/m")
        self.assertEqual(self.manager.start(token="a b"), status)
        self.popen.assert_called_once()
        self.assertEqual(self.popen.call_args.args[0], [
            self.executable, "tunnel", "--url", "http://127.0.0.1:8123", "--no-autoupdate",
        ])

        stopped = self.manager.stop()

        process.terminate.assert_called_once_with()
        process.wait.assert_called_once_with(timeout=3)
        self.assertFalse(stopped["running"])
        self.assertEqual(stopped["status"], "stopped")
        self.assertEqual(stopped["public_url"], "")
        self.assertEqual(stopped["magic_url"], "")
        self.assertEqual(stopped["shortcut_ping_url"], "")
        self.assertEqual(stopped, self.manager.get_status())

    def test_start_with_missing_cloudflared(self):
        self.find.return_value = None
        with self.assertRaisesRegex(RuntimeError, "cloudflared"):
            self.manager.start()

        self.popen.assert_not_called()
        status = self.manager.get_status()
        self.assertFalse(status["cloudflared_available"])
        self.assertFalse(status["running"])
        self.assertEqual(status["status"], "error")

    def test_start_times_out_and_terminates_process(self):
        process, _ = self.mock_process()
        with self.assertRaisesRegex(RuntimeError, "启动超时"):
            self.manager.start(timeout=0)

        process.terminate.assert_called_once_with()
        process.wait.assert_called_once_with(timeout=3)
        status = self.manager.get_status()
        self.assertFalse(status["running"])
        self.assertEqual(status["status"], "error")
        self.assertEqual(status["public_url"], "")
        self.assertIn("启动超时", status["error"])
        self.assertEqual(self.manager.stop()["error"], "")


class ActivityDigestTests(unittest.TestCase):
    def test_clean_window_activity(self):
        examples = [
            ("Code.EXE", "foo.py - yui-core - Visual Studio Code", "VS Code", "yui-core", "coding"),
            ("cursor.exe", "foo.py - yui-core - Cursor", "Cursor", "yui-core", "coding"),
            ("antigravity.exe", "foo.py - yui-core - Antigravity", "Antigravity", "yui-core", "coding"),
            ("pycharm64.exe", "yui-core – foo.py - PyCharm", "PyCharm", "yui-core", "coding"),
            ("chrome.exe", "B200 网页艺术_哔哩哔哩_bilibili - Google Chrome", "B站", "B200 网页艺术", "video"),
            ("msedge.exe", "教程 - YouTube - Microsoft Edge", "YouTube", "教程", "video"),
            ("firefox.exe", "GitHub - org/repo — Mozilla Firefox", "GitHub", "org/repo", "coding"),
            ("chrome.exe", "网页艺术 - 知乎 - Google Chrome", "知乎", "网页艺术", "browsing"),
            ("discord.exe", "#general - Discord", "Discord", "#general", "chat"),
            ("spotify.exe", "Song - Spotify", "Spotify", "Song", "other"),
            ("steam.exe", "Steam", "Steam", "", "game"),
            ("winword.exe", "报告 - Word", "Word", "报告", "office"),
        ]
        for process, title, app, topic, category in examples:
            with self.subTest(process=process, title=title):
                self.assertEqual(activity_digest.clean_window_activity(process, title), {
                    "app": app, "topic": topic, "category": category,
                })

    def test_digest_groups_project_and_estimates_durations_in_both_orders(self):
        logs = [
            {"timestamp": "2026-01-15T09:00:00Z", "process_name": "chrome.exe",
             "window_title": "B200 网页艺术 - B站 - Google Chrome"},
            {"created_at": "2026-01-15T10:08:00+01:00", "process_name": "code.exe",
             "window_title": "foo.py - yui-core - Visual Studio Code"},
            {"timestamp": "2026-01-15T09:26:00Z", "process_name": "code.exe",
             "window_title": "bar.py - yui-core - Visual Studio Code"},
        ]
        current = "当前正在 VS Code 处理 yui-core（约 18 分钟）"
        previous = "此前在 B站 看「B200 网页艺术」（约 8 分钟）"
        for ordered in (logs, list(reversed(logs))):
            with self.subTest(logs=ordered):
                self.assertEqual(activity_digest.format_activity_digest(ordered), f"{current}；{previous}")
                self.assertEqual(activity_digest.format_activity_digest(ordered, max_items=1), current)

    def test_digest_preserves_activity_switches_without_usable_timestamps(self):
        video = {"process_name": "chrome.exe", "window_title": "教程 - YouTube - Google Chrome"}
        chat = {"timestamp": "invalid", "process_name": "discord.exe", "window_title": "#general - Discord"}
        self.assertEqual(
            activity_digest.format_activity_digest([video, chat, video]),
            "当前正在 YouTube 看「教程」；此前在 Discord 查看「#general」；此前在 YouTube 看「教程」",
        )
        self.assertEqual(activity_digest.format_activity_digest([]), "")


class DiscordImageFileTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.png = self.folder / "screen.png"
        self.png.touch()
        self.svg = self.folder / "diagram.svg"
        self.svg.write_text("<svg/>", encoding="utf-8")
        self.attachments = [{"path": str(self.svg)}, {"path": str(self.png)}]

    def test_filter_keeps_existing_raster_files_only(self):
        jpeg = self.folder / "photo.JPG"
        jpeg.touch()
        audio = self.folder / "voice.mp3"
        audio.touch()
        directory = self.folder / "folder.png"
        directory.mkdir()

        result = bot._filter_discord_image_files(self.attachments + [
            {"path": jpeg}, {"path": audio}, {"path": directory},
            {"path": self.folder / "missing.png"}, {"path": 123}, {}, None,
        ])

        self.assertEqual(result, [self.png, jpeg])

    async def test_proactive_text_upload_keeps_only_allowed_screenshot_images(self):
        channel = SimpleNamespace(send=AsyncMock())
        with tempfile.TemporaryDirectory() as outside:
            other_png = Path(outside) / "outside.png"
            other_png.touch()
            message = {
                "role": "assistant", "source": "proactive", "content": "截图",
                "meta": {"attachments": self.attachments + [{"path": str(other_png)}]},
            }
            with (
                patch.multiple(bot, SCREENSHOT_DIR=self.folder.resolve(),
                               DISCORD_PROACTIVE_TEXT=True, DISCORD_PROACTIVE_VOICE=False),
                patch.object(bot, "_resolve_proactive_text_channel", return_value=channel),
            ):
                delivered = await bot.deliver_proactive_message(message)

        self.assertTrue(delivered)
        files = channel.send.call_args.kwargs["files"]
        self.assertEqual([file.filename for file in files], [self.png.name])

    async def test_chat_reply_upload_filters_svg_and_skips_empty_replies(self):
        channel = SimpleNamespace(id=56, name="chat", typing=MagicMock(), send=AsyncMock())
        message = SimpleNamespace(
            author=SimpleNamespace(bot=False, id=34), content="截图", channel=channel,
            mentions=[], reference=None, attachments=[],
        )
        with (
            patch.object(bot.bot._connection, "user", SimpleNamespace(id=12)),
            patch.multiple(bot, TARGET_USER_ID=34, CHAT_CHANNEL_IDS=(56,)),
            patch.object(bot, "find_user_voice_channel", return_value=None),
            patch.object(bot, "fetch_chat_reply", side_effect=[
                {"reply": "收到", "attachments": self.attachments},
                {"attachments": self.attachments[:1]},
            ]),
        ):
            await bot.on_message(message)
            await bot.on_message(message)

        channel.send.assert_awaited_once()
        self.assertEqual(channel.send.call_args.args, ("收到",))
        files = channel.send.call_args.kwargs["files"]
        self.assertEqual([file.filename for file in files], [self.png.name])
