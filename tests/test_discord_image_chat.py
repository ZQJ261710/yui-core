import base64
import gc
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import discord

from brain import chat_store, db, llm, main, pc_tools, webui_store
from voice_discord import bot


PNG_BASE64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8A"
    "AwMCAO+jz1sAAAAASUVORK5CYII="
)
PNG_BYTES = base64.b64decode(PNG_BASE64)
PNG_MODEL_IMAGE = {"mime_type": "image/png", "data_b64": PNG_BASE64}
PNG_UPLOAD = {**PNG_MODEL_IMAGE, "filename": "photo.png"}


def make_attachment(filename, content_type=None, raw=PNG_BYTES, size=None):
    return Mock(
        spec=discord.Attachment,
        filename=filename,
        content_type=content_type,
        size=len(raw) if size is None else size,
        read=AsyncMock(return_value=raw),
    )


class DiscordImageAttachmentTests(unittest.IsolatedAsyncioTestCase):
    async def test_extracts_supported_types_and_stops_after_four_images(self):
        attachments = [
            make_attachment("", " Image/PNG; charset=binary"),
            make_attachment("photo.jpg", "image/jpg"),
            make_attachment("photo.WEBP"),
            make_attachment("photo.gif", "application/octet-stream"),
            make_attachment("extra.jpeg", "image/jpeg"),
        ]

        images = await bot.extract_image_attachments(attachments)

        self.assertEqual(images, [
            {**PNG_MODEL_IMAGE, "filename": "image.png"},
            {**PNG_UPLOAD, "mime_type": "image/jpeg", "filename": "photo.jpg"},
            {**PNG_UPLOAD, "mime_type": "image/webp", "filename": "photo.WEBP"},
            {**PNG_UPLOAD, "mime_type": "image/gif", "filename": "photo.gif"},
        ])
        for attachment in attachments[:4]:
            attachment.read.assert_awaited_once_with()
        attachments[4].read.assert_not_awaited()

    async def test_skips_invalid_attachments_and_continues_after_read_error(self):
        text = make_attachment("notes.txt", "text/plain")
        oversize = 10 * 1024 * 1024 + 1
        too_large = make_attachment("large.png", size=oversize)
        size_mismatch = make_attachment("mismatch.png", raw=b"x" * oversize, size=1)
        unreadable = make_attachment("broken.png")
        unreadable.read.side_effect = OSError("download failed")
        empty = make_attachment("empty.png", raw=b"")
        valid = make_attachment("photo.png")

        with patch("builtins.print") as log:
            images = await bot.extract_image_attachments([
                text, too_large, size_mismatch, unreadable, empty, valid,
            ])

        self.assertEqual(images, [PNG_UPLOAD])
        text.read.assert_not_awaited()
        too_large.read.assert_not_awaited()
        size_mismatch.read.assert_awaited_once_with()
        log.assert_called_once()
        self.assertIn("[CHAT WARN]", log.call_args.args[0])

    async def test_accepts_missing_or_empty_attachments(self):
        for attachments in (None, []):
            with self.subTest(attachments=attachments):
                self.assertEqual(await bot.extract_image_attachments(attachments), [])


class DiscordImageMessageTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.bot_user = SimpleNamespace(id=12)
        self.enterContext(patch.object(bot.bot._connection, "user", self.bot_user))
        self.enterContext(patch.multiple(bot, TARGET_USER_ID=34, CHAT_CHANNEL_IDS=(56,)))
        self.enterContext(patch.object(bot, "find_user_voice_channel", return_value=None))
        self.fetch = self.enterContext(patch.object(
            bot, "fetch_chat_reply", return_value={"reply": "收到"},
        ))

    def make_message(self, content, attachments, *, reference=None, mentions=()):
        channel = SimpleNamespace(id=56, name="chat", typing=MagicMock(), send=AsyncMock())
        return Mock(
            spec=discord.Message,
            author=SimpleNamespace(bot=False, id=34),
            content=content,
            channel=channel,
            mentions=mentions,
            reference=reference,
            attachments=attachments,
        )

    async def test_image_only_message_replies_with_single_image_placeholder(self):
        message = self.make_message("", [make_attachment("photo.png")])

        await bot.on_message(message)

        self.fetch.assert_awaited_once_with("（发来一张图片）", channel_name="chat", images=[PNG_UPLOAD])
        message.channel.send.assert_awaited_once_with("收到")

    async def test_text_and_images_use_current_message_instead_of_reference(self):
        quoted_image = make_attachment("quoted.png")
        quoted = Mock(spec=discord.Message, author=self.bot_user, attachments=[quoted_image])
        message = self.make_message(
            "<@12> 看这张图", [make_attachment("photo.png")],
            reference=SimpleNamespace(resolved=quoted), mentions=[self.bot_user],
        )

        await bot.on_message(message)

        self.fetch.assert_awaited_once_with("看这张图", channel_name="chat", images=[PNG_UPLOAD])
        message.channel.send.assert_awaited_once_with("收到")
        quoted_image.read.assert_not_awaited()

    async def test_reply_uses_quoted_images_when_current_message_has_no_image(self):
        quoted = Mock(spec=discord.Message, author=self.bot_user, attachments=[
            make_attachment("photo.png"), make_attachment("second.png"),
        ])
        message = self.make_message(
            "", [make_attachment("notes.txt")], reference=SimpleNamespace(resolved=quoted),
        )
        message.channel.id = 57

        await bot.on_message(message)

        self.fetch.assert_awaited_once_with(
            "（发来 2 张图片）", channel_name="chat",
            images=[PNG_UPLOAD, {**PNG_UPLOAD, "filename": "second.png"}],
        )
        message.reply.assert_awaited_once_with("收到", mention_author=False)


class DiscordChatRequestTests(unittest.IsolatedAsyncioTestCase):
    async def test_fetch_chat_reply_serializes_only_nonempty_images(self):
        response = Mock()
        response.json.return_value = {"reply": "收到"}
        client = MagicMock()
        client.__aenter__.return_value.post = AsyncMock(return_value=response)
        post = client.__aenter__.return_value.post

        with patch.object(bot.httpx, "AsyncClient", return_value=client):
            for images in (None, [], [PNG_UPLOAD]):
                with self.subTest(images=images):
                    result = await bot.fetch_chat_reply("你好", channel_name="chat", images=images)
                    payload = {"message": "你好", "source": "discord", "channel_name": "chat"}
                    if images:
                        payload["images"] = images
                    post.assert_awaited_once_with(f"{bot.BRAIN_BASE_URL}/chat", json=payload)
                    self.assertEqual(result, {"reply": "收到"})
                    post.reset_mock()


class ImageChatEndpointTests(unittest.TestCase):
    def setUp(self):
        data_dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.addCleanup(gc.collect)
        self.screenshot_dir = data_dir / "screenshots"
        self.enterContext(patch.object(pc_tools, "SCREENSHOT_DIR", self.screenshot_dir))
        self.enterContext(patch.object(chat_store, "CHAT_DB_PATH", data_dir / "chat_history.db"))
        self.enterContext(patch.object(db, "DB_PATH", data_dir / "yui.db"))
        self.enterContext(patch.multiple(
            webui_store, CONFIG_PATH=data_dir / "webui_config.json", ENV_PATH=data_dir / ".env",
        ))
        db.init_db()
        webui_store.save_config(
            {"life": {"enabled": False}, "memory": {"enabled": False}}, sync_env=False,
        )

    def test_chat_endpoint_persists_uploaded_image_and_passes_it_to_model(self):
        payload = main.ChatPayload(source="discord", channel_name="chat", images=[PNG_UPLOAD])
        with (
            patch.object(main.proactive_engine, "on_user_message"),
            patch.object(main.process_manager, "add_log"),
            patch.object(llm, "generate_chat_reply_with_tools", return_value={"reply": "收到"}) as generate,
        ):
            result = main.chat_endpoint(payload)

        self.assertEqual(result["reply"], "收到")
        user = result["user_message"]
        self.assertEqual(user["content"], "（发送了图片）")
        self.assertEqual(user["source"], "discord")
        attachment, = user["meta"]["attachments"]
        saved_path = Path(attachment["path"])
        self.assertEqual(saved_path.parent, self.screenshot_dir)
        self.assertEqual(saved_path.suffix, ".png")
        self.assertEqual(saved_path.read_bytes(), PNG_BYTES)
        self.assertEqual(attachment["type"], "image")
        self.assertEqual(attachment["filename"], saved_path.name)
        self.assertEqual(attachment["url"], f"/api/agent/screenshots/{saved_path.name}")
        self.assertEqual(chat_store.get_recent_messages(), [user, result["assistant_message"]])
        generate.assert_called_once()
        self.assertEqual(generate.call_args.kwargs["user_images"], [PNG_MODEL_IMAGE])


class ImageChatLLMTests(unittest.TestCase):
    user_text = "图片里有什么？"
    image_part = {
        "type": "image_url",
        "image_url": {"url": f"data:image/png;base64,{PNG_BASE64}"},
    }

    def setUp(self):
        self.client = Mock()
        self.complete = self.client.chat.completions.create
        self.enterContext(patch.object(llm, "_get_client", return_value=self.client))
        self.enterContext(patch.object(llm, "_get_model", return_value="test-model"))
        self.enterContext(patch.object(llm, "_build_static_system_prompt", return_value="Test persona"))
        self.enterContext(patch.object(llm.token_tracker, "record_usage"))

    def generate_reply(self):
        return llm.generate_chat_reply_with_tools(
            user_message=self.user_text, history=[], summary=None, recent_logs=[],
            source="discord", time_context="测试时间", user_images=[PNG_MODEL_IMAGE],
        )

    def test_model_receives_text_and_image_url(self):
        self.complete.return_value = SimpleNamespace(choices=[
            SimpleNamespace(message=SimpleNamespace(content="看到了。"), finish_reason="stop"),
        ])

        result = self.generate_reply()

        self.assertEqual(result["reply"], "看到了。")
        self.complete.assert_called_once()
        user_turn = self.complete.call_args.kwargs["messages"][-1]
        self.assertEqual(user_turn["role"], "user")
        text_part, image_part = user_turn["content"]
        self.assertEqual(text_part["type"], "text")
        self.assertIn(self.user_text, text_part["text"])
        self.assertEqual(image_part, self.image_part)

    def test_model_retries_as_text_and_is_prompted_to_explain_unsupported_images(self):
        attempts = []
        reply = "当前模型暂不支持直接看图。"

        def complete(**kwargs):
            # The retry replaces the user turn's content in the shared messages list.
            attempts.append(kwargs["messages"][-1]["content"])
            if len(attempts) == 1:
                raise ValueError("Unsupported content type: image_url")
            return SimpleNamespace(choices=[
                SimpleNamespace(message=SimpleNamespace(content=reply), finish_reason="stop"),
            ])

        self.complete.side_effect = complete

        result = self.generate_reply()

        multimodal, text_only = attempts
        self.assertEqual(multimodal[1], self.image_part)
        self.assertIsInstance(text_only, str)
        self.assertIn(self.user_text, text_only)
        self.assertIn("当前模型暂不支持直接看图", text_only)
        self.assertEqual(result["reply"], reply)


class ImageChatHistoryTests(unittest.TestCase):
    def test_history_counts_only_image_attachments(self):
        history = [{
            "role": "user",
            "content": "看这几份附件",
            "source": "discord",
            "meta": {"attachments": [
                {"type": "image", "filename": "photo.png"},
                {"type": "file", "filename": "notes.txt"},
                {"type": "image", "filename": "second.gif"},
            ]},
        }]

        self.assertEqual(llm._build_history_messages(history), [
            {"role": "user", "content": "看这几份附件\n（附带了 2 张图片）"},
        ])
