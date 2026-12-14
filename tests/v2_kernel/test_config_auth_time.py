"""Unit tests for kernel configuration, Bearer/WS auth, and Europe/Madrid timezone helpers."""

import asyncio
import unittest
from datetime import datetime, timezone

from fastapi import HTTPException

from kernel import auth, config, time_utils


class TestConfig(unittest.TestCase):
    def test_defaults_match_v2_spec(self) -> None:
        cfg = config.load_config(env={}, load_env_file=False)
        self.assertEqual(cfg.host, "127.0.0.1")
        self.assertEqual(cfg.port, 8100)
        self.assertEqual(cfg.timezone, "Europe/Madrid")
        self.assertEqual(cfg.default_user_id, "owner")
        self.assertEqual(cfg.default_persona_id, "persona_e6ed39b6")
        self.assertEqual(cfg.bg_allowed_users, ("owner",))
        self.assertEqual(cfg.bg_active_window_hours, 24.0)
        self.assertEqual(cfg.bg_llm_daily_limit, 40)
        self.assertEqual(cfg.enabled_plugins, ("weather", "web_search", "market"))
        self.assertFalse(cfg.audio_enabled)

    def test_env_overrides_and_clamping(self) -> None:
        cfg = config.load_config(
            env={
                "YUI_HOST": "0.0.0.0",
                "YUI_PORT": "9001",
                "YUI_CORE_TOKEN": "secret-123",
                "YUI_TIMEZONE": "Asia/Shanghai",
                "YUI_BG_ALLOWED_USERS": "owner, alice, owner",
                "YUI_BG_LLM_DAILY_LIMIT": "-5",
                "YUI_ENABLED_PLUGINS": "",
            },
            load_env_file=False,
        )
        self.assertEqual(cfg.host, "0.0.0.0")
        self.assertEqual(cfg.port, 9001)
        self.assertEqual(cfg.core_token, "secret-123")
        self.assertEqual(cfg.timezone, "Asia/Shanghai")
        self.assertEqual(cfg.bg_allowed_users, ("owner", "alice"))
        self.assertEqual(cfg.bg_llm_daily_limit, 0)
        self.assertEqual(cfg.enabled_plugins, ())


class TestAuth(unittest.TestCase):
    def test_verify_token_fail_closed(self) -> None:
        self.assertFalse(auth.verify_token("", ""))
        self.assertFalse(auth.verify_token("abc", ""))
        self.assertFalse(auth.verify_token("", "abc"))
        self.assertFalse(auth.verify_token("wrong", "abc"))
        self.assertTrue(auth.verify_token("abc", "abc"))

    def test_http_bearer_dependency(self) -> None:
        dep = auth.make_http_auth_dependency(lambda: "top-secret")
        self.assertEqual(asyncio.run(dep(authorization="Bearer top-secret")), "top-secret")
        with self.assertRaises(HTTPException) as ctx:
            asyncio.run(dep(authorization="Bearer wrong"))
        self.assertEqual(ctx.exception.status_code, 401)

    def test_ws_auth_modes_and_redaction(self) -> None:
        tok, mode = auth.extract_ws_handshake_token(
            {"Authorization": "Bearer hdr-tok"},
            {"token": "qry-tok"},
        )
        self.assertEqual((tok, mode), ("hdr-tok", "header"))

        tok2, mode2 = auth.extract_ws_handshake_token({}, {"token": "qry-tok"})
        self.assertEqual((tok2, mode2), ("qry-tok", "query"))

        self.assertTrue(auth.verify_ws_auth_frame({"type": "auth", "token": "hdr-tok"}, "hdr-tok"))
        self.assertFalse(auth.verify_ws_auth_frame({"type": "ping", "token": "hdr-tok"}, "hdr-tok"))

        redacted = auth.redact_ws_target("/v1/ws?token=supersecret123&user_id=owner&t=abc")
        self.assertNotIn("supersecret123", redacted)
        self.assertNotIn("abc", redacted)
        self.assertIn("token=***", redacted)
        self.assertIn("t=***", redacted)
        self.assertIn("user_id=owner", redacted)


class TestTimeUtils(unittest.TestCase):
    def test_europe_madrid_resolves_without_crashing(self) -> None:
        tz = time_utils.resolve_timezone("Europe/Madrid")
        self.assertIsNotNone(tz)
        now_madrid = time_utils.now_in_tz("Europe/Madrid")
        self.assertIsNotNone(now_madrid.tzinfo)

    def test_parse_utc_and_legacy_timestamps(self) -> None:
        utc_dt = time_utils.parse_timestamp("2026-12-08T05:57:15Z", "Europe/Madrid")
        self.assertIsNotNone(utc_dt)
        assert utc_dt is not None
        self.assertEqual(utc_dt.astimezone(timezone.utc).hour, 5)
        self.assertEqual(utc_dt.hour, 6)

        legacy_dt = time_utils.parse_timestamp("2026-12-03 02:30:00", "Europe/Madrid")
        self.assertIsNotNone(legacy_dt)
        assert legacy_dt is not None
        self.assertEqual((legacy_dt.hour, legacy_dt.minute), (2, 30))

        self.assertEqual(time_utils.get_day_period_zh(datetime(2026, 12, 3, 2, 30)), "凌晨")
        self.assertEqual(time_utils.format_duration_zh(3720), "1 小时 2 分钟")


if __name__ == "__main__":
    unittest.main()
