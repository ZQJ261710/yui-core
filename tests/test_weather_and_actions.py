import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient

from brain import companion_fx, weather_engine, webui_api


class WeatherTests(unittest.TestCase):
    def setUp(self):
        weather_engine.clear_weather_cache()
        self.addCleanup(weather_engine.clear_weather_cache)
        self.clock = self.enterContext(patch.object(weather_engine, "time"))
        self.clock.monotonic.return_value = 100.0
        self.clock.time.return_value = 1_700_000_000.0
        self.client_factory = self.enterContext(patch.object(weather_engine.httpx, "Client"))
        self.http = self.client_factory.return_value.__enter__.return_value
        self.location = {"name": "上海", "latitude": 31.23, "longitude": 121.47}

    def mock_weather_responses(self, location_payload, code=0):
        forecast = {"current": {
            "weather_code": code,
            "temperature_2m": 18.5,
            "apparent_temperature": 17.0,
            "relative_humidity_2m": 72,
            "wind_speed_10m": 9.5,
        }}
        location_response = Mock()
        location_response.json.return_value = location_payload
        forecast_response = Mock()
        forecast_response.json.return_value = forecast
        self.http.get.side_effect = [location_response, forecast_response]

    def test_city_geocoding_and_wmo_labels(self):
        for code, label in ((0, "晴"), (61, "小雨")):
            with self.subTest(code=code):
                self.http.get.reset_mock()
                self.mock_weather_responses({"results": [self.location]}, code)
                weather = weather_engine.get_weather(city=" 上海 ", auto_ip=False, force=True)

                self.assertEqual(self.http.get.call_args_list, [
                    call("https://geocoding-api.open-meteo.com/v1/search",
                         params={"name": "上海", "count": 1, "language": "zh"}),
                    call("https://api.open-meteo.com/v1/forecast", params={
                        "latitude": 31.23,
                        "longitude": 121.47,
                        "current": (
                            "temperature_2m,apparent_temperature,relative_humidity_2m,"
                            "weather_code,wind_speed_10m"
                        ),
                        "timezone": "auto",
                    }),
                ])
                self.assertEqual(weather, {
                    "ok": True,
                    "city": "上海",
                    "estimated": False,
                    "condition": label,
                    "weather_code": code,
                    "temperature_c": 18.5,
                    "apparent_c": 17.0,
                    "humidity": 72,
                    "wind_kmh": 9.5,
                    "fetched_at": 1_700_000_000.0,
                })

    def test_cache_hits_until_thirty_minutes(self):
        self.assertIsNone(weather_engine.get_cached_weather())
        self.mock_weather_responses({"results": [self.location]})
        first = weather_engine.get_weather(city="上海")
        self.assertIs(first["ok"], True)
        self.assertEqual(self.http.get.call_count, 2)

        self.clock.monotonic.return_value = 1899.0
        self.assertEqual(weather_engine.get_weather(city="上海"), first)
        self.assertEqual(weather_engine.get_cached_weather(), first)
        self.assertEqual(self.http.get.call_count, 2)
        self.client_factory.assert_called_once()

        self.clock.monotonic.return_value = 1900.0
        self.assertIsNone(weather_engine.get_cached_weather())
        self.mock_weather_responses({"results": [self.location]}, code=61)
        self.assertEqual(weather_engine.get_weather(city="上海")["condition"], "小雨")
        self.assertEqual(self.http.get.call_count, 4)

    def test_auto_ip_weather_context_marks_location_as_estimated(self):
        self.mock_weather_responses({**self.location, "success": True, "city": "上海"}, code=61)
        weather = weather_engine.get_weather(auto_ip=True)

        self.assertEqual(self.http.get.call_args_list[0], call("https://ipwho.is/"))
        self.assertIs(weather["ok"], True)
        self.assertIs(weather["estimated"], True)
        context = weather_engine.format_weather_context_block(weather)
        for snippet in ("当前环境天气：上海", "按网络粗略定位", "小雨", "气温 18.5°C",
                        "体感 17.0°C", "湿度 72%", "风速 9.5 km/h"):
            with self.subTest(snippet=snippet):
                self.assertIn(snippet, context)

    def test_network_failure_returns_unsuccessful_weather(self):
        self.http.get.side_effect = httpx.ConnectError("weather offline")

        weather = weather_engine.get_weather(city="上海")

        self.assertIs(weather["ok"], False)
        self.assertEqual(weather_engine.format_weather_context_block(weather), "")
        self.assertIsNone(weather_engine.get_cached_weather())


class CompanionActionsTests(unittest.TestCase):
    def test_extract_action_tag(self):
        for text, expected in (
            ("[动作:傲娇] 哼", ("哼", "tsundere")),
            ("【动作：犯困】 晚安", ("晚安", "sleepy")),
            ("[动作:任意动作] 你好", ("你好", "")),
            ("今天见 [约定]", ("今天见 [约定]", "")),
        ):
            with self.subTest(text=text):
                self.assertEqual(companion_fx.extract_action_tag(text), expected)

    def test_infer_action_from_emotion(self):
        for emotion, action in (
            (" 正在生气 ", "angry"), ("有点小脾气", "tsundere"),
            ("犯困迷糊", "sleepy"), ("很开心", "happy"), ("平静", ""),
        ):
            with self.subTest(emotion=emotion):
                self.assertEqual(companion_fx.infer_action_from_emotion(emotion), action)

    def test_ensure_builtin_stickers_generates_svg_and_prefers_custom_png(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())) / "data" / "stickers"
        builtin = root / "builtin" / "happy.svg"
        self.assertEqual(companion_fx.ensure_builtin_stickers(root)["happy"], [builtin])
        self.assertTrue(builtin.read_text(encoding="utf-8").startswith("<svg "))

        custom = root / "happy" / "custom.png"
        custom.parent.mkdir()
        custom.write_bytes(b"\x89PNG\r\n\x1a\n")
        stickers = companion_fx.ensure_builtin_stickers(root)

        self.assertEqual(stickers["happy"], [custom])
        self.assertEqual(stickers["angry"], [root / "builtin" / "angry.svg"])

    def test_sticker_cooldown_and_force(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(companion_fx, "_last_sticker_at", None))
        clock = self.enterContext(patch.object(companion_fx, "time"))
        clock.monotonic.return_value = 100.0
        rng = Mock()
        rng.random.return_value = 0.0
        rng.choice.side_effect = lambda images: images[0]

        self.assertIsNotNone(companion_fx.maybe_pick_sticker("happy", base_dir=root, rng=rng))
        self.assertIsNone(companion_fx.maybe_pick_sticker("happy", base_dir=root, rng=rng))
        clock.monotonic.return_value = 279.0
        self.assertIsNone(companion_fx.maybe_pick_sticker("happy", base_dir=root, rng=rng))
        clock.monotonic.return_value = 280.0
        self.assertIsNotNone(companion_fx.maybe_pick_sticker("happy", base_dir=root, rng=rng))

        attachment = companion_fx.maybe_pick_sticker("happy", force=True, base_dir=root, rng=rng)
        self.assertEqual(attachment, {
            "type": "image",
            "path": str(root / "builtin" / "happy.svg"),
            "filename": "happy.svg",
            "url": "/api/stickers/builtin/happy.svg",
            "sticker": True,
            "action": "happy",
        })
        self.assertTrue(Path(attachment["path"]).is_file())

    def test_sleep_mutters_are_nonempty_and_do_not_repeat_consecutively(self):
        self.enterContext(patch.object(companion_fx, "_last_mutter", ""))
        self.enterContext(patch.object(companion_fx.random, "choice", side_effect=lambda lines: lines[0]))
        mutters = [companion_fx.pick_sleep_mutter() for _ in range(3)]

        self.assertTrue(all(mutter.strip() for mutter in mutters))
        for previous, current in zip(mutters, mutters[1:]):
            self.assertNotEqual(previous, current)


class CompanionRoutesTests(unittest.TestCase):
    def setUp(self):
        app = FastAPI()
        app.include_router(webui_api.router)
        self.client = self.enterContext(TestClient(app))

    def test_sticker_route_serves_svg_and_rejects_parent_segments(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(companion_fx, "STICKER_DIR", root))
        sticker = companion_fx.ensure_builtin_stickers(root)["happy"][0]

        response = self.client.get("/api/stickers/builtin/happy.svg")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "image/svg+xml")
        self.assertEqual(response.content, sticker.read_bytes())

        # Keep the parent segment encoded until routing so the client cannot normalize it away.
        traversal = self.client.get("/api/stickers/builtin/%2e%2e%2fbuiltin/happy.svg")
        self.assertEqual(traversal.status_code, 404)
        self.assertEqual(traversal.json(), {"detail": "表情包不存在"})

    def test_sleep_mutter_is_empty_while_awake_unless_forced(self):
        self.enterContext(patch.object(
            webui_api.screen_watcher, "get_status", return_value={"sleep_mode": False},
        ))
        self.enterContext(patch.object(
            webui_api, "get_companion_fx_config", return_value={"sleep_mutter_enabled": True},
        ))
        self.enterContext(patch.object(
            webui_api, "get_active_persona", return_value={"id": "yui", "name": "Yui"},
        ))
        self.enterContext(patch.object(webui_api.emotion_engine, "get_emotion_state", return_value={}))
        self.enterContext(patch.object(companion_fx, "_last_mutter", ""))

        response = self.client.get("/api/sleep/mutter")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"ok": True, "sleeping": False, "text": ""})

        forced = self.client.get("/api/sleep/mutter", params={"force": "true"})
        self.assertEqual(forced.status_code, 200)
        payload = forced.json()
        self.assertIs(payload["ok"], True)
        self.assertIs(payload["sleeping"], False)
        self.assertTrue(payload["text"].strip())

    def test_tts_removes_action_tag(self):
        self.assertEqual(webui_api._clean_text_for_tts("[动作:开心] 早上好"), "早上好")
