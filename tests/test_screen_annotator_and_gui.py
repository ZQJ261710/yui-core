import json
import struct
import subprocess
import unittest
import zlib
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np

from brain import pc_tools, screen_annotator


class ScreenAnnotatorTests(unittest.TestCase):
    def decode_rgb_png(self, png, expected_width, expected_height):
        self.assertIsInstance(png, bytes)
        self.assertEqual(png[:8], b"\x89PNG\r\n\x1a\n")
        chunks = {}
        offset = 8
        while offset < len(png):
            length, kind = struct.unpack_from(">I4s", png, offset)
            end = offset + 8 + length
            data = png[offset + 8:end]
            checksum, = struct.unpack_from(">I", png, end)
            self.assertEqual(checksum, zlib.crc32(kind + data))
            chunks.setdefault(kind, bytearray()).extend(data)
            offset = end + 4
        self.assertEqual(offset, len(png))
        self.assertEqual(chunks[b"IEND"], b"")
        self.assertEqual(
            struct.unpack(">IIBBBBB", chunks[b"IHDR"]),
            (expected_width, expected_height, 8, 2, 0, 0, 0),
        )
        raw = zlib.decompress(chunks[b"IDAT"])
        rows = np.frombuffer(raw, dtype=np.uint8).reshape(expected_height, 1 + expected_width * 3)
        np.testing.assert_array_equal(rows[:, 0], np.zeros(expected_height, dtype=np.uint8))
        return rows[:, 1:].reshape(expected_height, expected_width, 3)

    def test_normalized_coordinates_clamp_and_scale_to_last_pixel(self):
        self.assertEqual(pc_tools.norm_to_screen_coords(0, 0, 1920, 1080), (0, 0))
        self.assertEqual(pc_tools.norm_to_screen_coords(1000, 1000, 1920, 1080), (1919, 1079))
        self.assertEqual(pc_tools.norm_to_screen_coords(-300, 1200, 1920, 1080), (0, 1079))
        self.assertEqual(pc_tools.norm_to_screen_coords(1400, -20, 1920, 1080), (1919, 0))
        self.assertEqual(pc_tools.norm_to_screen_coords(250, 750, 801, 401), (200, 300))
        self.assertEqual(pc_tools.norm_to_screen_coords(1000, 500, 1, 1), (0, 0))

    def test_annotation_draws_scaled_overlays_without_mutating_input(self):
        rgb = np.full((200, 320, 3), 56, dtype=np.uint8)
        original = rgb.copy()
        elements = [
            {"id": 12, "rect": [80, 120, 240, 240]},
            {"id": 13, "rect": [520, 200, 620, 280]},
        ]

        png = screen_annotator.annotate_screenshot(
            rgb, 640, 400, elements=elements, click_point=(440, 280),
        )
        annotated = self.decode_rgb_png(png, 320, 200)
        np.testing.assert_array_equal(rgb, original)

        # The ninths of the grid use normalized coordinates on the resized image.
        self.assertTrue(np.all(annotated[150, 96] > original[150, 96]))
        self.assertTrue(np.all(annotated[80, 280] > original[80, 280]))
        np.testing.assert_array_equal(annotated[150, 95], original[150, 95])
        for label in (annotated[:11, 22:43], annotated[15:26, :21]):
            self.assertTrue(np.any(np.all(label > 240, axis=-1)))
            self.assertTrue(np.any(np.all(label < 32, axis=-1)))

        border = annotated[67, 40]
        self.assertGreater(int(border.max()), 200)
        np.testing.assert_array_equal(annotated[67, 41], border)
        np.testing.assert_array_equal(annotated[67, 42], original[67, 42])
        np.testing.assert_array_equal(annotated[119, 70], border)
        np.testing.assert_array_equal(annotated[67, 119], border)
        self.assertFalse(np.array_equal(annotated[107, 260], border))
        badge = annotated[49:60, 40:67]
        self.assertTrue(np.any(np.all(badge == border, axis=-1)))
        self.assertTrue(np.any(np.all(badge < 32, axis=-1)))

        red = annotated[140, 220]
        self.assertEqual(int(red[0]), 255)
        self.assertTrue(np.all(red[1:] < 80))
        np.testing.assert_array_equal(annotated[140, 232], red)  # Crosshair arm.
        np.testing.assert_array_equal(annotated[146, 226], red)  # Ring between arms.
        np.testing.assert_array_equal(annotated[144, 224], original[144, 224])

    def test_disabled_grid_and_target_at_screenshot_edge(self):
        rgb = np.zeros((24, 32, 3), dtype=np.uint8)
        plain = screen_annotator.annotate_screenshot(rgb, 64, 48, show_grid=False)
        np.testing.assert_array_equal(self.decode_rgb_png(plain, 32, 24), rgb)

        marked = screen_annotator.annotate_screenshot(
            rgb, 64, 48, show_grid=False, click_point=(63, 47),
        )
        annotated = self.decode_rgb_png(marked, 32, 24)
        self.assertEqual(int(annotated[23, 31, 0]), 255)
        np.testing.assert_array_equal(annotated[0], rgb[0])
        np.testing.assert_array_equal(annotated[:, 0], rgb[:, 0])

    def test_catalog_formats_labels_and_limits_entries(self):
        elements = [
            {"id": 1, "control_type": "Button", "name": "搜索",
             "center": [824, 168], "norm_center": [412, 84]},
            {"id": 7, "control_type": "Edit", "name": "  ", "norm_center": [0, 0]},
            {"id": 8, "control_type": "MenuItem", "name": "More\noptions", "norm_center": [80, 90]},
        ]
        self.assertEqual(
            screen_annotator.format_elements_catalog(elements),
            '[1] Button "搜索" @(412, 84)\n[7] Edit @(0, 0)\n[8] MenuItem "More options" @(80, 90)',
        )
        self.assertEqual(
            screen_annotator.format_elements_catalog(elements, max_items=1),
            '[1] Button "搜索" @(412, 84)',
        )
        self.assertEqual(screen_annotator.format_elements_catalog([], max_items=35), "")
        self.assertEqual(screen_annotator.format_elements_catalog(elements, max_items=0), "")
        self.assertEqual(len(screen_annotator.format_elements_catalog(elements * 12).splitlines()), 35)


class GuiTests(unittest.TestCase):
    def setUp(self):
        self.user32 = Mock()
        self.user32.SetCursorPos.return_value = True
        self.sleep = Mock()
        self.enterContext(patch.object(pc_tools, "_gui_user32", return_value=self.user32))
        self.enterContext(patch.object(pc_tools, "time", SimpleNamespace(sleep=self.sleep)))

    def test_wait_clamps_and_sleeps(self):
        self.assertEqual(pc_tools.gui_wait(), {"seconds": 1.0})
        self.assertEqual(pc_tools.gui_wait(-2), {"seconds": 0.1})
        self.assertEqual(pc_tools.gui_wait(0.75), {"seconds": 0.75})
        self.assertEqual(pc_tools.gui_wait(15), {"seconds": 10.0})
        self.assertEqual(self.sleep.call_args_list, [call(1.0), call(0.1), call(0.75), call(10.0)])

    def test_double_click_moves_then_presses_and_releases_twice(self):
        self.assertEqual(pc_tools.gui_double_click(80, 41, " RIGHT "), {"x": 80, "y": 41, "button": "right"})
        self.assertEqual(self.user32.mock_calls, [
            call.SetCursorPos(80, 41),
            call.mouse_event(0x0008, 0, 0, 0, 0),
            call.mouse_event(0x0010, 0, 0, 0, 0),
            call.mouse_event(0x0008, 0, 0, 0, 0),
            call.mouse_event(0x0010, 0, 0, 0, 0),
        ])
        self.assertEqual(self.sleep.call_args_list, [call(0.03), call(0.05)])

    def test_mouse_move_only_moves_cursor(self):
        self.assertEqual(pc_tools.gui_mouse_move(15, 23), {"x": 15, "y": 23})
        self.assertEqual(self.user32.mock_calls, [call.SetCursorPos(15, 23)])
        self.sleep.assert_not_called()

    def test_drag_moves_in_steps_while_button_is_held(self):
        self.assertEqual(
            pc_tools.gui_mouse_drag(10, 50, 42, 34, duration_ms=320),
            {"x1": 10, "y1": 50, "x2": 42, "y2": 34, "button": "left", "duration_ms": 320},
        )
        self.assertEqual(self.user32.mock_calls, [
            call.SetCursorPos(10, 50),
            call.mouse_event(0x0002, 0, 0, 0, 0),
            *[call.SetCursorPos(10 + 2 * step, 50 - step) for step in range(1, 17)],
            call.mouse_event(0x0004, 0, 0, 0, 0),
        ])
        self.assertEqual(self.sleep.call_args_list, [call(0.02)] * 16)

    def test_drag_releases_button_when_cursor_move_fails(self):
        self.user32.SetCursorPos.side_effect = [True, False]
        with self.assertRaises(RuntimeError):
            pc_tools.gui_mouse_drag(10, 50, 42, 34, button="middle")
        self.assertEqual(self.user32.mock_calls, [
            call.SetCursorPos(10, 50),
            call.mouse_event(0x0020, 0, 0, 0, 0),
            call.SetCursorPos(12, 49),
            call.mouse_event(0x0040, 0, 0, 0, 0),
        ])


class ForegroundUiTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(pc_tools, "os", SimpleNamespace(name="nt")))
        self.enterContext(patch.object(pc_tools, "_get_screen_bounds", return_value=(0, 0, 1920, 1080)))
        win32gui = SimpleNamespace(GetForegroundWindow=Mock(return_value=123))
        self.enterContext(patch.object(pc_tools, "win32gui", win32gui))
        self.run = self.enterContext(patch.object(pc_tools.subprocess, "run"))

    def test_inspector_parses_utf8_json_object_and_array(self):
        element = {"id": 1, "name": "搜索", "control_type": "Button", "rect": [20, 40, 100, 80],
                   "center": [60, 60], "norm_center": [31, 56]}
        for payload in (element, [element, {"id": 2}]):
            with self.subTest(payload=payload):
                self.run.return_value = subprocess.CompletedProcess(
                    [], 0, stdout="\ufeff" + json.dumps(payload, ensure_ascii=False),
                )
                self.assertEqual(pc_tools.inspect_foreground_ui_elements(max_elements=1), [element])
        command, = self.run.call_args.args
        self.assertEqual(command[:4], ["powershell", "-NoProfile", "-NonInteractive", "-Command"])
        self.assertIn("$hwnd = 123; $width = 1920; $height = 1080; $limit = 1", command[4])
        self.assertEqual(self.run.call_args.kwargs["encoding"], "utf-8")

    def test_inspector_returns_empty_list_on_timeout(self):
        self.run.side_effect = subprocess.TimeoutExpired("powershell", 0.25)
        self.assertEqual(pc_tools.inspect_foreground_ui_elements(timeout_sec=0.25), [])
        self.run.assert_called_once()
        self.assertEqual(self.run.call_args.kwargs["timeout"], 0.25)
