import json
import tempfile
import threading
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from brain import computer_use


class ComputerUseEngineTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.screenshot_dir = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.engine = computer_use.ComputerUseEngine()
        self.finished = threading.Event()
        self.addCleanup(self.stop_active_task)
        self.rgb = object()
        self.elements = [{"id": 7, "name": "Notes", "center": [641, 359]}]
        pc = computer_use.pc_tools
        stack.enter_context(patch.object(pc, "SCREENSHOT_DIR", self.screenshot_dir))
        self.capture = stack.enter_context(patch.object(
            pc, "capture_screen_rgb", return_value=(self.rgb, 1440, 810, 1921, 1080),
        ))
        stack.enter_context(patch.object(pc, "inspect_foreground_ui_elements", return_value=self.elements))
        self.cursor = stack.enter_context(patch.object(pc, "gui_get_cursor_pos", return_value=(50, 50)))
        self.key_down = stack.enter_context(patch.object(pc, "gui_is_key_down", return_value=False))
        self.click = stack.enter_context(patch.object(
            pc, "gui_mouse_click", create=True,
            side_effect=lambda x, y, button: {"x": x, "y": y, "button": button},
        ))
        self.type_text = stack.enter_context(patch.object(
            pc, "gui_type_text", create=True,
            side_effect=lambda text, press_enter: {"typed_length": len(text), "press_enter": press_enter},
        ))
        self.wait = stack.enter_context(patch.object(pc, "gui_wait", return_value={"seconds": 0.1}))
        self.annotate = stack.enter_context(patch.object(
            computer_use.screen_annotator, "annotate_screenshot", return_value=b"annotated image",
        ))
        stack.enter_context(patch.object(
            computer_use.screen_annotator, "format_elements_catalog", return_value="7 Notes",
        ))
        stack.enter_context(patch.object(computer_use.llm, "_get_client"))
        stack.enter_context(patch.object(computer_use.llm, "_get_model"))
        self.model = stack.enter_context(patch.object(computer_use.llm, "_tracked_completion_with_model"))
        self.publish = stack.enter_context(patch.object(
            computer_use.device_hub, "publish_event", side_effect=self.on_update,
        ))
        stack.enter_context(patch.object(computer_use.process_manager, "add_log"))

    def on_update(self, _event_type, payload):
        if payload["task"]["finished_at"] is not None:
            self.finished.set()

    def stop_active_task(self):
        active = self.engine.get_status()["active_task"]
        if active is not None:
            self.engine.stop_task(active["task_id"])
            self.assertTrue(self.finished.wait(2), "Worker did not stop")

    def set_plans(self, *plans):
        responses = []
        for plan in plans:
            message = SimpleNamespace(content=json.dumps(plan))
            response = SimpleNamespace(choices=[SimpleNamespace(message=message)])
            responses.append((response, "test-model"))
        self.model.side_effect = responses

    def start(self):
        self.finished.clear()
        return self.engine.start_task("Edit a note", wait_seconds=2)

    def test_observe_click_element_type_and_complete(self):
        desktop = Mock()
        desktop.attach_mock(self.capture, "observe")
        desktop.attach_mock(self.click, "click")
        desktop.attach_mock(self.type_text, "type")
        self.set_plans(
            {"action": "click_element", "args": {"id": "7", "x": 0, "y": 0}},
            {"action": "type", "args": {"text": "hello", "press_enter": True}},
            {"action": "done", "summary": "Note entered"},
        )

        task = self.start()

        self.assertEqual(task["status"], "completed")
        self.assertEqual(task["final_summary"], "Note entered")
        self.assertIsNone(task["error"])
        self.assertEqual(desktop.mock_calls, [
            call.observe(), call.click(641, 359, button="left"),
            call.observe(), call.type("hello", press_enter=True), call.observe(),
        ])
        first, second, third = task["steps"]
        self.assertEqual([entry["action"] for entry in task["steps"]], ["click_element", "type", "done"])
        self.assertEqual(first["result"], {"x": 641, "y": 359, "button": "left"})
        self.assertEqual(second["result"], {"typed_length": 5, "press_enter": True})
        self.assertEqual(task["screenshot_url"], third["screenshot_url"])
        urls = [first["click_preview_url"], *(step["screenshot_url"] for step in task["steps"])]
        self.assertEqual(len(set(urls)), 4)
        for url in urls:
            self.assertTrue(url.startswith("/api/agent/screenshots/"))
            self.assertEqual((self.screenshot_dir / Path(url).name).read_bytes(), b"annotated image")
        updates = self.publish.call_args_list
        self.assertEqual([update.args[0] for update in updates], ["computer_use_update"] * 4)
        self.assertEqual([update.args[1]["task"]["step"] for update in updates], [0, 1, 2, 3])
        self.assertEqual(updates[-1], call("computer_use_update", {"task": task}))

    def test_normalized_click_uses_physical_screen_dimensions(self):
        self.set_plans({"action": "click", "args": {"x": 250, "y": 1000}}, {"action": "done"})

        self.assertEqual(self.start()["status"], "completed")
        self.click.assert_called_once_with(480, 1079, button="left")
        self.annotate.assert_any_call(
            self.rgb, 1921, 1080, elements=self.elements, show_grid=True, click_point=(480, 1079),
        )

    def test_physical_fail_safes_abort_before_observation(self):
        for cursor, escape_down in [((0, 0), False), ((50, 50), True)]:
            with self.subTest(cursor=cursor, escape_down=escape_down):
                self.cursor.return_value = cursor
                self.key_down.return_value = escape_down
                task = self.start()
                self.assertEqual(task["status"], "aborted")
                self.assertEqual(task["error"], computer_use._PHYSICAL_STOP)
                self.assertEqual(task["steps"], [])
        self.key_down.assert_called_once_with(0x1B)
        self.capture.assert_not_called()
        self.model.assert_not_called()
        self.click.assert_not_called()
        self.type_text.assert_not_called()

    def test_confirmation_resumes_or_aborts_and_blocks_concurrent_start(self):
        for approve in (True, False):
            with self.subTest(approve=approve):
                self.type_text.reset_mock()
                self.set_plans(
                    {"action": "type", "args": {"text": "hello"}, "risky": True},
                    {"action": "done"},
                )
                paused = self.start()
                self.assertEqual(paused["status"], "awaiting_confirmation")
                self.assertEqual(paused["pending_confirmation"], paused["steps"][0])
                self.type_text.assert_not_called()
                with self.assertRaises(RuntimeError):
                    self.engine.start_task("Another goal")

                confirmed = self.engine.confirm_task(paused["task_id"], approve)
                self.assertEqual(confirmed["status"], "running" if approve else "awaiting_confirmation")
                self.assertIsNone(confirmed["pending_confirmation"])
                self.assertTrue(self.finished.wait(2), "Worker did not finish after confirmation")
                task = self.engine.get_task(paused["task_id"])
                self.assertFalse(self.engine.get_status()["running"])
                if approve:
                    self.assertEqual(task["status"], "completed")
                    self.type_text.assert_called_once_with("hello", press_enter=False)
                else:
                    self.assertEqual(task["status"], "aborted")
                    self.assertTrue(task["stop_requested"])
                    self.assertTrue(task["error"])
                    self.type_text.assert_not_called()

    def test_third_identical_action_is_recorded_without_execution(self):
        repeated = {"action": "wait", "args": {"seconds": 0.1}}
        self.set_plans(repeated, repeated, repeated, {"action": "done"})

        task = self.start()

        self.assertEqual(task["status"], "failed")
        self.assertIn("wait", task["error"])
        self.assertEqual([entry["action"] for entry in task["steps"]], ["wait"] * 3)
        self.assertEqual(self.wait.call_args_list, [call(0.1), call(0.1)])
        self.assertNotIn("result", task["steps"][-1])
        self.assertFalse(self.engine.get_status()["running"])
