import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from brain import pc_agent, webui_api


API = "/api/computer_use"
TASK_ID = "task-1"
GOAL = "Open Calculator"
GUI_CONFIG = {"enabled": True, "groups": {"gui": True}, "auth_mode": "auto"}


class ComputerUseAPITests(unittest.TestCase):
    def setUp(self):
        app = FastAPI()
        app.include_router(webui_api.router)
        self.client = self.enterContext(TestClient(app))
        self.engine = self.enterContext(patch.object(webui_api, "computer_use_engine", autospec=True))
        self.enterContext(patch.object(webui_api, "get_sync_config", return_value={"enabled": False}))
        self.enterContext(patch.object(webui_api, "get_agent_config", return_value=GUI_CONFIG))
        self.task = {"task_id": TASK_ID, "status": "running"}

    def assert_response(self, response, status_code, body):
        self.assertEqual(response.status_code, status_code, response.text)
        self.assertEqual(response.json(), body)

    def test_status(self):
        status = {"running": True, "active_task": self.task, "recent_tasks": [self.task]}
        self.engine.get_status.return_value = status

        self.assert_response(self.client.get(f"{API}/status"), 200, status)
        self.engine.get_status.assert_called_once_with()

    def test_start(self):
        self.engine.start_task.return_value = self.task
        payload = {"goal": GOAL, "max_steps": 5, "confirm_risky": False}

        response = self.client.post(f"{API}/start", json=payload)

        self.assert_response(response, 200, {"ok": True, "task": self.task})
        self.engine.start_task.assert_called_once_with(GOAL, max_steps=5, confirm_risky=False)

    def test_start_returns_400_for_engine_errors(self):
        for error in (ValueError("Invalid goal"), RuntimeError("Task already running")):
            with self.subTest(error=type(error).__name__):
                self.engine.start_task.side_effect = error
                response = self.client.post(f"{API}/start", json={"goal": GOAL})
                self.assert_response(response, 400, {"detail": str(error)})

    def test_stop(self):
        task = {**self.task, "stop_requested": True}
        self.engine.stop_task.return_value = task
        payload = {"task_id": TASK_ID, "reason": "User cancelled"}

        response = self.client.post(f"{API}/stop", json=payload)

        self.assert_response(response, 200, {"ok": True, "task": task})
        self.engine.stop_task.assert_called_once_with(TASK_ID, reason="User cancelled")

    def test_confirm(self):
        self.engine.confirm_task.return_value = self.task
        response = self.client.post(f"{API}/confirm", json={"task_id": TASK_ID, "approve": True})

        self.assert_response(response, 200, {"ok": True, "task": self.task})
        self.engine.confirm_task.assert_called_once_with(TASK_ID, True)

    def test_confirm_maps_engine_errors(self):
        for error, status in ((KeyError(TASK_ID), 404), (ValueError("No pending action"), 400)):
            with self.subTest(status=status):
                self.engine.confirm_task.side_effect = error
                response = self.client.post(f"{API}/confirm", json={"task_id": TASK_ID, "approve": False})
                self.assert_response(response, status, {"detail": str(error)})

    def test_get_task(self):
        self.engine.get_task.return_value = self.task

        self.assert_response(self.client.get(f"{API}/tasks/{TASK_ID}"), 200, {"ok": True, "task": self.task})
        self.engine.get_task.assert_called_once_with(TASK_ID)

    def test_get_missing_task(self):
        self.engine.get_task.return_value = None

        response = self.client.get(f"{API}/tasks/missing")

        self.assertEqual(response.status_code, 404, response.text)
        self.engine.get_task.assert_called_once_with("missing")


class ComputerUseAgentTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(pc_agent, "get_agent_config", return_value=GUI_CONFIG))
        self.enterContext(patch.object(pc_agent, "_insert_action", return_value={"id": 1}))
        self.enterContext(patch.object(pc_agent.process_manager, "add_log"))

    def test_dispatch_pc_computer_use(self):
        task = {"task_id": TASK_ID, "status": "completed", "final_summary": "Calculator opened"}
        with patch.object(pc_agent.computer_use_engine, "start_task", return_value=task) as start:
            result = pc_agent.handle_tool_call("pc_computer_use", {"goal": GOAL, "max_steps": 5}, source="discord")

        start.assert_called_once_with(GOAL, source="discord", max_steps=5, wait_seconds=20.0)
        self.assertEqual(result, {
            "ok": True,
            "status": "executed",
            "action_id": 1,
            "summary": task["final_summary"],
            "result": {"ok": True, "task": task, "summary": task["final_summary"]},
            "attachments": [],
        })

    def test_dispatch_gui_tools(self):
        cases = (
            ("gui_double_click", {"x": 10, "y": 20}, (10, 20, "left")),
            ("gui_mouse_move", {"x": 30, "y": 40}, (30, 40)),
            ("gui_mouse_drag", {"x1": 10, "y1": 20, "x2": 30, "y2": 40}, (10, 20, 30, 40, "left", 260)),
            ("gui_wait", {"seconds": 0.25}, (0.25,)),
        )
        for name, args, expected_args in cases:
            with self.subTest(tool=name):
                tool_result = {"tool": name}
                with patch.object(pc_agent.pc_tools, name, return_value=tool_result) as tool:
                    result = pc_agent.handle_tool_call(name, args)

                tool.assert_called_once_with(*expected_args)
                self.assertTrue(result["ok"])
                self.assertEqual(result["status"], "executed")
                self.assertEqual(result["result"], tool_result)
                self.assertEqual(result["attachments"], [])
