import json
import subprocess
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from brain import process_manager


class ProcessManagerCleanupTests(unittest.TestCase):
    def test_terminate_process_tree_calls_taskkill_on_windows(self):
        with (
            patch.object(process_manager.os, "name", "nt"),
            patch.object(process_manager.subprocess, "run") as run_mock,
        ):
            process_manager._terminate_process_tree(4321)

        run_mock.assert_called_once()
        cmd = run_mock.call_args.args[0]
        self.assertEqual(cmd, ["taskkill", "/PID", "4321", "/T", "/F"])

    def test_stop_uses_process_tree_kill_for_running_service(self):
        mgr = process_manager.ProcessManager()
        proc = Mock(spec=subprocess.Popen)
        proc.pid = 7788
        proc.poll.side_effect = [None, 0, 0]
        mgr._services["ptt"].proc = proc
        mgr._services["ptt"].started_at = 1.0

        with (
            patch.object(process_manager.os, "name", "nt"),
            patch.object(process_manager, "_terminate_process_tree") as tree_kill,
        ):
            status = mgr.stop("ptt")

        tree_kill.assert_called_once_with(7788)
        self.assertFalse(status["running"])
        self.assertIsNone(mgr._services["ptt"].proc)

    def test_cleanup_orphan_services_spares_tracked_and_kills_stale_orphans(self):
        mgr = process_manager.ProcessManager()
        tracked_proc = Mock(spec=subprocess.Popen)
        tracked_proc.pid = 100
        tracked_proc.poll.return_value = None
        mgr._services["discord"].proc = tracked_proc
        mgr._services["discord"].started_at = 1.0

        repo_str = str(process_manager.PROJECT_ROOT)
        ps_rows = [
            {"ProcessId": 100, "ParentProcessId": 1, "CommandLine": rf"{repo_str}\.venv\Scripts\python.exe {repo_str}\voice_discord\bot.py"},
            {"ProcessId": 101, "ParentProcessId": 100, "CommandLine": rf"python.exe {repo_str}\voice_discord\bot.py"},
            {"ProcessId": 200, "ParentProcessId": 999, "CommandLine": rf"python.exe {repo_str}\probe_pc\voice_ptt.py"},
            {"ProcessId": 201, "ParentProcessId": 998, "CommandLine": rf"python.exe {repo_str}\voice_discord\bot.py"},
            {"ProcessId": 300, "ParentProcessId": 1, "CommandLine": r"python.exe C:\other\project\voice_ptt.py"},
        ]
        fake_res = SimpleNamespace(returncode=0, stdout=json.dumps(ps_rows))

        with (
            patch.object(process_manager.os, "name", "nt"),
            patch.object(process_manager.subprocess, "run", return_value=fake_res),
            patch.object(process_manager, "_terminate_process_tree") as tree_kill,
        ):
            killed = mgr.cleanup_orphan_services()

        self.assertEqual(killed, 2)
        self.assertEqual([call.args[0] for call in tree_kill.call_args_list], [200, 201])

    def test_cleanup_stale_yui_processes_spares_self_and_parent_when_including_server(self):
        repo_str = str(process_manager.PROJECT_ROOT)
        ps_rows = [
            {"ProcessId": 500, "ParentProcessId": 1, "CommandLine": rf"{repo_str}\.venv\Scripts\python.exe -m brain.process_manager --cleanup-all"},
            {"ProcessId": 501, "ParentProcessId": 500, "CommandLine": r"python.exe -m brain.process_manager --cleanup-all"},
            {"ProcessId": 600, "ParentProcessId": 1, "CommandLine": r"python.exe -m uvicorn brain.main:app --host 0.0.0.0 --port 8000"},
            {"ProcessId": 601, "ParentProcessId": 1, "CommandLine": rf"python.exe {repo_str}\probe_pc\voice_ptt.py"},
        ]
        fake_res = SimpleNamespace(returncode=0, stdout=json.dumps(ps_rows))

        with (
            patch.object(process_manager.os, "name", "nt"),
            patch.object(process_manager.os, "getpid", return_value=501),
            patch.object(process_manager.os, "getppid", return_value=500),
            patch.object(process_manager.subprocess, "run", return_value=fake_res),
            patch.object(process_manager, "_terminate_process_tree") as tree_kill,
        ):
            killed = process_manager.cleanup_stale_yui_processes(include_server=True)

        self.assertEqual(killed, 2)
        self.assertEqual([call.args[0] for call in tree_kill.call_args_list], [600, 601])

    def test_query_python_processes_sets_utf8_console_encoding(self):
        fake_res = SimpleNamespace(returncode=0, stdout="[]")
        with (
            patch.object(process_manager.os, "name", "nt"),
            patch.object(process_manager.subprocess, "run", return_value=fake_res) as run_mock,
        ):
            process_manager._query_python_processes()

        ps_cmd = run_mock.call_args.args[0][-1]
        self.assertIn("[Console]::OutputEncoding = [System.Text.Encoding]::UTF8", ps_cmd)
