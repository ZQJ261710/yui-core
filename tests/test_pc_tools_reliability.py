import ctypes
import os
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY, Mock, call, patch

from brain import db, pc_agent, pc_tools


class PcToolsReliabilityTests(unittest.TestCase):
    def test_find_installed_app_searches_both_start_menus(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = {"APPDATA": str(root / "user"), "ProgramData": str(root / "shared")}
            shortcuts = {}
            for key, name in (("APPDATA", "微信"), ("ProgramData", "网易云音乐")):
                programs = Path(env[key]) / "Microsoft" / "Windows" / "Start Menu" / "Programs"
                shortcut = programs / "Apps" / f"{name}.lnk"
                shortcut.parent.mkdir(parents=True)
                shortcut.touch()
                shortcuts[name] = str(shortcut)

            windows_os = SimpleNamespace(name="nt", getenv=env.get, walk=os.walk)
            with (
                patch.object(pc_tools, "os", windows_os),
                patch.object(pc_tools, "_get_known_folder", return_value=root / "Desktop"),
                patch.object(pc_tools, "winreg", None),
            ):
                self.assertEqual(pc_tools._find_installed_app(" WeChat "), shortcuts["微信"])
                self.assertEqual(pc_tools._find_installed_app("网易云音乐"), shortcuts["网易云音乐"])
                self.assertIsNone(pc_tools._find_installed_app("missing-app"))

    def test_localized_desktop_resolves_to_windows_known_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            desktop = Path(tmp) / "OneDrive" / "桌面"
            desktop.mkdir(parents=True)
            path_buffer = ctypes.create_unicode_buffer(str(desktop))

            def get_known_folder_path(_guid, _flags, _token, output):
                ctypes.cast(output, ctypes.POINTER(ctypes.c_void_p))[0] = ctypes.addressof(path_buffer)
                return 0

            ole32 = Mock()
            ole32.CoInitializeEx.return_value = 0
            shell32 = SimpleNamespace(SHGetKnownFolderPath=get_known_folder_path)
            with (
                patch.object(pc_tools, "os", SimpleNamespace(name="nt")),
                patch.object(ctypes, "windll", SimpleNamespace(ole32=ole32, shell32=shell32), create=True),
            ):
                self.assertEqual(pc_tools._get_known_folder("桌面"), desktop)
                self.assertEqual(pc_tools._expand_user_shortcuts(r"桌面\notes.txt"), desktop / "notes.txt")

    def test_gui_type_text_sends_unicode_key_down_and_up(self):
        user32 = Mock()
        user32.SendInput.side_effect = lambda count, _events, _size: count
        with (
            patch.object(pc_tools, "os", SimpleNamespace(name="nt")),
            patch.object(ctypes, "windll", SimpleNamespace(user32=user32), create=True),
            patch.object(pc_tools, "_ensure_dpi_aware"),
        ):
            result = pc_tools._tool_gui_type_text({"text": "你好"}, {})

        self.assertEqual(result, {"typed_length": 2, "press_enter": False})
        user32.SendInput.assert_called_once_with(4, ANY, ctypes.sizeof(pc_tools._INPUT))
        _, events, _ = user32.SendInput.call_args.args
        self.assertEqual(
            [(event.type, event.union.ki.wVk, event.union.ki.wScan, event.union.ki.dwFlags)
             for event in events],
            [(1, 0, ord(char), flags) for char in "你好" for flags in (0x0004, 0x0006)],
        )

    def test_gui_focus_window_restores_and_detaches_input(self):
        windows = Mock()
        gui = windows.gui
        gui.EnumWindows.side_effect = lambda callback, param: callback(101, param)
        gui.IsWindowVisible.return_value = True
        gui.GetWindowText.return_value = "Project Notes"
        gui.IsIconic.return_value = True
        gui.GetForegroundWindow.return_value = 202
        windows.process.GetWindowThreadProcessId.return_value = (20, 2000)
        windows.kernel32.GetCurrentThreadId.return_value = 10
        windows.user32.AttachThreadInput.return_value = True
        with (
            patch.object(pc_tools, "win32gui", gui),
            patch.object(pc_tools, "win32process", windows.process),
            patch.object(pc_tools, "win32con", SimpleNamespace(SW_RESTORE=9)),
            patch.object(ctypes, "windll", windows, create=True),
            patch.object(pc_tools, "_ensure_dpi_aware"),
        ):
            result = pc_tools._tool_gui_focus_window({"title_keyword": "notes"}, {})

        self.assertEqual(result, {"focused_title": "Project Notes", "hwnd": 101})
        windows.process.GetWindowThreadProcessId.assert_called_once_with(202)
        windows.assert_has_calls([
            call.gui.ShowWindow(101, 9),
            call.kernel32.GetCurrentThreadId(),
            call.user32.PeekMessageW(ANY, None, 0, 0, 0),
            call.user32.AttachThreadInput(10, 20, True),
            call.gui.BringWindowToTop(101),
            call.gui.SetForegroundWindow(101),
            call.user32.AttachThreadInput(10, 20, False),
        ])

    def test_auto_mode_executes_system_info_and_open_app(self):
        cfg = {"enabled": True, "groups": {"system": True}, "auth_mode": "auto"}
        exe = r"C:\Apps\WeChat.exe"
        stats = SimpleNamespace(
            cpu_percent=Mock(return_value=12.5),
            virtual_memory=Mock(return_value=SimpleNamespace(used=0, total=1 << 30, percent=0)),
            disk_usage=Mock(return_value=SimpleNamespace(free=1 << 30, total=1 << 30)),
            sensors_battery=Mock(return_value=None),
        )
        with (
            closing(sqlite3.connect(":memory:")) as conn,
            patch.object(db, "get_conn", return_value=conn),
            patch.object(pc_agent, "get_agent_config", return_value=cfg),
            patch.object(pc_agent.process_manager, "add_log"),
            patch.object(pc_tools, "psutil", stats),
            patch.object(pc_tools, "win32gui", None),
            patch.object(pc_tools.shutil, "which", return_value=exe) as which,
            patch.object(pc_tools.subprocess, "Popen") as popen,
        ):
            conn.row_factory = sqlite3.Row
            info = pc_agent.handle_tool_call("pc_system_info", {})
            opened = pc_agent.handle_tool_call("pc_open_app", {"target": "微信"})
            for response in (info, opened):
                self.assertTrue(response["ok"], response)
                self.assertEqual(response["status"], "executed")
                action = pc_agent.get_action(response["action_id"])
                self.assertEqual(action["status"], "executed")
                self.assertEqual(action["result"], response["result"])

        self.assertEqual(info["result"]["cpu_percent"], 12.5)
        self.assertEqual(opened["result"], {"launched": "微信", "executable": "wechat.exe"})
        which.assert_called_once_with("wechat.exe")
        popen.assert_called_once_with([exe], creationflags=pc_tools.CREATE_NO_WINDOW)
