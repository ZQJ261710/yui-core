"""AST guard tests enforcing platform independence and strict kernel boundaries."""

import ast
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
KERNEL_DIR = PROJECT_ROOT / "kernel"

FORBIDDEN_ROOT_MODULES = {
    "brain",
    "pywin32",
    "winreg",
    "msvcrt",
    "winsound",
    "ctypes",
    "psutil",
    "numpy",
    "discord",
    "sounddevice",
    "pynput",
    "pyautogui",
    "dashscope",
    "ntpath",
    "plugins",
}
FORBIDDEN_PREFIXES = ("win32", "brain.", "plugins.")
FORBIDDEN_NAMES = {"PureWindowsPath"}
FORBIDDEN_LITERALS = ("System.Speech", "powershell", "taskkill", "CREATE_NO_WINDOW")


class TestPlatformIsolation(unittest.TestCase):
    def test_kernel_has_no_forbidden_imports_or_windows_references(self) -> None:
        py_files = sorted(KERNEL_DIR.rglob("*.py"))
        self.assertGreater(len(py_files), 0, "Expected kernel Python files to exist")

        violations: list[str] = []
        for path in py_files:
            rel = path.relative_to(PROJECT_ROOT).as_posix()
            src = path.read_text(encoding="utf-8")
            for literal in FORBIDDEN_LITERALS:
                if literal in src:
                    violations.append(f"{rel}: forbidden literal {literal!r}")

            tree = ast.parse(src, filename=rel)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        mod = alias.name
                        root = mod.split(".", 1)[0]
                        if root in FORBIDDEN_ROOT_MODULES or mod.startswith(FORBIDDEN_PREFIXES):
                            violations.append(f"{rel}:{node.lineno} import {mod}")
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    root = mod.split(".", 1)[0]
                    if root in FORBIDDEN_ROOT_MODULES or mod.startswith(FORBIDDEN_PREFIXES):
                        violations.append(f"{rel}:{node.lineno} from {mod} import ...")
                    for alias in node.names:
                        if alias.name in FORBIDDEN_NAMES:
                            violations.append(f"{rel}:{node.lineno} imported {alias.name}")

        self.assertEqual(violations, [], "\n".join(violations))


if __name__ == "__main__":
    unittest.main()
