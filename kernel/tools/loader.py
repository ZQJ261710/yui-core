"""Fault-isolated path-based plugin loader for Layer-1 cloud plugins."""

from __future__ import annotations

import importlib.util
import logging
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

from kernel.config import KernelConfig
from kernel.tools.registry import ToolRegistry

_LOGGER = logging.getLogger(__name__)
_PLUGIN_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]+$")


@dataclass(slots=True)
class PluginLoadReport:
    loaded: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    skipped: list[str] = field(default_factory=list)


def _resolve_plugin_entry(plugins_dir: Path, name: str) -> Path | None:
    file_candidate = plugins_dir / f"{name}.py"
    if file_candidate.is_file():
        return file_candidate
    pkg_candidate = plugins_dir / name / "__init__.py"
    if pkg_candidate.is_file():
        return pkg_candidate
    return None


def load_plugins(registry: ToolRegistry, config: KernelConfig) -> PluginLoadReport:
    """Load enabled plugins from config.plugins_dir with full exception isolation."""
    report = PluginLoadReport()
    plugins_dir = Path(config.plugins_dir)
    if not plugins_dir.is_dir():
        _LOGGER.info("Plugins directory %s does not exist; skipping Layer-1 plugins", plugins_dir)
        report.skipped.extend(config.enabled_plugins)
        return report

    for raw_name in config.enabled_plugins:
        name = raw_name.strip()
        if not name:
            continue
        if not _PLUGIN_NAME_RE.fullmatch(name):
            msg = f"Invalid plugin identifier: {name!r}"
            _LOGGER.warning(msg)
            report.failed[name] = msg
            continue

        entry = _resolve_plugin_entry(plugins_dir, name)
        if entry is None:
            _LOGGER.warning("Enabled plugin %r not found under %s", name, plugins_dir)
            report.skipped.append(name)
            continue

        module_name = f"yui_cloud_plugin_{name}"
        try:
            spec = importlib.util.spec_from_file_location(module_name, entry)
            if spec is None or spec.loader is None:
                raise ImportError(f"Could not create module spec for {entry}")
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)

            register_fn = getattr(module, "register", None)
            if not callable(register_fn):
                raise AttributeError(f"Plugin {name!r} does not define callable register(registry, config)")
            register_fn(registry, config)
            report.loaded.append(name)
            _LOGGER.info("Loaded cloud plugin %r from %s", name, entry)
        except Exception as exc:
            sys.modules.pop(module_name, None)
            err = f"{type(exc).__name__}: {exc}"
            _LOGGER.exception("Failed to load plugin %r (isolated; kernel continues): %s", name, err)
            report.failed[name] = err

    return report
