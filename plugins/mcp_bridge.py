"""Template plugin illustrating external MCP server or MQTT/Home Assistant IoT bridging.

Not enabled by default in YUI_ENABLED_PLUGINS. Add 'mcp_bridge' to YUI_ENABLED_PLUGINS
once configured with an external MCP endpoint or Home Assistant / MQTT adapter.
"""

from __future__ import annotations

from kernel.config import KernelConfig
from kernel.tools.registry import ToolRegistry


def register(registry: ToolRegistry, config: KernelConfig) -> None:
    """Register external MCP or IoT bridge tools when configured."""
    # Example extension point:
    # registry.register(FunctionTool(name="ha_toggle_light", ...))
    _ = (registry, config)
