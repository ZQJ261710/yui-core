"""Draw coordinate and accessibility overlays on captured RGB screenshots."""

from __future__ import annotations

import json
from math import ceil, floor
from typing import TYPE_CHECKING, Any

from brain import pc_tools

if TYPE_CHECKING:
    import numpy as np


# Each integer is one row of a five-column, seven-row bitmap.
_GLYPHS = {
    "0": (14, 17, 19, 21, 25, 17, 14),
    "1": (4, 12, 4, 4, 4, 4, 14),
    "2": (14, 17, 1, 2, 4, 8, 31),
    "3": (30, 1, 1, 14, 1, 1, 30),
    "4": (2, 6, 10, 18, 31, 2, 2),
    "5": (31, 16, 16, 30, 1, 1, 30),
    "6": (14, 16, 16, 30, 17, 17, 14),
    "7": (31, 1, 2, 4, 8, 8, 8),
    "8": (14, 17, 17, 14, 17, 17, 14),
    "9": (14, 17, 17, 15, 1, 1, 14),
    "[": (14, 8, 8, 8, 8, 8, 14),
    "]": (14, 2, 2, 2, 2, 2, 14),
}
_LABEL_HEIGHT = 11
_LABEL_DARK = (13, 18, 24)
_LABEL_LIGHT = (245, 248, 252)
_BOX_COLORS = (
    (0, 236, 255),
    (255, 220, 60),
    (113, 250, 81),
    (255, 104, 221),
    (255, 159, 64),
    (127, 174, 255),
)


def _label_width(text: str) -> int:
    return 5 * len(text) + (len(text) - 1) + 4


def _draw_label(
    canvas: np.ndarray,
    text: str,
    left: int,
    top: int,
    background: tuple[int, int, int],
    foreground: tuple[int, int, int],
) -> None:
    import numpy as np

    canvas[top:top + _LABEL_HEIGHT, left:left + _label_width(text)] = background
    y = top + 2
    for index, character in enumerate(text):
        x = left + 2 + index * 6
        pixels = canvas[y:y + 7, x:x + 5]
        rows, columns = pixels.shape[:2]
        bitmap = (np.array(_GLYPHS[character])[:, None] & (16, 8, 4, 2, 1)) != 0
        pixels[bitmap[:rows, :columns]] = foreground


def _draw_grid_line(pixels: np.ndarray) -> None:
    target = (pixels.mean(axis=-1, keepdims=True) < 128) * 255
    pixels[:] = (3 * pixels.astype("uint16") + target) // 4


def _draw_grid(canvas: np.ndarray) -> None:
    height, width = canvas.shape[:2]
    ticks = [
        (str(value), round(value * (width - 1) / 1000), round(value * (height - 1) / 1000))
        for value in range(100, 1000, 100)
    ]
    for x in {x for _, x, _ in ticks}:
        _draw_grid_line(canvas[:, x])
    for y in {y for _, _, y in ticks}:
        _draw_grid_line(canvas[y, :])

    label_width = _label_width("100")
    next_left, next_top = 0, _LABEL_HEIGHT
    for label, x, y in ticks:
        left = min(max(0, x - label_width // 2), width - label_width)
        top = min(max(_LABEL_HEIGHT, y - _LABEL_HEIGHT // 2), height - _LABEL_HEIGHT)
        if left >= next_left:
            _draw_label(canvas, label, left, 0, _LABEL_DARK, _LABEL_LIGHT)
            next_left = left + label_width
        if top >= next_top and width >= label_width:
            _draw_label(canvas, label, 0, top, _LABEL_DARK, _LABEL_LIGHT)
            next_top = top + _LABEL_HEIGHT


def _draw_elements(
    canvas: np.ndarray, elements: list[dict[str, Any]], orig_width: int, orig_height: int,
) -> None:
    height, width = canvas.shape[:2]
    for index, element in enumerate(elements):
        rect = element.get("rect")
        if rect is None:
            continue
        left, top, right, bottom = rect
        # UI Automation supplies exclusive right and bottom edges.
        left = max(0, floor(left * width / orig_width))
        top = max(0, floor(top * height / orig_height))
        right = min(width, ceil(right * width / orig_width))
        bottom = min(height, ceil(bottom * height / orig_height))
        if left >= right or top >= bottom:
            continue

        color = _BOX_COLORS[index % len(_BOX_COLORS)]
        box = canvas[top:bottom, left:right]
        box[:2, :] = color
        box[-2:, :] = color
        box[:, :2] = color
        box[:, -2:] = color

        identifier = str(element.get("id", ""))
        if identifier.isascii() and identifier.isdecimal():
            label = f"[{identifier}]"
            badge_left = min(left, max(0, width - _label_width(label)))
            badge_top = top - _LABEL_HEIGHT if top >= _LABEL_HEIGHT else top
            _draw_label(canvas, label, badge_left, badge_top, color, _LABEL_DARK)


def _draw_target(canvas: np.ndarray, x: int, y: int) -> None:
    import numpy as np

    height, width = canvas.shape[:2]
    reach = 14
    top, bottom = max(0, y - reach), min(height, y + reach + 1)
    left, right = max(0, x - reach), min(width, x + reach + 1)
    dy, dx = np.ogrid[top - y:bottom - y, left - x:right - x]
    distance_squared = dx ** 2 + dy ** 2
    axis_distance = np.minimum(abs(dx), abs(dy))
    arm_distance = np.maximum(abs(dx), abs(dy))
    outline = ((7 ** 2 <= distance_squared) & (distance_squared <= 11 ** 2)) | (axis_distance <= 2)
    red = ((8 ** 2 <= distance_squared) & (distance_squared <= 10 ** 2)) | (
        (axis_distance <= 1) & (arm_distance < reach)
    )
    target = canvas[top:bottom, left:right]
    target[outline] = (38, 0, 0)
    target[red] = (255, 35, 40)


def annotate_screenshot(
    rgb: Any,
    orig_width: int,
    orig_height: int,
    *,
    elements: list[dict[str, Any]] | None = None,
    show_grid: bool = True,
    click_point: tuple[int, int] | None = None,
) -> bytes:
    """Encode a copy of the screenshot with the requested overlays."""
    canvas = rgb.copy()
    height, width = canvas.shape[:2]
    if show_grid:
        _draw_grid(canvas)
    if elements:
        _draw_elements(canvas, elements, orig_width, orig_height)
    if click_point is not None:
        px, py = click_point
        x = max(0, min(width - 1, px * width // orig_width))
        y = max(0, min(height - 1, py * height // orig_height))
        _draw_target(canvas, x, y)
    return pc_tools._encode_png(width, height, canvas.tobytes())


def format_elements_catalog(elements: list[dict[str, Any]], max_items: int = 35) -> str:
    """List element IDs, control types, names, and normalized centers when available."""
    lines = []
    for element in elements[:max(0, max_items)]:
        control_type = element.get("control_type") or "Element"
        line = f"[{element['id']}] {control_type}"
        name = " ".join((element.get("name") or "").split())
        if name:
            line += f" {json.dumps(name, ensure_ascii=False)}"
        center = element.get("norm_center") or element.get("center")
        if center is not None:
            x, y = center
            line += f" @({x}, {y})"
        lines.append(line)
    return "\n".join(lines)
