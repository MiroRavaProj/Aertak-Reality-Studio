"""Every colour of the interface, once for the dark theme and once for the light one.

A colour such as :data:`ACCENT` looks its value up each time it is read, so a theme change reaches all who use it.
The 3D view, the maps, the photos and what lies on them stay dark in both themes: see :func:`on_view`.
"""
from __future__ import annotations

from contextlib import contextmanager

DARK, LIGHT = "dark", "light"

# name: (dark, light)
COLORS = {
    # Surfaces
    "ground": (0x17191D, 0xE9ECF1),         # the menu bar, the status bar, the explorer
    "panel": (0x202329, 0xF7F8FA),          # the sidebar, dialogs, project cards
    "child": (0x1E2026, 0xF2F4F7),
    "inset": (0x1A1C21, 0xFFFFFF),          # plots, the status card, the log
    "popup": (0x22252C, 0xFFFFFF),
    "raised": (0x262A31, 0xFFFFFF),         # a card under the mouse
    "frame": (0x2A2E36, 0xE2E6EC),          # buttons and fields
    "frame_hover": (0x333843, 0xD5DBE4),
    "frame_active": (0x3B4150, 0xC7CFDB),
    "header": (0x272B33, 0xE6E9EF),
    "header_hover": (0x2F343E, 0xDCE1E9),
    "header_active": (0x363C48, 0xCED5E0),
    "border": (0x30343D, 0xC3CAD4),
    "grab": (0x3A3F4A, 0xB4BCC8),           # scroll bars
    "grab_hover": (0x4A505D, 0x98A1AF),
    "grab_active": (0x5A6170, 0x7F8998),
    # Text
    "text": (0xE6E8EC, 0x1B1F26),
    "text_dim": (0xA9B0BC, 0x454D5A),
    "text_faint": (0x9BA3B0, 0x555D6B),
    "accent": (0x4C8DFF, 0x1A56C4),
    "accent_hover": (0x6AA0FF, 0x1A56C4),
    "green": (0x3DD68C, 0x12663A),
    "amber": (0xF5B942, 0x7D4C00),
    "red": (0xF4737E, 0xB3202F),
    "blue": (0x58A6FF, 0x1A5CA8),
    "violet": (0xB48CFF, 0x6538BD),
    # Behind text: see on()
    "accent_fill": (0x2B68DB, 0x2360D3),
    "green_fill": (0x1B7F4D, 0x1B7F4D),
    "red_fill": (0xC73645, 0xC73645),
    "busy": (0xC2963F, 0xE5A93A),           # progress bars
    "feedback": (0x7CC4FF, 0x7CC4FF),
}


def rgba(value: int, a: float = 1.0) -> tuple[float, float, float, float]:
    return ((value >> 16) & 255) / 255.0, ((value >> 8) & 255) / 255.0, (value & 255) / 255.0, a


SETS = {theme: {name: rgba(pair[k]) for name, pair in COLORS.items()} for k, theme in enumerate((DARK, LIGHT))}
_now = SETS[DARK]


class Color:
    """A colour of the palette, read like a tuple (r, g, b, a) of the theme shown now."""

    __slots__ = ("name",)

    def __init__(self, name: str) -> None:
        self.name = name

    def __iter__(self):
        return iter(_now[self.name])

    def __getitem__(self, index):
        return _now[self.name][index]

    def __len__(self) -> int:
        return 4

    def __repr__(self) -> str:
        return f"Color({self.name})"


GROUND, PANEL, CHILD, INSET, POPUP, RAISED = map(Color, ("ground", "panel", "child", "inset", "popup", "raised"))
FRAME, FRAME_HOVER, FRAME_ACTIVE = map(Color, ("frame", "frame_hover", "frame_active"))
HEADER, HEADER_HOVER, HEADER_ACTIVE = map(Color, ("header", "header_hover", "header_active"))
BORDER, GRAB, GRAB_HOVER, GRAB_ACTIVE = map(Color, ("border", "grab", "grab_hover", "grab_active"))
TEXT, TEXT_DIM, TEXT_FAINT = map(Color, ("text", "text_dim", "text_faint"))
ACCENT, ACCENT_HOVER = map(Color, ("accent", "accent_hover"))
GREEN, AMBER, RED, BLUE, VIOLET = map(Color, ("green", "amber", "red", "blue", "violet"))
ACCENT_FILL, GREEN_FILL, RED_FILL = map(Color, ("accent_fill", "green_fill", "red_fill"))
BUSY, FEEDBACK = map(Color, ("busy", "feedback"))

CHIP = (0.07, 0.075, 0.09, 0.9)  # Behind text on the 3D view: opaque enough to read it over a white model.


def use(theme: str) -> None:
    global _now
    _now = SETS[theme]


def theme() -> str:
    return LIGHT if _now is SETS[LIGHT] else DARK


@contextmanager
def on_view():
    """What is drawn on the 3D view, a map or a photo: always the dark colours."""
    global _now
    before, _now = _now, SETS[DARK]
    try:
        yield
    finally:
        _now = before


def luminance(color) -> float:
    """The relative luminance of WCAG 2."""
    r, g, b = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in color[:3])
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a, b) -> float:
    """The contrast ratio of WCAG 2, from 1 to 21."""
    low, high = sorted((luminance(a), luminance(b)))
    return (high + 0.05) / (low + 0.05)


def over(color, ground, a: float | None = None) -> tuple[float, float, float]:
    """``color`` with its transparency, or ``a``, on top of ``ground``."""
    a = color[3] if a is None else a
    return tuple(c * a + g * (1.0 - a) for c, g in zip(color[:3], ground[:3]))


def on(fill) -> tuple[float, float, float, float]:
    """The colour of text on ``fill``: white or black, whichever reads better."""
    white, black = (1.0, 1.0, 1.0, 1.0), (0.0, 0.0, 0.0, 1.0)
    return white if contrast(white, fill) >= contrast(black, fill) else black
