"""The text size and the light theme of Studio."""
from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import slangpy as spy

pytest.importorskip("imgui_bundle")

from engine.frontend.viewer.ui import palette, studio
from engine.frontend.viewer.ui.palette import contrast, on, over

SRC = Path(__file__).resolve().parents[1] / "src"
READABLE = 4.5
BOTH = pytest.mark.parametrize("theme", (palette.DARK, palette.LIGHT))


@pytest.fixture(autouse=True)
def dark_again():
    yield
    palette.use(palette.DARK)


# ---- the palette ----

@BOTH
@pytest.mark.parametrize("text", ("text", "text_dim", "text_faint", "accent", "accent_hover",
                                  "green", "amber", "red", "blue", "violet"))
def test_text_can_be_read_on_every_surface(theme, text) -> None:
    c = palette.SETS[theme]
    for surface in ("ground", "panel", "child", "inset", "popup", "raised"):
        assert contrast(c[text], c[surface]) >= READABLE, surface


@BOTH
def test_text_can_be_read_on_buttons_fields_and_rows(theme) -> None:
    c = palette.SETS[theme]
    for text, surfaces in {
        "text": ("frame", "frame_hover", "frame_active", "header", "header_hover", "header_active"),
        "text_dim": ("frame", "frame_hover", "header", "header_hover"),
        "text_faint": ("frame", "header"),          # the hint in an empty field
        "red": ("frame", "header"), "amber": ("frame", "header"),
    }.items():
        for surface in surfaces:
            assert contrast(c[text], c[surface]) >= READABLE, (text, surface)


@BOTH
def test_text_can_be_read_on_coloured_buttons_and_progress_bars(theme) -> None:
    c = palette.SETS[theme]
    for name in ("accent_fill", "green_fill", "red_fill", "busy", "feedback"):
        text = on(c[name])
        assert contrast(text, c[name]) >= READABLE, name
        if name != "busy":      # Under the mouse it moves away from its text.
            toward = (0.0,) * 3 if text[0] else (1.0,) * 3
            for a in (0.12, 0.24):
                assert contrast(text, over(toward, c[name], a)) >= READABLE, name


@BOTH
def test_badges_can_be_read(theme) -> None:
    palette.use(theme)
    for color in {*studio.BADGE_COLORS.values(), studio.TEXT_DIM}:
        for surface in (palette.GROUND, palette.PANEL, palette.INSET):
            assert contrast(color, over(color, surface, studio.BADGE_FILL)) >= READABLE, (color, surface)


def test_text_on_the_3d_view_can_be_read_over_black_and_over_white() -> None:
    c = palette.SETS[palette.DARK]
    for behind in ((0.0,) * 3, (1.0,) * 3):
        chip = over(palette.CHIP, behind)
        for text in ("text", "text_dim", "text_faint", "green", "amber", "red"):
            assert contrast(c[text], chip) >= READABLE, text


def test_a_colour_follows_the_theme_and_stays_dark_on_the_view() -> None:
    palette.use(palette.LIGHT)
    light = tuple(palette.TEXT)
    with palette.on_view():
        assert tuple(palette.TEXT) == palette.SETS[palette.DARK]["text"] != light
    assert tuple(palette.TEXT) == light and palette.theme() == palette.LIGHT


def test_the_contrast_is_the_one_of_wcag() -> None:
    assert contrast((0, 0, 0), (1, 1, 1)) == pytest.approx(21.0)
    assert contrast(palette.rgba(0x767676), (1, 1, 1)) == pytest.approx(4.54, abs=0.01)


def test_colours_are_written_only_in_the_palette() -> None:
    files = [*(SRC / "aertak/studio").glob("*.py"), *(SRC / "engine/frontend/viewer/ui").glob("*.py")]
    assert len(files) > 5
    for file in files:
        if file.name != "palette.py":
            found = re.findall(r"\b0x[0-9A-Fa-f]{6}\b", file.read_text(encoding="utf-8"))
            assert not found, (file.name, found)


# ---- the window ----

class Extension:
    """The least that the window asks of what fills it."""
    title = short_title = "Test"
    active = covered = False

    def __init__(self, look=(1.0, "dark")) -> None:
        self.saved, self.kept = look, []

    def look(self):
        return self.saved

    def keep_look(self, size, theme) -> None:
        self.kept.append((size, theme))


def _window(device, look=(1.0, "dark")):
    ui = studio.StudioUI(device, hub=False, actions=None, setup=None, rig=None,
                         commands=studio.UiCommands(), settings=studio.ViewportSettings(), extension=Extension(look))
    ui._activate()
    ui._display_scale = 1.0
    ui._follow_look(1920, 1080)
    return ui


def test_the_text_size_multiplies_the_display_scale_and_is_drawn_sharp(gpu_device) -> None:
    from imgui_bundle import imgui
    ui = _window(gpu_device)
    ui._display_scale = 1.5
    ui.set_look(size=1.25)
    ui._follow_look(3840, 2160)
    style = imgui.get_style()
    assert ui.scale == pytest.approx(1.875, abs=0.04)
    assert style.font_size_base == ui.font_size == pytest.approx(15 * ui.scale)     # Letters made at their real size.
    assert style.font_scale_main == style.font_scale_dpi == 1.0                     # Nothing stretched.
    assert style.frame_padding.x == int(9 * ui.scale)


def test_changing_the_size_often_leaves_no_trace(gpu_device) -> None:
    from imgui_bundle import imgui
    ui = _window(gpu_device)

    def sizes():
        s = imgui.get_style()
        return (ui.scale, ui.font_size, s.frame_padding.x, s.item_spacing.y, s.scrollbar_size, s.frame_rounding,
                s.child_border_size, s.separator_text_border_size, round(ui._sidebar_w))

    before = sizes()
    for size in (*studio.TEXT_SIZES, 1.0):
        ui.set_look(size=size)
        ui._follow_look(1920, 1080)
        assert imgui.get_style().child_border_size >= 1     # 80% must not round lines away.
    assert sizes() == before


def test_a_small_window_limits_only_the_enlargement(gpu_device) -> None:
    ui = _window(gpu_device)
    ui.set_look(size=2.0)
    assert ui._wanted_scale(1280, 720) == 2.0
    assert ui._wanted_scale(960, 540) == pytest.approx(1.5, abs=0.04)
    assert ui._wanted_scale(300, 200) == 1.0        # Never smaller than without the setting.
    ui.set_look(size=0.8)
    assert ui._wanted_scale(300, 200) == pytest.approx(0.8)
    assert ui.text_size == 0.8


class Key:
    def __init__(self, key, mod=spy.KeyModifier.ctrl, press=True) -> None:
        self.key, self.mod, self.press = key, mod, press

    def has_modifier(self, mod) -> bool:
        return mod == self.mod

    def is_key_press(self) -> bool:
        return self.press

    def is_key_repeat(self) -> bool:
        return False

    def is_key_release(self) -> bool:
        return not self.press


@pytest.mark.parametrize("system", ("win32", "darwin"))
def test_the_shortcuts(gpu_device, monkeypatch, system) -> None:
    ui, K = _window(gpu_device), spy.KeyCode
    monkeypatch.setattr(studio.sys, "platform", system)
    monkeypatch.setattr(studio, "_layout_key", lambda: None)
    none = spy.KeyModifier.shift
    if system == "darwin":
        ui._size_key(Key(K.left_super, none))
    for key, size in ((K.equal, 1.1), (K.keypad_add, 1.25), (K.minus, 1.1), (K.key0, 1.0), (K.keypad_subtract, 0.9),
                      (K.minus, 0.8), (K.minus, 0.8), (K.keypad0, 1.0)):
        assert ui._size_key(Key(key))
        assert ui.text_size == size
    assert not ui._size_key(Key(K.a))
    if system == "darwin":
        ui._size_key(Key(K.left_super, none, press=False))
        assert not ui._size_key(Key(K.equal))
    assert not ui._size_key(Key(K.equal, none))     # Without Ctrl the keys belong to the window.
    assert ui.text_size == 1.0


@pytest.mark.parametrize("plus, minus, held, by", (
    (0xBB, 0x36, {0x36}, -1),               # France: "-" is on the 6
    (0xBB, 0x36, {0xBB}, 1),
    (0x131, 0xBD, {0x10, 0x31}, 1),         # Switzerland: "+" is Shift and 1 ...
    (0x131, 0xBD, {0x31}, None),            # ... and 1 alone is not
    (0xBB, 0xBD, {0x41}, None),
    (0xFFFF, 0xFFFF, set(), None),          # a layout without these signs
))
def test_the_signs_are_found_on_other_keyboards(monkeypatch, plus, minus, held, by) -> None:
    import ctypes
    user32 = SimpleNamespace(GetKeyState=lambda key: -0x8000 if key in held else 0,
                             VkKeyScanW=lambda sign: {"+": plus, "-": minus}[chr(sign)])
    monkeypatch.setattr(studio.sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(user32=user32), raising=False)
    assert studio._layout_key() == by


def test_both_are_remembered_and_taken_over_at_the_start(gpu_device) -> None:
    ui = _window(gpu_device)
    ui.set_look(size=1.5)
    ui.set_look(theme="light")
    ui.set_look(theme="light")      # No change: nothing to save.
    assert ui.extension.kept == [(1.5, "dark"), (1.5, "light")]
    again = _window(gpu_device, look=(1.5, "light"))
    assert (again.text_size, again.theme, palette.theme()) == (1.5, "light", palette.LIGHT)
    assert again.extension.kept == []


def test_the_theme_reaches_the_window_and_its_title_bar(gpu_device) -> None:
    from imgui_bundle import imgui
    ui, bars = _window(gpu_device), []
    ui._commands = SimpleNamespace(title_bar=bars.append)
    for theme in ("light", "dark"):
        ui.set_look(theme=theme)
        ui._follow_look(1920, 1080)
        shown = imgui.get_style().color_(imgui.Col_.window_bg.value)
        assert (shown.x, shown.y, shown.z) == pytest.approx(palette.SETS[theme]["panel"][:3], abs=0.01)
    assert bars == [False, True]


@BOTH
def test_no_colour_is_left_at_the_default_of_the_library(gpu_device, theme) -> None:
    """Dear ImGui's own colours are made for its dark theme: one that is forgotten is a dark spot in the light one."""
    from imgui_bundle import imgui
    _window(gpu_device, look=(1.0, theme))
    style, c = imgui.get_style(), palette.SETS[theme]
    text = imgui.Col_.text.value
    for name in ("frame_bg", "checkbox_selected_bg", "button", "header", "popup_bg", "table_header_bg", "tab", "menu_bar_bg"):
        fill = style.color_(getattr(imgui.Col_, name).value)
        ground = over((fill.x, fill.y, fill.z, fill.w), c["panel"])
        ink = style.color_(text)
        assert contrast((ink.x, ink.y, ink.z), ground) >= READABLE, name


def test_the_theme_of_the_system(gpu_device, monkeypatch) -> None:
    now = ["light"]
    monkeypatch.setattr(studio, "system_theme", lambda: now[0])
    ui = _window(gpu_device, look=(1.0, "system"))
    assert (ui.theme, palette.theme()) == ("system", "light")
    now[0] = "dark"
    ui._system_seen = -10.0 ** 9
    ui._follow_look(1920, 1080)
    assert palette.theme() == "dark"
    now[0] = None       # A system that does not tell, such as Linux.
    assert _window(gpu_device, look=(1.0, "system")).theme == "dark"


@pytest.mark.parametrize("look", (("big", "pink"), (None, None), (float("nan"), 3), (40, ""), (-1, "DARK"),
                                  (1.0, []), (1.0, {"dark": 1}), (10 ** 400, None)))
def test_settings_that_make_no_sense_do_not_stop_the_window(look) -> None:
    size, theme = studio.StudioUI._checked_look(*look)
    assert 0.8 <= size <= 2.0 and theme == "dark"


def test_old_settings_files_stay_readable(tmp_path, monkeypatch) -> None:
    from aertak import config
    from aertak.studio.link import StudioLink
    monkeypatch.setattr(config, "HOME", tmp_path)
    (tmp_path / "settings.json").write_text(json.dumps({"projects": "D:/Mine", "port": 9000}), encoding="utf-8")
    link = SimpleNamespace(ask=lambda what: what(None))
    assert StudioLink.look(link) == (1.0, "dark")
    StudioLink.keep_look(link, 1.25, "light")
    assert StudioLink.look(link) == (1.25, "light")
    saved = json.loads((tmp_path / "settings.json").read_text(encoding="utf-8"))
    assert (saved["projects"], saved["port"], saved["text_size"], saved["theme"]) == ("D:/Mine", 9000, 125, "light")


# ---- everything in reach ----

@pytest.mark.parametrize("which", ("preferences", "confirm", "about", "shortcuts"))
def test_a_dialog_stays_in_the_window_when_the_text_size_changes(gpu_device, monkeypatch, which) -> None:
    """Preferences has the text size in it: its Save button must not leave the window as the text grows."""
    from imgui_bundle import imgui
    from slangpy.ui import imgui_bundle as bridge

    from aertak.studio.ui import StudioPanels
    from engine.frontend.viewer.session import Confirm

    ui, seen = _window(gpu_device), {}
    ui.extension.about = lambda st: st._dim("A tool and its licence. " * 60)
    ui._commands = studio.UiCommands(shortcuts=[(f"Key {i}", "does something") for i in range(30)])
    panels = StudioPanels(SimpleNamespace(ask_live=lambda: False, settings={}))
    panels._dialog = {"kind": "preferences", "points": 90.0, "updates": True}
    ui._actions = SimpleNamespace(confirm=None, cancel=None)
    view = SimpleNamespace(confirm=Confirm("", "Sure?", "A long text. " * 40, ""))
    build = {"preferences": lambda: panels._dialogs(ui), "confirm": lambda: ui._confirm_modal(view),
             "about": ui._about_window, "shortcuts": ui._shortcuts_window}[which]

    for end in ("end", "end_popup"):
        def note(real=getattr(imgui, end)):
            low, size = imgui.get_window_pos(), imgui.get_window_size()
            seen["box"] = low.x, low.y, low.x + size.x, low.y + size.y
            real()
        monkeypatch.setattr(imgui, end, note)
    for size in (1.0, 1.5, 2.0, 0.8, 2.0):
        ui.set_look(size=size)
        for _ in range(8):
            ui._activate()
            ui._follow_look(1280, 720)
            bridge.begin_frame(1280, 720, 1 / 60)
            build()
            imgui.render()
        left, top, right, bottom = seen["box"]
        assert left >= 0 and top >= 0 and right <= 1280 and bottom <= 720, (size, seen["box"])
        assert (left + right) / 2 == pytest.approx(640, abs=2)


@BOTH
@pytest.mark.parametrize("size", (0.8, 1.0, 1.5, 2.0))
def test_the_top_bar_stays_in_a_small_window(gpu_device, monkeypatch, size, theme) -> None:
    """At 1280 x 720 the feedback and theme buttons are inside the window, whatever else has to go."""
    from imgui_bundle import imgui
    from slangpy.ui import imgui_bundle as bridge

    from aertak.studio.ui import StudioPanels
    from engine.frontend.viewer.session import Session

    ui, seen = _window(gpu_device, look=(size, theme)), {}
    ext = ui.extension
    panels = StudioPanels(ext)
    ext.page, ext.project, ext.runs = "project", None, []
    ext.projects = [dict(id=f"p{i}", name=f"A project with a long name {i}", state="done", run=None) for i in range(6)]
    ext.open_tabs, ext.project_id = [p["id"] for p in ext.projects], "p3"
    ext.status = lambda: ("3 RUNNING", "")
    ext.feedback = ext.file_menu = ext.help_menu = lambda *_: None
    ext.tabs = lambda st, room: panels.tabs(st, room)
    ext.tabs_width = lambda st: panels.tabs_width(st)
    real = imgui.button

    def button(label, *args):
        pressed = real(label, *args)
        low, high = imgui.get_item_rect_min(), imgui.get_item_rect_max()
        seen[label] = (low.x, high.x)
        return pressed

    monkeypatch.setattr(imgui, "button", button)
    view, info = Session().view(), studio.FrameInfo(fps=60, frame_ms=16.7)
    for _ in range(3):
        ui._activate()
        ui._follow_look(1280, 720)
        bridge.begin_frame(1280, 720, 1 / 60)
        seen.clear()
        ui._menu_bar(view, info)
        imgui.end_frame()
    assert ui.scale == pytest.approx(size, abs=0.04)
    ours = {k: v for k, v in seen.items() if "eedback" in k or "##theme" in k}
    assert len(ours) == 2, list(seen)
    (_, feedback), (theme_left, theme_right) = ours.values()
    assert feedback <= theme_left and theme_right <= 1280
    others = [right for k, (_, right) in seen.items() if k not in ours]
    assert all(right <= min(v[0] for v in ours.values()) for right in others)


def test_the_status_badge_stays_still_while_the_frame_rate_changes(gpu_device, monkeypatch) -> None:
    """The frame rate's digits have different widths: the badge after it must not move with them."""
    from imgui_bundle import imgui
    from slangpy.ui import imgui_bundle as bridge

    from engine.frontend.viewer.session import Session

    ui, seen = _window(gpu_device), []
    ext = ui.extension
    ext.page, ext.project, ext.runs, ext.projects, ext.open_tabs = "explorer", None, [], [], []
    ext.status = lambda: ("1 RUNNING", "")
    ext.feedback = ext.file_menu = ext.help_menu = lambda *_: None
    ext.tabs = lambda st, room: None
    ext.tabs_width = lambda st: (0.0, 0.0)
    monkeypatch.setattr(ui, "_badge", lambda text, color, draw_list, pos: seen.append(pos[0]))
    view = Session().view()
    for fps in (7, 111, 1000, 48, 2):
        ui._activate()
        ui._follow_look(1280, 720)
        bridge.begin_frame(1280, 720, 1 / 60)
        ui._menu_bar(view, studio.FrameInfo(fps=fps, frame_ms=1000 / fps))
        imgui.end_frame()
    assert len(seen) == 5 and max(seen) - min(seen) < 0.5, seen
