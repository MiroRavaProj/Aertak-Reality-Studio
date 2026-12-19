"""The tour of Studio: when it opens by itself, and its window, driven with a real ImGui and no graphics card."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from aertak import config

imgui = pytest.importorskip("imgui_bundle").imgui


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "HOME", tmp_path)
    return tmp_path


@pytest.mark.parametrize("saved, seen", [
    (None, False),                                             # run from the source code for the first time
    ('{"projects": "D:\\\\Projects"}', False),                 # as the installer leaves it
    ('{"projects": "D:\\\\Projects", "web": false}', True),    # used before there was a tour
    ('{"tutorial_seen": false, "web": false}', False),
    ('{"tutorial_seen": true}', True),
    ('{"web": fal', True),                                     # unreadable: closing the tour must not replace it
])
def test_who_gets_the_tour(home, saved, seen):
    if saved is not None:
        (home / "settings.json").write_text(saved)
    assert config.settings()["tutorial_seen"] is seen


def test_another_setting_does_not_end_the_tour(home):
    config.change(gpu_api="vulkan")
    assert config.settings()["tutorial_seen"] is False
    (home / "settings.json").write_text('{"web": false, "region_points": 80}')
    config.change(region_points=70)
    assert config.settings()["tutorial_seen"] is True


def test_a_settings_file_in_use_does_not_reach_the_window(home, monkeypatch):
    from aertak.studio.link import StudioLink

    def busy(**_values):
        raise PermissionError("in use")
    monkeypatch.setattr(config, "change", busy)
    asked = []
    link = SimpleNamespace(tutorial_pending=True, ask=asked.append)
    StudioLink.mark_tutorial_seen(link)
    assert link.tutorial_pending is False and len(asked) == 1


class Window:
    """Studio's panels in a window of their own, with the mouse and the keyboard."""

    def __init__(self, monkeypatch, width: int = 960, height: int = 540, scale: float = 1.0) -> None:
        from aertak.studio.ui import StudioPanels
        from engine.frontend.viewer.ui.studio import StudioUI
        self.seen = 0
        link = SimpleNamespace(tutorial_pending=True, mark_tutorial_seen=self._mark, page="project",
                               ask_live=lambda: False, settings={"projects": "D:\\Projects"})
        self.link, self.ui = link, StudioPanels(link)
        self.st = SimpleNamespace(scale=scale, font_bold=None, font_regular=None, font_size=13 * scale)
        for name in ("_primary_button", "_button", "_dim", "_colored"):
            setattr(self.st, name, getattr(StudioUI, name).__get__(self.st))
        self.io = imgui.get_io()
        self.io.display_size = imgui.ImVec2(width, height)
        self.io.backend_flags |= imgui.BackendFlags_.renderer_has_textures.value
        self.io.set_ini_filename("")
        imgui.get_style().font_size_base = 13 * scale
        self.buttons: dict[str, tuple] = {}
        real = imgui.button

        def button(label, *size):
            pressed = real(label, *size)
            low, high = imgui.get_item_rect_min(), imgui.get_item_rect_max()
            box, wide = imgui.get_window_pos(), imgui.get_window_size()
            self.buttons[label] = (low.x, low.y, high.x, high.y, box.x, box.x + wide.x)
            return pressed
        monkeypatch.setattr(imgui, "button", button)
        self.frames()

    def _mark(self) -> None:
        self.seen += 1
        self.link.tutorial_pending = False

    def frames(self, count: int = 4) -> None:
        for _ in range(count):
            self.buttons.clear()
            self.io.delta_time = 1 / 60
            imgui.new_frame()
            self.ui.full_page(self.st, 0, 0, 0)
            imgui.render()

    def click(self, label: str) -> None:
        x0, y0, x1, y1, *_ = self.buttons[label]
        self.io.add_mouse_pos_event((x0 + x1) / 2, (y0 + y1) / 2)
        self.frames(2)
        for down in (True, False):
            self.io.add_mouse_button_event(0, down)
            self.frames(2)

    def escape(self) -> None:
        for down in (True, False):
            self.io.add_key_event(imgui.Key.escape, down)
            self.frames(2)


@pytest.fixture
def context():
    context = imgui.create_context()
    imgui.set_current_context(context)
    yield
    imgui.destroy_context(context)


@pytest.mark.parametrize("width, height, scale", [(960, 540, 1.0), (960, 540, 2.0), (560, 420, 1.0)])
def test_every_button_is_inside_the_window(context, monkeypatch, width, height, scale):
    window = Window(monkeypatch, width, height, scale)
    places = set()
    for page in range(7):
        assert window.ui._tutorial_page == page
        assert set(window.buttons) == {"Skip", "Back", "Finish" if page == 6 else "Next"}
        for x0, y0, x1, y1, left, right in window.buttons.values():
            assert max(left, 0) <= x0 < x1 <= min(right, width)
            assert 0 <= y0 < y1 <= height
        places.add(window.buttons["Skip"][:4])
        window.click("Finish" if page == 6 else "Next")
    assert len(places) == 1  # the buttons do not move from page to page
    assert window.seen == 1 and not window.buttons


def test_skip_escape_and_replay(context, monkeypatch):
    window = Window(monkeypatch)
    window.click("Skip")
    assert window.seen == 1 and not window.buttons
    window.ui.start_tutorial()
    window.frames()
    window.click("Next")
    window.click("Back")
    assert window.ui._tutorial_page == 0
    window.escape()
    assert window.seen == 2 and not window.buttons


def test_photos_dropped_during_the_tour_do_not_end_it(context, monkeypatch):
    window = Window(monkeypatch)
    window.click("Next")
    window.ui.ask_new(["D:\\Photos"])
    window.frames()
    assert "Make the project" in window.buttons and "Skip" not in window.buttons
    window.escape()  # closes only the dialog
    assert window.ui._dialog is None
    assert "Skip" in window.buttons and window.ui._tutorial_page == 1 and not window.seen


def test_the_guide_names_every_preset_and_setting():
    from aertak.presets import BUILT_IN
    from aertak.tools import all_tools
    guide = (Path(__file__).parents[1] / "docs" / "ui-guide.md").read_text(encoding="utf-8")
    names = [p["title"] for p in BUILT_IN.values()]
    for tool in all_tools().values():
        names += [tool.title, *(s.title.removesuffix(" (cm)") for s in tool.settings)]
    assert not [n for n in names if n.lower() not in guide.lower()]


def test_the_installer_leaves_out_the_documentation_site(monkeypatch):
    root = Path(__file__).parents[1]
    if not (root / ".git").exists():
        pytest.skip("not a git checkout")
    monkeypatch.syspath_prepend(str(root / "installer"))
    import build
    sys.modules.pop("build")
    shipped = build.app_files()
    assert "docs/studio.md" in shipped
    assert not {"mkdocs.yml", "docs/CNAME", "docs/index.md"} & set(shipped)


def test_a_new_project_asks_for_its_photos_at_once(context, monkeypatch, tmp_path):
    from aertak.studio.link import StudioLink
    window = Window(monkeypatch)
    said = []
    real = window.st._dim
    window.st._dim = lambda text, **how: (said.append(text), real(text, **how))[1]
    window.link.project = None
    window.ui.ask_new([])
    dialog = window.ui._dialog
    window.frames()
    assert "Next, add its photos or videos." in said and "Photos or videos" not in said
    assert window.ui.take_dropped([str(tmp_path)]) and dialog["photos"] == [str(tmp_path)]
    window.frames()
    assert "Photos or videos" in said

    posted, opened = [], []
    client = SimpleNamespace(get=lambda path: {}, post=lambda path, **what: (
        posted.append(path), {"id": "p1", "chunks": [{"id": "chunk-1"}]})[1])
    link = SimpleNamespace(ask=lambda what: what(client), open_project=opened.append, ui=window.ui)
    StudioLink.create(link, "House", str(tmp_path), [])
    made = window.ui._dialog
    assert posted == ["/projects"] and opened == ["p1"]
    assert (made["kind"], made["chunk"], made["photos"]) == ("add", "chunk-1", [])
    window.frames()  # The first window closes after its button: the new one stays.
    assert window.ui._dialog is made
    StudioLink.create(link, "Barn", str(tmp_path), [str(tmp_path)])
    assert posted[-1] == "/projects/p1/chunks/chunk-1/folders" and window.ui._dialog is made
    window.escape()
    assert window.ui._dialog is None and not window.ui.take_dropped([str(tmp_path)])


def test_the_dialog_says_how_many_photos_a_video_gives(context, monkeypatch, tmp_path):
    from aertak.studio import preview
    from engine.survey import video
    from engine.survey.video import Video
    window = Window(monkeypatch)
    said = []
    real = window.st._dim
    window.st._dim = lambda text, **how: (said.append(text), real(text, **how))[1]
    shown = []
    seen = SimpleNamespace(pixels=None, problem="", at=-1.0, show=shown.append, close=lambda: shown.append("closed"))
    monkeypatch.setattr(preview, "Preview", lambda path: seen.__dict__.update(path=path) or seen)
    flight, clip = str(tmp_path / "flight"), str(tmp_path / "walk.mp4")
    window.ui._look_in = lambda found, path: found.__setitem__(path, {
        "photos": 40 if path == flight else 0, "videos": [Video(30.0, 30.0, 1920, 1080)],
        "paths": [str(Path(path) / "clip.mp4") if path == flight else path], "problem": ""})
    window.link.project = None
    window.ui.ask_add([flight, clip])
    dialog = window.ui._dialog
    window.frames()
    assert "Photos are taken from 1 video, about 2 to 8 a second. They are saved in the project." in said
    rules = {}  # Every photo: blurred and repeated ones are left out only when asked.
    assert window.ui._video_settings(dialog) == {"videos": None, "video_rate": 0, **rules}
    assert shown[-1] == 0.0

    def press(name: str) -> None:
        window.click(next(label for label in window.buttons if label.endswith(name)))
    dialog["time"], seen.at = 10.03, 0.0  # The frame at the slider is not shown yet: not taken.
    window.frames()
    press("Start here")
    assert dialog["start"] == 0.0
    seen.at = 10.0  # Now it is: the one before the slider's time.
    window.frames()
    press("Start here")
    dialog["time"], seen.at = 20.03, 20.0
    window.frames()
    press("End here")
    assert (dialog["start"], round(dialog["end"], 4)) == (10.0, 20.0167) and round(shown[-1], 2) == 20.03
    dialog["how"], dialog["every"] = 1, 15
    window.frames()
    assert "About 21 photos from 1 video, 2 a second. They are saved in the project." in said  # Both ends used.
    assert window.ui._video_settings(dialog) == {"videos": None, "video_rate": 0, "video_every": 15,
                                                 "video_start": 10.0, "video_end": 20.017, **rules}
    dialog["every"], dialog["time"] = 1, 30.0
    window.frames()
    assert shown[-1] == 30.0 - 1 / 30  # The end of the video is its last frame.
    assert "About 301 photos from 1 video, 30 a second. They are saved in the project." in said
    dialog["every"] = 15
    press("Whole video")
    assert (dialog["start"], dialog["end"]) == (0.0, 0.0)
    dialog["start"], dialog["videos"], dialog["how"] = 5.0, True, 1
    said.clear()
    window.frames()
    assert "closed" in shown and dialog["start"] == 0.0  # A part is chosen of one video only.
    assert "About 120 photos from 2 videos, 2 a second. They are saved in the project." in said
    assert window.ui._video_settings(dialog) == {"videos": True, "video_rate": 0, "video_every": 15, **rules}
    dialog["blur"] = True
    assert window.ui._video_settings(dialog) == {"videos": True, "video_rate": 0, "video_every": 15,
                                                 "video_blur": video.STUDIO_BLUR, **rules}
    dialog["blur"], dialog["repeat"] = False, True
    assert window.ui._video_settings(dialog) == {"videos": True, "video_rate": 0, "video_every": 15,
                                                 "video_repeat": video.STUDIO_REPEAT}
    dialog["repeat"] = False  # Every photo, as before 0.5.3.
    assert window.ui._video_settings(dialog) == {"videos": True, "video_rate": 0, "video_every": 15}
    dialog["how"], dialog["budget"] = 2, 250  # About so many from them all.
    said.clear()
    window.frames()
    assert "About 250 photos from 2 videos. They are saved in the project." in said
    assert window.ui._video_settings(dialog) == {"videos": True, "video_rate": 0, "video_photos": 250}
    dialog["colour"] = "dji-dlog-m"
    assert window.ui._video_settings(dialog)["video_colour"] == "dji-dlog-m"
