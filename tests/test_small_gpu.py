"""What a card with little video memory changes: errors in plain words, and what the view shows."""
from __future__ import annotations

import queue
from types import SimpleNamespace

import pytest

from aertak.studio import link as L
from aertak.work.__main__ import in_words


def test_memory_errors_are_in_plain_words(monkeypatch):
    monkeypatch.setattr("sys.platform", "win32")     # a Mac has its own words: tests/test_out_of_memory.py
    assert "graphics card ran out of memory" in in_words(RuntimeError("vkAllocateMemory: VK_ERROR_OUT_OF_DEVICE_MEMORY"))
    assert "(RAM)" in in_words(MemoryError())
    assert in_words(RuntimeError("no photo sees the region")) == "no photo sees the region"
    assert in_words(ValueError()) == "ValueError"


@pytest.fixture
def link():
    made = object.__new__(L.StudioLink)
    made.__dict__.update(project_id="p", follow=True, live=True, _left=False, _preview_path="", _last_states={},
                         _views=queue.Queue(), shown=("p", "c", "preview"), runs=[], project=None, say=lambda *_a, **_k: None)
    return made


def _project(state):
    return {"id": "p", "chunks": [{"id": "c", "items": [
        {"id": "alignment-1", "chunk": "c", "kind": "alignment", "state": "done", "name": "A"},
        {"id": "gs-1", "chunk": "c", "kind": L.MODEL, "state": state, "star": False, "alignment": "alignment-1", "name": "M"}]}]}


def _shown(link):
    return [link._views.get()[1][2]["id"] for _ in range(link._views.qsize())]


def test_after_a_failure_the_view_goes_back_to_what_is_finished(link):
    for state, want in (("running", []), ("failed", ["alignment-1"]), ("failed", [])):
        link.project, link.runs = _project(state), [{"project": "p", "state": state}]
        link._follow_runs(link.project)
        assert _shown(link) == want


def test_a_finished_model_is_shown_once(link):
    for state, want in (("running", []), ("done", ["gs-1"]), ("done", [])):
        link.project, link.runs = _project(state), [{"project": "p", "state": state}]
        link._follow_runs(link.project)
        assert _shown(link) == want


@pytest.mark.parametrize("gib, chosen, live, asked", [(7, "", False, True), (22, "", True, False),
                                                      (7, "on", True, False), (22, "off", False, False)])
def test_a_small_card_asks_before_showing_the_training(link, monkeypatch, gib, chosen, live, asked):
    monkeypatch.setattr("engine.backend.platform.query_video_memory", lambda _name: (gib * 1024**3, 0))
    link.settings, link.video_gb = {"live_view": chosen}, 0.0
    link.runs = [{"project": "p", "state": "running", "steps": [{"step": "align", "state": "running"},
                                                                {"step": "train", "state": "queued"}]}]
    link.live, link.hub = None, SimpleNamespace(app=SimpleNamespace(device=SimpleNamespace(info=SimpleNamespace(adapter_name="x"))))
    assert (link._live(), link.ask_live()) == (live, asked)
    link.runs = []
    assert not link.ask_live()
