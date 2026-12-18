"""A group of photos instead of a whole folder, the Mac's and Linux's file windows, and projects inside projects."""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from aertak import config, library, projects
from engine.frontend import folder_dialog

KINDS = ("Photos and videos", "*.jpg;*.mp4")


@pytest.fixture
def lib(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "HOME", tmp_path / "home")
    config.change(projects=str(tmp_path / "projects"))
    found = library.Library()
    found.queue.start()
    yield found
    found.queue.close()


def photos(folder: Path, n: int) -> list[str]:
    from PIL import Image
    folder.mkdir(parents=True)
    for i in range(n):
        Image.new("RGB", (32, 24), (i, 80, 90)).save(folder / f"p{i}.jpg")
    return [str(folder / f"p{i}.jpg") for i in range(n)]


def added(lib, project, paths, **how) -> list[dict]:
    lib.add_folders(project, "chunk-1", paths, **how)
    until = time.time() + 20
    while project.chunk("chunk-1").get("adding"):
        assert time.time() < until
        time.sleep(0.02)
    assert "problem" not in project.chunk("chunk-1")
    return project.chunk("chunk-1")["photos"]


@pytest.mark.parametrize("keep", [False, True])
def test_only_the_chosen_photos_are_added(lib, tmp_path, keep):
    one, two, whole = photos(tmp_path / "one", 5), photos(tmp_path / "two", 3), photos(tmp_path / "whole", 4)
    project = lib.create("Roof")
    entries = added(lib, project, [one[1], two[0], one[3], str(Path(whole[0]).parent)], keep=keep)
    assert [(Path(e["folder"]).name, e["count"], e["kept"]) for e in entries] == [
        ("one", 2, False), ("two", 1, False), ("whole", 4, keep)]
    assert [p.name for p in projects.photo_files(project.photo_folders("chunk-1")[0])] == ["p1.jpg", "p3.jpg"]
    assert all(Path(p).is_file() for p in one + two + whole)


def test_other_files_are_refused(lib, tmp_path):
    (tmp_path / "notes.txt").write_text("x")
    with pytest.raises(ValueError, match="not a folder, a photo or a video"):
        lib.add_folders(lib.create("Roof"), "chunk-1", [str(tmp_path / "notes.txt")])


def test_chosen_photos_are_listed_by_their_folder(tmp_path):
    from aertak.studio.ui import chosen
    a, b = tmp_path / "a", tmp_path / "b"
    assert chosen([str(a / "1.jpg"), str(b), str(a / "2.JPG"), str(a), str(b / "c.mp4")]) == [
        (str(a), [str(a / "1.jpg"), str(a / "2.JPG")]), (str(b), []), (str(a), []), (str(b / "c.mp4"), [])]


@pytest.mark.parametrize("page, asked", [("explorer", "new"), ("classic", "new"), ("project", "add")])
def test_photos_can_be_dropped(tmp_path, page, asked):
    from aertak.studio.link import StudioLink
    files, seen = photos(tmp_path / "a", 2), []
    link = SimpleNamespace(page=page, ui=SimpleNamespace(ask_new=lambda p: seen.append(("new", p)),
                                                        ask_add=lambda p: seen.append(("add", p)),
                                                        take_dropped=lambda p: False))
    for dropped in (files, files[:1]):
        assert StudioLink.dropped(link, dropped) and seen.pop() == (asked, dropped)


def test_a_project_inside_another_is_not_deleted_with_it(lib, tmp_path, monkeypatch):
    gone = []
    monkeypatch.setattr(library, "recycle", gone.append)
    outer = lib.create("Outer", str(tmp_path / "p"))
    with pytest.raises(ValueError, match="the folder of the project Outer"):
        lib.create("Inner", str(outer.folder))
    with pytest.raises(ValueError, match="the folder of the project Outer"):
        lib.create("Inner", str(outer.folder / "photos"))
    inner = lib.open(str(projects.Project.create("Inner", outer.folder).file))      # as older versions saved it
    beside = lib.create("Beside", str(tmp_path / "p"))
    with pytest.raises(ValueError, match="Inner is saved inside"):
        lib.remove(outer, files=True)
    assert not gone and lib.find("Outer") is outer
    lib.remove(inner, files=True)
    lib.remove(beside, files=True)
    assert gone == [inner.folder, beside.folder]


def test_photos_from_one_place_do_not_stop_the_alignment_with_a_library_error(monkeypatch):
    import cv2
    import numpy as np

    from engine.sfm import mapper

    def fails(*_args, **_kw):
        raise cv2.error("solvePoly: Assertion failed")
    sv = SimpleNamespace(names=["a", "b"], pairs=[(0, 1, np.zeros((200, 2), int))], faces=[None, None], groups=[[0, 1]],
                         params=np.ones((1, 4)), cameras=[0, 0], bearings=lambda _k: np.zeros((200, 3)))
    for broken in ("findEssentialMat", "recoverPose"):
        with monkeypatch.context() as m:
            m.setattr(cv2, "findEssentialMat", lambda *_a: (np.eye(3), np.ones((200, 1), np.uint8)))
            m.setattr(cv2, broken, fails)
            assert not mapper.start(sv, say=lambda _text: None)[2].any()


def test_linux_asks_zenity_or_kdialog(monkeypatch, tmp_path):
    asked, there = [], {"zenity"}
    monkeypatch.setattr(folder_dialog.sys, "platform", "linux")
    monkeypatch.setattr(folder_dialog.shutil, "which", lambda name: name if name in there else None)
    answer = SimpleNamespace(returncode=0, stdout="/a/1 x.jpg\n/a/2.jpg\n")
    monkeypatch.setattr(folder_dialog.subprocess, "run", lambda command, **_k: asked.append(command) or answer)
    assert folder_dialog.choose_folders("T", str(tmp_path), files=KINDS) == [Path("/a/1 x.jpg"), Path("/a/2.jpg")]
    assert "--multiple" in asked[-1] and "--directory" not in asked[-1]
    assert any(a.startswith("--file-filter=") and "*.JPG" in a for a in asked[-1])
    folder_dialog.choose_folders("T")
    assert "--directory" in asked[-1]
    answer.returncode = 1
    assert folder_dialog.choose_folders("T") == []
    there.clear()
    assert folder_dialog.choose_folders("T") is None


@pytest.mark.skipif(sys.platform != "darwin", reason="the Mac's own window")
@pytest.mark.parametrize("files", [None, KINDS])
def test_the_macs_window_takes_files_and_folders(monkeypatch, tmp_path, files):
    import AppKit
    real, seen = AppKit.NSOpenPanel.openPanel(), {}

    class Panel:
        def __getattr__(self, name):
            return getattr(real, name)

        def runModal(self):
            seen.update(files=real.canChooseFiles(), folders=real.canChooseDirectories(),
                        several=real.allowsMultipleSelection(), says=real.message())
            return AppKit.NSModalResponseCancel
    monkeypatch.setattr(AppKit, "NSOpenPanel", SimpleNamespace(openPanel=Panel))
    assert folder_dialog.choose_folders("Choose them", str(tmp_path), files=files) == []
    assert seen == {"files": files is not None, "folders": True, "several": True, "says": "Choose them"}


def test_two_chunks_adding_folders_of_one_name_never_touch_the_originals(lib, tmp_path, monkeypatch):
    """The second folder's photos are links to the originals; the first one, from another drive, is copied."""
    import os
    from concurrent.futures import ThreadPoolExecutor
    card, disk = tmp_path / "card" / "DCIM", tmp_path / "disk" / "DCIM"
    photos(card, 40), photos(disk, 40)
    for p in card.iterdir():
        p.write_bytes(b"card")
    before = {p: p.read_bytes() for p in disk.iterdir()}
    link = os.link

    def from_card_fails(src, dst, **how):
        if "card" in Path(src).parts:
            time.sleep(0.002)
            if Path(dst).exists():
                raise FileExistsError(dst)
            raise OSError("another drive")
        link(src, dst, **how)
    monkeypatch.setattr(projects.os, "link", from_card_fails)
    # Both look for a free name before either has made its folder.
    exists, meet = Path.exists, threading.Barrier(2)

    def together(path, *how, **named):
        found = exists(path, *how, **named)
        if path.name == "DCIM" and path.parent.name == "photos" and not found:
            meet.wait(5)
        return found
    monkeypatch.setattr(Path, "exists", together)
    project = lib.create("Roof")
    with ThreadPoolExecutor(2) as pool:
        entries = list(pool.map(lambda f: projects.add_photos(project, "chunk-1", f), (card, disk)))
    assert {e["folder"] for e in entries} == {"photos/DCIM", "photos/DCIM 2"}
    assert {p: p.read_bytes() for p in disk.iterdir()} == before


def test_a_photo_given_twice_is_added_once(lib, tmp_path):
    one = photos(tmp_path / "one", 2)
    assert [e["count"] for e in added(lib, lib.create("Roof"), [one[0], one[0]])] == [1]
