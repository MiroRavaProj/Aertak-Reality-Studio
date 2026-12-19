"""Photos from videos: which frames are taken, and how videos come into a project."""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from aertak import config
from aertak.library import Library
from aertak.projects import Project, add_photos, sources
from engine.survey import video
from engine.survey.pairs import PhotoSet
from engine.survey.photos import read_photo

FPS = 20


def clip(path, seconds=2.0, sharp=(), size=(320, 240)):
    """A moving pattern, more blurred the further a frame is from those in ``sharp``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    noise = np.random.default_rng(1).integers(0, 255, (size[1] // 8, size[0] // 8 + 40, 3), np.uint8)
    wide = cv2.resize(noise, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST)
    kind = "MJPG" if path.suffix == ".avi" else "mp4v"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*kind), FPS, size)
    assert out.isOpened()
    for n in range(round(seconds * FPS)):
        frame = wide[:, n:n + size[0]]
        blur = min((abs(n - s) for s in sharp), default=0)
        out.write(cv2.GaussianBlur(frame, (0, 0), 0.5 * blur) if blur else frame)
    out.release()
    return path


def names(folder):
    return sorted(p.name for p in folder.iterdir())


@pytest.fixture
def lib(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "HOME", tmp_path / "home")
    config.change(projects=str(tmp_path / "projects"))
    return Library()


def add(lib, project, paths, video_rate=2, **how):
    lib.add_folders(project, "chunk-1", [str(p) for p in paths], video_rate=video_rate, **how)
    for thread in threading.enumerate():
        if thread.name == "aertak-photos":
            thread.join(60)
    return project.chunk("chunk-1")


@pytest.mark.parametrize("ending", [".mp4", ".avi"])
def test_the_sharpest_frame_of_each_stretch_is_taken(tmp_path, ending):
    path = clip(tmp_path / f"walk{ending}", sharp=(3, 17, 25, 38))
    assert video.extract(path, tmp_path / "out", rate=2) == 4
    assert names(tmp_path / "out") == [f"frame_{n:06d}.jpg" for n in (3, 17, 25, 38)]


@pytest.mark.parametrize("ending", [".mp4", ".avi"])
def test_one_every_n_frames_is_the_sharpest_of_each_run(tmp_path, ending):
    path = clip(tmp_path / f"walk{ending}", sharp=(3, 17, 25, 38))
    assert video.extract(path, tmp_path / "ten", every=10) == 4
    assert names(tmp_path / "ten") == [f"frame_{n:06d}.jpg" for n in (3, 17, 25, 38)]
    assert video.extract(path, tmp_path / "all", every=1) == 40
    assert names(tmp_path / "all") == [f"frame_{n:06d}.jpg" for n in range(40)]


@pytest.mark.parametrize("how, made", [
    ({"rate": 2, "start": 1.0, "end": 3.0}, (25, 38, 47, 51)),       # stretches of half a second
    ({"every": 10, "start": 1.0, "end": 3.0}, (25, 38, 47, 51)),     # runs of ten frames
    ({"every": 1, "start": 3.5}, tuple(range(70, 80))),
    ({"every": 1, "end": 0.5}, tuple(range(10))),
    ({"every": 10, "start": 1.04, "end": 2.96}, (25, 38, 47, 51)),  # into a run: all of it
])
def test_only_the_chosen_part_is_used(tmp_path, how, made):
    path = clip(tmp_path / "walk.mp4", seconds=4.0, sharp=(3, 17, 25, 38, 47, 51, 66, 72))
    assert video.extract(path, tmp_path / "out", **how) == len(made)
    assert names(tmp_path / "out") == [f"frame_{n:06d}.jpg" for n in made]
    every = how.get("every") or FPS // how["rate"]
    assert video.probe(path).taken(every, how.get("start", 0.0), how.get("end", 0.0)) == len(made)


def test_parts_of_a_range_make_the_same_photos_as_one_pass(tmp_path, monkeypatch):
    path = clip(tmp_path / "long.mp4", seconds=13, sharp=range(4, 260, 7))
    made = []
    for workers in (1, 3):
        monkeypatch.setattr(video, "_workers", lambda _video, n=workers: n)
        folder = tmp_path / f"by {workers}"
        assert video.extract(path, folder, every=5, start=1.5, end=12.0) == 42
        made.append({p.name: p.read_bytes() for p in folder.iterdir()})
    assert made[0] == made[1]


def test_what_a_part_gives_is_said_before(tmp_path):
    seen = video.Video(30.0, 30.0, 1920, 1080)
    assert seen.taken(15) == 60 and seen.taken(1) == 900 and seen.taken(15, 10.0, 20.0) == 20
    assert seen.taken(15, 25.0, 99.0) == 10  # An end after the video's is its end.


@pytest.mark.parametrize("how", [{"every": -1}, {"start": -1.0}, {"start": 3.0, "end": 2.0}])
def test_a_wrong_part_is_refused(how):
    with pytest.raises(ValueError):
        video.check_rate(video.AUTO, **{"every": 0, **how})


def test_the_preview_shows_the_frame_asked_for(tmp_path):
    from aertak.studio.preview import Preview
    path = clip(tmp_path / "walk.mp4", seconds=4.0)
    preview = Preview(path)
    try:
        # Read on, looked for, and the very end of the video, which is its last frame.
        for want, frame in ((2.0, 2.0), (2.5, 2.5), (0.5, 0.5), (video.probe(path).seconds, 3.95)):
            preview.show(want)
            ends = time.time() + 20
            while abs(preview.at - frame) > 0.01 and time.time() < ends:
                time.sleep(0.01)
            assert abs(preview.at - frame) <= 0.01 and preview.pixels.shape == (240, 320, 4)
    finally:
        preview.close()


def test_the_preview_reads_on_while_the_window_holds_python(tmp_path):
    """Studio's drawing holds Python's lock for long stretches; the preview must not wait for it."""
    import random

    from aertak.studio.preview import Preview
    path = clip(tmp_path / "walk.mp4", seconds=4.0)
    busy = [random.random() for _ in range(4_000_000)]
    preview = Preview(path)
    try:
        ends = time.time() + 30
        while preview.at < 0 and time.time() < ends:
            time.sleep(0.01)
        preview.show(2.5)
        started = time.perf_counter()
        sorted(busy)  # One long call that keeps the lock, as drawing a frame of the window does.
        assert time.perf_counter() - started > 0.5
        assert abs(preview.at - 2.5) <= 0.01
    finally:
        preview.close()


def test_parts_make_the_same_photos_as_one_pass(tmp_path, monkeypatch):
    path = clip(tmp_path / "long.mp4", seconds=13, sharp=range(4, 260, 7))
    made = []
    for workers in (1, 3):
        monkeypatch.setattr(video, "_workers", lambda _video, n=workers: n)
        folder = tmp_path / f"by {workers}"
        assert video.extract(path, folder, rate=2) == 26
        made.append({p.name: p.read_bytes() for p in folder.iterdir()})
    assert made[0] == made[1]


def test_more_photos_are_taken_where_the_camera_moves(tmp_path):
    """Two seconds standing still, then two of turning."""
    noise = np.random.default_rng(1).integers(0, 255, (60, 400, 3), np.uint8)
    wide = cv2.GaussianBlur(cv2.resize(noise, None, fx=8, fy=8, interpolation=cv2.INTER_CUBIC), (0, 0), 2)
    path = tmp_path / "turn.mp4"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (640, 480))
    for n in range(4 * FPS):
        x = max(0, n - 2 * FPS) * 16  # Half the picture's width a second.
        out.write(wide[:, x:x + 640])
    out.release()
    count = video.extract(path, tmp_path / "out")
    taken = [int(n[6:12]) for n in names(tmp_path / "out")]
    still, turning = sum(n < 2 * FPS for n in taken), sum(n >= 2 * FPS for n in taken)
    assert count == len(taken) and still <= 5 and turning >= 9


def test_the_photos_kept_overlap_and_are_the_sharpest():
    times = [k / 8 for k in range(17)]
    still = video.choose(times, [1.0] * 17, [0.0] * 16)
    assert still[0] == 0 and still[-1] == 16 and max(np.diff(still)) <= 8 / video.LEAST
    assert video.choose(times, [1.0] * 17, [9.0] * 16) == list(range(17))  # Nothing to spare.
    assert video.choose(times, [1.0] * 17, [float("inf")] * 16) == list(range(17))  # Not known: kept.
    scores = [1.0] * 17
    scores[4] = 5.0
    assert video.choose(times, scores, [0.0] * 16)[1] == 4
    assert video.choose([0.0], [1.0], []) == [0]


def test_a_video_that_cannot_jump_is_read_up_to_the_part(tmp_path, monkeypatch):
    path = clip(tmp_path / "a.mp4", seconds=4)
    real = video._open

    class Stuck:
        """A jump lands at the end."""

        def __init__(self, inner):
            self.inner = inner

        def set(self, key, _value):
            return self.inner.set(key, 3900)

        def __getattr__(self, name):
            return getattr(self.inner, name)
    monkeypatch.setattr(video, "_open", lambda *a: Stuck(real(*a)))
    times = [at for _video, at in video._frames(path, 2.0, 1)]
    assert times[0] == pytest.approx(2.0, abs=0.01) and len(times) == 2 * FPS


def test_a_failed_video_leaves_nothing(tmp_path):
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"not a video" * 1000)
    with pytest.raises(ValueError, match="broken.mp4"):
        video.extract_apart(broken, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_the_alignment_uses_every_photo_of_a_video(tmp_path):
    video.extract(clip(tmp_path / "video_20261217_163018.mp4"), tmp_path / "out", rate=5)
    photos = [read_photo(p, tmp_path / "out", need_gps=False) for p in (tmp_path / "out").iterdir()]
    assert len(PhotoSet(video_stride=2).add(photos)) == 10


def test_what_a_path_adds(tmp_path):
    both, only = tmp_path / "flight", tmp_path / "clips"
    a, b = clip(both / "a.mp4", 0.5), clip(only / "day" / "B.MP4", 0.5)
    cv2.imwrite(str(both / "p.jpg"), np.zeros((24, 32, 3), np.uint8))
    assert sources(a) == [a]
    assert sources(only) == [b]
    assert sources(both) == [both]  # Adding a photo folder stays what it was.
    assert sources(both, videos=True) == [both, a]
    (tmp_path / "empty").mkdir()
    for wrong in (both / "p.jpg", tmp_path / "empty"):
        with pytest.raises(ValueError):
            sources(wrong)


def test_videos_come_into_a_project(lib, tmp_path):
    folder = tmp_path / "clips"
    clip(folder / "one.mp4"), clip(folder / "two.mp4", 1.0)
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    project = lib.create("House")
    chunk = add(lib, project, [folder], keep=True)  # Nothing of it may land beside the videos.
    assert "problem" not in chunk and "adding" not in chunk
    assert [(p["folder"], p["count"], p["kept"]) for p in chunk["photos"]] == [
        ("photos/one", 4, False), ("photos/two", 2, False)]
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == before
    assert len(lib.photos(project, "chunk-1")) == 6
    chunk = add(lib, project, [folder / "one.mp4"], video_rate=5)
    assert chunk["photos"][-1]["folder"] == "photos/one 2" and chunk["photos"][-1]["count"] == 10
    assert Project.open(project.file).photo_count("chunk-1") == 16
    chunk = add(lib, project, [folder / "one.mp4"], video_rate=0, video_every=4, video_start=0.4, video_end=1.2)
    assert chunk["photos"][-1]["folder"] == "photos/one 3" and chunk["photos"][-1]["count"] == 4


def test_one_unreadable_video_does_not_lose_the_others(lib, tmp_path):
    folder = tmp_path / "clips"
    clip(folder / "b.mp4", 1.0)
    (folder / "a.mp4").write_bytes(b"cut short")
    chunk = add(lib, lib.create("House"), [folder])
    assert [p["folder"] for p in chunk["photos"]] == ["photos/b"]
    assert "a.mp4" in chunk["problem"]


def test_wrong_requests_are_refused_at_once(lib, tmp_path):
    project = lib.create("House")
    text = tmp_path / "notes.txt"
    text.write_text("hello")
    with pytest.raises(ValueError):
        lib.add_folders(project, "chunk-1", [str(text)])
    with pytest.raises(ValueError):
        lib.add_folders(project, "chunk-1", [str(clip(tmp_path / "a.mp4", 0.5))], video_rate=-1)
    with pytest.raises(ValueError):
        lib.add_folders(project, "chunk-1", [str(tmp_path / "a.mp4")], video_start=2.0, video_end=1.0)
    assert "adding" not in project.chunk("chunk-1")


def test_a_photo_folder_is_added_as_before(tmp_path):
    folder = tmp_path / "shots"
    folder.mkdir()
    cv2.imwrite(str(folder / "p.jpg"), np.zeros((24, 32, 3), np.uint8))
    project = Project.create("House", tmp_path / "projects")
    assert add_photos(project, "chunk-1", folder)["folder"] == "photos/shots"
    assert add_photos(project, "chunk-1", folder)["folder"] == "photos/shots 2"


def test_videos_dropped_on_studio_open_the_dialog(tmp_path):
    from aertak.studio.link import CLASSIC, EXPLORER, PROJECT, StudioLink
    one, two = str(clip(tmp_path / "a.mp4", 0.5)), str(clip(tmp_path / "b.mp4", 0.5))
    asked = []
    link = SimpleNamespace(page=EXPLORER, ui=SimpleNamespace(ask_new=lambda p: asked.append(("new", p)),
                                                             ask_add=lambda p: asked.append(("add", p)),
                                                             take_dropped=lambda p: False))
    assert StudioLink.dropped(link, [one])
    link.page = PROJECT
    assert StudioLink.dropped(link, [one, two])
    link.page = CLASSIC
    assert not StudioLink.dropped(link, [str(tmp_path)])
    assert StudioLink.dropped(link, [one]) and link.page == EXPLORER
    assert asked == [("new", [one]), ("add", [one, two]), ("new", [one])]
    link.ui.take_dropped = lambda p: asked.append(("taken", p)) or True  # A window for photos is open.
    assert StudioLink.dropped(link, [two]) and asked[-1] == ("taken", [two])


def test_a_folder_without_photos_does_not_lose_the_others(lib, tmp_path):
    (tmp_path / "empty").mkdir()
    chunk = add(lib, lib.create("House"), [tmp_path / "empty", clip(tmp_path / "a.mp4", 1.0)])
    assert [p["folder"] for p in chunk["photos"]] == ["photos/a"] and "empty" in chunk["problem"]


def test_adding_is_work_that_is_not_lost_or_left_half_done(lib, tmp_path, monkeypatch):
    import threading

    from aertak import library
    started = threading.Event()

    def slow(_project, _video, _rate, progress, *_part):
        started.set()
        while True:
            progress(1, 2)
            time.sleep(0.01)
    monkeypatch.setattr(library, "add_video", slow)
    project = lib.create("House")
    assert not lib.busy
    lib.add_folders(project, "chunk-1", [str(clip(tmp_path / "a.mp4", 0.5))])
    assert started.wait(10) and lib.busy and not lib.queue.busy
    with pytest.raises(ValueError, match="until its photos are added"):
        lib.remove(project, files=True)
    project.add_chunk()
    with pytest.raises(ValueError, match="until its photos are added"):
        lib.remove_chunk(project, "chunk-1")
    assert "adding" in Project.open(project.file).chunk("chunk-1")      # the next start knows, also after a crash
    lib.close()
    assert not lib.busy and not any((project.folder / "photos").iterdir())
    chunk = Library().find(project.id).chunk("chunk-1")
    assert "adding" not in chunk and chunk["problem"] == library.INTERRUPTED


def test_a_chunk_that_misses_photos_is_not_aligned_after_a_restart(lib):
    project = lib.create("House")
    other = project.add_chunk()["id"]
    project.chunk("chunk-1")["adding"] = project.chunk(other)["adding"] = {"done": 0, "total": 0, "folder": "a"}
    steps = [{"step": "align", "tool": "aertak-align", "settings": {}}]
    for chunk in ("chunk-1", other):
        lib.queue.add(project, chunk, [dict(s) for s in steps])
    project.chunk(other).pop("adding")
    project.save()
    again = Library()
    assert {r["chunk"]: r["state"] for r in again.queue.runs} == {"chunk-1": "failed", other: "queued"}


def test_no_waiting_alignment_is_missed_when_old_runs_are_forgotten(lib):
    from aertak.queue import KEEP_RUNS
    project = lib.create("House")
    project.chunk("chunk-1")["adding"] = {"done": 0, "total": 0, "folder": "a"}
    steps = [{"step": "align", "tool": "aertak-align", "settings": {}}]
    waiting = [lib.queue.add(project, "chunk-1", [dict(s) for s in steps], realign=True)["id"] for _ in range(2)]
    old = [dict(lib.queue.runs[0], id=f"old{n}", project="gone", state="done", steps=[]) for n in range(KEEP_RUNS)]
    lib.queue.runs[:0] = old
    lib.queue.photos_missing(project.id, "chunk-1", "x")
    assert [r["state"] for r in lib.queue.runs if r["id"] in waiting] == ["failed", "failed"]


def test_a_project_that_cannot_be_written_does_not_stop_the_start(lib, monkeypatch):
    from aertak import projects
    house, other = lib.create("House"), lib.create("Other")
    house.chunk("chunk-1")["adding"] = {"done": 0, "total": 0, "folder": "a"}
    lib.queue.add(house, "chunk-1", [{"step": "align", "tool": "aertak-align", "settings": {}}])
    house.save()

    def locked(*_args):
        raise PermissionError("in use")
    monkeypatch.setattr(projects.Project, "save", locked)
    monkeypatch.setattr(projects.Project, "save_item", locked)
    again = Library()
    assert again.find(other.id) and again.queue.runs[0]["state"] == "failed"
    assert Library().queue.runs[0]["state"] == "failed"


@pytest.mark.parametrize("when", ["first", "last"])
def test_a_project_that_cannot_be_saved_does_not_stay_busy(lib, tmp_path, monkeypatch, when):
    project = lib.create("House")
    real, calls = project.save, []

    def save():
        calls.append(1)
        if len(calls) == (1 if when == "first" else 2):
            raise PermissionError("in use")
        real()
    monkeypatch.setattr(project, "save", save)
    if when == "first":
        with pytest.raises(PermissionError):
            add(lib, project, [clip(tmp_path / "a.mp4", 1.0)])
    else:
        assert "in use" in add(lib, project, [clip(tmp_path / "a.mp4", 1.0)])["problem"]
    assert not lib.busy and "adding" not in project.chunk("chunk-1")


def test_4k_is_read_by_fewer_processes_on_a_small_computer(monkeypatch):
    from engine.backend.memory import budget
    from engine.survey import video
    monkeypatch.setattr(video.os, "cpu_count", lambda: 32)
    found = {}
    for gb in (8, 16, 64):
        monkeypatch.setattr(budget, "host_memory_bytes", lambda gb=gb: gb * 2**30)
        found[gb] = [video._workers(video.Video(60, 30, w, h)) for w, h in ((3840, 2160), (1920, 1080))]
    assert found == {8: [1, 6], 16: [3, 8], 64: [8, 8]}


def test_videos_share_the_photos_asked_for(lib, tmp_path):
    folder = tmp_path / "clips"
    clip(folder / "one.mp4", 4.0), clip(folder / "two.mp4", 2.0)
    chunk = add(lib, lib.create("House"), [folder], video_rate=0, video_photos=12)
    assert "problem" not in chunk
    counts = [p["count"] for p in chunk["photos"]]
    assert [p["folder"] for p in chunk["photos"]] == ["photos/one", "photos/two"]
    assert 9 <= sum(counts) <= 12 and counts[0] > counts[1]
    one = add(lib, lib.create("Shed"), [folder / "one.mp4"], video_rate=0, video_photos=5, video_spacing="view")
    assert 3 <= one["photos"][0]["count"] <= 5
    with pytest.raises(ValueError):
        lib.add_folders(lib.create("Barn"), "chunk-1", [str(folder)], video_spacing="sideways")


def test_a_drones_subtitles_place_its_photos(lib, tmp_path):
    folder = tmp_path / "flight"
    path = clip(folder / "DJI_0001.MP4", 2.0)
    cues = []
    for k in range(2 * FPS):
        start, stop = k / FPS, (k + 1) / FPS
        cues.append(f"{k + 1}\n00:00:{start:06.3f} --> 00:00:{stop:06.3f}\n".replace(".", ",")
                    + f"<font size=\"28\">FrameCnt: {k + 1}, DiffTime: 50ms\n2021-05-10 12:12:34.000\n"
                    f"[iso: 100] [shutter: 1/500.0] [fnum: 2.8] [ev: 0] [latitude: 45.{1000000 + 20 * k}] "
                    f"[longitude: 10.{2000000 + 30 * k}] [rel_alt: 50.000 abs_alt: 120.500]</font>\n")
    srt = folder / "DJI_0001.SRT"
    srt.write_text("\n".join(cues), encoding="utf-8")
    project = lib.create("Field")
    chunk = add(lib, project, [path, srt])
    assert "problem" not in chunk
    entry = chunk["photos"][0]
    assert entry["track"] == str(srt.resolve()) and entry["count"] == 4
    photos = sorted((project.folder / entry["folder"]).iterdir())
    read = [read_photo(p) for p in photos]
    assert all(r is not None and r.alt == pytest.approx(120.5, abs=0.01) for r in read)
    lats = [r.lat for r in read]
    assert lats == sorted(lats) and 45.1 < lats[0] < lats[-1] < 45.1001
    frame = int(photos[0].stem[6:])
    assert read[0].lat == pytest.approx(45.1 + 2e-6 * frame, abs=2e-8)  # The fix of the frame itself.


def test_a_video_without_a_track_has_no_gps(tmp_path):
    path = clip(tmp_path / "walk.mp4", 1.0)
    video.extract(path, tmp_path / "out", 2.0)
    for photo in (tmp_path / "out").iterdir():
        assert read_photo(photo) is None and read_photo(photo, need_gps=False) is not None
