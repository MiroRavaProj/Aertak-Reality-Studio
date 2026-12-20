"""Choosing a video's photos: blur, repeats, deciding while reading, and the frames that are read."""
from __future__ import annotations

import dataclasses
import math
import random

import cv2
import numpy as np
import pytest

from engine.survey import blur, choice, frames, video
from test_video import FPS, clip, names


def paused(path, seconds=13.0, sharp=(), still=()):
    """:func:`test_video.clip`, standing still from ``still[0]`` to ``still[1]`` (frames)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    size = (320, 240)
    noise = np.random.default_rng(1).integers(0, 255, (size[1] // 8, size[0] // 8 + 40, 3), np.uint8)
    wide = cv2.resize(noise, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST)
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, size)
    x = 0
    for n in range(round(seconds * FPS)):
        if not (still and still[0] <= n < still[1]):
            x += 1
        frame = wide[:, x // 2:x // 2 + size[0]]
        far = min((abs(n - s) for s in sharp), default=0)
        out.write(cv2.GaussianBlur(frame, (0, 0), 0.5 * far) if far else frame)
    out.release()
    return path


def choose_0_5_2(times, scores, moves, shift=video.SHIFT, rate=video.LEAST):
    """``video.choose`` as 0.5.2 had it, over a whole list."""
    far_from = moves if callable(moves) else lambda a, b: sum(moves[a:b])
    kept, last = [0], len(times) - 1
    while kept[-1] < last:
        here, near = kept[-1], []
        for k in range(here + 1, last + 1):
            part = max(far_from(here, k) / shift, (times[k] - times[here]) * rate)
            if part > 1.0 + 1e-6:
                break
            near.append((k, part))
        far = [k for k, part in near if part >= 0.5 * near[-1][1]]
        kept.append(max(far, key=lambda k: scores[k]) if far else here + 1)
    return kept


def test_deciding_as_they_come_keeps_what_the_whole_list_kept():
    pick = random.Random(5)
    for _ in range(300):
        n = pick.randint(1, 80)
        times = [k / 8 + pick.uniform(0, 0.01) for k in range(n)]
        scores = [pick.choice([1.0, 2.0, pick.uniform(0, 9)]) for _ in range(n)]
        moves = [pick.choice([0.0, 0.01, 0.04, pick.uniform(0, 0.2), math.inf]) for _ in range(n - 1)]
        assert video.choose(times, scores, moves) == choose_0_5_2(times, scores, moves)


def steps(size=400, period=40):
    """Black and white squares: sharp edges both ways."""
    y, x = np.mgrid[:size, :size]
    return np.where((x // period + y // period) % 2, 200, 40).astype(np.uint8)


def test_edges_widen_as_the_picture_blurs():
    sharp = steps()
    widths = [blur.edge_width(cv2.GaussianBlur(sharp, (0, 0), s) if s else sharp) for s in (0, 1, 2, 4, 8)]
    assert widths[0] <= 10 and all(a < b for a, b in zip(widths, widths[1:])), widths  # The smoothing adds a few.
    moving = [blur.edge_width(cv2.filter2D(sharp, -1, np.full((1, n), 1 / n)) if n > 1 else sharp)
              for n in (1, 5, 11, 21)]
    assert all(a < b for a, b in zip(moving, moving[1:])), moving  # Along one axis only: the wider one counts.
    assert math.isnan(blur.edge_width(np.full((300, 300), 128, np.uint8)))  # A white wall says nothing.


def test_blur_is_measured_against_what_the_camera_always_leaves():
    rule = blur.BlurRule(3.0, 4.0)
    assert rule.blur(4.0) == 0.0 and rule.blur(5.0) == pytest.approx(3.0) and not rule.blurred(5.0)
    assert rule.blurred(5.1) and not rule.blurred(math.nan) and not blur.BlurRule(0.0, 4.0).blurred(50.0)
    assert blur.lens_width([3.0] * 11 + [20.0] * 89 + [math.nan]) == pytest.approx(3.0 * blur.LENS_MARGIN)


def test_never_three_in_a_row_are_left_out_for_blur():
    left = blur.blurred([2.0] * 20 + [9.0] * 10 + [2.0, 9.0, 9.0, 9.0], 3.0)
    assert left[:20] == [False] * 20
    assert left[20:30] == [True, True, False] * 3 + [True]
    assert left[30:] == [False, True, True, False]
    walk = choice.Walk(False, blur=blur.BlurRule(3.0, 2.0))
    kept = [photo for w in [2.0] * 3 + [9.0] * 7 for _, photo in walk.feed(choice.Candidate(0, 0.0, 1.0, w))]
    assert kept == [True] * 3 + [False, False, True] * 2 + [False] and walk.left_blurred == 5


def test_the_same_view_has_nearly_the_same_hash():
    noise = np.random.default_rng(3).integers(0, 255, (60, 90), np.uint8)
    view = cv2.resize(cv2.GaussianBlur(noise, (0, 0), 1.5), (900, 600), interpolation=cv2.INTER_CUBIC)
    shaken = np.clip(view + np.random.default_rng(4).normal(0, 3, view.shape), 0, 255).astype(np.uint8)
    pictures = (view[:, :810], shaken[:, :810], view[:, 90:], cv2.convertScaleAbs(view[:, :810], alpha=0.8, beta=20))
    hashes = [choice.frame_hash(video._small(p)) for p in pictures]
    assert choice.differ(hashes[0], hashes[1]) < 6  # Noise.
    assert choice.differ(hashes[0], hashes[2]) > 12  # Moved by a ninth of its width.
    assert choice.differ(hashes[0], hashes[3]) < 6  # Darker or brighter is the same view.


def candidates(still: int, moving: int, hashes=None):
    """``still`` candidates of one view at 8 a second, then ``moving`` of a new view each."""
    out = []
    for k in range(still + moving):
        out.append(choice.Candidate(k, k / 8, 1.0, math.nan, 0 if k < still else (k * 0x9E3779B97F4A7C15) % 2**64))
    return out


def walk(cs, moves, **how):
    w = choice.Walk(True, choice.Flat([math.inf, *moves]).far, video.SHIFT, video.LEAST, **how)
    kept = [c.stretch for x in cs for c, photo in w.feed(x) if photo]
    return kept + [c.stretch for c, photo in w.finish() if photo], w


def test_standing_still_gives_one_photo_not_one_in_every_window():
    cs = candidates(40, 16)  # Five seconds of a hover, then two of flying on.
    moves = [0.0] * 39 + [0.02] * 16
    before, _ = walk(cs, moves)
    after, w = walk(cs, moves, repeat=6)
    assert sum(k < 40 for k in before) >= 7  # 1.5 a second of the same view.
    assert [k for k in after if k < 40] == [0] and w.still > 3.0
    assert [k for k in after if k >= 40] == [k for k in before if k >= 40] or len(after) - 1 >= 4
    moving_on = [0.0] * 39 + [0.06] * 16  # Moving fast: the movement rule decides, repeats or not.
    assert walk(cs, moving_on, repeat=6)[0][1:] == [k for k in walk(cs, moving_on)[0] if k >= 40]


def test_panning_along_a_plain_wall_is_no_repeat():
    cs = candidates(80, 0)  # The same hash all along, as a plain wall gives,
    moves = [0.004] * 79  # but the picture moves 3% a second: the time rule still adds its photos.
    before, after = walk(cs, moves)[0], walk(cs, moves, repeat=6)[0]
    assert len(before) > 20 and after[:20] == before[:20]  # Only a photo less than 1% on is a repeat.


def test_after_a_blurred_window_the_first_sharp_one_is_kept():
    cs = candidates(0, 40)
    for c in cs:
        c.width = 9.0 if 7 <= c.stretch <= 12 else 2.0
        c.score = 1.0 + (c.stretch % 5) * 0.1  # The sharpest of the next window would be later.
    kept, w = walk(cs, [0.02] * 39, blur=blur.BlurRule(3.0, 2.0))
    assert not any(7 <= k <= 12 for k in kept) and 13 in kept and w.left_blurred == 1


def test_a_blurred_photo_gives_way_to_a_sharp_one_of_its_window():
    cs = candidates(0, 24)
    for c in cs:
        c.width = 9.0 if c.stretch in (5, 6, 7, 8, 9, 10) else 2.0
        c.score = 5.0 if c.stretch in (5, 6, 7, 8, 9, 10) else 1.0  # Blur can even look like detail.
    moves = [0.02] * 23
    before, _ = walk(cs, moves)
    after, w = walk(cs, moves, blur=blur.BlurRule(3.0, 2.0))
    assert any(k in range(5, 11) for k in before)
    assert not any(k in range(5, 11) for k in after) and len(after) >= len(before) - 1
    cs = candidates(0, 40)
    for c in cs:
        c.width = 9.0  # All blurred: still never three windows in a row without a photo.
    kept, w = walk(cs, [0.04] * 39, blur=blur.BlurRule(3.0, 2.0))
    gaps = np.diff([0, *kept])
    assert kept and w.left_blurred > 0 and gaps.max() <= 3 * 4


def test_only_the_photos_kept_are_written(tmp_path, monkeypatch):
    path = clip(tmp_path / "walk.mp4", seconds=6.0, sharp=range(2, 120, 9))
    written = []
    real = video._write
    monkeypatch.setattr(video, "_write", lambda *a: written.append(a[2].stretch) or real(*a))
    monkeypatch.setattr(video, "_workers", lambda _video: 1)
    count = video.extract(path, tmp_path / "out")
    assert count == len(written) == len(names(tmp_path / "out"))


@pytest.mark.parametrize("how", [{}, {"blur": 2.0, "repeat": 6}, {"every": 4, "blur": 2.0, "repeat": 6},
                                 {"rate": 4, "repeat": 6}])
def test_parts_decide_as_one_pass_would(tmp_path, monkeypatch, how):
    """Each part reads on before its start until it falls into step; what it cannot know is put right after."""
    path = paused(tmp_path / "long.mp4", sharp=range(4, 260, 7), still=(60, 130))
    made = []
    for workers in (1, 4):
        monkeypatch.setattr(video, "_workers", lambda _video, n=workers: n)
        folder = tmp_path / f"by {workers}"
        video.extract(path, folder, **how)
        made.append({p.name: p.read_bytes() for p in folder.iterdir()})
    assert made[0] == made[1] and len(made[0]) > 5


def test_the_progress_counts_what_is_read(tmp_path):
    path = clip(tmp_path / "walk.mp4", seconds=3.0)
    seen = []
    count = video.extract_apart(path, tmp_path / "out", every=2, progress=lambda done, total: seen.append((done,
                                                                                                         total)))
    assert count == 30 and seen and all(total == 30 and 0 <= done <= 30 for done, total in seen)
    left = names(tmp_path / "out")
    assert len(left) == 30 and all(n.startswith("frame_") and n.endswith(".jpg") for n in left)  # Nothing else.


def test_both_readers_give_the_same_frames(tmp_path):
    path = clip(tmp_path / "walk.mp4", seconds=2.0)
    ours, theirs = frames.Frames(path, 2, False), frames.Captured(path, 2)
    try:
        for start in (0.0, 0.73):
            a, b = list(ours.read(start)), list(theirs.read(start))
            assert [f.time for f in a] == pytest.approx([f.time for f in b]) and a[0].time >= start
        a, b = next(iter(ours.read(1.0))), next(iter(theirs.read(1.0)))
        assert np.array_equal(a.colour(), b.colour())  # To the bit: the photos are as before.
        assert np.abs(a.luma().astype(int) - cv2.cvtColor(b.colour(), cv2.COLOR_BGR2GRAY)).mean() < 20
    finally:
        ours.close()
        theirs.close()


def test_a_video_that_cannot_jump_is_read_up_to_the_part_with_pyav(tmp_path):
    path = clip(tmp_path / "a.mp4", seconds=4)
    reader = frames.Frames(path, 1, False)

    class Stuck:
        """A jump lands near the end."""

        def __init__(self, inner):
            self.inner = inner

        def seek(self, offset, **how):
            return self.inner.seek(offset * 0 + int(3.9 / reader.base) if offset else 0, **how)

        def __getattr__(self, name):
            return getattr(self.inner, name)
    reader.box = Stuck(reader.box)
    try:
        times = [f.time for f in reader.read(2.0)]
    finally:
        reader.close()
    assert times[0] == pytest.approx(2.0, abs=0.01) and len(times) == 2 * FPS


def test_the_processor_decodes_unless_the_graphics_card_is_asked_for(monkeypatch):
    import av.codec.hwaccel
    monkeypatch.setattr(av.codec.hwaccel, "hwdevices_available", lambda: ["d3d11va", "cuda", "vaapi", "videotoolbox"])
    monkeypatch.delenv("AERTAK_VIDEO_HARDWARE", raising=False)
    assert frames.devices() == ()  # Its pictures can be wrong while the card is busy.
    monkeypatch.setenv("AERTAK_VIDEO_HARDWARE", "0")
    assert frames.devices() == ()
    monkeypatch.setenv("AERTAK_VIDEO_HARDWARE", "1")
    assert frames.devices() == frames.HARDWARE.get(frames.sys.platform, ())


def test_the_setting_asks_for_the_graphics_card_unless_the_variable_was_set(tmp_path, monkeypatch):
    from aertak import config
    monkeypatch.setattr(config, "HOME", tmp_path)
    monkeypatch.setattr(config, "_VIDEO_HARDWARE", None)
    monkeypatch.delenv("AERTAK_VIDEO_HARDWARE", raising=False)
    config.video_decoder()
    assert frames.os.environ["AERTAK_VIDEO_HARDWARE"] == "0"  # Off by default.
    config.change(video_card=True)
    config.video_decoder()
    assert frames.os.environ["AERTAK_VIDEO_HARDWARE"] == "1"
    monkeypatch.setattr(config, "_VIDEO_HARDWARE", "1")  # Set before Aertak started: kept.
    config.change(video_card=False)
    config.video_decoder()
    assert frames.os.environ["AERTAK_VIDEO_HARDWARE"] == "1"


def test_hardware_decoding_gives_what_the_processor_gives(tmp_path, monkeypatch):
    """Exact on an idle graphics card; while other work keeps it busy an RTX 4090 gave frames whose lower part was
    wrong, which is why the processor decodes unless the card is asked for."""
    monkeypatch.setenv("AERTAK_VIDEO_HARDWARE", "1")
    if not frames.devices():
        pytest.skip("no video decoder on this graphics card")
    import av
    path = tmp_path / "walk.mp4"
    noise = np.random.default_rng(1).integers(0, 255, (68, 120, 3), np.uint8)
    wide = cv2.resize(noise, None, fx=16, fy=16, interpolation=cv2.INTER_CUBIC)
    for encoder in ("h264_nvenc", "h264"):  # A listed encoder may still not open without its graphics card.
        try:
            with av.open(str(path), "w") as box:
                stream = box.add_stream(encoder, rate=FPS)
                stream.width, stream.height, stream.pix_fmt = 1920, 1088, "yuv420p"
                for n in range(FPS):
                    frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(wide[:1088, n:n + 1920]), format="bgr24")
                    for packet in stream.encode(frame):
                        box.mux(packet)
                for packet in stream.encode():
                    box.mux(packet)
            break
        except (av.FFmpegError, ValueError):
            continue
    else:
        pytest.skip("no H.264 encoder to make a test video with")
    graphics, processor = frames.Frames(path, 1, True), frames.Frames(path, 1, False)
    try:
        if not graphics.decoder:
            pytest.skip("the graphics card does not decode this video")
        for a, b in zip(graphics.read(0.3), processor.read(0.3)):
            assert a.time == b.time and np.array_equal(a.luma(), b.luma())
            assert np.array_equal(a.colour(), b.colour())
    finally:
        graphics.close()
        processor.close()


def test_rules_out_of_range_are_refused():
    for how in ({"blur": -1.0}, {"blur": 101.0}, {"repeat": -1}, {"repeat": 33}):
        with pytest.raises(ValueError):
            video.check_rate(video.AUTO, **how)
    video.check_rate(video.AUTO, 0, 0.0, 0.0, video.STUDIO_BLUR, video.STUDIO_REPEAT)


def test_a_decoder_that_cannot_read_the_video_leaves_it_to_the_processor(tmp_path, monkeypatch):
    path = clip(tmp_path / "walk.mp4", seconds=1.0)
    monkeypatch.setattr(frames, "devices", lambda: ("no such decoder", "vaapi" if frames.sys.platform == "win32"
                                                    else "d3d11va"))
    reader = frames.Frames(path, 3, True)
    try:
        assert reader.decoder == "" and reader.stream.thread_count == 3  # Read by the processor, with all its threads.
        assert len(list(reader.read())) == FPS
    finally:
        reader.close()


@pytest.mark.parametrize("size, said, expected", [
    ((1280, 720), frames.UNSAID, (250, 91, 41)),  # HD that does not say: BT.709, as cameras record it.
    ((640, 480), frames.UNSAID, (236, 77, 44)),  # Smaller: BT.601.
    ((1280, 720), 9, (242, 81, 40)),  # BT.2020, as said.
    ((1280, 720), 6, (236, 77, 44))])  # BT.601, as said.
def test_colour_is_made_with_the_videos_own_matrix(size, said, expected):
    av = pytest.importorskip("av")
    frame = av.VideoFrame(*size, "yuv420p")
    for plane, value in zip(frame.planes, (120, 90, 200)):
        plane.update(bytes([value]) * plane.buffer_size)
    frame.colorspace = said
    for given in (frame, frame.reformat(format="nv12")):  # As the processor and the graphics card decode it.
        given.colorspace = said
        bgr = frames._Decoded(given, 0.0, 0).colour()[0, 0]
        assert np.abs(bgr[::-1].astype(int) - expected).max() <= 1


def test_along_a_gps_track_a_photo_every_so_many_metres_however_little_the_picture_moves():
    """High up at speed the picture hardly moves (#125): the GPS caps the gaps in metres."""
    from engine.survey.track import Sample, Track
    speed = 15.0
    fixes = Track([Sample(float(s), 45.0 + s * speed / 111195.0, 9.0) for s in range(30)], "test")
    cs = [choice.Candidate(k, k / 4, 1.0) for k in range(4 * 25)]
    rules = video.Rules(shift=video.SHIFT_360, rate=video.LEAST_360)
    picture = choice.Flat([math.inf] + [0.0] * (len(cs) - 1)).far
    gaps = []
    for track, metres in ((None, video.METRES), (fixes, 0.0), (fixes, video.METRES)):
        far = video.flown(picture, lambda k: cs[k].time, track, dataclasses.replace(rules, metres=metres))
        w = choice.Walk(True, far, rules.shift, rules.rate)
        kept = [c.time for x in cs for c, photo in w.feed(x) if photo] + [c.time for c, photo in w.finish() if photo]
        gaps.append(max(np.diff(kept)))
    assert gaps[0] == gaps[1] >= 2.0  # The time rule alone: 30 m and more.
    assert gaps[2] * speed <= video.METRES + 0.25 * speed  # The next candidate past 20 m, at most.
