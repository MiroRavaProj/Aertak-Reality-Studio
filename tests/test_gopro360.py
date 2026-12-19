"""GoPro .360 files: the cube's faces in two tracks, back to a panorama, and refused when they do not meet."""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest

from engine.survey import gopro360

SMALL = (2272, 1472)  # Two 3K tracks, one above the other.
RNG = np.random.default_rng(97)
WAVES = [(RNG.normal(size=3), RNG.uniform(0, 2 * math.pi)) for _ in range(18)]


def scene(d: np.ndarray) -> np.ndarray:
    """A made-up world, smooth but full of detail, as BGR (..., 3) of directions (..., 3): the same all round."""
    d = d / np.linalg.norm(d, axis=-1, keepdims=True)
    out = []
    for channel in range(3):
        value = np.zeros(d.shape[:-1])
        for n, (k, phase) in enumerate(WAVES[channel::3]):
            value += np.sin(d @ (k / np.linalg.norm(k) * (12 + 9 * n)) + phase)
        out.append(128 + 110 * value / 6)
    return np.stack(out, -1)


def cell(n: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """A direction of the cube's cell n ([left front right / down back up]), at its own coordinates a, b in [-1, 1]
    across and down as stored: the bottom row's cells turned as FFmpeg's ``v360`` keeps them."""
    one = np.ones_like(a)
    return np.stack([(-one, b, a), (a, b, one), (one, b, -a), (-b, one, -a), (-b, -a, -one), (-b, -one, a)][n], -1)


def directions_of(x: np.ndarray, y: np.ndarray, width: int, side: int) -> np.ndarray:
    """The direction each place (x, y) of two tracks one above the other shows; the strips are copies of the sides of
    the seam they cut."""
    strip, half = (width - 3 * side) // 2, side / 2
    cube = np.where(x >= 2 * side + half + 1.5 * strip - 0.5, x - 2 * strip, np.where(x >= half + strip / 2 - 0.5,
                                                                                    x - strip, x))
    column = np.clip(np.floor((cube + 0.5) / side), 0, 2)
    track = (y + 0.5 >= side).astype(int)
    a = np.tan(math.pi / 4 * (2 * (cube - column * side + 0.5) / side - 1))
    b = np.tan(math.pi / 4 * (2 * (y - track * side + 0.5) / side - 1))
    d = np.zeros((*x.shape, 3))
    for n in range(6):
        mine = (track * 3 + column) == n
        d[mine] = cell(n, a[mine], b[mine])
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


def picture(size=SMALL) -> np.ndarray:
    width, height = size
    y, x = np.mgrid[:height, :width].astype(np.float64)
    return np.clip(np.round(scene(directions_of(x, y, width, height // 2))), 0, 255).astype(np.uint8)


def panorama_directions(width: int) -> np.ndarray:
    y, x = np.mgrid[:width // 2, :width].astype(np.float64)
    across, down = ((x + 0.5) / width - 0.5) * 2 * math.pi, ((y + 0.5) / (width // 2) - 0.5) * math.pi
    return np.stack([np.sin(across) * np.cos(down), np.sin(down), np.cos(across) * np.cos(down)], -1)


@pytest.fixture(scope="module")
def frame():
    return picture()


def test_only_known_sizes_have_a_layout():
    for size in ((4096, 2688), (2272, 1472)):
        lay = gopro360.layout(*size)
        assert lay.side == size[1] // 2 and lay.strip == 32
    for size in ((5952, 3840), (4096, 1344), (3840, 1920), (4096, 2689)):
        with pytest.raises(ValueError):
            gopro360.layout(*size)


@pytest.mark.parametrize("size", [(4096, 2688), (2272, 1472)])
def test_each_pixel_of_the_panorama_is_read_where_it_is_seen(size):
    lay = gopro360.layout(*size)
    x, y, _ = gopro360.Pictures(lay).where()
    assert x.shape == (lay.side * 2, lay.side * 4)
    want = panorama_directions(x.shape[1])[::7, ::5]
    got = directions_of(x[::7, ::5].astype(np.float64), y[::7, ::5].astype(np.float64), lay.width, lay.side)
    off = np.arccos(np.clip(np.sum(want * got, -1), -1, 1))
    assert off.max() < 0.5 * (math.pi / 2) / lay.side  # Within half a pixel.


def test_a_panorama_cut_into_the_cube_comes_back(frame):
    whole = gopro360.Pictures(gopro360.layout(*SMALL))
    photo = whole.photo(frame)
    side = SMALL[1] // 2
    assert photo.shape == (2 * side, 4 * side, 3)
    d = panorama_directions(4 * side)
    big = np.sort(np.abs(d), -1)
    seam = big[..., 1] / big[..., 2] > math.tan(math.pi / 4 * (1 - 2 * 3 / side))  # Within 3 pixels of an edge.
    error = np.abs(photo.astype(np.float64) - scene(d))[~seam]
    assert error.mean() < 0.8 and np.percentile(error, 99.9) < 3
    assert np.abs(photo.astype(np.float64) - scene(d))[seam].mean() < 2


def test_faces_that_meet_agree(frame):
    lay = gopro360.layout(*SMALL)
    grey = frame[..., 1].copy()
    found = gopro360.edges(grey, lay)
    assert len(found) == 12 and max(found.values()) < 1.5, found
    assert gopro360.agree([grey], lay) == ""


@pytest.mark.parametrize("how", ["swapped", "turned", "upside down"])
def test_faces_out_of_place_are_found(frame, how):
    lay = gopro360.layout(*SMALL)
    grey = frame[..., 1].copy()
    side, strip = lay.side, lay.strip
    front = grey[:side, side + strip:2 * side + strip]
    back = grey[side:, side + strip:2 * side + strip]
    if how == "swapped":
        front[:], back[:] = back.copy(), front.copy()
    else:
        front[:] = np.rot90(front, 1 if how == "turned" else 2).copy()
    why = gopro360.agree([grey], lay)
    assert "do not agree" in why and ("front" in why or "back" in why and how == "swapped")


def test_too_plain_a_picture_is_not_taken_for_one_that_fits():
    lay = gopro360.layout(*SMALL)
    assert "too little to see" in gopro360.agree([np.full((SMALL[1], SMALL[0]), 90, np.uint8)], lay)


def test_sharpness_is_judged_on_the_four_side_faces_upright(frame):
    lay = gopro360.layout(*SMALL)
    side = lay.side
    seen = gopro360.Pictures(lay).look(frame)
    assert seen.shape == (side, 4 * side) and seen.dtype == np.uint8
    import cv2
    front = cv2.cvtColor(np.ascontiguousarray(frame[:side, side + lay.strip:2 * side + lay.strip]), cv2.COLOR_BGR2GRAY)
    assert np.array_equal(seen[:, side:2 * side], front)  # Not remapped.
    assert np.array_equal(gopro360.Pictures(lay).look(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)), seen)
    row, column = side // 4, side // 2
    up = math.tan(math.pi / 4 * (2 * (row + 0.5) / side - 1))
    right = math.tan(math.pi / 4 * (2 * (column + 0.5) / side - 1))
    for k, (normal, across) in enumerate((((-1, 0, 0), (0, 0, 1)), ((0, 0, 1), (1, 0, 0)), ((1, 0, 0), (0, 0, -1)),
                                          ((0, 0, -1), (-1, 0, 0)))):
        d = np.array(normal) + up * np.array([0, 1, 0]) + right * np.array(across)
        want = cv2.cvtColor(np.clip(np.round(scene(d[None])), 0, 255).astype(np.uint8)[None], cv2.COLOR_BGR2GRAY)
        assert abs(int(seen[row, k * side + column]) - int(want[0, 0])) <= 2, k


def _write(path, tracks, codec):
    """A video file with one video track for each list of BGR pictures."""
    import av
    with av.open(str(path), "w", format="mp4") as box:
        streams = []
        for pictures in tracks:
            stream = box.add_stream(codec, rate=Fraction(30))
            stream.width, stream.height, stream.pix_fmt = pictures[0].shape[1], pictures[0].shape[0], "yuv420p"
            stream.options = {"crf": "12"} if codec == "libx264" else {"qscale": "2"}
            streams.append(stream)
        for n in range(len(tracks[0])):
            for stream, pictures in zip(streams, tracks):
                for packet in stream.encode(av.VideoFrame.from_ndarray(pictures[n], format="bgr24")):
                    box.mux(packet)
        for stream in streams:
            for packet in stream.encode():
                box.mux(packet)


def _encoder() -> str:
    av = pytest.importorskip("av")
    for codec in ("libx264", "mpeg4"):
        try:
            av.codec.Codec(codec, "w")
            return codec
        except Exception:
            continue
    pytest.skip("no video encoder")


def test_both_tracks_are_read_in_step(tmp_path):
    codec = _encoder()
    count = 20
    first = [np.full((48, 64, 3), 20 + 10 * n, np.uint8) for n in range(count)]
    second = [np.full((48, 64, 3), 230 - 10 * n, np.uint8) for n in range(count)]
    path = tmp_path / "two.360"
    _write(path, [first, second], codec)
    video = gopro360.Frames(path, hardware=False)
    try:
        assert video.decoder == "" and video.size == (64, 96)
        frames = list(video.read())
        assert len(frames) == count
        for n, f in enumerate(frames):
            assert abs(f.time - n / 30) < 1e-3
            luma = f.kept().luma()
            assert luma.shape == (96, 64)
            top, bottom = float(f.colour()[:48].mean()), float(f.colour()[48:].mean())
            assert abs(top - (20 + 10 * n)) < 6 and abs(bottom - (230 - 10 * n)) < 6, n
        later = list(video.read(0.4))
        assert abs(later[0].time - 0.4) < 1e-3 and len(later) == count - 12
        near = video.near(0.3)
        assert near is not None and near.time <= 0.3 and near.colour().shape == (96, 64, 3)
    finally:
        video.close()


def test_one_video_track_is_not_a_360_file(tmp_path):
    codec = _encoder()
    path = tmp_path / "one.360"
    _write(path, [[np.zeros((48, 64, 3), np.uint8)] * 3], codec)
    with pytest.raises(ValueError):
        gopro360.Frames(path, hardware=False)


def test_a_file_is_checked_by_where_its_faces_meet(tmp_path, frame):
    codec = _encoder()
    side = SMALL[1] // 2
    good = tmp_path / "good.360"
    _write(good, [[frame[:side]] * 3, [frame[side:]] * 3], codec)
    gopro360.check(good, hardware=False)
    shuffled = frame.copy()
    shuffled[:side, :side // 2], shuffled[side:, :side // 2] = frame[side:, :side // 2], frame[:side, :side // 2]
    bad = tmp_path / "bad.360"
    _write(bad, [[shuffled[:side]] * 3, [shuffled[side:]] * 3], codec)
    with pytest.raises(ValueError, match="GoPro Player.*do not agree"):
        gopro360.check(bad, hardware=False)


def test_a_360_file_gives_panoramas(tmp_path, frame):
    from engine.survey import video
    from engine.survey.photos import read_photo
    codec = _encoder()
    side = SMALL[1] // 2
    path = tmp_path / "GS010001.360"
    _write(path, [[frame[:side]] * 30, [frame[side:]] * 30], codec)
    found = video.probe(path)
    assert found.panorama and (found.width, found.height) == (4 * side, 2 * side) and found.fps == 30
    assert video.extract_apart(path, tmp_path / "out", 2.0) == 2
    for photo in sorted((tmp_path / "out").iterdir()):
        read = read_photo(photo, need_gps=False)
        assert read.panorama and (read.width, read.height) == (4 * side, 2 * side)
