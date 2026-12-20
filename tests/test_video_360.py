"""360° videos: stitched ones, and the cameras' own files with two lenses. All pictures and numbers here are made up."""
from __future__ import annotations

import math
import struct
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from aertak import projects
from engine.survey import insta360, video, video360
from engine.survey.photos import read_photo

FPS = 10
SIDE, FOCAL = 720, 300  # Of a lens's picture.
APART = 0.03
CENTRES = (354, 364), (363, 353)  # Of the two lenses, in their pictures.


@pytest.fixture(scope="module")
def world():
    """What is on a sphere around the camera, as a panorama."""
    random, d, total = np.random.default_rng(3), sphere(2048).astype(np.float32), 0.0
    for _ in range(80):
        way = random.normal(size=3)
        way *= random.uniform(8, 150) / np.linalg.norm(way)
        total = total + np.sin((d @ way.astype(np.float32))[..., None] + random.uniform(0, 6, 3).astype(np.float32))
    return np.clip(128 + 12 * total, 0, 255).astype(np.uint8)


def seen(world, d, at=(0.0, 0.0, 0.0)):
    """The picture whose pixels look in directions d, from ``at`` inside the sphere of radius 1."""
    at = np.array(at)
    along = d @ at
    p = at + d * (np.sqrt(along ** 2 + 1 - at @ at) - along)[..., None]
    high, wide = world.shape[:2]
    u = (np.arctan2(p[..., 0], p[..., 2]) / (2 * math.pi) + 0.5) * wide - 0.5
    v = (np.arcsin(np.clip(p[..., 1], -1, 1)) / math.pi + 0.5) * high - 0.5
    return cv2.remap(world, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def sphere(wide):
    across, down = np.meshgrid(((np.arange(wide) + 0.5) / wide - 0.5) * 2 * math.pi,
                               ((np.arange(wide // 2) + 0.5) / (wide // 2) - 0.5) * math.pi)
    return np.stack([np.sin(across) * np.cos(down), np.sin(down), np.cos(across) * np.cos(down)], -1)


def about(axis, degrees):
    return cv2.Rodrigues(np.array(axis, float) * math.radians(degrees))[0]


def write(path, frames):
    path.parent.mkdir(parents=True, exist_ok=True)
    out = cv2.VideoWriter(str(path.with_suffix(".mp4")), cv2.VideoWriter_fourcc(*"mp4v"), FPS, frames[0].shape[1::-1])
    assert out.isOpened()
    for frame in frames:
        out.write(frame)
    out.release()
    if path.suffix != ".mp4":
        path.with_suffix(".mp4").replace(path)
    return path


def box(kind, *content):
    content = b"".join(content)
    return struct.pack(">I4s", 8 + len(content), kind) + content


def says(**more):
    """The mark Google's older way of saying 360° leaves in a file."""
    text = {"Spherical": "true", "Stitched": "true", "ProjectionType": "equirectangular", **more}
    return box(b"uuid", video360._UUID, b"<rdf:SphericalVideo>",
               *(f"<GSpherical:{k}>{v}</GSpherical:{k}>".encode() for k, v in text.items()), b"</rdf:SphericalVideo>")


def add(path, data):
    path.write_bytes(path.read_bytes() + data)
    return path


# Stitched videos

def test_what_a_file_says_of_its_picture(tmp_path):
    def new_way(equi=bytes(20), stereo=b""):
        picture = box(b"avc1", bytes(78), stereo, box(b"sv3d", box(b"svhd", bytes(5)), box(b"proj", equi)))
        out = box(b"stsd", bytes(8), picture)
        for kind in (b"stbl", b"minf", b"mdia", b"trak", b"moov"):
            out = box(kind, out)
        return box(b"mdat", bytes(50)) + out
    whole = box(b"equi", bytes(20))
    for name, data, kind in (
            ("new", new_way(whole), "360"), ("old", says(), "360"), ("nothing", box(b"moov"), ""),
            ("part", new_way(box(b"equi", bytes(4), b"\x40\0\0\0", bytes(12))), "other"),
            ("cube", new_way(box(b"cbmp", bytes(12))), "other"),
            ("eyes", new_way(whole, box(b"st3d", bytes(4), b"\1")), "3d"),
            ("one eye", new_way(whole, box(b"st3d", bytes(5))), "360"),
            ("old eyes", says(StereoMode="top-bottom"), "3d"),
            ("old part", says(CroppedAreaImageWidthPixels=1000, FullPanoWidthPixels=2000), "other"),
            ("broken", box(b"moov")[:4] + b"\xff\xff\xff\xff" * 9, "")):
        path = tmp_path / name
        path.write_bytes(box(b"ftyp", b"isom") + data)
        assert video360.said(path) == kind, name


def test_360_videos_are_recognized(tmp_path, world):
    frames = [seen(world, sphere(1280))] * 5
    marked = add(write(tmp_path / "marked.mp4", frames), says())
    assert video.probe(marked).panorama and video.probe(write(tmp_path / "plain.mp4", frames)).panorama
    assert not video.probe(write(tmp_path / "wide.mp4", [f[200:420, 300:740] for f in frames])).panorama
    assert not video.probe(write(tmp_path / "screen.mp4", [f[:, :1000] for f in frames])).panorama
    film = np.zeros((640, 1280, 3), np.uint8)  # A wide film, dark, with black bars above and below.
    film[53:587] = cv2.resize(frames[0][100:400, 200:1000], (1280, 534)) // 4
    assert not video.probe(write(tmp_path / "film.mp4", [film] * 5)).panorama
    assert not video.probe(write(tmp_path / "black.mp4", [film * 0] * 5)).panorama
    for mark, advice in (({"StereoMode": "top-bottom"}, "3D"), ({"ProjectionType": "cubemap"}, "2:1")):
        with pytest.raises(ValueError, match=advice):
            video.probe(add(write(tmp_path / "other.mp4", frames), says(**mark)))


def test_its_photos_are_360_photos_taken_as_the_camera_travels(tmp_path, world):
    """Two seconds still, two turning on the spot, two moving on; a person below who always moves."""
    frames, d = [], sphere(1024)
    for n in range(6 * FPS):
        turn = about((0, 1, 0), 90 * min(2, max(0, n / FPS - 2)))
        frame = seen(world, d @ turn.T, (0.3 * max(0, n / FPS - 4), 0, 0)).copy()
        frame[400:, n * 10:n * 10 + 200] = 20 * (n % 10)
        frames.append(frame)
    path = add(write(tmp_path / "walk.mp4", frames), says())
    count = video.extract(path, tmp_path / "out")
    taken = sorted(int(p.name[6:12]) for p in (tmp_path / "out").iterdir())
    assert count == len(taken)
    assert sum(0 < n < 4 * FPS - 2 for n in taken) <= 2  # At least one in four seconds.
    assert 4 <= sum(n >= 4 * FPS for n in taken) <= 8  # At most four in one.
    for p in (tmp_path / "out").iterdir():
        assert read_photo(p, need_gps=False).panorama
    assert video.extract(path, tmp_path / "even", rate=2) == 12


def test_turning_is_not_travelling(world):
    d = sphere(video360.SMALL[0])
    before = video360.small(seen(world, d))
    for turn in (np.eye(3), about((0, 1, 0), 8), about((1, 2, 1), 5)):
        assert np.allclose(video360._spun(before, video360.small(seen(world, d @ turn.T))), turn, atol=0.1)
        for far in (0.0, 0.05, 0.1):
            moved, turned = video360.travelled(before, video360.small(seen(world, d @ turn.T, (0, 0, far))))
            assert np.allclose(turned, turn, atol=0.01)
            assert moved == 0 if not far else 0.5 * far < moved < far
    assert video360.travelled(before, np.zeros_like(before))[0] == math.inf


def test_choosing_measures_from_the_last_photo_kept():
    """Back and forth on the spot adds up to nothing."""
    where = [0, 1, 0, 1, 0, 1, 0, 3, 6, 9]
    times = [k / 4 for k in range(10)]
    kept = video.choose(times, [1.0] * 10, lambda a, b: abs(where[a] - where[b]), 4, 0.1)
    assert kept[0] == 0 and kept[-1] == 9 and [k for k in kept if 0 < k < 6] == []


# The cameras' own files

def numbers(terms=5, off=0.0):
    """A made-up calibration as the cameras write it; ``off``: how many degrees the second lens is told wrong."""
    text = ["2"]
    for n in range(2):
        x, y = CENTRES[n]
        lens = [1.0, FOCAL, FOCAL, x + n * SIDE, y, 0, 0, 90 + off * n, 0, 0, n * APART]
        text += [*lens, *[0.0] * terms, 2 * SIDE, SIDE, 0]
    return "_".join(f"{n:g}" if n != "2" else n for n in text) + f"_{({5: 3, 13: 6}[terms] << 16) + 1}"


def field(number, data):
    size = bytes([len(data) & 127 | 128, len(data) >> 7]) if len(data) > 127 else bytes([len(data)])
    return bytes([number << 3 | 2]) + size + data


def trailer(text, model="Insta360 X9", table=False):
    about = field(2, model.encode()) + field(5, text.encode())
    last, kind = about, 1
    if table:
        last, kind = struct.pack("<BBII", 3, 0, 5, 0) + struct.pack("<BBII", 1, 1, len(about), 5), 0
        about = b"other" + about
    body = about + last if table else about
    return body + struct.pack("<BBI32xI4x", 1, kind, len(last), len(body) + 78) + insta360._MAGIC


def fisheyes(world, rig, turn=np.eye(3), at=(0.0, 0.0, 0.0), distance=math.inf):
    """What the two lenses of the made-up camera see."""
    out = []
    for n, lens in enumerate(rig.lenses):
        u, v = np.meshgrid(*((np.arange(SIDE) - c) / FOCAL for c in CENTRES[n]))
        r = u * u + v * v
        d = np.stack([2 * u, 2 * v, 1 - r], -1) / (1 + r)[..., None]
        middle = np.array(at) + turn @ np.array([0, 0, (0.5 - n) * APART / distance])
        picture = seen(world, d @ lens.turn @ turn.T, middle).copy()
        picture[r > math.tan(math.radians(48.5)) ** 2] = 0
        out.append(picture)
    return out


def one_file(first, second, path):
    """An MP4 with the video tracks of two."""
    parts = []
    for p in (first, second):
        with p.open("rb") as file:
            found = {k: (a, b) for k, a, _, b in video360.boxes(file, 0, p.stat().st_size)}
            offsets = [(a, i) for k, a, i, _ in video360.boxes(file, 0, p.stat().st_size) if k == b"stco"]
        parts.append((p.read_bytes(), found, offsets))
    (a, where, _), (b, there, offsets) = parts
    start, end = there[b"mdat"]
    head = a[:where[b"mdat"][1]]
    moved, changed = len(head) - start, bytearray(b)
    for _, inside in offsets:
        for k in range(struct.unpack(">I", b[inside + 4:inside + 8])[0]):
            at = inside + 8 + 4 * k
            changed[at:at + 4] = struct.pack(">I", struct.unpack(">I", b[at:at + 4])[0] + moved)
    track = changed[slice(*there[b"trak"])]
    track[8 + 8 + 12:8 + 8 + 16] = struct.pack(">I", 2)
    movie = a[slice(*where[b"moov"])] + bytes(track)
    path.write_bytes(head + b[start:end] + struct.pack(">I", len(movie)) + movie[4:])
    first.unlink(), second.unlink()
    return path


def recording(folder, world, text=None, together=False, swap=False, frames=12, table=False, model="Insta360 X9",
              rig=None, **how):
    """A recording of the made-up camera moving on; the file to add."""
    text = text or numbers()
    rig = rig or insta360._rig(numbers(), {})
    pictures = [fisheyes(world, rig, at=(0.04 * n, 0, 0), **how) for n in range(frames)]
    paths = [folder / f"VID_20260101_120000_{lens}0_001.insv" for lens in (0, 1)]
    for n, path in enumerate(paths):
        write(path, [p[n ^ swap] for p in pictures])
    path = one_file(*paths, folder / "VID_20260101_120000_00_002.insv") if together else paths[0]
    return add(path, trailer(text, model, table))


@pytest.mark.parametrize("together", [False, True])
@pytest.mark.parametrize("swap", [False, True])
def test_two_lenses_become_one_panorama(tmp_path, world, together, swap):
    path = recording(tmp_path, world, together=together, swap=swap, table=together)
    found = video.probe(path)
    assert (found.width, found.height, found.panorama) == (2 * SIDE, SIDE, True)
    assert insta360.fit(path).swapped == swap
    assert video.extract(path, tmp_path / "out", rate=4) == math.ceil(12 / FPS * 4)
    for photo in (tmp_path / "out").iterdir():
        n = int(photo.name[6:12])
        error = cv2.absdiff(cv2.imread(str(photo)), seen(world, sphere(2 * SIDE), (0.04 * n, 0, 0)))
        assert error[5:-5].mean() < 8 and read_photo(photo, need_gps=False).panorama
        seam = error[5:-5, SIDE // 2 - 8:SIDE // 2 + 8]
        assert seam.mean() < 8


@pytest.mark.parametrize("swap", [False, True])
def test_two_lenses_become_rig_frames_that_each_lens_sees_through_its_own_model(tmp_path, world, swap):
    """#56: with ``lenses`` a frame is the two lens pictures as recorded, the rig beside them; each lens's pixel of a
    direction is where its Mei camera, at the lens's own place, puts it, and the survey stitches the same panorama."""
    from engine.data.distortion import mei_direction
    from engine.sfm.cutting import _panorama
    path = recording(tmp_path, world, swap=swap, distance=2.0)
    assert video.extract(path, tmp_path / "out", rate=4, lenses=True) == math.ceil(12 / FPS * 4)
    rig = insta360.rig_of(tmp_path / "out" / insta360.RIG_FILE)
    assert rig is not None and rig.swapped == swap and rig.apart == pytest.approx(APART)
    d = sphere(256).reshape(-1, 3)
    for photo in sorted((tmp_path / "out").glob("*.jpg")):
        at, frame = np.array([0.04 * int(photo.name[6:12]), 0, 0]), cv2.imread(str(photo))
        assert frame.shape == (SIDE, 2 * SIDE, 3) and read_photo(photo, need_gps=False).panorama
        for n in range(2):
            turn, centre = insta360.lens_place(rig, n, 1 / 2.0)  # The sphere is 2 m away.
            params = insta360.lens_params(rig, n, SIDE)
            q = d @ turn.T
            ahead = q[:, 2] > math.cos(math.radians(80))
            m = mei_direction(q[ahead], params[4], params[5:10], params[10:12])
            u, v = (params[0] * m[:, 0] + params[2] - 0.5, params[1] * m[:, 1] + params[3] - 0.5)
            got = cv2.remap(insta360.lens_picture(frame, rig, n), u.astype(np.float32)[:, None],
                            v.astype(np.float32)[:, None], cv2.INTER_LINEAR)[:, 0]
            # The video's own loss; from the middle of the rig, without the lens's offset, twice as much.
            assert np.abs(got.astype(float) - seen(world, d[ahead], at + centre)).mean() < 9
            assert np.abs(got.astype(float) - seen(world, d[ahead], at)).mean() > 13
        error = cv2.absdiff(_panorama(photo), seen(world, sphere(2 * SIDE), at))
        assert error[5:-5].mean() < 8


def test_the_pictures_meet_where_most_things_are(tmp_path, world):
    rig = insta360.fit(recording(tmp_path, world, distance=2.0))
    assert rig.distance == pytest.approx(2.0, rel=0.15)


def test_a_drones_first_lens_looks_down(tmp_path, world):
    path = recording(tmp_path, world, together=True, table=True, model="Antigravity A1")
    rig = insta360.fit(path)
    assert rig.level
    video.extract(path, tmp_path / "out", rate=4)
    first = cv2.imread(str(tmp_path / "out" / min(p.name for p in (tmp_path / "out").iterdir())))
    n = int(min(p.name for p in (tmp_path / "out").iterdir())[6:12])
    down = sphere(2 * SIDE) @ np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]])  # Below is where that lens looks.
    assert cv2.absdiff(first, seen(world, down, (0.04 * n, 0, 0)))[5:-5].mean() < 12


@pytest.mark.parametrize("angle, degrees", [(0, 0.4), (0, -0.4), (0, 2), (1, 0.4), (1, -0.4), (2, 0.3), (2, 2)])
def test_a_calibration_that_does_not_fit_is_refused(tmp_path, world, angle, degrees):
    """Never a poor panorama without a word. A lens tilted sideways moves things across the seam, one way here and the
    other way there."""
    text = numbers().split("_")
    text[1 + 19 + 5 + angle] = f"{float(text[1 + 19 + 5 + angle]) + degrees:g}"
    path = recording(tmp_path, world, "_".join(text))
    with pytest.raises(ValueError, match="do not fit together.*Insta360 Studio or Antigravity Studio"):
        video.extract(path, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_the_newer_calibration_has_more_terms():
    text = numbers(13).split("_")
    text[12:25] = ["0.01", "0.02", "0.03", "0.04", "0.05", "0.001", "0.002", "0.003", "0.004", "0.005", "0.006", "0.007",
                   "0.008"]
    rig = insta360._rig("_".join(text), {})
    assert rig.apart == pytest.approx(APART)
    x, y, r = 0.3, -0.2, 0.13  # Written out, as the layout is described.
    grow = 1 + 0.01 * r + 0.02 * r ** 2 + 0.03 * r ** 3 + 0.04 * r ** 4 + 0.05 * r ** 5
    a, b = 0.001 + 0.003 * r, 0.002 + 0.004 * r
    z = ((1 - r) / (1 + r))  # The direction that a centre of 1 behind the sphere shows at (x, y).
    u, v = rig.lenses[0].project(np.array([x * (1 + z), y * (1 + z), z]), SIDE)
    assert (u - CENTRES[0][0]) / FOCAL == pytest.approx(
        x * grow + (r + 2 * x * x) * a + 2 * x * y * b + 0.005 * r + 0.007 * r * r)
    assert (v - CENTRES[0][1]) / FOCAL == pytest.approx(
        y * grow + (r + 2 * y * y) * b + 2 * x * y * a + 0.006 * r + 0.008 * r * r)
    assert np.allclose(np.array([0, 0, -1]) @ rig.lenses[1].turn.T, [0, 0, 1])  # It looks the other way.
    assert insta360._rig("_".join(text[:-1] + [str(9 << 16)]), {}) is None


def test_only_a_part_of_the_sensor_is_recorded():
    """The calibration is for all of it, which need not be square; the middle, moved a little, is in the file."""
    text = numbers().split("_")
    for n in range(2):
        text[1 + 19 * n + 3] = str(500 + n * 1000)
        text[1 + 19 * n + 4] = "380"
        text[1 + 19 * n + 16:1 + 19 * n + 18] = ["2000", "750"]
    window = {1: 1000, 2: 750, 3: 720, 4: 720, 5: 4, 6: (1 << 64) - 2}
    rig = insta360._rig("_".join(text), window)
    assert [lens.centre for lens in rig.lenses] == [(356, 367)] * 2 and rig.lenses[0].side == 720
    assert rig.lenses[0].focal == (FOCAL, FOCAL)
    assert insta360._rig("_".join(text), {}) is None
    twice = insta360._rig("_".join(text), {1: 2000, 2: 1500, 3: 1440, 4: 1440})
    assert twice.lenses[0].focal == (2 * FOCAL, 2 * FOCAL) and twice.lenses[0].centre == (720.5, 730.5)


def test_why_a_recording_is_refused_is_said_plainly(tmp_path, world):
    """In the words of the program, also from the process that reads the video."""
    def why(path):
        with pytest.raises(ValueError) as error:
            video.extract_apart(path, tmp_path / "out")
        assert not (tmp_path / "out").exists()
        assert str(error.value).count(path.name) == 1 and "360° video (twice" in str(error.value)
        return str(error.value)
    assert "do not fit together" in why(recording(tmp_path / "wrong", world, numbers(off=2.0)))
    assert "too close to the camera, within about 1.1 m" in why(recording(tmp_path / "near", world, distance=0.8))
    assert "too little to see" in why(recording(tmp_path / "dark", np.full_like(world, 9)))
    both = tmp_path / "both" / "VID_20260101_120000_00_001.insv"
    write(both, [np.hstack(fisheyes(world, insta360._rig(numbers(), {})))] * 3)
    assert "both lenses in one picture" in why(add(both, trailer(numbers())))


def test_lenses_that_the_file_puts_in_one_place(tmp_path, world):
    text = numbers().split("_")
    text[1 + 19 + 10] = "0"
    path = recording(tmp_path, world, "_".join(text), distance=2.0)
    assert insta360.fit(path).distance == math.inf and video.extract(path, tmp_path / "out", rate=1) == 2


def test_a_second_file_that_is_cut_short_is_not_taken(tmp_path, world):
    path = recording(tmp_path, world, frames=20)
    second = path.with_name(path.name.replace("_00_", "_10_"))
    write(second, [np.zeros((SIDE, SIDE, 3), np.uint8)] * 5)
    with pytest.raises(ValueError, match="_10_001.insv is 2 seconds shorter"):
        video.probe(path)


def test_damaged_files_take_neither_time_nor_memory(tmp_path, monkeypatch):
    def rigs(body, length=None):
        path = tmp_path / "a.insv"
        path.write_bytes(body + struct.pack("<BBI32xI4x", 1, 1, length or len(body), len(body) + 78) + insta360._MAGIC)
        return insta360.calibration(path)
    good = field(5, numbers().encode())
    assert len(rigs(good)) == 1 and rigs(good, 1 << 31) == []
    start = time.monotonic()
    assert rigs(b"\xff" * (4 << 20)) == []  # A number without an end.
    assert time.monotonic() - start < 2
    many = b"".join(field(5, f"2_{n / 100:g}_{numbers().split('_', 2)[2]}".encode()) for n in range(1, 50))
    assert len(rigs(many)) == insta360.MOST_RIGS
    monkeypatch.setattr(insta360, "MOST_SAID", len(good) - 1)
    assert rigs(good) == []
    nested = b"".join(struct.pack(">I4s", 8 * (3000 - k), b"moov") for k in range(3000))
    (tmp_path / "deep.mp4").write_bytes(box(b"ftyp", b"isom") + nested)
    assert video360.said(tmp_path / "deep.mp4") == ""


def test_files_that_cannot_be_used_say_what_to_do(tmp_path, world):
    path = recording(tmp_path / "pair", world, frames=3)
    alone = tmp_path / path.name
    alone.write_bytes(path.read_bytes())
    with pytest.raises(ValueError, match="one lens only.*put both in one folder"):
        video.probe(alone)
    unknown = tmp_path / "unknown" / path.name
    recording(unknown.parent, world, frames=3)
    unknown.write_bytes(unknown.read_bytes()[:-200])
    with pytest.raises(ValueError, match="export it as a 360° video"):
        video.probe(unknown)
    for name, advice in (("a.lrv", "recording itself"), ("a.360", "GoPro Player"), ("a.osv", "DJI Studio")):
        (tmp_path / name).write_bytes(b"x")
        with pytest.raises(ValueError, match=advice):
            video.extract_apart(tmp_path / name, tmp_path / "out")
    (tmp_path / "empty.insv").write_bytes(b"")
    with pytest.raises(ValueError, match="cannot be read"):
        video.probe(tmp_path / "empty.insv")


def test_a_recording_of_two_files_is_added_once(tmp_path):
    first, second, other = (tmp_path / f"VID_20260101_120000_{n}.insv" for n in ("00_001", "10_001", "10_002"))
    for path in (first, second, other, tmp_path / "LRV_20260101_120000_01_001.lrv",
                 preview := tmp_path / "LRV_20260101_120000_11_001.insv"):
        path.write_bytes(b"x")
    assert video.list_videos(tmp_path) == [first, other]
    with pytest.raises(ValueError, match="small preview.*recording itself"):
        video.probe(preview)
    assert projects.sources(second) == [first] and projects.sources(tmp_path) == [first, other]
    assert video.recordings([second, first, Path("b.mp4")]) == [first, Path("b.mp4")]


def test_8k_is_read_by_few_processes(monkeypatch):
    from engine.backend.memory import budget
    for gigabytes, most in ((8, 1), (32, 1), (64, 3), (256, 4)):
        monkeypatch.setattr(budget, "host_memory_bytes", lambda n=gigabytes: n * 2**30)
        assert video._workers(video.Video(60, 30, 7680, 3840, True)) <= most
