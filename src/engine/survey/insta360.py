"""The cameras' own 360° files (``.insv``: Insta360, and the Antigravity A1) as panoramas, without the maker's software.

A recording is two fisheye pictures of 190 degrees or more, back to back: two video tracks of one file, or
(ONE X, X2, X3) two files, ``VID_<date>_<time>_00_<n>.insv`` and ``..._10_...``. At the end of the first
file is what the factory measured of the two lenses, as a line of numbers: a sphere projected from a second
centre (Mei's model) with lens distortion, each lens's turn, and how far apart they are. The layout of that part is
known from telemetry-parser (https://github.com/AdrianEddy/telemetry-parser); no code is taken from it.

Whether the numbers were understood is not assumed but looked at (:func:`fit`): where both lenses see the same thing,
they have to agree along the seam. Across it near things move, as the lenses sit 3 to 7 cm apart, but only one way: a
lens that is tilted moves them the other way too. How far they move says how far away most things are, and the pictures
are put together for that distance. Where one lens sees nothing but what is right beside it, nothing can be compared.

The gyro and GPS are not read: the panoramas turn as the camera did, with its stick below. The A1's lenses look down
and up: its panoramas are upright, tilted only as the drone was, and the seam is about the horizon."""
from __future__ import annotations

import io
import math
import re
import struct
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from engine.survey.video360 import boxes

SUFFIX = ".insv"
_MAGIC = b"8db42d694ccc418790edff439fe026bf"
_NAME = re.compile(r"^(?P<a>.+_)(?P<lens>[01])0(?P<b>_\d+)$")
_NUMBERS = re.compile(rb"2(?:_-?[\d.]+(?:e-?\d+)?)+")
_MODEL, _WINDOW = 2, 27  # The fields of the camera's name, and of the part of the sensor that was recorded.
_LEVEL = "Antigravity"  # Cameras whose first lens looks down.
MOST_SAID = 16 << 20  # Bytes about the camera that are read; no camera writes nearly as many.
MOST_RIGS = 8  # Calibrations that are tried.
EXPORT = ("export it as a 360° video (twice as wide as high) with Insta360 Studio or Antigravity Studio, and add "
          "that")
FEATHER = math.radians(2.0)  # How wide the two pictures run into each other.
BAND = math.radians(6.0)  # To either side of the seam, where the two are compared.
BAND_WIDTH = 4096
STEP = 8  # Where the panorama's pixels are in the pictures is worked out for one in so many, and in between taken as even.
FITS = math.radians(0.1)  # They agree along the seam: 0.05 degrees on an X3, 0.02 on an A1, 0.15 with its lenses swapped.
NEAREST = math.radians(1.5)  # Across it, most things: with lenses 3 cm apart what is about 1 m away.
BEHIND = math.radians(-0.2)  # Across it the other way, which no distance does: 0.1 degrees on an A1, 0.24 to 0.36 with
BEHIND_PART = 5  # a lens tilted by 0.3. This percentile of the points.
ENOUGH = 40  # Points to compare.
PARTS, ROUND = 16, 12  # Of the seam, each with its own points; seen in so many, a frame says more than one that is not.


@dataclass(frozen=True)
class Lens:
    """One fisheye lens. A direction d of the camera (z to where the first lens looks, whose picture has x to the right
    and y down) is ``turn @ d`` in it."""
    focal: tuple[float, float]  # Pixels of the calibrated picture.
    centre: tuple[float, float]
    side: float  # Of that (square) picture.
    turn: np.ndarray
    xi: float  # How far the second centre is behind the sphere's.
    radial: tuple[float, ...]
    tangential: tuple[float, float, float, float]  # p1, p2, and how both grow with r squared.
    prism: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)

    def project(self, d: np.ndarray, side: int) -> tuple[np.ndarray, np.ndarray]:
        """Where directions (..., 3) are in a picture of ``side`` pixels."""
        x, y, z = np.moveaxis(d @ self.turn.T, -1, 0)
        behind = z + self.xi * np.sqrt(x * x + y * y + z * z)
        x, y = x / behind, y / behind
        r = x * x + y * y
        grow = sum(k * r ** (n + 1) for n, k in enumerate(self.radial)) + 1.0
        (p1, p2, p3, p4), (s1, s2, s3, s4) = self.tangential, self.prism
        p1, p2 = p1 + p3 * r, p2 + p4 * r
        u = x * grow + 2 * p1 * x * y + p2 * (r + 2 * x * x) + s1 * r + s2 * r * r
        v = y * grow + p1 * (r + 2 * y * y) + 2 * p2 * x * y + s3 * r + s4 * r * r
        scale = side / self.side
        return ((self.focal[0] * u + self.centre[0] + 0.5) * scale - 0.5,
                (self.focal[1] * v + self.centre[1] + 0.5) * scale - 0.5)


@dataclass(frozen=True)
class Rig:
    lenses: tuple[Lens, Lens]
    apart: float  # Metres between the two.
    swapped: bool = False  # The second picture is the first lens's.
    distance: float = math.inf  # Metres to where the two pictures meet.
    level: bool = False  # The first lens looks down: in the panorama that is below.

    def seen_from(self, lens: int, d: np.ndarray) -> np.ndarray:
        """The directions from one lens to what lies at ``distance`` in the directions d from the camera's middle."""
        if not math.isfinite(self.distance) or not self.apart:
            return d
        return d - np.array([0.0, 0.0, (0.5 - lens) * self.apart / self.distance])


def _fields(data: bytes) -> Iterator[tuple[int, int | bytes]]:
    """The (number, value) pairs of a protocol buffers message."""
    at = 0

    def whole() -> int:
        nonlocal at
        value = shift = 0
        while True:
            byte = data[at]
            at += 1
            if shift > 63:
                raise ValueError("not a message")
            value |= (byte & 127) << shift
            shift += 7
            if byte < 128:
                return value
    while at < len(data):
        key = whole()
        if key & 7 == 0:
            yield key >> 3, whole()
            continue
        size = {1: 8, 5: 4}.get(key & 7)
        if size is None:
            if key & 7 != 2:
                raise ValueError("not a message")
            size = whole()
        yield key >> 3, data[at:at + size]
        at += size


def _described(path: Path) -> bytes:
    """The message about the camera at the end of a file; empty when there is none."""
    return record(path, 1)


def record(path: Path, wanted: int) -> bytes:
    """The part of kind ``wanted`` of the data at the end of a file (1: about the camera, 7: GPS); empty when there
    is none. Newer files end with a table of their parts (an Antigravity A1 has nothing else); older ones with a
    chain of parts, each followed by its kind and length."""
    with Path(path).open("rb") as file:
        file.seek(0, 2)
        size = file.tell()
        if size < 78:
            return b""
        file.seek(size - 78)
        end = file.read(78)
        _, kind, length, whole = struct.unpack("<BBI32xI", end[:42])
        if end[-32:] != _MAGIC or not 78 + length <= whole <= size or length > MOST_SAID:
            return b""
        if not kind:
            file.seek(size - 78 - length)
            table = file.read(length)
            for k in range(0, length - 9, 10):
                kind, _, part, start = struct.unpack("<BBII", table[k:k + 10])
                if kind == wanted and part and start + part <= whole and part <= MOST_SAID:
                    file.seek(size - whole + start)
                    return file.read(part)
            return b""
        back = 78
        while kind != wanted:
            back += length + 6
            if back > whole:
                return b""
            file.seek(size - back)
            _, kind, length = struct.unpack("<BBI", file.read(6))
            if length > whole - back:
                return b""
        if length > MOST_SAID:
            return b""
        file.seek(size - back - length)
        return file.read(length)


def _turn(yaw: float, pitch: float, roll: float, first: bool) -> np.ndarray:
    (cy, sy), (cp, sp), (cr, sr) = ((math.cos(a), math.sin(a)) for a in (yaw, pitch + math.pi / 2, roll))
    turn = (np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]]) @ np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
            @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]))
    return turn @ np.diag([-1.0, -1.0, 1.0]) if first else turn


def _rig(text: str, window: dict[int, int]) -> Rig | None:
    """The two lenses a calibration describes; None for a kind that is not known (older ones have no distortion)."""
    numbers = [float(n) for n in text.split("_")]
    kind = int(numbers[-1]) >> 16
    terms = {3: 5, 6: 13}.get(kind)
    if terms is None or len(numbers) != 2 + 2 * (14 + terms) or not all(map(math.isfinite, numbers)):
        return None
    lenses, places = [], []
    for n in range(2):
        xi, fx, fy, cx, cy, yaw, pitch, roll, *rest = numbers[1 + n * (14 + terms):][:14 + terms]
        places.append(np.array(rest[:3]))
        d, (wide, high) = rest[3:3 + terms], rest[3 + terms:5 + terms]
        if min(fx, fy, wide, high) <= 0:
            return None
        wide, cx = wide / 2, cx - n * wide / 2
        sensor, part = [window.get(k, 0) for k in (1, 2)], [window.get(k, 0) for k in (3, 4)]
        if min(*sensor, *part) > 0 and wide * sensor[1] == high * sensor[0]:  # Only a part of the sensor was recorded.
            grow = sensor[0] / wide
            fx, fy = fx * grow, fy * grow
            cx, cy = ((c + 0.5) * grow - 0.5 - (whole - kept) / 2 - _signed(window.get(k, 0))
                      for c, whole, kept, k in ((cx, sensor[0], part[0], 5), (cy, sensor[1], part[1], 6)))
            wide, high = map(float, part)
        if abs(wide - high) > 1:
            return None
        side = high
        if terms == 5:
            radial, tangential, prism = d[:3], (*d[3:5], 0.0, 0.0), (0.0,) * 4
        else:  # Here what moves x comes first.
            radial, tangential, prism = d[:5], (d[6], d[5], d[8], d[7]), (d[9], d[11], d[10], d[12])
        turn = _turn(*map(math.radians, (yaw, pitch, roll)), n == 0)
        turn = turn @ lenses[0].turn.T if n else turn
        lenses.append(Lens((fx, fy), (cx, cy), side, turn, xi, tuple(radial), tuple(tangential), tuple(prism)))
    lenses[0] = replace(lenses[0], turn=np.eye(3))  # Only how one is turned against the other counts.
    return Rig((lenses[0], lenses[1]), float(np.linalg.norm(places[1] - places[0])))


def _signed(value: int) -> int:
    return value - (1 << 64) if value >> 63 else value


def calibration(path: Path) -> list[Rig]:
    """What the file says of its two lenses, the newest way of saying it first."""
    found: dict[str, None] = {}
    window: dict[int, int] = {}
    model = b""
    try:
        for number, value in _fields(_described(path)):
            if not isinstance(value, bytes):
                continue
            if number == _MODEL:
                model = value
            elif number == _WINDOW:
                window = {k: v for k, v in _fields(value) if isinstance(v, int)}
            elif _NUMBERS.fullmatch(value):
                found[value.decode()] = None
            elif len(value) < 4096:  # Or inside a message of its own, with a number for its kind.
                found.update((t.decode(), None) for t in _NUMBERS.findall(value) if t.count(b"_") > 30)
        rigs = [(int(text.rpartition("_")[2]) >> 16, rig) for text in found if (rig := _rig(text, window))]
    except (ValueError, IndexError, OverflowError):
        return []
    level = model.startswith(_LEVEL.encode())
    return [replace(rig, level=level) for _, rig in sorted(rigs, key=lambda r: -r[0])][:MOST_RIGS]


def is_preview(path: Path) -> bool:
    """Whether it is the small preview of a recording, which some cameras also call ``.insv``."""
    return Path(path).suffix.lower() == SUFFIX and Path(path).name.upper().startswith("LRV_")


def main_file(path: Path) -> Path:
    """The file that stands for the recording: of two files with a lens each, the first."""
    path = Path(path)
    name = _NAME.match(path.stem) if path.suffix.lower() == SUFFIX else None
    if name and name["lens"] == "1":
        first = path.with_name(f"{name['a']}00{name['b']}{path.suffix}")
        return first if first.is_file() else path
    return path


def _tracks(path: Path) -> list[int]:
    """Where each video track of the file starts."""
    tracks = []
    with path.open("rb") as file:
        file.seek(0, 2)
        start = 0
        for kind, at, inside, _ in boxes(file, 0, file.tell()):
            if kind == b"trak":
                start = at
            elif kind == b"mdia":
                for part, _, where, _ in boxes(file, inside, inside + 256):
                    if part == b"hdlr":
                        file.seek(where + 8)
                        if file.read(4) == b"vide":
                            tracks.append(start)
                        break
    return tracks


class _OneTrack(io.BufferedIOBase):
    """A file that seems to have none of the video tracks at ``hide``: OpenCV only reads the first one."""

    def __init__(self, path: Path, hide: list[int]) -> None:
        self.file, self.hide = path.open("rb"), [at + 4 for at in hide]

    def read(self, size: int = -1) -> bytes:
        at = self.file.tell()
        data = self.file.read(size)
        for where in self.hide:
            if at - 4 < where < at + len(data):
                changed = bytearray(data)
                for k, byte in enumerate(b"free", where - at):
                    if 0 <= k < len(changed):
                        changed[k] = byte
                data = bytes(changed)
        return data

    def seek(self, offset: int, whence: int = 0) -> int:
        return self.file.seek(offset, whence)

    def close(self) -> None:
        self.file.close()
        super().close()


class Two:
    """The two lenses' videos read together, as far as ``cv2.VideoCapture`` is used; a frame is the two side by side."""

    def __init__(self, path: Path, threads: int = 0) -> None:
        self.readers: list[_OneTrack] = []
        path, how = Path(path), [cv2.CAP_PROP_N_THREADS, max(1, threads // 2)] if threads else []
        tracks, name = _tracks(path), _NAME.match(path.stem)
        if len(tracks) == 2:
            self.readers = [_OneTrack(path, [at for at in tracks if at != mine]) for mine in tracks]
            self.videos = [cv2.VideoCapture(r, cv2.CAP_FFMPEG, how) for r in self.readers]
            return
        if not tracks:
            raise ValueError(f"{path.name} cannot be read as a video")
        second = name and path.with_name(f"{name['a']}10{name['b']}{path.suffix}")
        if len(tracks) > 2:
            raise ValueError(f"{path.name} holds {len(tracks)} videos, which Aertak does not know yet: {EXPORT}")
        if not second or second == path or not second.is_file():
            video = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, how)
            wide, high = (video.get(k) for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
            video.release()
            if high and abs(wide - 2 * high) <= 2:
                raise ValueError(f"{path.name} holds both lenses in one picture, which Aertak cannot read yet: {EXPORT}")
            raise ValueError(f"{path.name} holds the picture of one lens only. If the camera wrote a second file, "
                             "the same name with _00_ or _10_, put both in one folder; otherwise "
                             f"{EXPORT}")
        self.videos = [cv2.VideoCapture(str(p), cv2.CAP_FFMPEG, how) for p in (path, second)]
        frames = [v.get(cv2.CAP_PROP_FRAME_COUNT) for v in self.videos]
        apart = abs(frames[0] - frames[1]) / (self.videos[0].get(cv2.CAP_PROP_FPS) or 30.0)
        if min(frames) > 0 and apart > 1:
            self.release()
            shorter = (path, second)[frames[1] < frames[0]]
            raise ValueError(f"{shorter.name} is {apart:.0f} seconds shorter than the other lens's file: copy both from the "
                             "camera again")

    def isOpened(self) -> bool:
        return all(v.isOpened() for v in self.videos)

    def grab(self) -> bool:
        if not all([v.grab() for v in self.videos]):
            return False
        late = 500.0 / (self.videos[0].get(cv2.CAP_PROP_FPS) or 30.0)
        for _ in range(1000):  # After a jump one may be behind.
            a, b = (v.get(cv2.CAP_PROP_POS_MSEC) for v in self.videos)
            if abs(a - b) < late:
                return True
            if not self.videos[0 if a < b else 1].grab():
                return False
        return False

    def retrieve(self) -> tuple[bool, np.ndarray | None]:
        (a, left), (b, right) = (v.retrieve() for v in self.videos)
        return (True, np.hstack([left, right])) if a and b and left.shape == right.shape else (False, None)

    def get(self, key: int) -> float:
        value = self.videos[0].get(key)
        if key == cv2.CAP_PROP_FRAME_WIDTH:
            return 2 * value
        return min(value, self.videos[1].get(key)) if key == cv2.CAP_PROP_FRAME_COUNT else value

    def set(self, key: int, value: float) -> bool:
        return all([v.set(key, value) for v in self.videos])

    def release(self) -> None:
        for one in (*self.videos, *self.readers):
            one.release() if isinstance(one, cv2.VideoCapture) else one.close()


def check(path: Path) -> None:
    """ValueError when it can be said at once that the file cannot be used."""
    if not calibration(path):
        raise ValueError(f"{path.name} does not say how its two lenses belong together, or in a way Aertak does not know "
                         f"yet: {EXPORT}")


def _band(side: int, lens: int, rig: Rig) -> tuple[np.ndarray, np.ndarray]:
    """Where a lens sees the band around the seam: once round it, and from the second lens's side to the first's."""
    rows = round(BAND_WIDTH * 2 * BAND / (2 * math.pi))
    along, across = np.meshgrid((np.arange(BAND_WIDTH) + 0.5) / BAND_WIDTH * 2 * math.pi, np.linspace(-BAND, BAND, rows))
    d = np.stack([np.cos(along) * np.cos(across), np.sin(along) * np.cos(across), np.sin(across)], -1)
    u, v = rig.lenses[lens].project(d, side)
    return u.astype(np.float32), v.astype(np.float32)


def _compared(frame: np.ndarray, maps: list) -> np.ndarray:
    """(n, 3): how much further along and across the seam the second lens sees what the first does, in radians, and in
    which of its ``PARTS`` that is."""
    side = frame.shape[0]
    even = cv2.createCLAHE(3.0, (64, 4))
    a, b = (even.apply(cv2.cvtColor(cv2.remap(frame[:, k * side:(k + 1) * side], *maps[n], cv2.INTER_LINEAR),
                                    cv2.COLOR_BGR2GRAY)) for n, k in enumerate(maps[2]))
    inner, points = len(a) // 6, []
    for k in range(PARTS):  # Each with its own: where something stands out little counts as much.
        left = k * BAND_WIDTH // PARTS
        part = np.ascontiguousarray(a[inner:-inner, left:left + BAND_WIDTH // PARTS])
        found = cv2.goodFeaturesToTrack(part, 1500 // PARTS, 0.01, 8)
        if found is not None:
            points.append(found + np.float32([left, inner]))
    if not points:
        return np.zeros((0, 3))
    points = np.concatenate(points)
    how = dict(winSize=(31, 31), maxLevel=3)
    there, found, _ = cv2.calcOpticalFlowPyrLK(a, b, points, None, **how)
    back, again, _ = cv2.calcOpticalFlowPyrLK(b, a, there, None, **how)
    good = (found.ravel() == 1) & (again.ravel() == 1) & (np.linalg.norm(back - points, axis=-1).ravel() < 0.5)
    part = points[:, 0, 0] * PARTS // BAND_WIDTH
    return np.column_stack([(there - points).reshape(-1, 2) * (2 * math.pi / BAND_WIDTH), part])[good]


def fit(path: Path) -> Rig:
    """The calibration under which the two pictures agree where they meet; ValueError when none does."""
    video, frames = Two(path), []
    try:
        count = video.get(cv2.CAP_PROP_FRAME_COUNT)
        for part in (0.1, 0.3, 0.5, 0.7, 0.9):
            if count > 10:
                video.set(cv2.CAP_PROP_POS_FRAMES, int(count * part))
            found, frame = video.retrieve() if video.grab() else (False, None)
            if found:
                frames.append(frame)
    finally:
        video.release()
    best, least, why = None, math.inf, "there is too little to see where its two lenses meet to check that they fit"
    if not frames:
        why = "its pictures cannot be read, or those of its two lenses differ in size"
    near_by = False
    for rig in calibration(path):
        for order in ((0, 1), (1, 0)) if frames else ():
            maps = [*(_band(frames[0].shape[0], n, rig) for n in range(2)), order]
            moved = [m for f in frames if len(m := _compared(f, maps)) >= ENOUGH]
            if not moved:
                continue
            # One that shows things all round, if there is one: elsewhere a tilted lens looks like a near thing.
            judged = [m for m in moved if len(np.unique(m[:, 2])) >= ROUND] or moved
            # The calmest one: while the camera turns fast the two lenses do not see the same moment.
            off = min(max(float(np.percentile(np.abs(m[:, 0]), 75)) / FITS,
                          float(np.percentile(m[:, 1], BEHIND_PART)) / BEHIND) for m in judged)
            near = float(np.median(np.concatenate(moved)[:, 1]))
            if off >= 1:
                why = why if near_by else "the pictures of its two lenses do not fit together where they meet"
            elif near >= NEAREST:
                near_by = True
                why = ("most of what is to see where its two lenses meet is too close to the camera"
                       + (f", within about {rig.apart / NEAREST:.1f} m" if rig.apart else ""))
            elif off < least:
                far = rig.apart / near if rig.apart and near > math.radians(0.1) else math.inf
                best, least = replace(rig, swapped=order == (1, 0), distance=far), off
        if best:
            return best  # An older way of saying the same is not better.
    raise ValueError(f"{path.name}: {why}. Please {EXPORT}")


class Pictures:
    """Panoramas from the frames of :class:`Two`."""

    def __init__(self, rig: Rig) -> None:
        self.rig, self.maps = rig, {}

    def look(self, frame: np.ndarray) -> np.ndarray:
        """What sharpness is judged on: the middle of both pictures, in colour or grey."""
        side, edge = frame.shape[0], frame.shape[0] // 4
        middle = np.hstack([frame[edge:-edge, k * side + edge:(k + 1) * side - edge] for k in range(2)])
        return middle if middle.ndim == 2 else cv2.cvtColor(middle, cv2.COLOR_BGR2GRAY)

    def _tables(self, side: int, lens: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(which columns, or for a level camera rows, of the panorama a lens sees, where each of their pixels is in
        its picture, and how much of it is used)."""
        wide, half = 2 * side, math.pi / 2
        most = 1.0 + 2 * FEATHER / math.pi  # Of half the sphere.
        if self.rig.level:
            count = math.ceil(side * most / 2)
            rows, columns = (0 if lens else side - count, count), (0, wide)
        else:
            count = 2 * math.ceil(side * most / 2)
            rows, columns = (0, side), ((1 + lens) * side - count // 2, count)

        def nodes(start: int, length: int) -> np.ndarray:
            """The middles of the squares of ``STEP`` pixels, and one more at either end."""
            return start + (np.arange(-1, -(-length // STEP) + 1) + 0.5) * STEP
        across, down = (nodes(*columns) / wide - 0.5) * 2 * math.pi, (nodes(*rows) / side - 0.5) * math.pi
        level = np.cos(down)[:, None]
        x, y, z = np.broadcast_arrays(np.sin(across) * level, np.sin(down)[:, None], np.cos(across) * level)
        d = np.stack([x, -z, y] if self.rig.level else [x, y, z], -1)
        where = [cv2.resize(m.astype(np.float32), None, fx=STEP, fy=STEP, interpolation=cv2.INTER_LINEAR)
                 [STEP:STEP + rows[1], STEP:STEP + columns[1]]
                 for m in self.rig.lenses[lens].project(self.rig.seen_from(lens, d), side)]
        first, count = rows if self.rig.level else columns
        seen = np.arange(first, first + count)
        if self.rig.level:
            away = np.abs((seen + 0.5) / side * math.pi - (1 - lens) * math.pi)
        else:
            away = np.abs((seen + 0.5) / wide * 2 * math.pi - (1 + lens) * math.pi)
        share = np.clip((half + FEATHER - away) / (2 * FEATHER), 0, 1).astype(np.float32)
        return (seen % (side if self.rig.level else wide), *cv2.convertMaps(*where, cv2.CV_16SC2), share)

    def written(self, frame: np.ndarray) -> np.ndarray:
        """What is written of a frame: its panorama."""
        return self.photo(frame)

    def photo(self, frame: np.ndarray) -> np.ndarray:
        side = frame.shape[0]
        if side not in self.maps:
            self.maps[side] = [self._tables(side, lens) for lens in range(2)]
        out = np.zeros((side, 2 * side, 3), np.uint8)
        for lens, (places, where, fine, share) in enumerate(self.maps[side]):
            k = lens ^ self.rig.swapped
            seen = cv2.remap(frame[:, k * side:(k + 1) * side], where, fine, cv2.INTER_CUBIC)
            for whole in (True, False):
                mine = (share == 1) == whole
                at, part = places[mine], seen[mine] if self.rig.level else seen[:, mine]
                if not whole:  # Both lenses add their share.
                    much = share[mine][:, None, None] if self.rig.level else share[mine][None, :, None]
                    part = np.round(part * much).astype(np.uint8)
                if self.rig.level:
                    out[at] = part if whole else cv2.add(out[at], part)
                else:
                    out[:, at] = part if whole else cv2.add(out[:, at], part)
        return out


# Rig frames (#56): a frame written as the camera recorded it, the two lens pictures side by side, with the rig that
# made them in RIG_FILE beside it. The survey stitches a panorama of each in memory, only to find features on; training
# takes each lens's own picture, a Mei camera at the lens's own place.
RIG_FILE = "rig.json"
LENS_NAMES = ("lens0", "lens1")


def rig_record(rig: Rig) -> dict:
    """What RIG_FILE holds."""
    return {"apart": rig.apart, "swapped": rig.swapped, "distance": rig.distance if math.isfinite(rig.distance) else None,
            "level": rig.level,
            "lenses": [{"focal": list(n.focal), "centre": list(n.centre), "side": n.side, "turn": n.turn.tolist(),
                        "xi": n.xi, "radial": list(n.radial), "tangential": list(n.tangential), "prism": list(n.prism)}
                       for n in rig.lenses]}


def rig_from(record: dict) -> Rig:
    lenses = tuple(Lens(tuple(n["focal"]), tuple(n["centre"]), float(n["side"]), np.array(n["turn"], np.float64),
                        float(n["xi"]), tuple(n["radial"]), tuple(n["tangential"]), tuple(n["prism"]))
                   for n in record["lenses"])
    distance = record.get("distance")
    return Rig((lenses[0], lenses[1]), float(record["apart"]), bool(record["swapped"]),
               math.inf if distance is None else float(distance), bool(record["level"]))


def save_rig(rig: Rig, folder: Path) -> None:
    import json
    (Path(folder) / RIG_FILE).write_text(json.dumps(rig_record(rig), indent=1), encoding="utf-8")


@lru_cache(maxsize=64)
def _rig_in(folder: Path, stamp: float) -> Rig | None:
    import json
    try:
        return rig_from(json.loads((folder / RIG_FILE).read_text(encoding="utf-8")))
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return None


def rig_of(path: Path) -> Rig | None:
    """The rig of a rig frame: the RIG_FILE in its folder; None for any other photo."""
    record = Path(path).parent / RIG_FILE
    try:
        stamp = record.stat().st_mtime
    except OSError:
        return None
    return _rig_in(record.parent, stamp)


def natively(rig: Rig) -> bool:
    """Whether training can draw its lenses through their own model: Mei's with up to five radial terms and p1 p2,
    nothing that grows the tangential terms and no thin prism (the X3's and A1's calibrations so far)."""
    return all(len(n.radial) <= 5 and not any(n.tangential[2:]) and not any(n.prism) for n in rig.lenses)


def lens_picture(frame: np.ndarray, rig: Rig, lens: int) -> np.ndarray:
    """The picture of one lens in a rig frame."""
    side, k = frame.shape[0], lens ^ rig.swapped
    return frame[:, k * side:(k + 1) * side]


def lens_params(rig: Rig, lens: int, side: int) -> list[float]:
    """A lens's MEI camera (fx fy cx cy xi k1..k5 p1 p2) for its picture at ``side`` pixels, whose pixels' corners are
    at whole numbers (the calibration's pixel centres are)."""
    n = rig.lenses[lens]
    scale = side / n.side
    return [n.focal[0] * scale, n.focal[1] * scale, (n.centre[0] + 0.5) * scale, (n.centre[1] + 0.5) * scale, n.xi,
            *(*n.radial, 0.0, 0.0, 0.0, 0.0, 0.0)[:5], *n.tangential[:2]]


def lens_down(rig: Rig) -> list[list[float]]:
    """Straight down below the camera (the panorama's y) in each lens's frame."""
    return [(lens_place(rig, n)[0] @ np.array([0.0, 1.0, 0.0])).tolist() for n in range(2)]


def lens_side(rig: Rig, side: int, focal: float) -> int:
    """Pixels of the lens pictures, at most their own ``side``, that are as sharp in the middle as a pinhole of
    ``focal`` pixels (a panorama's cube faces): there a Mei lens has ``fx / (1 + xi)`` pixels a radian."""
    sharpest = max(n.focal[0] * side / n.side / (1 + n.xi) for n in rig.lenses)
    return max(2, min(side, round(side * focal / sharpest)))


def frame_turn(rig: Rig) -> np.ndarray:
    """The turn from a stitched panorama's frame (x right, y down, z to its middle) to the camera's (z where the first
    lens looks)."""
    return np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]]) if rig.level else np.eye(3)


def lens_place(rig: Rig, lens: int, scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """(turn, centre) of a lens in the panorama's frame: a point p of that frame is ``turn @ (p - centre)`` in the
    lens's. ``scale``: the model's units per metre (0 where it has none: the lenses then sit at one place)."""
    a = frame_turn(rig)
    centre = a.T @ np.array([0.0, 0.0, (0.5 - lens) * rig.apart * scale])
    return rig.lenses[lens].turn @ a, centre


_stitchers: dict[tuple, Pictures] = {}


def panorama_picture(path: Path, picture: np.ndarray) -> np.ndarray:
    """``picture``, read from ``path``: a rig frame's panorama, stitched, else the picture as it is."""
    record = Path(path).parent / RIG_FILE
    rig = rig_of(path)
    if rig is None or picture.shape[1] != 2 * picture.shape[0]:
        return picture
    key = (str(record), record.stat().st_mtime)
    if key not in _stitchers:
        _stitchers.clear()
        _stitchers[key] = Pictures(rig)
    return _stitchers[key].photo(picture)


class Lenses(Pictures):
    """Rig frames (#56) from the frames of :class:`Two`: what the photos are chosen on is the panorama, what is written
    the two lens pictures as recorded."""

    def written(self, frame: np.ndarray) -> np.ndarray:
        return frame
