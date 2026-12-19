"""360° videos (equirectangular, twice as wide as high): how they are known, and how their frames are judged.

A file says that it is 360° with Google's spherical video boxes (``sv3d``, or the older ``uuid``); Insta360
Studio writes both. One that says nothing is taken for 360° when its frames are whole spheres, as photos are.

Sharpness is judged around the horizon: at the poles the picture is stretched, and below is whoever holds the
camera. The movement is how far directions changed besides the camera's own turning (:func:`travelled`): a
360° camera that turns on the spot sees nothing new."""
from __future__ import annotations

import math
import re
import struct
from pathlib import Path
from typing import BinaryIO, Iterator

import cv2
import numpy as np

SMALL = (768, 384)  # The size the movement is measured at.
LOOK_WIDTH = 5120  # Sharpness is judged at: a quarter of it is about a training picture.
LEVEL = 40.0  # Degrees above and below the horizon that are looked at.
STILL = math.radians(0.15)  # Less movement than this from one picture to the next is taken for none.
DARK = 24  # A row without a pixel brighter than this is taken for a black bar.
_DEEPEST = 16  # Boxes inside each other; those that matter are nine deep.
_UUID = bytes.fromhex("ffcc8263f8554a938814587a02521fdd")
_INSIDE = {b"moov": 0, b"trak": 0, b"mdia": 0, b"minf": 0, b"stbl": 0, b"stsd": 8, b"sv3d": 0, b"proj": 0}
_PICTURES = (b"avc1", b"avc3", b"hvc1", b"hev1", b"dvh1", b"dvhe", b"av01", b"vp09", b"mp4v", b"apcn", b"apch",
             b"apcs", b"apco", b"ap4h", b"ap4x")


def boxes(file: BinaryIO, start: int, end: int, deep: int = 0) -> Iterator[tuple[bytes, int, int, int]]:
    """(kind, where it starts, where its content starts, its end) of the MP4 boxes there, those that matter also
    from inside others."""
    while start + 8 <= end:
        file.seek(start)
        head = file.read(16)
        if len(head) < 8:
            return
        size, kind = struct.unpack(">I4s", head[:8])
        inside = start + 8
        if size == 1 and len(head) == 16:
            size, inside = struct.unpack(">Q", head[8:])[0], start + 16
        stop = start + size if size else end
        if stop < inside or stop > end:
            return
        yield kind, start, inside, stop
        skip = 78 if kind in _PICTURES else _INSIDE.get(kind)
        if skip is not None and deep < _DEEPEST:
            yield from boxes(file, inside + skip, stop, deep + 1)
        start = stop


def said(path: Path) -> str:
    """What the file says of its picture: ``360``, ``3d`` (one for each eye), ``other`` (a part of the sphere, or
    another layout than equirectangular), or "" when it says nothing."""
    found, stereo = "", False
    try:
        with Path(path).open("rb") as file:
            file.seek(0, 2)
            size = file.tell()
            file.seek(4)
            if file.read(4) != b"ftyp":
                return ""
            for kind, _, inside, stop in boxes(file, 0, size):
                if kind not in (b"st3d", b"equi", b"cbmp", b"mshp", b"uuid") or stop - inside > 1 << 20:
                    continue
                file.seek(inside)
                data = file.read(stop - inside)
                if kind == b"st3d":
                    stereo = stereo or data[4:5] not in (b"", b"\0")
                elif kind == b"equi":
                    found = "other" if any(data[4:20]) else "360"
                elif kind in (b"cbmp", b"mshp"):
                    found = "other"
                elif data[:16] == _UUID:
                    text = {k.decode(): v.strip().decode("ascii", "replace").lower() for k, v in
                            re.findall(rb"<GSpherical:(\w+)>([^<]*)<", data)}
                    stereo = stereo or text.get("StereoMode", "mono") not in ("", "mono")
                    if not found and text.get("Spherical") == "true":
                        whole = (text.get("ProjectionType", "equirectangular") == "equirectangular"
                                 and text.get("CroppedAreaImageWidthPixels") == text.get("FullPanoWidthPixels")
                                 and text.get("CroppedAreaImageHeightPixels") == text.get("FullPanoHeightPixels"))
                        found = "360" if whole else "other"
    except OSError:
        return ""
    return "3d" if found and stereo else found


def double(width: int, height: int) -> bool:
    return abs(width - 2 * height) <= 2


def barred(grey: np.ndarray) -> bool:
    """Whether a small grey picture has black bars above and below, as a wide film in a 2:1 video does: to
    :func:`engine.sfm.cube.wraps` they look like poles. So does a picture that is all black."""
    edge = max(1, len(grey) // 40)
    return max(grey[:edge].max(), grey[-edge:].max()) < DARK


def is_360(path: Path, video: cv2.VideoCapture, width: int, height: int, frames: float) -> bool:
    """Whether the frames of the open ``video`` are whole spheres; ValueError for 360° videos of a kind that cannot be
    used."""
    from engine.sfm import cube
    kind = said(path)
    if kind == "3d":
        raise ValueError(f"{path.name} is a 3D video, with a picture for each eye: export it as an ordinary (2D) 360° "
                         "video")
    if kind == "other" or (kind == "360" and not double(width, height)):
        raise ValueError(f"{path.name} does not show the whole sphere, or not as a picture twice as wide as high: "
                         "export it as a 360° video of 2:1")
    if kind or not double(width, height):
        return bool(kind)
    votes = []
    for part in (0.1, 0.5, 0.9):
        if math.isfinite(frames) and frames > 1:
            video.set(cv2.CAP_PROP_POS_FRAMES, int(frames * part))
        found, picture = video.read()
        if found:
            grey = cv2.cvtColor(cv2.resize(picture, (width // 8, height // 8), interpolation=cv2.INTER_AREA),
                                cv2.COLOR_BGR2GRAY)
            votes.append(not barred(grey) and cube.wraps(grey))
    return bool(sum(votes) * 2 > len(votes))


def marked(jpeg: bytes, width: int, height: int) -> bytes:
    """The JPEG, saying that it is a whole 360° panorama (GPano)."""
    sizes = "".join(f' GPano:{name}="{value}"' for name, value in (
        ("FullPanoWidthPixels", width), ("FullPanoHeightPixels", height), ("CroppedAreaImageWidthPixels", width),
        ("CroppedAreaImageHeightPixels", height), ("CroppedAreaLeftPixels", 0), ("CroppedAreaTopPixels", 0)))
    xmp = ('http://ns.adobe.com/xap/1.0/\0<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf='
           '"http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" xmlns:GPano='
           '"http://ns.google.com/photos/1.0/panorama/" GPano:ProjectionType="equirectangular"'
           f'{sizes}/></rdf:RDF></x:xmpmeta>').encode()
    at = 2  # After the start of the picture, and its JFIF header, which has to be first.
    if jpeg[2:4] == b"\xff\xe0":
        at = 4 + struct.unpack(">H", jpeg[4:6])[0]
    return jpeg[:at] + b"\xff\xe1" + struct.pack(">H", len(xmp) + 2) + xmp + jpeg[at:]


def around_the_horizon(picture: np.ndarray) -> np.ndarray:
    """The part of a panorama (in colour, or grey) that sharpness is judged on, grey."""
    high, wide = picture.shape[:2]
    edge = round(high * (0.5 - LEVEL / 180.0))
    part = picture[edge:high - edge]
    if wide > LOOK_WIDTH:
        part = cv2.resize(part, (LOOK_WIDTH, round(len(part) * LOOK_WIDTH / wide)), interpolation=cv2.INTER_AREA)
    return part if part.ndim == 2 else cv2.cvtColor(part, cv2.COLOR_BGR2GRAY)


def small(panorama: np.ndarray) -> np.ndarray:
    """The small grey copy of a panorama, in colour or grey, that the movement is measured on."""
    shrunk = cv2.resize(panorama, SMALL, interpolation=cv2.INTER_AREA)
    return shrunk if shrunk.ndim == 2 else cv2.cvtColor(shrunk, cv2.COLOR_BGR2GRAY)


def horizon(small_copy: np.ndarray) -> np.ndarray:
    """The band of a small copy around the horizon: the poles and whoever holds the camera stay the same."""
    edge = round(SMALL[1] * (0.5 - LEVEL / 180.0))
    return small_copy[edge:-edge]


def _directions(points: np.ndarray) -> np.ndarray:
    """Unit directions of points of a small copy (x right, y down, z to the picture's middle)."""
    across = ((points[:, 0] + 0.5) / SMALL[0] - 0.5) * 2 * math.pi
    down = ((points[:, 1] + 0.5) / SMALL[1] - 0.5) * math.pi
    return np.stack([np.sin(across) * np.cos(down), np.sin(down), np.cos(across) * np.cos(down)], 1)


def _points(directions: np.ndarray) -> np.ndarray:
    x, y, z = directions.T
    return np.stack([(np.arctan2(x, z) / (2 * math.pi) + 0.5) * SMALL[0] - 0.5,
                     (np.arctan2(y, np.hypot(x, z)) / math.pi + 0.5) * SMALL[1] - 0.5], 1)


def travelled(before: np.ndarray, after: np.ndarray, turned: np.ndarray | None = None) -> tuple[float, np.ndarray]:
    """(how far the things around moved between two small copies, in radians, once the camera's own turning is taken
    out; that turning). Infinite when they show too little in common to tell. ``turned``: about how it turned."""
    pad = SMALL[0] // 4  # The left and right edge are the same place.
    turned = np.eye(3) if turned is None else turned
    before, after = (cv2.copyMakeBorder(p, 0, 0, pad, pad, cv2.BORDER_WRAP) for p in (before, after))
    look = np.zeros_like(before)
    edge = round(SMALL[1] * (0.5 - LEVEL / 180.0))
    look[edge:-edge, pad:-pad] = 255
    points = cv2.goodFeaturesToTrack(before, 400, 0.005, 10, mask=look)
    if points is None or len(points) < 24:
        return math.inf, turned
    shift = np.float32([pad, 0])
    guess = (_points(_directions(points.reshape(-1, 2) - shift) @ turned) + shift).astype(np.float32).reshape(-1, 1, 2)
    how = dict(winSize=(21, 21), maxLevel=3, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    there, found, _ = cv2.calcOpticalFlowPyrLK(before, after, points, guess, **how)
    back, again, _ = cv2.calcOpticalFlowPyrLK(after, before, there, points.copy(), **how)
    good = (found.ravel() == 1) & (again.ravel() == 1) & (np.linalg.norm(back - points, axis=-1).ravel() < 0.5)
    if good.sum() < 24:
        return math.inf, turned
    a, b = (_directions((p.reshape(-1, 2) - shift)[good]) for p in (points, there))
    weight = np.ones(len(a))
    for _ in range(10):  # The turn that leaves the least, whatever some of them do.
        u, _, vt = np.linalg.svd((a * weight[:, None]).T @ b)
        turn = u @ np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))]) @ vt
        left = np.linalg.norm(b - a @ turn, axis=1)
        weight = 1.0 / np.maximum(left, 1e-3)
    moved = float(np.median(left))
    return (moved if moved > STILL else 0.0), turn


def _spun(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """About how far an upright camera turned: how far the horizon moved along."""
    edge = round(SMALL[1] * (0.5 - LEVEL / 180.0))
    (x, _), _ = cv2.phaseCorrelate(np.float32(before[edge:-edge]), np.float32(after[edge:-edge]))
    return cv2.Rodrigues(np.array([0.0, -x / SMALL[0] * 2 * math.pi, 0.0]))[0]


def follow(small: list[np.ndarray]):
    """``far(a, b)``: how far the things around moved from one of the small copies to a later one."""
    travel = Travel()
    for picture in small:
        travel.add(picture)
    return travel.far


def turned(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """How the camera turned from one small copy to the next."""
    return travelled(before, after, _spun(before, after))[1]


class Travel:
    """How far the things around moved from one small copy to a later one, with the camera's turning between them
    taken out. ``turns[k]``: from the one before to the k-th. ``known``: distances already measured, by the times of
    the two."""

    def __init__(self) -> None:
        self.small: list[np.ndarray | None] = []
        self.times: list[float] = []
        self.turns: list[np.ndarray] = []
        self.known: dict[tuple[float, float], float] = {}
        self._from, self._to, self._turned = -1, -1, np.eye(3)

    def add(self, picture: np.ndarray | None, turn: np.ndarray | None = None, time: float | None = None) -> None:
        if turn is None:
            turn = turned(self.small[-1], picture) if self.small else np.eye(3)
        self.small.append(picture)
        self.turns.append(turn)
        self.times.append(len(self.times) if time is None else time)

    def far(self, a: int, b: int) -> float:
        if self._from != a or self._to > b:
            self._from, self._to, self._turned = a, a, np.eye(3)
        while self._to < b:
            self._to += 1
            self._turned = self._turned @ self.turns[self._to]
        key = (self.times[a], self.times[b])
        if key not in self.known:
            self.known[key] = travelled(self.small[a], self.small[b], self._turned)[0]
        return self.known[key]


class Panoramas:
    """How the frames of a stitched video become photos; :class:`engine.survey.insta360.Pictures` is the same for two
    lenses."""

    def look(self, frame: np.ndarray) -> np.ndarray:
        return around_the_horizon(frame)

    def photo(self, frame: np.ndarray) -> np.ndarray:
        return frame
