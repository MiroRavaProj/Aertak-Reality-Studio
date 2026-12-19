"""GoPro MAX 360° files (``.360``) as panoramas, without GoPro Player.

A ``.360`` holds two HEVC video tracks, together the six faces of a cube around the camera (an equi-angular cubemap:
on a face the pixels are spread evenly by angle, s = (4/π)·atan(u), not by distance). Each track is three square faces
side by side, as high as the track: the first holds left, front and right, the second down, back and up, each of those
turned a quarter turn. Down the middle of each track's two outer faces, where the camera's two lenses meet, is a strip
of overlap (32 pixels on a MAX): its first half is the one lens's picture going on past the seam, its second half the
other's before it. The strips are left out: the cube is the track with them cut away.

The layout (:data:`FACES`, :data:`SIZES`) is what others measured on real MAX files and agrees with FFmpeg's ``v360``
filter; it has not yet been checked here on a real file. So it is not trusted but looked at (:func:`check`): faces that
meet have to agree along their shared edge. A file whose faces do not (another layout, a newer camera) is refused with
the message of before, and which edge disagreed. Sizes that are not known are refused too: a MAX 2 at 8K may hold only
one lens's picture, repeated turned round for the other, and that agrees along every edge.

Frames are read with PyAV, the two tracks in step (:class:`Frames`); a frame is the two tracks one above the other,
the first on top. Sharpness and movement are judged on the four side faces as they are (:meth:`Pictures.look`), and
only the photos kept are turned into panoramas (:meth:`Pictures.photo`). The GPS of the file is not read yet."""
from __future__ import annotations

import collections
import itertools
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from engine.survey.frames import Frame, _Decoded, _sampling, devices

SUFFIX = ".360"
REFUSED = ("is a GoPro's own 360° file, which Aertak cannot read: export it as a 360° video (twice as wide as high) "
           "with GoPro Player, and add that")
# One track's (width, height): its face side is the height, and what is left over is the two strips.
SIZES = {(4096, 1344): "5.6K", (2272, 736): "3K"}
# (name, track, place in it once the strips are cut away, quarter turns (as np.rot90) that make it upright).
FACES = (("left", 0, 0, 0), ("front", 0, 1, 0), ("right", 0, 2, 0),
         ("down", 1, 0, 3), ("back", 1, 1, 1), ("up", 1, 2, 3))
# An upright face's right, down and the way it looks; x right, y down, z to the front, as the panoramas are.
# Down and up are seen with the front at their top and bottom.
UPRIGHT = {"left": ((0, 0, 1), (0, 1, 0), (-1, 0, 0)), "front": ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
           "right": ((0, 0, -1), (0, 1, 0), (1, 0, 0)), "back": ((-1, 0, 0), (0, 1, 0), (0, 0, -1)),
           "down": ((1, 0, 0), (0, 0, -1), (0, 1, 0)), "up": ((1, 0, 0), (0, 0, 1), (0, -1, 0))}
AROUND = ("left", "front", "right", "back")  # The side faces, as :meth:`Pictures.look` puts them.
PAD = 2  # Rows repeated above and below each track, so that a cubic tap does not read the other.
ROWS = 256  # Of the panorama, whose places are worked out at once.
INSIDE = (1.5, 4.5)  # Pixels from an edge where the two faces are compared, and within one.
LIMIT = 2.0  # How much more two faces may differ across their edge than each does over as many pixels within itself.
PLAIN = 3.0  # Grey levels: along an edge whose two sides vary less than this, nothing can be told.
ENOUGH = 3  # Edges between the two tracks that have to be seen.
TIMES = (0.1, 0.3, 0.5, 0.7, 0.9)  # Parts of the video whose frames are checked.


@dataclass(frozen=True)
class Face:
    name: str
    track: int
    column: int
    turns: int
    across: np.ndarray  # The directions that pixel columns and rows of the face as stored run along,
    along: np.ndarray
    normal: np.ndarray  # and the one it looks to.


@dataclass(frozen=True)
class Layout:
    """Where the six faces are in two tracks of ``width`` × ``height``."""
    width: int
    height: int
    side: int  # Of a face.
    strip: int
    faces: tuple[Face, ...]

    def face(self, name: str) -> Face:
        return next(f for f in self.faces if f.name == name)


def _stored(right: np.ndarray, down: np.ndarray, turns: int) -> tuple[np.ndarray, np.ndarray]:
    """The directions columns and rows run along in a face that np.rot90 turns upright by ``turns``."""
    return [(right, down), (-down, right), (-right, -down), (down, -right)][turns % 4]


def layout(width: int, height: int) -> Layout:
    """The layout of frames of ``width`` × ``height``, the two tracks one above the other; ValueError for a size that
    is not known."""
    if height % 2 or (width, height // 2) not in SIZES:
        raise ValueError(f"GoPro 360° frames of {width} × {height} are not known")
    side = height // 2
    faces = []
    for name, track, column, turns in FACES:
        right, down, normal = (np.array(v, np.float64) for v in UPRIGHT[name])
        faces.append(Face(name, track, column, turns, *_stored(right, down, turns), normal))
    return Layout(width, side, side, (width - 3 * side) // 2, tuple(faces))


def place(directions: np.ndarray, lay: Layout) -> tuple[np.ndarray, np.ndarray]:
    """Where directions (..., 3) are in the two tracks one above the other: (x, y), float32, pixel centres whole."""
    return _place(directions, lay)[:2]


def _place(directions: np.ndarray, lay: Layout) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """:func:`place`, and in which track."""
    d = directions.astype(np.float32)
    normals = np.float32([f.normal for f in lay.faces])
    which = np.argmax(d @ normals.T, axis=-1)
    side, half = lay.side, lay.side / 2
    x, y = (np.empty(d.shape[:-1], np.float32) for _ in range(2))
    for k, f in enumerate(lay.faces):
        mine = which == k
        if not mine.any():
            continue
        p = d[mine]
        ahead = p @ f.normal.astype(np.float32)
        s = np.arctan(p @ f.across.astype(np.float32) / ahead) * (4 / math.pi)  # Equi-angular.
        t = np.arctan(p @ f.along.astype(np.float32) / ahead) * (4 / math.pi)
        cube = f.column * side + np.clip((s + 1) * half - 0.5, -0.5, side - 0.5)
        x[mine] = cube + lay.strip * ((cube >= half - 0.5).astype(np.float32) + (cube >= 2 * side + half - 0.5))
        y[mine] = f.track * side + np.clip((t + 1) * half - 0.5, -0.5, side - 0.5)
    tracks = np.float32([f.track for f in lay.faces])[which]
    return x, y, tracks


def _cube(picture: np.ndarray, lay: Layout, track: int) -> np.ndarray:
    """A track's three faces, the strips cut away."""
    rows, half, s = picture[track * lay.side:(track + 1) * lay.side], lay.side // 2, lay.strip
    return np.hstack([rows[:, :half], rows[:, half + s:2 * lay.side + half + s], rows[:, 2 * lay.side + half + 2 * s:]])


def face(picture: np.ndarray, lay: Layout, name: str) -> np.ndarray:
    """One face of a frame, upright."""
    f = lay.face(name)
    if f.column == 1:  # Whole in the track, between the strips.
        start = lay.side + lay.strip
        part = picture[f.track * lay.side:(f.track + 1) * lay.side, start:start + lay.side]
    else:
        part = _cube(picture, lay, f.track)[:, f.column * lay.side:(f.column + 1) * lay.side]
    return np.rot90(part, f.turns) if f.turns else part


def _edges(lay: Layout) -> list[tuple[str, str, np.ndarray]]:
    """The cube's twelve edges: the two faces, and where each sees the points ``INSIDE`` from it (2, 2, n, 3)."""
    count = lay.side - lay.side // 8  # Not the corners, where three faces meet.
    along = np.tan(np.linspace(-1, 1, count) * math.pi / 4 * (count / lay.side))
    out = []
    for a, b in itertools.combinations(lay.faces, 2):
        if abs(float(a.normal @ b.normal)) > 0.5:
            continue  # The same or opposite: they do not meet.
        edge = np.cross(a.normal, b.normal)
        points = []
        for mine, other in ((a, b), (b, a)):
            near = [np.tan(math.pi / 4 * (1 - 2 * k / lay.side)) for k in INSIDE]
            points.append([mine.normal + c * other.normal + along[:, None] * edge for c in near])
        out.append((a.name, b.name, np.array(points)))
    return out


def edges(grey: np.ndarray, lay: Layout, maps: list | None = None) -> dict[str, float]:
    """For each edge where two faces meet, ``a/b``: how much more they differ across it than each does within itself
    (about 1 where they meet as they should); NaN where too little is to see."""
    maps = maps or [(a, b, *place(p, lay)) for a, b, p in _edges(lay)]
    out = {}
    for a, b, x, y in maps:
        values = cv2.remap(grey, x.reshape(4, -1), y.reshape(4, -1), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        (a0, a1), (b0, b1) = values.astype(np.float32).reshape(2, 2, -1)
        across = float(np.mean(np.abs(a0 - b0)))
        within = float(np.mean(np.abs(a0 - a1)) + np.mean(np.abs(b0 - b1))) / 2
        plain = max(float(a0.std()), float(b0.std())) < PLAIN
        out[f"{a}/{b}"] = math.nan if plain else across / max(within, 0.5)
    return out


def agree(pictures: list[np.ndarray], lay: Layout) -> str:
    """"" when the faces of these grey frames meet as the layout says, otherwise what does not."""
    maps = [(a, b, *place(p, lay)) for a, b, p in _edges(lay)]
    seen: dict[str, list[float]] = collections.defaultdict(list)
    for grey in pictures:
        for name, ratio in edges(grey, lay, maps).items():
            if math.isfinite(ratio):
                seen[name].append(ratio)
    judged = {name: float(np.median(r)) for name, r in seen.items() if r}
    tracks = {f.name: f.track for f in lay.faces}
    between = [n for n in judged if len({tracks[f] for f in n.split("/")}) == 2]
    if len(between) < ENOUGH:
        return "there is too little to see where its faces meet to check that they fit"
    worst = max(judged, key=judged.get)
    if judged[worst] > LIMIT:
        a, b = worst.split("/")
        return f"its {a} and {b} faces do not agree where they meet ({judged[worst]:.1f} times more apart than within)"
    return ""


class _Pair(Frame):
    """A frame of both tracks, the first above the second."""

    def __init__(self, first, second, time: float) -> None:
        self.parts, self.time = (_Decoded(first, time, 0), _Decoded(second, time, 0)), time
        self._luma = None

    def luma(self) -> np.ndarray:
        if self._luma is None:
            self._luma = np.vstack([p.luma() for p in self.parts])
        return self._luma

    def colour(self) -> np.ndarray:
        return np.vstack([p.colour() for p in self.parts])


class Frames:
    """The frames of a ``.360`` from ``start`` seconds on, its two video tracks decoded in step, with PyAV.
    ``hardware``: try the graphics card's decoder."""

    def __init__(self, path: Path, threads: int = 0, hardware: bool = True) -> None:
        import av
        self.path, self.threads = Path(path), threads
        self.decoder = ""  # The graphics card's decoder used, or "" for the processor.
        self.turns = 0
        self.box = None
        for device in (devices() if hardware else ()) + ("",):
            try:
                self._open(device)
                return
            except (av.FFmpegError, OSError, ValueError):
                self.close()
                if not device:
                    raise

    def _open(self, device: str) -> None:
        import av
        from av.codec.hwaccel import HWAccel
        how = {"hwaccel": HWAccel(device_type=device, allow_software_fallback=True)} if device else {}
        self.box = av.open(str(self.path), **how)
        self.streams = sorted(self.box.streams.video, key=lambda s: s.index)
        if len(self.streams) != 2:
            raise ValueError(f"{self.path.name} holds {len(self.streams)} videos, not the two of a GoPro 360° file")
        for stream in self.streams:
            if not device:
                stream.thread_type, stream.thread_count = "AUTO", max(1, self.threads // 2) if self.threads else 0
        self.bases = [s.time_base for s in self.streams]
        self.zeros = [s.start_time or 0 for s in self.streams]
        rate = self.streams[0].average_rate or self.streams[0].guessed_rate or 30
        self.late = 0.5 / float(rate)  # Two frames further apart than this are not one moment.
        first = next(self._pairs(self.box.demux(*self.streams)), None)
        if first is None:
            raise ValueError(f"{self.path.name} cannot be read as a video")
        if device and not all(s.codec_context.is_hwaccel for s in self.streams):
            raise ValueError(f"{device} does not decode {self.path.name}")
        if first.parts[0].frame.width != first.parts[1].frame.width:
            raise ValueError(f"the two videos of {self.path.name} differ in size")
        self.decoder = device
        self.sampling = _sampling(first.parts[0].frame.format.name)
        self.size = (first.parts[0].frame.width, 2 * first.parts[0].frame.height)
        self._rewind()

    def _rewind(self) -> None:
        self.box.seek(self.zeros[0], stream=self.streams[0])

    def _time(self, k: int, frame) -> float | None:
        at = frame.pts if frame.pts is not None else frame.best_effort_timestamp
        return None if at is None else float((at - self.zeros[k]) * self.bases[k])

    def _pairs(self, packets) -> Iterator[_Pair]:
        """The frames of both tracks that show the same moment; one without the other's is left out."""
        waiting = (collections.deque(), collections.deque())
        for packet in packets:
            k = 0 if packet.stream.index == self.streams[0].index else 1
            for frame in packet.decode():
                at = self._time(k, frame)
                if at is not None:
                    waiting[k].append((at, frame))
            while waiting[0] and waiting[1]:
                (a, first), (b, second) = waiting[0][0], waiting[1][0]
                if abs(a - b) <= self.late:
                    waiting[0].popleft()
                    waiting[1].popleft()
                    yield _Pair(first, second, a)
                else:
                    waiting[0 if a < b else 1].popleft()

    def read(self, start: float = 0.0) -> Iterator[Frame]:
        if start > 0:
            self.box.seek(self.zeros[0] + int(max(0.0, start - 1.0) / self.bases[0]), stream=self.streams[0])
        frames = self._pairs(self.box.demux(*self.streams))
        if start > 0:
            first = next(frames, None)
            if first is None or first.time > start:
                self._rewind()  # It cannot jump there: read up to it.
                frames = self._pairs(self.box.demux(*self.streams))
            else:
                frames = itertools.chain([first], frames)
        for frame in frames:
            if frame.time >= start:
                yield frame

    def near(self, at: float) -> Frame | None:
        """The key frame at or before ``at`` seconds: one frame of each track decoded, not all those up to it."""
        self.box.seek(self.zeros[0] + int(max(0.0, at) / self.bases[0]), stream=self.streams[0])
        return next(self._pairs(self.box.demux(*self.streams)), None)

    def length(self) -> float:
        """Seconds, or 0 when the file does not say."""
        stream = self.streams[0]
        if stream.duration:
            return float(stream.duration * stream.time_base)
        return float(self.box.duration / 1e6) if self.box.duration else 0.0

    def close(self) -> None:
        if self.box is not None:
            self.box.close()
            self.box = None


def check(path: Path, hardware: bool = True) -> None:
    """ValueError when the faces of a few frames do not meet as :data:`FACES` says, or the file is not one known."""
    path = Path(path)
    try:
        video = Frames(path, 1, hardware)
    except Exception as error:
        raise ValueError(f"{path.name} {REFUSED} ({error})") from error
    try:
        try:
            lay = layout(*video.size)
        except ValueError as error:
            raise ValueError(f"{path.name} {REFUSED} ({error})") from None
        length, pictures = video.length(), []
        for part in TIMES:
            frame = video.near(length * part)
            if frame is not None:
                pictures.append(frame.luma())
    finally:
        video.close()
    why = agree(pictures, lay) if pictures else "its pictures cannot be read"
    if why:
        raise ValueError(f"{path.name} {REFUSED} ({why})")


class Pictures:
    """Panoramas from the frames of :class:`Frames`, ``width`` wide (0: four faces, as sharp as the cube)."""

    def __init__(self, lay: Layout, width: int = 0) -> None:
        self.layout, self.width = lay, width or 4 * lay.side
        self.maps = None

    def look(self, frame: np.ndarray) -> np.ndarray:
        """What sharpness is judged on: the four side faces side by side, grey, as they are."""
        sides = np.hstack([_cube(frame, self.layout, 0), face(frame, self.layout, "back")])  # As AROUND.
        return sides if sides.ndim == 2 else cv2.cvtColor(sides, cv2.COLOR_BGR2GRAY)

    def where(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Where each pixel of the panorama is in a frame, x and y, and in which track."""
        wide, high = self.width, self.width // 2
        across = ((np.arange(wide, dtype=np.float32) + 0.5) / wide - 0.5) * np.float32(2 * math.pi)
        x, y, tracks = (np.empty((high, wide), np.float32) for _ in range(3))
        for top in range(0, high, ROWS):
            down = ((np.arange(top, min(high, top + ROWS), dtype=np.float32) + 0.5) / high - 0.5) * np.float32(math.pi)
            level = np.cos(down)[:, None]
            d = np.stack(np.broadcast_arrays(np.sin(across) * level, np.sin(down)[:, None], np.cos(across) * level), -1)
            rows = slice(top, top + len(down))
            x[rows], y[rows], tracks[rows] = _place(d, self.layout)
        return x, y, tracks

    def photo(self, frame: np.ndarray) -> np.ndarray:
        lay = self.layout
        if frame.shape[:2] != (2 * lay.side, lay.width):
            raise ValueError(f"a frame of {frame.shape[1]} × {frame.shape[0]} is not one of this layout")
        if self.maps is None:
            x, y, tracks = self.where()
            y += PAD + tracks * (2 * PAD)  # Into the padded tracks.
            self.maps = cv2.convertMaps(x, y, cv2.CV_16SC2)
        side, tall = lay.side, lay.side + 2 * PAD
        padded = np.empty((2 * tall, *frame.shape[1:]), frame.dtype)
        for k in range(2):
            track, at = frame[k * side:(k + 1) * side], k * tall
            padded[at + PAD:at + PAD + side] = track
            padded[at:at + PAD] = track[:1]
            padded[at + PAD + side:at + tall] = track[-1:]
        return cv2.remap(padded, *self.maps, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
