# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""360° panoramas as the six faces of a cube.

A panorama stays one photo with one pose; each of its features also says which face it lies on.
A point x in the panorama's frame (x right, y down, z to the picture's middle) is
``ROTATIONS[face] @ x`` on a face, an ordinary pinhole camera of 90 degrees without distortion.
The front face's rotation is the identity, so a photo that is no panorama is all "front" and
goes through the same code (``shaders/sfm/camera.slang`` holds the same table).

Features are found on a sheet: the faces, three by two, each with a margin so that nothing is lost
at the edges. A keypoint belongs to the face its direction falls on, so none is there twice."""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

FACES = ("front", "right", "back", "left", "up", "down")
ROTATIONS = np.array([
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    [[0, 0, -1], [0, 1, 0], [1, 0, 0]],
    [[-1, 0, 0], [0, 1, 0], [0, 0, -1]],
    [[0, 0, 1], [0, 1, 0], [-1, 0, 0]],
    [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
    [[1, 0, 0], [0, 0, -1], [0, 1, 0]]], dtype=np.float64)
CUBE = 1000  # The camera model of a panorama in our own files: a face's OPENCV parameters.
COLUMNS, ROWS = 3, 2
MAX_FACE = 2000  # Pixels of a face on the sheet: the size ordinary photos' features are found at.
MARGIN = 1 / 16  # Of a face, around it.
MAX_SIDE = 32000  # OpenCV's remap takes no larger picture.
SUFFIX = ".360"
BELOW_FILE = "panoramas.json"  # Beside the training pictures: the part below that they leave out.
_FACE = re.compile(r"^(?P<photo>.+\.360\.[^/.]+)/(?:s(?P<set>[1-9][0-9]*)/)?(?P<face>" + "|".join(FACES) + r")\.jpg$")


def _turned() -> np.ndarray:
    """The turn of the second face set: its corners at the middles of the first one's faces (45 degrees about the
    vertical, then the cube's corner angle, 35.26 degrees, about the horizontal), so that no direction is near a
    face's edge in both."""
    c, d = math.cos(math.radians(45.0)), math.sin(math.radians(45.0))
    about_vertical = np.array([[c, 0, -d], [0, 1, 0], [d, 0, c]])
    up = math.atan(1 / math.sqrt(2))
    c, d = math.cos(up), math.sin(up)
    return np.array([[1, 0, 0], [0, c, -d], [0, d, c]]) @ about_vertical


MAX_SETS = 2
_TURNS = np.concatenate([ROTATIONS, ROTATIONS @ _turned()])


def turns(sets: int = 1) -> np.ndarray:
    """(6 * sets, 3, 3): a point x in the panorama's frame is ``turns(sets)[face] @ x`` on that face; face
    ``k + 6 * s`` is face ``k`` of set ``s``, and the first six are :data:`ROTATIONS`."""
    if not 1 <= sets <= MAX_SETS:
        raise ValueError(f"{sets} face sets: there are 1 or {MAX_SETS}")
    return _TURNS[:6 * sets].copy()


def photo_name(name: str) -> str:
    """The working name of a panorama: ``a/b.jpg`` is ``a/b.360.jpg``, so that nothing kept for it
    is mistaken for the same file taken as an ordinary photo."""
    stem, dot, suffix = name.rpartition(".")
    return f"{stem}{SUFFIX}{dot}{suffix}"


def original_name(name: str) -> str:
    """A photo's name without what :func:`photo_name` added."""
    stem, dot, suffix = name.rpartition(".")
    return f"{stem[:-len(SUFFIX)]}{dot}{suffix}" if stem.endswith(SUFFIX) else name


def face_name(name: str, face: int) -> str:
    """The training picture of one face of the panorama ``name``: face ``k + 6 * s`` of :func:`turns` is
    ``name/front.jpg`` and so on for set 0, ``name/s1/front.jpg`` for set 1."""
    s, k = divmod(face, len(FACES))
    return f"{name}/{FACES[k]}.jpg" if s == 0 else f"{name}/s{s}/{FACES[k]}.jpg"


def split_name(name: str) -> tuple[str, int | None]:
    """(photo, face) of a training picture, the face as :func:`face_name` numbers it; None for an ordinary photo."""
    found = _FACE.match(name)
    if not found:
        return name, None
    return found["photo"], FACES.index(found["face"]) + len(FACES) * int(found["set"] or 0)


def photo_groups(names) -> list[list[int]]:
    """The indices of the pictures of each photo, photos in the order they first appear."""
    groups: dict[str, list[int]] = {}
    for k, name in enumerate(names):
        groups.setdefault(split_name(name)[0], []).append(k)
    return list(groups.values())


def face_size(width: int, most: int) -> int:
    """Pixels of a 90 degree face as sharp as a panorama ``width`` pixels wide, at most ``most``."""
    return max(2, 2 * int(min(width / (2 * math.pi), most / 2)))


def sheet_tile(width: int) -> tuple[int, float]:
    """(pixels of a tile of the sheet, focal length) for a panorama ``width`` pixels wide."""
    size = face_size(width, MAX_FACE)
    return size + 2 * max(1, round(MARGIN * size)), size / 2.0


def focal_of(tile: int) -> float:
    """The focal length that :func:`sheet_tile` gives a tile of this size."""
    half = max(1, int(tile / (2 + 4 * MARGIN)) - 2)
    while 2 * half + 2 * max(1, round(MARGIN * 2 * half)) < tile:
        half += 1
    return float(half)


def camera_params(tile: int) -> np.ndarray:
    """A tile's OPENCV parameters."""
    focal = focal_of(tile)
    return np.array([focal, focal, tile / 2, tile / 2, 0, 0, 0, 0], np.float64)


def tile_corner(face: int, tile: int) -> tuple[int, int]:
    return face % COLUMNS * tile, face // COLUMNS * tile


def tiles(sheet: np.ndarray) -> list[np.ndarray]:
    """The six faces of a sheet, with their margins."""
    t = sheet.shape[0] // ROWS
    return [sheet[y:y + t, x:x + t] for x, y in (tile_corner(k, t) for k in range(6))]


def from_sheet(xy: np.ndarray, tile: int) -> tuple[np.ndarray, np.ndarray]:
    """(pixels in their tile, face) of points of a sheet."""
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    at = np.clip((xy // tile).astype(np.int64), 0, (COLUMNS - 1, ROWS - 1))
    return xy - at * tile, at[:, 0] + COLUMNS * at[:, 1]


def rays(local: np.ndarray, face: np.ndarray, tile: int, focal: float) -> np.ndarray:
    """Unit directions, in the panorama's frame, of pixels of tiles."""
    d = np.column_stack([(local - tile / 2) / focal, np.ones(len(local))])
    d = np.einsum("nji,nj->ni", ROTATIONS[face], d)
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def face_of(directions: np.ndarray) -> np.ndarray:
    """The face each direction of the panorama's frame falls on."""
    return np.argmax(directions @ ROTATIONS[:, 2].T, axis=1)


def hidden_below(tile: int, focal: float, degrees: float, sets: int = 1) -> np.ndarray | None:
    """(6 * sets, tile, tile): the pixels within ``degrees`` of straight down; None when there are none."""
    if degrees <= 0:
        return None
    at = (np.arange(tile) + 0.5 - tile / 2) / focal
    x, y = np.meshgrid(at, at)
    down = np.einsum("kj,jhw->khw", turns(sets)[:, :, 1], np.stack([x, y, np.ones_like(x)]))
    return down >= math.cos(math.radians(degrees)) * np.sqrt(x * x + y * y + 1)


@lru_cache(maxsize=4)
def hidden_in(image_dir: Path, size: int) -> np.ndarray | None:
    """What the faces in ``image_dir``, trained at this size, leave out below, for every face of
    :func:`turns` (``MAX_SETS``); None for nothing."""
    try:
        degrees = float(json.loads((Path(image_dir) / BELOW_FILE).read_text())["hide_below"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return hidden_below(size, size / 2, degrees, MAX_SETS)


def looking_down(rotations: np.ndarray) -> np.ndarray:
    """The panoramas' rotations as if each were a photo taken straight down: what levels a survey
    and finds the ground reads a photo's direction, and a panorama has none."""
    r = np.asarray(rotations)
    return np.stack([r[..., 0, :], -r[..., 2, :], r[..., 1, :]], axis=-2)


_GPANO = {key: re.compile(rb"GPano:" + key.encode() + rb"""\s*(?:=\s*["']|>)\s*([^"'<]+)""") for key in (
    "ProjectionType", "FullPanoWidthPixels", "FullPanoHeightPixels", "CroppedAreaImageWidthPixels",
    "CroppedAreaImageHeightPixels", "CroppedAreaLeftPixels", "CroppedAreaTopPixels")}
BLACK = 6  # A row of a panorama no brighter than this, at its top or bottom, is no picture (#57).
LEAST_COVER = 0.25  # Of the sphere's height: a part-sphere panorama that shows less is left out.


@dataclass(frozen=True)
class Place:
    """Where a panorama's picture lies on the whole sphere, in its own pixels: the sphere is ``wide`` x ``high``
    (twice as wide as high) and the picture shows ``box`` (left, top, right, bottom) of it. A panorama that
    shows the whole sphere has the box (0, 0, wide, high)."""
    wide: int
    high: int
    box: tuple[int, int, int, int]

    @property
    def whole(self) -> bool:
        return self.box == (0, 0, self.wide, self.high)

    @property
    def share(self) -> float:
        """The share of the sphere's height that the picture shows."""
        return (self.box[3] - self.box[1]) / self.high


def gpano(head: bytes) -> dict[str, str]:
    """The GPano numbers of a file's first bytes."""
    return {k: m[1].strip().decode("ascii", "replace") for k, rx in _GPANO.items() if (m := rx.search(head))}


def place_of(head: bytes, width: int, height: int) -> Place | None:
    """Where a picture of ``width`` x ``height`` lies on the sphere, by its GPano block; None when it has none,
    or says nothing that can be used."""
    found = gpano(head)
    if found.get("ProjectionType", "").lower() != "equirectangular":
        return None
    try:
        full_w, full_h = float(found["FullPanoWidthPixels"]), float(found["FullPanoHeightPixels"])
        crop_w = float(found.get("CroppedAreaImageWidthPixels", full_w))
        crop_h = float(found.get("CroppedAreaImageHeightPixels", full_h))
        left, top = float(found.get("CroppedAreaLeftPixels", 0)), float(found.get("CroppedAreaTopPixels", 0))
    except (KeyError, ValueError):
        return None
    if min(full_w, full_h, crop_w, crop_h) <= 0:
        return None
    wide = round(full_w * width / crop_w)  # At the picture's own sharpness: it may have been made smaller since.
    high = wide // 2  # Twice as wide as high, whatever the block says of the height: its numbers are shares of it.
    if crop_w >= 0.99 * full_w and crop_h >= 0.99 * full_h:
        return Place(wide, high, (0, 0, wide, high))
    box = (round(left / full_w * wide), round(top / full_h * high),
           round((left + crop_w) / full_w * wide), round((top + crop_h) / full_h * high))
    box = (max(0, box[0]), max(0, box[1]), min(wide, box[2]), min(high, box[3]))
    return Place(wide, high, box) if box[2] > box[0] and box[3] > box[1] else None


def black_rows(grey: np.ndarray) -> tuple[int, int]:
    """(rows at the top, rows at the bottom) of a grey picture that are black from edge to edge."""
    dark = grey.max(axis=1) <= BLACK
    if dark.all():
        return len(dark), len(dark)
    return int(np.argmin(dark)), int(np.argmin(dark[::-1]))


@lru_cache(maxsize=4096)
def _place(path: str, stamp: int) -> Place:
    with open(path, "rb") as f:
        head = f.read(131072)
    from PIL import Image
    with Image.open(path) as im:
        width, height = im.size
    found = place_of(head, width, height)
    if found is not None:
        return found
    reduced = read(Path(path), cv2.IMREAD_REDUCED_GRAYSCALE_8)
    top, bottom = black_rows(reduced)
    scale = height / reduced.shape[0]
    top, bottom = round(top * scale), round(bottom * scale)
    if top + bottom < 0.01 * height:  # A black row or two at a pole is a picture of the dark.
        top = bottom = 0
    return Place(width, width // 2, (0, top, width, height - bottom))


def place(path: Path) -> Place:
    """Where a panorama's file lies on the sphere: by its GPano block, else whole but for black rows at its top
    and bottom (#57)."""
    return _place(str(path), Path(path).stat().st_mtime_ns)


def width_of(path: Path) -> int:
    """The width of the whole sphere of a panorama's file, at the file's own sharpness."""
    return place(path).wide


def read(path: Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    """A photo's pixels as stored (EXIF orientation ignored), 8-bit BGR unless ``flags`` say otherwise. Not
    ``cv2.imread``: on Windows it cannot open a path with letters outside the system's code page (#159)."""
    data = np.fromfile(path, np.uint8)
    image = cv2.imdecode(data, flags | cv2.IMREAD_IGNORE_ORIENTATION) if len(data) else None
    if image is None:
        raise OSError(f"cannot read {path}")
    return image


def read_sphere(path: Path) -> np.ndarray:
    """A panorama's file as the whole sphere: a part-sphere picture is put in its place, black around it."""
    picture = read(path)
    where = place(path)
    if picture.shape[:2] == (where.high, where.wide):
        return picture
    whole = np.zeros((where.high, where.wide, 3), np.uint8)
    x0, y0, x1, y1 = where.box
    if picture.shape[:2] != (y1 - y0, x1 - x0):  # A block whose numbers are not in the picture's own pixels.
        picture = cv2.resize(picture, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
    whole[y0:y1, x0:x1] = picture
    return whole


MARGIN_PIXELS = 3  # Next to what a part-sphere panorama does not show, the cubic cut also reads the black.


def covered(where: Place, size: int, focal: float, faces: np.ndarray) -> np.ndarray:
    """(len(faces), size, size): the pixels of these faces (by their turns, :func:`turns`) that show what the
    panorama shows, away from the black around a part-sphere picture by a few of its pixels."""
    at = (np.arange(size) + 0.5 - size / 2) / focal
    x, y = np.meshgrid(at, at)
    d = np.einsum("kji,jn->kni", faces, np.stack([x.ravel(), y.ravel(), np.ones(x.size)]))
    return covered_ways(where, d.reshape(-1, 3)).reshape(len(faces), size, size)


def covered_ways(where: Place, ways: np.ndarray) -> np.ndarray:
    """Which directions, in the panorama's frame, fall on what it shows (as :func:`covered`)."""
    u = (np.arctan2(ways[:, 0], ways[:, 2]) / (2 * math.pi) + 0.5) * where.wide
    v = (np.arctan2(ways[:, 1], np.hypot(ways[:, 0], ways[:, 2])) / math.pi + 0.5) * where.high
    x0, y0, x1, y1 = where.box
    m = MARGIN_PIXELS
    keep = (v >= (y0 + m if y0 > 0 else -1)) & (v <= (y1 - m if y1 < where.high else where.high + 1))
    if x0 > 0 or x1 < where.wide:
        keep &= (u >= x0 + m) & (u <= x1 - m)
    return keep


def reduced(width: int, height: int, focal: float) -> tuple[int, int]:
    """The size at which a panorama is as sharp as faces of this focal length; its own when that is
    hardly smaller."""
    wide = min(round(2 * math.pi * focal), MAX_SIDE - 2 * PAD)
    return (wide, max(2, round(wide * height / width))) if wide < 0.98 * width else (width, height)


def prepared(panorama: np.ndarray, focal: float) -> np.ndarray:
    """``panorama`` reduced to the sharpness of faces of this focal length, then continued past its
    left and right edge, which are the same place."""
    height, width = panorama.shape[:2]
    size = reduced(width, height, focal)
    if size != (width, height):
        panorama = cv2.resize(panorama, size, interpolation=cv2.INTER_AREA)
    return cv2.copyMakeBorder(panorama, 0, 0, PAD, PAD, cv2.BORDER_WRAP)


PAD = 4  # Columns repeated at either edge: more than the interpolation reads.


def face_maps(size: int, focal: float, wide: int, high: int,
              faces: np.ndarray = ROTATIONS) -> list[tuple[np.ndarray, np.ndarray]]:
    """Where each pixel of each face (by its turn, :func:`turns`) samples a :func:`prepared` panorama of
    ``wide`` x ``high`` pixels (without its added columns)."""
    at = (np.arange(size) + 0.5 - size / 2) / focal
    x, y = np.meshgrid(at, at)
    out = []
    for turn in faces:
        d = np.einsum("ji,jhw->ihw", turn, np.stack([x, y, np.ones_like(x)]))
        across = np.arctan2(d[0], d[2]) / (2 * math.pi) + 0.5
        down = np.arctan2(d[1], np.hypot(d[0], d[2])) / math.pi + 0.5
        out.append(((across * wide - 0.5 + PAD).astype(np.float32), (down * high - 0.5).astype(np.float32)))
    return out


def cut(panorama: np.ndarray, size: int, focal: float, maps: dict | None = None,
        sets: int = 1) -> list[np.ndarray]:
    """The faces of :func:`turns` (six a set), ``size`` pixels with this focal length. ``maps`` keeps the
    tables for the next."""
    source = prepared(panorama, focal)
    high, wide = source.shape[0], source.shape[1] - 2 * PAD
    key = (size, focal, wide, high) if sets == 1 else (size, focal, wide, high, sets)
    tables = maps.get(key) if maps is not None else None
    if tables is None:
        tables = face_maps(size, focal, wide, high, turns(sets))
        if maps is not None:
            maps[key] = tables
    return [cv2.remap(source, u, v, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE) for u, v in tables]


def sheet(faces: list[np.ndarray]) -> np.ndarray:
    """The faces, with their margins, as one picture."""
    return np.concatenate([np.concatenate(faces[r * COLUMNS:(r + 1) * COLUMNS], 1) for r in range(ROWS)])


def wraps(image: np.ndarray) -> bool:
    """Whether a grey 2:1 picture is a whole sphere: its left and right edges continue each other, and
    its first and last rows, which go round a pole, hardly change from one pixel to the next."""
    grey = image.astype(np.float32)
    steps = np.abs(np.diff(grey, axis=1)).mean(axis=1)
    quarter = len(grey) // 4
    usual = float(steps[quarter:-quarter].mean()) + 0.5
    seam = float(np.abs(grey[:, 0] - grey[:, -1]).mean())
    return seam < 4.0 * (float(steps.mean()) + 0.5) and max(steps[0], steps[-1]) < 0.4 * usual
