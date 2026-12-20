# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Fisheye photos in the alignment: COLMAP's OPENCV_FISHEYE camera (Kannala-Brandt, fx, fy, cx, cy,
k1..k4 of the angle from the axis), valid past 90 degrees.

A fisheye stays one photo with one pose and its own lens, which the adjustment refines from its own
pixels. Only its features are found elsewhere: on five pinhole faces of a cube cut from it through the
start's lens (the front and the four sides, as a panorama's, :mod:`engine.sfm.cube`), where SIFT sees
an ordinary perspective picture instead of one bent more the further it is from the middle. Each
keypoint is then taken back through the same lens to the fisheye's own pixels. That is the exact
inverse of the cut, however wrong the start's lens is: a keypoint lands where SIFT found it in the
fisheye, and only how straight the faces look depends on the start's lens. Matches are then verified
on directions, as a panorama's, and a keypoint keeps the face its direction falls on: the triangulation
sees the faces as views of their own, in front of which their points lie.

Without EXIF, the focal length starts from the field of view a fisheye usually has: 180 degrees across
its image circle when the picture shows one (dark all around a disc), else across its diagonal (f = r /
(pi / 2): COLMAP's and the usual guess, diagonal / pi)."""
from __future__ import annotations

import math
import threading
from pathlib import Path
from dataclasses import dataclass

import cv2
import numpy as np

from engine.sfm import cube
from engine.sfm.reference import FISHEYE, MODELS, fisheye_theta, project, theta_d

MODEL_ID = MODELS[FISHEYE].id
FACES = (0, 1, 3, 4, 5)  # front, right, left, up, down: a lens sees the back face only past 135 degrees.
MAX_FACE = 2000  # Pixels of a face: no more than a photo's features are found at.
MARGIN = 1 / 16  # Of a face, around it, as a panorama's.
EDGE = 0.985  # Of the image circle's radius: features nearer its edge are not kept.
BORDER = 6  # Pixels of a face: features nearer what the lens does not see are not kept.
DARK = 20  # Grey levels: the outside of an image circle.


@dataclass(frozen=True)
class Circle:
    """The image circle of a circular fisheye, in pixels of its picture."""
    cx: float
    cy: float
    radius: float


def image_circle(gray: np.ndarray) -> Circle | None:
    """The image circle of a circular fisheye's grey picture (dark all around a lit disc, cut or not by
    the picture's edges), None when its corners are not dark."""
    h, w = gray.shape[:2]
    small = cv2.blur(gray, (5, 5))
    lit = small > DARK
    corner = max(2, int(0.03 * min(w, h)))
    if any(lit[ys, xs].mean() > 0.02 for ys, xs in ((slice(0, corner), slice(0, corner)),
                                                   (slice(0, corner), slice(w - corner, w)),
                                                   (slice(h - corner, h), slice(0, corner)),
                                                   (slice(h - corner, h), slice(w - corner, w)))):
        return None
    rows, cols = np.flatnonzero(lit.mean(1) > 0.01), np.flatnonzero(lit.mean(0) > 0.01)
    if len(rows) < 0.3 * h or len(cols) < 0.3 * w:
        return None
    x0, x1, y0, y1 = cols[0], cols[-1] + 1, rows[0], rows[-1] + 1
    across, down = x1 - x0, y1 - y0
    cut_x, cut_y = x0 <= 1 and x1 >= w - 1, y0 <= 1 and y1 >= h - 1
    radius = 0.5 * (min(across, down) if cut_x == cut_y else down if cut_x else across)
    cx = 0.5 * w if cut_x else 0.5 * (x0 + x1)
    cy = 0.5 * h if cut_y else 0.5 * (y0 + y1)
    return Circle(float(cx), float(cy), float(radius))


def circle_of(gray: np.ndarray, longest: int = 1024) -> Circle | None:
    """:func:`image_circle` of a grey picture of any size, found at most ``longest`` pixels."""
    factor = max(gray.shape) / longest
    if factor <= 1:
        return image_circle(gray)
    small = cv2.resize(gray, (round(gray.shape[1] / factor), round(gray.shape[0] / factor)),
                       interpolation=cv2.INTER_AREA)
    found = image_circle(small)
    return None if found is None else Circle(found.cx * factor, found.cy * factor, found.radius * factor)


def guess_focal(width: int, height: int, circle: Circle | None) -> float:
    """The start's focal length of a fisheye without EXIF: 180 degrees across its image circle, else
    across its diagonal."""
    radius = circle.radius if circle is not None else 0.5 * math.hypot(width, height)
    return radius / (0.5 * math.pi)


def start_params(width: int, height: int, focal: float, circle: Circle | None) -> np.ndarray:
    """OPENCV_FISHEYE parameters of the start: equidistant, centred on the circle or the picture."""
    cx, cy = (circle.cx, circle.cy) if circle is not None else (0.5 * width, 0.5 * height)
    return np.array([focal, focal, cx, cy, 0.0, 0.0, 0.0, 0.0])


def reach(params: np.ndarray, width: int, height: int, circle: Circle | None = None) -> float:
    """The pixels from the lens's centre that the picture holds, furthest: to its circle's edge, else
    to its furthest corner."""
    cx, cy = params[2], params[3]
    corners = max(math.hypot(x - cx, y - cy) for x in (0, width) for y in (0, height))
    if circle is None:
        return corners
    return min(corners, circle.radius + math.hypot(circle.cx - cx, circle.cy - cy))


def theta_max(params: np.ndarray, width: int, height: int, circle: Circle | None = None) -> float:
    """The widest angle from the axis the photo shows (radians): where its circle or furthest corner
    is, or where the lens stops widening outwards, whichever comes first."""
    p = np.asarray(params, np.float64)
    distorted = reach(p, width, height, circle) / math.sqrt(p[0] * p[1])
    theta, ok = fisheye_theta(p[None, 4:8], np.array([distorted]))
    if ok[0]:
        return float(theta[0])
    grid = np.linspace(0.0, math.pi, 2049)  # Past the fold: its last angle.
    slope = theta_d(np.repeat(p[None, 4:8], len(grid), 0), grid)[1]
    bad = np.flatnonzero(slope <= 0)
    return float(grid[bad[0] - 1] if len(bad) else grid[-1])


@dataclass(frozen=True)
class FaceCut:
    """Where the pixels of one face come from in a fisheye picture: ``box`` (x0, y0, x1, y1) of the
    face's tile, with OpenCV's remap tables over it; ``lit``: which of its pixels the lens shows,
    ``seen``: those BORDER pixels in from the edge of what it shows, where features are kept."""
    face: int
    tile: int
    focal: float
    box: tuple[int, int, int, int]
    map_x: np.ndarray
    map_y: np.ndarray
    lit: np.ndarray
    seen: np.ndarray


def _to_fisheye(params: np.ndarray, local: np.ndarray, face: int, tile: int, focal: float):
    """Pixels (n, 2) of a fisheye picture (``params`` in its pixels) seen at tile pixels ``local`` of a
    face, and whether the lens shows them at all."""
    ways = cube.rays(local, np.full(len(local), face), tile, focal)
    pixels, valid = project(FISHEYE, np.repeat(np.asarray(params, np.float64)[None], len(local), 0), ways)[:2]
    return pixels, valid


STEP = 4  # Tile pixels between the places projected exactly; the tables between them are interpolated.


def face_cuts(params: np.ndarray, width: int, height: int, circle: Circle | None = None) -> list[FaceCut]:
    """The faces to find a fisheye's features on, with their tables, for a picture of ``width`` x
    ``height`` pixels whose lens (``params``) and ``circle`` are in its own pixels. Each face is as
    sharp as the fisheye's middle, at most MAX_FACE pixels; the parts of a face the lens does not show
    are left out of its box."""
    p = np.asarray(params, np.float64)
    size = max(2, 2 * int(min(math.sqrt(p[0] * p[1]), MAX_FACE / 2)))
    tile = size + 2 * max(1, round(MARGIN * size))
    tile += -tile % STEP
    focal = cube.focal_of(tile)
    coarse = tile // STEP
    at = (np.arange(coarse) + 0.5) * STEP  # Sampled so that cv2.resize puts them back in place.
    u, v = np.meshgrid(at, at)
    local = np.column_stack([u.ravel(), v.ravel()])
    radius = None if circle is None else EDGE * circle.radius
    kernel = np.ones((2 * BORDER + 1,) * 2, np.uint8)
    cuts = []
    for face in FACES:
        pixels, valid = _to_fisheye(p, local, face, tile, focal)
        grid = pixels.reshape(coarse, coarse, 2).astype(np.float32)
        full = cv2.resize(grid, (tile, tile), interpolation=cv2.INTER_LINEAR)
        shown = cv2.resize(valid.reshape(coarse, coarse).astype(np.uint8), (tile, tile),
                           interpolation=cv2.INTER_NEAREST) > 0
        x, y = full[..., 0], full[..., 1]
        lit = shown & (x >= 1) & (y >= 1) & (x <= width - 1) & (y <= height - 1)
        if radius is not None:
            lit &= np.hypot(x - circle.cx, y - circle.cy) <= radius
        if lit.mean() < 0.01:
            continue
        rows, cols = np.flatnonzero(lit.any(1)), np.flatnonzero(lit.any(0))
        pad = 2 * BORDER
        x0, x1 = max(0, cols[0] - pad), min(tile, cols[-1] + 1 + pad)
        y0, y1 = max(0, rows[0] - pad), min(tile, rows[-1] + 1 + pad)
        box = full[y0:y1, x0:x1] - 0.5  # OpenCV's pixel centres are at whole numbers.
        part = lit[y0:y1, x0:x1]
        seen = cv2.erode(part.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
        cuts.append(FaceCut(face, tile, focal, (int(x0), int(y0), int(x1), int(y1)),
                            np.ascontiguousarray(box[..., 0]), np.ascontiguousarray(box[..., 1]), part, seen))
    return cuts


def _filled(face: np.ndarray, lit: np.ndarray) -> np.ndarray:
    """``face`` with what the lens does not show filled smoothly from what it does, so that the edge
    of the image circle gives SIFT no features."""
    out = face.astype(np.float32)
    have = lit.copy()
    for k in (15, 63, 255):
        if have.all():
            break
        total = cv2.blur(out * have, (k, k))
        count = cv2.blur(have.astype(np.float32), (k, k))
        fill = ~have & (count > 1e-3)
        out[fill] = total[fill] / count[fill]
        have |= fill
    if not have.all():
        out[~have] = float(out[have].mean()) if have.any() else 0.0
    return out


def cut(gray: np.ndarray, cuts: list[FaceCut]) -> list[np.ndarray]:
    """The faces' boxes of a fisheye's grey picture (float), filled where the lens shows nothing."""
    return [_filled(cv2.remap(gray, c.map_x, c.map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), c.lit)
            for c in cuts]


def to_fisheye(keypoints: np.ndarray, params: np.ndarray, c: FaceCut) -> tuple[np.ndarray, np.ndarray]:
    """COLMAP keypoints (n, 6: x, y, a11, a12, a21, a22) found in a face's box, in the fisheye picture's
    pixels: places through the lens, shapes through its derivative there; and which to keep (on what
    the lens shows, and on this face by their direction)."""
    k = np.asarray(keypoints, np.float64)
    local = k[:, :2] + c.box[:2]
    step = 0.25
    centre, ok = _to_fisheye(params, local, c.face, c.tile, c.focal)
    jx = (_to_fisheye(params, local + [step, 0], c.face, c.tile, c.focal)[0]
          - _to_fisheye(params, local - [step, 0], c.face, c.tile, c.focal)[0]) / (2 * step)
    jy = (_to_fisheye(params, local + [0, step], c.face, c.tile, c.focal)[0]
          - _to_fisheye(params, local - [0, step], c.face, c.tile, c.focal)[0]) / (2 * step)
    jac = np.stack([jx, jy], -1)  # d fisheye / d face, (n, 2, 2)
    shape = k[:, 2:6].reshape(-1, 2, 2)
    out = np.column_stack([centre, (jac @ shape).reshape(-1, 4)])
    x = np.clip(np.floor(k[:, 0]).astype(int), 0, c.seen.shape[1] - 1)
    y = np.clip(np.floor(k[:, 1]).astype(int), 0, c.seen.shape[0] - 1)
    keep = ok & c.seen[y, x] & (cube.face_of(cube.rays(local, np.full(len(local), c.face), c.tile, c.focal)) == c.face)
    return out.astype(np.float32), keep


_CUTS: dict[tuple, list[FaceCut]] = {}
_LOCK = threading.Lock()


def cuts_for(params: np.ndarray, width: int, height: int, circle: Circle | None) -> list[FaceCut]:
    """:func:`face_cuts`, made once for each lens and size."""
    key = (tuple(np.round(np.asarray(params, np.float64), 9)), int(width), int(height), circle)
    with _LOCK:  # Made by one decoding thread; the others wait for it.
        if key not in _CUTS:
            if len(_CUTS) > 16:
                _CUTS.clear()
            _CUTS[key] = face_cuts(params, width, height, circle)
        return _CUTS[key]


def scaled(params: np.ndarray, circle: Circle | None, factor: float):
    """A lens and circle in pixels ``factor`` times as large (the picture's corner stays at 0)."""
    p = np.asarray(params, np.float64).copy()
    p[:4] *= factor
    return p, None if circle is None else Circle(circle.cx * factor, circle.cy * factor, circle.radius * factor)


LENS_WORDS = ("fisheye", "fish-eye", "fish eye")


def _png_exif(path) -> bytes | None:
    """A PNG's eXIf chunk, found by its chunks' lengths: the pixels are skipped, not decoded."""
    import struct
    with open(path, "rb") as f:
        if f.read(8) != b"\x89PNG\r\n\x1a\n":
            return None
        while len(head := f.read(8)) == 8:
            size, kind = struct.unpack(">I4s", head)
            if kind == b"eXIf":
                return f.read(size)
            if kind == b"IEND":
                return None
            f.seek(size + 4, 1)
    return None


def says_fisheye(path) -> bool:
    """Whether a photo's EXIF names a fisheye lens (LensModel, LensMake or the maker's own lens name)."""
    from PIL import Image
    try:
        if Path(path).suffix.lower() == ".png":
            # PIL decodes a PNG's whole picture to reach EXIF written after it: 2.6 s on 116 4K frames.
            data = _png_exif(path)
            if data is None:
                return False
            exif = Image.Exif()
            exif.load(data)
        else:
            with Image.open(path) as im:
                exif = im.getexif()
        sub = exif.get_ifd(0x8769)
    except (OSError, ValueError, TypeError, SyntaxError):
        return False
    words = " ".join(str(v) for v in (sub.get(0xA434), sub.get(0xA433), exif.get(0xA434)) if v).lower()
    return any(w in words for w in LENS_WORDS)
