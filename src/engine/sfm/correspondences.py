# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""A survey's features and matches on the GPU, into COLMAP's database: what COLMAP's
feature_extractor (OPENCV camera per group, focal length from EXIF, SIFT at most 2,000 px) and
matches_importer (the planned pairs, verified) write. The database grows: photos with features
and pairs already verified are kept. A panorama's working copy is the sheet of its faces
(:mod:`engine.sfm.cube`); it stays one image, with the features of all six."""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import slangpy as spy
from PIL import Image

from engine.sfm import cube
from engine.sfm.database import OPENCV, Database, pair_id
from engine.sfm.features import Features, Sift, SiftOptions
from engine.sfm.gpu import Gpu
from engine.sfm.matching import CPU, Matcher, MatchOptions, count_cpu
from engine.sfm.state import _USAGE

FEATURE_SIZE = 2000
MAX_FEATURES = 6000
HARD_MAX_FEATURES = 9000
FACE_FEATURES, FACE_HARD_MAX = 2000, 3000  # Of one face of a panorama: twice a photo's in all.


@dataclass(frozen=True)
class AlignQuality:
    """How the features of a photo are found: at most ``size`` pixels on its longest side, and
    ``features`` of them; ``exact``: exactly that many, the largest, else whole levels from the
    coarsest until there are that many, at most 1.5 times as many (SiftGPU's rule)."""
    size: int
    features: int
    exact: bool

    def sift(self, faces: bool = False) -> SiftOptions:
        """The options of a photo's search, or of one face of a panorama (a third of a photo's each)."""
        if not self.exact:
            return SiftOptions(FACE_FEATURES, FACE_HARD_MAX) if faces else SiftOptions(self.features, HARD_MAX_FEATURES)
        count = self.features // 3 if faces else self.features
        return SiftOptions(count, count, exact=True)

    def describe(self) -> str:
        if self.exact:
            return f"{self.features:,} a photo at {self.size:,} px"
        return f"{self.features:,} to {HARD_MAX_FEATURES:,} a photo at {self.size:,} px"


QUALITY = {"fast": AlignQuality(1600, 4096, True),
           "balanced": AlignQuality(FEATURE_SIZE, MAX_FEATURES, False),
           "high": AlignQuality(2400, 8192, True)}
DEFAULT_QUALITY = "balanced"
FULL_FRAME_DIAGONAL = 43.27  # mm; COLMAP's 35 mm equivalent focal length is diagonal-based.
DEFAULT_FOCAL = 1.2
DECODERS = 8
RESIDENT = 2 << 30  # Bytes of descriptors kept on the GPU (about 1,800 photos at 9,000 features).
LARGEST = 512  # A photo's largest-scale descriptors kept apart, to choose pairs by (#79).
COUNT_JOBS = 1 << 22  # (query, train) counts in one go.
BLOCK = 4096  # Pairs matched at once.


FOCAL_BAND = (0.1, 100.0)  # A focal length from EXIF outside so many times the long side is not believed.
_UNIT_MM = {2: 25.4, 3: 10.0, 4: 1.0, 5: 0.001}  # FocalPlaneResolutionUnit: inch, cm, mm, micrometre.
FOCAL_SOURCES = {"35mm": "from the 35 mm value", "focal plane": "from the focal length and focal plane resolution",
                 "guess": "guessed"}


def exif_focal(path: Path, width: int, height: int) -> tuple[float, str]:
    """A photo's focal length in pixels from its EXIF and how it was found: by the 35 mm equivalent
    over the 43.27 mm diagonal ("35mm"), else FocalLength x FocalPlaneXResolution, rescaled when the
    file was resized ("focal plane"); (0, "guess") when neither gives one within FOCAL_BAND."""
    try:
        with Image.open(path) as im:
            sub = im.getexif().get_ifd(0x8769)
    except (OSError, ValueError, TypeError):
        return 0.0, "guess"
    longest = max(width, height)

    def believed(focal: float) -> bool:
        return FOCAL_BAND[0] * longest <= focal <= FOCAL_BAND[1] * longest

    try:
        focal = float(sub.get(41989) or 0) * float(np.hypot(width, height)) / FULL_FRAME_DIAGONAL
        if believed(focal):
            return focal, "35mm"
    except (ValueError, TypeError, ZeroDivisionError):
        pass
    try:
        mm, resolution = float(sub.get(37386) or 0), float(sub.get(41486) or 0)
        unit = _UNIT_MM.get(int(sub.get(41488) or 2))
        original = float(sub.get(40962) or 0)
        if unit is not None:
            focal = mm * resolution / unit * (width / original if original > 0 else 1.0)
            if believed(focal):
                return focal, "focal plane"
    except (ValueError, TypeError, ZeroDivisionError):
        pass
    return 0.0, "guess"


def camera_prior(path: Path, width: int, height: int) -> tuple[np.ndarray, bool]:
    """COLMAP's OPENCV parameters of a photo and whether its focal length came from EXIF."""
    focal = exif_focal(path, width, height)[0]
    prior = focal > 0
    if not prior:
        focal = DEFAULT_FOCAL * max(width, height)
    return np.array([focal, focal, width / 2, height / 2, 0, 0, 0, 0], np.float64), prior


def largest_scale(keypoints: np.ndarray, descriptors: np.ndarray, rows: int = LARGEST) -> np.ndarray:
    """The ``rows`` descriptors of largest scale (the determinant of the keypoint's affine shape,
    columns 2 to 5), largest first, ties by row: the most repeatable features of a photo."""
    if not len(keypoints):
        return np.zeros((0, 128), np.uint8)
    k = np.asarray(keypoints, np.float64)
    order = np.argsort(-(k[:, 2] * k[:, 5] - k[:, 3] * k[:, 4]), kind="stable")[:rows]
    return np.ascontiguousarray(np.asarray(descriptors, np.uint8)[order])


def _gray(path: Path) -> np.ndarray:
    """The photo in grey, as stored (no EXIF rotation, as COLMAP reads it)."""
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise OSError(f"cannot read {path}")
    return image


class Correspondences:
    def __init__(self, gpu: Gpu, database: Path, images: Path, *,
                 progress: Callable[[int, int], None] = lambda done, total: None,
                 stopped: Callable[[], bool] = lambda: False,
                 sky: Callable[[str], np.ndarray | None] = lambda name: None,
                 panoramas: set[str] | frozenset[str] = frozenset(), hide_below: float = 0.0,
                 quality: AlignQuality = QUALITY[DEFAULT_QUALITY], log: Callable[[str], None] = lambda line: None,
                 places: dict[str, cube.Place] | None = None) -> None:
        """``panoramas``: the photos whose working copy is a sheet; ``sky`` gives six masks for them.
        ``hide_below``: no features within so many degrees of straight down in them. ``places``: where the
        part-sphere ones lie on the sphere; no features where they show nothing. ``quality``: the
        size the features of the other photos are found at, and how many. ``log``: where each new
        camera's focal length and its source are told."""
        self.gpu, self.database, self.images = gpu, Path(database), Path(images)
        self.progress, self.stopped, self.sky, self.log = progress, stopped, sky, log
        self.panoramas, self.hide_below, self.places = panoramas, float(hide_below), dict(places or {})
        self.quality, self.feature_size = quality, int(quality.size)
        self.sift = Sift(gpu.commands, gpu.kernels, quality.sift())
        self.matcher = Matcher(gpu.commands, gpu.kernels, MatchOptions())
        self.features: dict[str, Features] = {}  # Those with descriptors on the GPU.
        self.resident = RESIDENT
        self.sizes: dict[str, tuple[int, int]] = {}
        self.largest: dict[str, np.ndarray] = {}  # Each photo's LARGEST largest-scale descriptors.

    def close(self) -> None:
        """Frees the descriptors kept on the GPU."""
        self.features.clear()
        self.matcher.close()

    def missing(self, names: list[str]) -> list[str]:
        with Database(self.database) as db:
            done = db.with_features()
        return [n for n in names if n not in done]

    def extract(self, cameras: dict[str, str], positions: dict[str, tuple[float, float, float]] | None = None) -> float:
        """Features of the photos (name -> camera key) without them; one camera per key."""
        started = time.perf_counter()
        positions = positions or {}
        with Database(self.database, threads=True) as db:
            db.settle_scales()
            done = db.with_features()
            ids = db.image_ids()
            todo = [n for n in cameras if n not in done]
            stored = db.camera_of()
            camera_of = {cameras[n]: stored[n] for n in cameras if n in stored}
            for name in todo:
                key = cameras[name]
                if name in ids:
                    continue
                if key not in camera_of:
                    w, h = Image.open(self.images / name).size
                    whole = name in self.panoramas
                    params, prior = ((cube.camera_params(h // cube.ROWS), True) if whole
                                     else camera_prior(self.images / name, w, h))
                    if not whole:
                        source = exif_focal(self.images / name, w, h)[1]
                        self.log(f"camera {' '.join(key.split('|')[1:2]) or 'without a name'} {w}x{h}: "
                                 f"focal {params[0]:,.0f} px {FOCAL_SOURCES[source]}")
                    camera_of[key] = db.add_camera(w, h, params, prior, cube.CUBE if whole else OPENCV)
                ids[name] = db.add_image(name, camera_of[key], positions.get(name))
            recorded = {c for (c,) in db.db.execute("select camera_id from aertak_extraction")}
            for camera, model, longest in db.db.execute(
                    "select camera_id, model, max(width, height) from cameras").fetchall():
                if camera not in recorded:  # Its photos' features are found now, by this rule.
                    db.set_pixel_scale(camera, 1.0 if model == cube.CUBE else self.pixel_scale(longest))
            db.commit()
            # Decoding runs ahead in threads; reading descriptors back and storing them, behind.
            with ThreadPoolExecutor(DECODERS) as pool, ThreadPoolExecutor(1) as writer:
                pending, resident = [], sum(128 * len(f.keypoints) for f in self.features.values())
                loaded = zip(todo, pool.map(self._load_image, todo))
                following = next(loaded, None)
                for k in range(len(todo)):
                    (name, (image, size, sky)), following = following, next(loaded, None)
                    if self.stopped():
                        raise RuntimeError("stopped")
                    # The next photo's pyramid is made while this one's results are read.
                    ahead = following[1][0] if following and following[0] not in self.panoramas else None
                    features = (self._cube_features(image, sky, self.places.get(name)) if name in self.panoramas
                                else self.sift.extract(image, sky, ahead))
                    if image.shape[::-1] != size:
                        features.keypoints[:, [0, 2, 3]] *= size[0] / image.shape[1]
                        features.keypoints[:, [1, 4, 5]] *= size[1] / image.shape[0]
                    self.sizes[name] = size
                    if resident + 128 * len(features.keypoints) <= self.resident:
                        self.features[name] = features
                        resident += 128 * len(features.keypoints)
                    pending.append(writer.submit(self._store, db, ids[name], features, k + 1, len(todo), name))
                for done in pending:
                    done.result()
            db.commit()
        return time.perf_counter() - started

    def _cube_features(self, sheet: np.ndarray, sky: list | None, where: cube.Place | None = None) -> Features:
        """The features of a panorama's six faces, in pixels of its sheet, each on the one face its
        direction falls on; of a part-sphere panorama (``where``), only those on what it shows."""
        tile = sheet.shape[0] // cube.ROWS
        focal, usual = cube.focal_of(tile), self.sift.options
        keypoints, descriptors = [], []
        self.sift.options = self.quality.sift(faces=True)
        try:
            for face, image in enumerate(cube.tiles(sheet)):
                found = self.sift.extract(image, sky[face] if sky else None)
                if not len(found.keypoints):
                    continue
                ways = cube.rays(found.keypoints[:, :2], np.full(len(found.keypoints), face), tile, focal)
                keep = cube.face_of(ways) == face
                if self.hide_below > 0:
                    keep &= ways[:, 1] < np.cos(np.radians(self.hide_below))
                if where is not None and not where.whole:
                    keep &= cube.covered_ways(where, ways)
                own = found.keypoints[keep]
                own[:, :2] += cube.tile_corner(face, tile)
                keypoints.append(own)
                descriptors.append(found.read_descriptors()[keep])
        finally:
            self.sift.options = usual
        if not sum(map(len, keypoints)):
            return Features(np.zeros((0, 6), np.float32), None)
        return Features(np.concatenate(keypoints), self._upload(np.concatenate(descriptors)))

    def _upload(self, descriptors: np.ndarray):
        buffer = self.gpu.device.create_buffer(size=descriptors.nbytes, usage=_USAGE)
        buffer.copy_from_numpy(np.array(descriptors))  # Writable: slangpy refuses read-only arrays.
        return buffer

    def _store(self, db: Database, image: int, features: Features, k: int, n: int, name: str = "") -> None:
        descriptors = features.read_descriptors()
        db.write_features(image, features.keypoints, descriptors)
        if name and name not in self.panoramas:
            self.largest[name] = largest_scale(features.keypoints, descriptors)
        features.host = None  # Stored: kept on the GPU only, as the matching reads them there.
        self.progress(k, n)

    def _largest(self, names: list[str]) -> tuple[spy.Buffer | None, np.ndarray, np.ndarray]:
        """All ``names``' largest-scale descriptors in one GPU buffer (None on the CPU route), each
        one's first row and how many it has (read from the database for photos found before)."""
        missing = [n for n in names if n not in self.largest]
        if missing:
            with Database(self.database) as db:
                ids = db.image_ids()
                for n in missing:
                    keypoints, descriptors = db.read_features(ids[n]) if n in ids else (np.zeros((0, 6)), [])
                    self.largest[n] = largest_scale(np.asarray(keypoints), np.asarray(descriptors, np.uint8))
        rows = np.array([len(self.largest[n]) for n in names], np.int64)
        first = np.concatenate([[0], np.cumsum(rows)])[:-1]
        if self.matcher.route == CPU or not rows.sum():
            return None, first, rows
        return self._upload(np.concatenate([self.largest[n] for n in names])), first, rows

    def shortlist(self, names: list[str], pairs: np.ndarray, rows: int = 256) -> np.ndarray:
        """For each (i, j) of ``pairs`` (indices of ``names``) how many of i's ``rows`` largest-scale
        descriptors pass the ratio test against j's ``rows`` largest: one way, the first stage."""
        pairs = np.asarray(pairs, np.int64).reshape(-1, 2)
        buffer, first, count = self._largest(names)
        n = np.minimum(count, rows)
        if buffer is None:
            return np.array([count_cpu(self.largest[names[i]][:rows], self.largest[names[j]][:rows])
                             for i, j in pairs], np.int64)
        out = []
        for start in range(0, len(pairs), COUNT_JOBS):
            i, j = pairs[start:start + COUNT_JOBS].T
            out.append(self.matcher.count(buffer, buffer, np.stack([first[i], n[i], first[j], n[j]], 1), rows))
        return np.concatenate([np.zeros(0, np.int64), *out])

    def score(self, names: list[str], pairs: np.ndarray, rows: int = LARGEST) -> np.ndarray:
        """For each (q, t) of ``pairs`` how many of q's ``rows`` largest-scale descriptors pass the ratio
        test against all of t's: the second stage, by train photo, so each one's are loaded once."""
        pairs = np.asarray(pairs, np.int64).reshape(-1, 2)
        out = np.zeros(len(pairs), np.int64)
        if not len(pairs):
            return out
        buffer, first, count = self._largest(names)
        n = np.minimum(count, rows)
        order = np.argsort(pairs[:, 1], kind="stable")
        starts = np.flatnonzero(np.r_[True, np.diff(pairs[order, 1]) != 0])
        with Database(self.database) as db:
            ids = db.image_ids()
            for a, b in zip(starts, np.r_[starts[1:], len(order)]):
                these = order[a:b]
                t = names[int(pairs[these[0], 1])]
                if buffer is None:
                    train = np.asarray(db.read_features(ids[t])[1], np.uint8)
                    out[these] = [count_cpu(self.largest[names[q]][:rows], train) for q in pairs[these, 0]]
                    continue
                if t not in self.features:
                    self._evict({t})
                    self._load(db, ids[t], t)
                train = self.features[t]
                if train.descriptors is None:
                    continue
                q = pairs[these, 0]
                jobs = np.stack([first[q], n[q], np.zeros_like(q), np.full_like(q, len(train.keypoints))], 1)
                out[these] = self.matcher.count(buffer, train.descriptors, jobs, rows)
        return out

    def pixel_scale(self, longest: int) -> float:
        """Stored pixels in a pixel of the image the features of a photo ``longest`` pixels long are found in."""
        return max(1.0, longest / self.feature_size)

    def _load_image(self, name: str) -> tuple[np.ndarray, tuple[int, int], np.ndarray | None]:
        """The photo in grey in [0, 1], at most ``feature_size`` pixels, its own size, and its sky."""
        image = _gray(self.images / name)
        height, width = image.shape
        scale = 1.0 if name in self.panoramas else max(width, height) / self.feature_size
        if scale > 1:
            image = cv2.resize(image, (round(width / scale), round(height / scale)), interpolation=cv2.INTER_AREA)
        return image.astype(np.float32) / 255, (width, height), self.sky(name)

    def match(self, pairs: list[tuple[str, str]]) -> float:
        """Matches and two-view geometry of the pairs not verified yet, in blocks whose photos'
        descriptors fit in ``resident`` bytes of GPU memory (pairs of nearby photos come together)."""
        started = time.perf_counter()
        with Database(self.database) as db:
            db.settle_scales()
            db.commit()
            ids = db.image_ids()
            scale_of, camera_of = db.pixel_scales(), db.camera_of()
            done = db.verified_pairs()
            todo = sorted({tuple(sorted((a, b), key=ids.get)) for a, b in pairs
                           if a in ids and b in ids and a != b and pair_id(ids[a], ids[b]) not in done},
                          key=lambda pair: (ids[pair[0]], ids[pair[1]]))
            matched = 0
            for part in self._blocks(todo, db, ids):
                if self.stopped():
                    raise RuntimeError("stopped")
                names = sorted({n for pair in part for n in pair}, key=ids.get)
                self._evict(set(names))
                for name in names:
                    if name not in self.features:
                        self._load(db, ids[name], name)
                index = {n: k for k, n in enumerate(names)}
                sizes = np.array([self.sizes[n] for n in names], float).reshape(-1, 2)
                results = self.matcher.match([self.features[n] for n in names], sizes,
                                             np.array([(index[a], index[b]) for a, b in part]),
                                             np.array([pair_id(ids[a], ids[b]) for a, b in part]),
                                             np.array([n in self.panoramas for n in names]),
                                             np.array([scale_of[camera_of[n]] for n in names]))
                for (a, b), r in zip(part, results):
                    db.write_pair(ids[a], ids[b], r.matches, r.inliers, r.config, r.F, r.H)
                db.commit()
                matched += len(part)
                self.progress(matched, len(todo))
        return time.perf_counter() - started

    def _blocks(self, todo: list[tuple[str, str]], db: Database, ids: dict[str, int]):
        """Runs of at most BLOCK pairs whose photos' descriptors fit in ``resident`` bytes."""
        rows = dict(db.db.execute("select image_id, rows from descriptors"))
        part: list[tuple[str, str]] = []
        names: set[str] = set()
        size = 0
        for pair in todo:
            new = [n for n in pair if n not in names]
            extra = sum(128 * rows.get(ids[n], 0) for n in new)
            if part and (len(part) == BLOCK or size + extra > self.resident):
                yield part
                part, names, size = [], set(), 0
                new = list(pair)
                extra = sum(128 * rows.get(ids[n], 0) for n in new)
            part.append(pair)
            names.update(new)
            size += extra
        if part:
            yield part

    def _evict(self, keep: set[str]) -> None:
        """Frees the descriptors of photos outside ``keep`` while over ``resident`` bytes."""
        used = sum(128 * len(f.keypoints) for f in self.features.values())
        for name in [n for n in self.features if n not in keep]:
            if used <= self.resident:
                break
            used -= 128 * len(self.features.pop(name).keypoints)

    def _load(self, db: Database, image: int, name: str) -> None:
        """A stored photo's features; its size is its camera's (camera keys include the size)."""
        keypoints, descriptors = db.read_features(image)
        buffer = self._upload(descriptors) if len(descriptors) else None
        self.features[name] = Features(np.array(keypoints), buffer)
        (cam,) = db.db.execute("select camera_id from images where image_id = ?", (image,)).fetchone()
        self.sizes[name] = db.db.execute("select width, height from cameras where camera_id = ?", (cam,)).fetchone()

