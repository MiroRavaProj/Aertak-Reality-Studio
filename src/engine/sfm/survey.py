# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The alignment of a survey: its photos and tracks, the choice of tracks, the chunks of large
surveys and the steps of one group, around any ``Adjuster`` (``engine.sfm.align``'s). It imports
only numpy, scipy and OpenCV.

A panorama is one photo: its keypoints are kept in pixels of their face (``faces``, see
:mod:`engine.sfm.cube`), and its camera, known exactly, is never refined. A fisheye (OPENCV_FISHEYE)
keeps its keypoints in its own pixels and its lens is refined, but each keypoint also has the face of
the cube its direction falls on: the triangulation sees each face as a view of its own, in front of
which its points must lie, as a panorama's. Fisheyes are aligned with fisheyes only.

Every pixel here is a pixel of the image the features were found in, whatever the size of the
stored photos: keypoints, focal lengths, centres and sizes are divided by each camera's pixel scale
(``aertak_extraction`` in the database), and the results multiplied back. Every tolerance of the
adjustment, and the error it reports, then means the same angle whatever size the photos were kept at.

A survey that fits is adjusted in one go, on a share of its feature tracks. A larger one (past
``chunk_photos`` photos) is first adjusted whole on as few tracks as fit, which fixes its shape
and lenses, then in overlapping spatial chunks on many more tracks; every chunk is laid back
onto the whole by the photos they share, so nothing drifts between chunks."""
from __future__ import annotations

import math
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Protocol

import numpy as np
from PIL import Image

from engine.sfm import cube
from engine.sfm.reference import FISHEYE, MODELS

FISHEYE_ID = MODELS[FISHEYE].id



def is_fisheye(sv, photo: int) -> bool:
    """Whether a photo of a survey (or of what stands in for one) was taken through a fisheye lens."""
    fisheyes = getattr(sv, "fisheyes", None)
    return fisheyes is not None and bool(fisheyes[sv.cameras[photo]])


OBS_PER_PHOTO = 1100
MIN_OBS_PER_PHOTO = 150
WEAK_PHOTO = 300
MIN_MATCHES = 15
MIN_PHOTOS = 8
FULL_LENS_PHOTOS = 20
RATIONAL_TERMS = 9
FISHEYE_TERMS = 8  # All of OPENCV_FISHEYE's: f, c, k1..k4.
MAX_CENTRE_SHIFT = 0.1
OVERLAP = 0.3


class Stopped(RuntimeError):
    """The aligner was asked to stop."""


def say(message: str) -> None:
    print(message, flush=True)


def options(**kw) -> SimpleNamespace:
    base = dict(num_rounds=2, num_inner_iterations=3, min_observation_change=1e-3,
                ba_max_iterations=50, ba_function_tolerance=1e-4, max_angle_error=2.0,
                min_triangulation_angle=1.5, max_reprojection_error=4.0, extra_rounds=0)
    return SimpleNamespace(**{**base, **kw})


ROUGH = options(num_inner_iterations=2, ba_max_iterations=30, ba_function_tolerance=1e-3,
                max_angle_error=6.0, max_reprojection_error=60.0)
FINE = options()
# The whole survey's last stage. A clip that few matches tie to the rest can slide a long way while
# the error of all the photos together hardly changes: FINE's 1e-4 stops before it arrives.
WHOLE = options(ba_max_iterations=200, ba_function_tolerance=1e-6, extra_rounds=3)


class Survey:
    """Photos with their matched keypoints, grouped into tracks."""

    def __init__(self, job: dict) -> None:
        start = np.load(job["start"])
        self.names = [str(n) for n in start["names"]]
        self.rot, self.pos = start["rotations"].astype(float), start["centres"].astype(float)
        self.xy = start["looks"].astype(float)
        # Each photo's GPS (NaN without), held softly where the job asks for it (``gps_sigma``, metres).
        self.gps = start["gps"].astype(float) if "gps" in start.files else np.full((len(self.names), 3), np.nan)
        n = len(self.names)
        db = sqlite3.connect(f"file:{Path(job['database']).as_posix()}?mode=ro", uri=True)
        rows = {name: (i, c) for i, name, c in db.execute("select image_id, name, camera_id from images")}
        at = {rows[name][0]: k for k, name in enumerate(self.names)}
        cams = {c: (w, h, np.frombuffer(p), prior, model == cube.CUBE, model == FISHEYE_ID) for c, w, h, p, prior, model
                in db.execute("select camera_id, width, height, params, prior_focal_length, model from cameras")}
        try:
            scales = dict(db.execute("select camera_id, pixel_scale from aertak_extraction"))
        except sqlite3.OperationalError:  # A database from before it was recorded: features found as stored.
            scales = {}
        cam_of = [rows[name][1] for name in self.names]
        ids = sorted(set(cam_of))
        self.cameras = np.array([ids.index(c) for c in cam_of])
        self.sizes = np.array([(cams[c][1], cams[c][0]) for c in cam_of])
        self.params = np.stack([cams[c][2] for c in ids])
        self.cubes = np.array([cams[c][4] for c in ids], bool)
        self.fisheyes = np.array([cams[c][5] for c in ids], bool)
        try:  # Of fisheyes that show one, in stored pixels.
            circles = {c: (x, y, r) for c, x, y, r in db.execute("select camera_id, cx, cy, radius from aertak_circles")}
        except sqlite3.OperationalError:
            circles = {}
        self.circles = [circles.get(c) for c in ids]
        if self.fisheyes.any() and not self.fisheyes.all():
            raise SystemExit("fisheye photos cannot be aligned together with ordinary photos or panoramas yet: "
                             "align them apart")
        self.model = FISHEYE if self.fisheyes.any() else "OPENCV"
        whole = self.cubes[self.cameras]
        self.sizes[whole] = self.sizes[whole] // (cube.ROWS, cube.COLUMNS)  # Of a face, not of the sheet.
        self.pixel = np.array([float(scales.get(c, 1.0)) for c in ids])
        self.stored_sizes = self.sizes.copy()
        for c in np.flatnonzero(self.pixel != 1.0):
            own = self.cameras == c
            self.sizes[own] = np.round(self.sizes[own] / self.pixel[c])
            self.params[c, :4] /= self.pixel[c]
        self.kp = [np.zeros((0, 2))] * n
        for i, r, c, blob in db.execute("select image_id, rows, cols, data from keypoints"):
            if i in at and r:
                k = at[i]
                self.kp[k] = np.frombuffer(blob, np.float32).reshape(r, c)[:, :2].astype(np.float64)
                if self.pixel[self.cameras[k]] != 1.0:
                    self.kp[k] /= self.pixel[self.cameras[k]]
        self.pairs = []
        for pid, r, blob in db.execute(
                "select pair_id, rows, data from two_view_geometries where rows >= ?", (MIN_MATCHES,)):
            a, b = divmod(pid, 2147483647)
            if a in at and b in at:
                m = np.frombuffer(blob, np.uint32).reshape(r, 2).astype(np.int64)
                i, j = at[a], at[b]
                # Matches past a photo's keypoints: a pair with a photo without features, verified
                # by an earlier version and kept in the database (#111). They are not matches.
                if (m[:, 0] >= len(self.kp[i])).any() or (m[:, 1] >= len(self.kp[j])).any():
                    continue
                self.pairs.append((i, j, m) if i < j else (j, i, m[:, ::-1]))
        db.close()
        self.faces: list[np.ndarray | None] = [None] * n
        for k in np.flatnonzero(whole):
            self.kp[k], self.faces[k] = cube.from_sheet(self.kp[k], int(self.sizes[k][0]))
        for k in np.flatnonzero(self.fisheyes[self.cameras]):  # The faces of the start's lens: views to triangulate in.
            self.faces[k] = cube.face_of(self.bearings(k))
        if not self.pairs:
            raise SystemExit("the photos share too few matches")
        self.pairs.sort(key=lambda p: p[:2])
        used = [np.zeros(len(k), dtype=bool) for k in self.kp]
        for i, j, m in self.pairs:
            used[i][m[:, 0]] = used[j][m[:, 1]] = True
        new = [np.cumsum(u) - 1 for u in used]
        self.pairs = [(i, j, np.stack([new[i][m[:, 0]], new[j][m[:, 1]]], 1)) for i, j, m in self.pairs]
        self.kp = [k[u] for k, u in zip(self.kp, used)]
        self.faces = [None if f is None else f[u] for f, u in zip(self.faces, used)]
        self.known = np.array([bool(cams[c][3]) and not cams[c][4] for c in ids])  # Focal lengths from EXIF (or given).
        self.exif = self.params[:, 0].copy()
        self.found: dict[int, float] = {}  # Focal lengths found by focal.estimate.
        self.camera_ids = ids
        self.focals = self._find_focals(np.array([bool(cams[c][3]) for c in ids]))
        self._tracks()

    def _find_focals(self, known: np.ndarray) -> list[tuple[float, float | None, str]]:
        """Set the focal length of the cameras that do not record it from the matches; (guess, found, how)
        of each in stored pixels, None where the matches do not tell it (see focal.estimate)."""
        from engine.sfm.focal import estimate
        out = []
        for c in np.flatnonzero(~known & ~self.fisheyes):  # A fisheye's comes from its field of view.
            photos = self.cameras == c
            f, how = estimate(self.kp, self.pairs, photos, self.params[c, 2:4], float(max(self.sizes[photos][0])))
            out.append((float(self.params[c, 0] * self.pixel[c]), None if f is None else f * self.pixel[c], how))
            if f is not None:
                self.params[c, :2] = f
                self.found[int(c)] = float(f)
        return out

    def focal_priors(self) -> dict[int, tuple[float, float]]:
        """camera -> (f0, sigma): the soft priors of a set without GPS. A focal length from EXIF is
        within a few percent of the lens's; one that focal.estimate found from the matches, less so."""
        priors = {int(c): (float(self.exif[c]), EXIF_SIGMA) for c in np.flatnonzero(self.known)}
        priors.update({c: (f, FOUND_SIGMA) for c, f in self.found.items()})
        return priors

    def stored(self, params: np.ndarray, cameras: np.ndarray) -> np.ndarray:
        """``params`` of ``cameras`` in stored pixels."""
        out = np.array(params, np.float64)
        out[:, :4] *= self.pixel[cameras][:, None]
        return out

    def camera_name(self, camera: int, images: Path | None = None) -> str:
        """Maker and model from the EXIF of its first photo, and size."""
        first = np.flatnonzero(self.cameras == camera)[0]
        h, w = self.stored_sizes[first]
        name = f"camera {self.camera_ids[camera]}"
        if images is not None:
            try:
                with Image.open(images / self.names[first]) as im:
                    exif = im.getexif()
                maker, model = (str(exif.get(tag) or "").replace("\0", "").strip() for tag in (271, 272))
                if model:
                    name = model if not maker or model.lower().startswith(maker.lower()) else f"{maker} {model}"
            except (OSError, ValueError):
                pass
        return f"{name} {w}x{h}"

    def bearings(self, photo: int) -> np.ndarray:
        """Directions (n, 3) of a photo's keypoints in its own frame, of no particular length."""
        from engine.sfm.reference import fisheye_rays, full_params
        if is_fisheye(self, photo):
            params = np.repeat(self.params[self.cameras[photo]][None, :8], len(self.kp[photo]), 0)
            return fisheye_rays(params, self.kp[photo])[0]
        f, c, _ = full_params("OPENCV", self.params[self.cameras[photo]][None, :8])
        ahead = np.column_stack([(self.kp[photo] - c[0]) / f[0], np.ones(len(self.kp[photo]))])
        face = self.faces[photo]
        return ahead if face is None else np.einsum("nji,nj->ni", cube.ROTATIONS[face], ahead)

    def _tracks(self) -> None:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        self.offset = np.cumsum([0] + [len(k) for k in self.kp])
        n, total = len(self.names), int(self.offset[-1])
        e = np.concatenate([np.stack([m[:, 0] + self.offset[i], m[:, 1] + self.offset[j]], 1)
                            for i, j, m in self.pairs])
        _, self.track = connected_components(
            coo_matrix((np.ones(len(e), bool), (e[:, 0], e[:, 1])), shape=(total, total)), directed=False)
        self.length = np.bincount(self.track)
        self.dice = np.random.default_rng(0).random(len(self.length))
        ij = np.array([(i, j) for i, j, _ in self.pairs])
        links = coo_matrix((np.array([len(m) for *_, m in self.pairs], dtype=float),
                            (ij[:, 0], ij[:, 1])), shape=(n, n)).tocsr()
        self.links = (links + links.T).tocsr()
        count, label = connected_components(self.links, directed=False)
        groups = [np.flatnonzero(label == c) for c in range(count)]
        self.groups = sorted((g for g in groups if len(g) >= MIN_PHOTOS), key=len, reverse=True)

    def tracks_of(self, photo: int) -> np.ndarray:
        return self.track[self.offset[photo]:self.offset[photo + 1]]

    def observations(self, photos: np.ndarray) -> int:
        """Keypoints of ``photos`` on tracks seen by three photos or more."""
        return sum(int((self.length[self.tracks_of(i)] >= 3).sum()) for i in photos)

    def choose(self, photos: np.ndarray, share: float) -> np.ndarray:
        """A ``share`` of the tracks at random, topped up for photos left with few."""
        chosen = (self.dice < share) & (self.length >= 3)
        floor = int(min(WEAK_PHOTO, 0.3 * share * self.observations(photos) / len(photos)))
        for i in photos:
            t = np.unique(self.tracks_of(i))
            if chosen[t].sum() < floor:
                chosen[t[np.argsort(self.dice[t] + (self.length[t] < 3))[:floor]]] = True
        return chosen

    def scene(self, photos: np.ndarray, chosen: np.ndarray, rot, pos, params, cameras) -> dict:
        """Keystone's scene of ``photos`` on the ``chosen`` tracks."""
        where = np.full(len(self.names), -1)
        where[photos] = np.arange(len(photos))
        keep = [chosen[self.tracks_of(i)] for i in photos]
        new = [np.cumsum(k) - 1 for k in keep]
        verified = []
        for i, j, m in self.pairs:
            a, b = int(where[i]), int(where[j])
            if a < 0 or b < 0:
                continue
            m = m[keep[a][m[:, 0]]]
            if len(m):
                m = np.stack([new[a][m[:, 0]], new[b][m[:, 1]]], 1)
                verified.append((a, b, m) if a < b else (b, a, m[:, ::-1]))
        poses = np.tile(np.eye(4), (len(photos), 1, 1))
        poses[:, :3, :3] = np.transpose(rot, (0, 2, 1))
        poses[:, :3, 3] = pos
        self.kept = np.concatenate([np.flatnonzero(k) + self.offset[i] for i, k in zip(photos, keep)])
        return dict(names=tuple(self.names[i] for i in photos), sizes=self.sizes[photos], model=self.model,
                    groups=cameras, params=params, poses=poses,
                    keypoints=[self.kp[i][k] for i, k in zip(photos, keep)], verified=verified,
                    faces=[None if self.faces[i] is None else self.faces[i][k] for i, k in zip(photos, keep)])


def similarity(src: np.ndarray, dst: np.ndarray):
    """(scale, rotation, shift, median error) taking ``src`` to ``dst``, ignoring the photos
    that fit badly."""
    w = np.ones(len(src), dtype=bool)
    for _ in range(4):
        a, b = src[w] - src[w].mean(0), dst[w] - dst[w].mean(0)
        u, d, vt = np.linalg.svd(b.T @ a)
        sign = np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
        rot = u @ sign @ vt
        s = float(np.trace(np.diag(d) @ sign) / max((a * a).sum(), 1e-12))
        t = dst[w].mean(0) - s * rot @ src[w].mean(0)
        e = np.linalg.norm(s * src @ rot.T + t - dst, axis=1)
        w = e <= 3.0 * np.median(e) + 1e-9
    return s, rot, t, float(np.median(e))


def split(sv: Survey, photos: np.ndarray, capacity: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """(own photos, own + neighbours) of every chunk of at most ``capacity`` photos."""
    cap = max(20, int(capacity * (1.0 - OVERLAP)))
    parts, todo = [], [photos]
    while todo:
        idx = todo.pop()
        if len(idx) <= cap:
            parts.append(idx)
            continue
        axis = int(np.argmax(np.ptp(sv.xy[idx], axis=0)))
        order = idx[np.argsort(sv.xy[idx, axis], kind="stable")]
        todo += [order[:len(order) // 2], order[len(order) // 2:]]
    member = np.zeros(len(sv.names), dtype=bool)
    member[photos] = True
    out = []
    for own in parts:
        near = np.asarray(sv.links[own].sum(axis=0)).reshape(-1)
        near[own] = 0.0
        near[~member] = 0.0
        best = np.argsort(-near, kind="stable")[:max(0, capacity - len(own))]
        out.append((own, np.sort(np.concatenate([own, best[near[best] > 0]]))))
    return out


def colours(sv: Survey, keypoints: np.ndarray, root: Path) -> np.ndarray:
    import cv2
    from concurrent.futures import ThreadPoolExecutor
    photo = np.searchsorted(sv.offset, keypoints, side="right") - 1
    xy = np.concatenate(sv.kp)[keypoints]
    out = np.full((len(keypoints), 3), 128, dtype=np.uint8)

    def one(i: int) -> None:
        img = cv2.imdecode(np.fromfile(root / sv.names[i], np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return
        at = np.flatnonzero(photo == i)
        h, w = img.shape[:2]
        across, down = xy[at].T
        wide, high = sv.sizes[i][1], sv.sizes[i][0]
        if sv.cubes[sv.cameras[i]]:  # Back onto the sheet.
            face = sv.faces[i][keypoints[at] - sv.offset[i]]
            across, down = across + face % cube.COLUMNS * wide, down + face // cube.COLUMNS * high
            wide, high = wide * cube.COLUMNS, high * cube.ROWS
        x = np.clip((across * w / wide).astype(int), 0, w - 1)
        y = np.clip((down * h / high).astype(int), 0, h - 1)
        out[at] = img[y, x, ::-1]

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(one, np.unique(photo)))
    return out


EXIF_SIGMA = 0.05  # Of ln f: the data moves an EXIF focal a few percent; 28 % costs as 50 one-pixel residuals.
FOUND_SIGMA = 0.15  # A focal length found from the same matches.
HELD_SIGMA = 1e-3  # A focal held at its EXIF value.
FOCAL_WARN, FOCAL_CHECK = 0.10, 0.20  # Changes from EXIF told in the log, and checked by holding it.
HELD_ERROR = 1.1  # The held run is kept unless its error is more than so many times the free one's.
FOCAL_STARTS = {"35mm": "from the EXIF 35 mm value", "focal plane": "from the EXIF focal plane resolution",
                "exif": "from EXIF", "matches": "from the matches", "guess": "from a guess of 1.2 times the long side",
                "fisheye": "from the fisheye's field of view (EXIF, else its circle or diagonal)"}


class Adjuster(Protocol):
    """One backend of the adjustment (Keystone's torch or the engine's Slang)."""

    free_gb: float

    def observations(self) -> int:
        """How many feature observations one adjustment can hold."""

    def photos(self) -> int:
        """How many photos one adjustment can hold at full accuracy."""

    def adjust(self, sv: Survey, photos, rot, pos, params, stages, share: float, lens: bool = True,
               priors: dict[int, tuple[float, float]] | None = None, gps=None):
        """(rotations, centres, params, used cameras, observations per photo, error px) after the
        refinement ``stages`` (options, refine the lens centre); ``priors``: camera -> (f0, sigma),
        soft priors on focal lengths; ``gps``: (every photo's GPS, NaN without; sigma in metres), soft priors on
        the centres."""

    def dense_points(self, sv: Survey, photos, rot, pos, params, cams):
        """(points, one keypoint of each, mean error, observations) of every track."""

    def peak_gb(self) -> float:
        ...


def run_group(sv: Survey, photos: np.ndarray, gpu: Adjuster, job: dict,
              say: Callable[[str], None] = say) -> dict:
    rot, pos = sv.rot.copy(), sv.pos.copy()
    counts = np.bincount(sv.cameras[photos])
    counts = counts[(counts > 0) & ~sv.cubes[:len(counts)]]
    centre = len(counts) > 0 and int(counts.min()) >= FULL_LENS_PHOTOS
    have, room, capacity = max(1, sv.observations(photos)), gpu.observations(), gpu.photos()
    per_photo = min(OBS_PER_PHOTO, max(MIN_OBS_PER_PHOTO, room // len(photos)))
    share = min(1.0, per_photo * len(photos) / have)
    free = f" ({gpu.free_gb:.1f} GB of GPU memory free)" if gpu.free_gb > 0 else ""
    say(f"adjusting {len(photos):,} photos together on {share * 100:.0f}% of the feature tracks{free}")
    t = time.time()
    gps = not job.get("focal_prior", False)
    priors = {} if gps else sv.focal_priors()
    if priors:
        say(f"focal lengths held softly to their EXIF values, as the photos have no GPS "
            f"({len(priors)} camera{'s' if len(priors) > 1 else ''})")
    held = (sv.gps, float(job["gps_sigma"])) if job.get("gps_sigma") else None
    if held:
        say(f"each photo held softly to its GPS ({held[1]:.1f} m)")

    def adjusted(priors):
        nonlocal centre
        try:
            return gpu.adjust(sv, photos, rot, pos, sv.params, [(ROUGH, False), (WHOLE, centre)], share,
                              priors=priors, gps=held)
        except RuntimeError as error:
            if not centre or isinstance(error, (NotImplementedError, Stopped)):
                raise
            say(f"adjusting again with a simpler lens model ({error})")
            centre = False
            return gpu.adjust(sv, photos, rot, pos, sv.params, [(ROUGH, False), (WHOLE, False)], share,
                              priors=priors, gps=held)

    r, p, k, used, seen, err = adjusted(priors)
    far = [c for c, change in focal_changes(sv, k, used).items() if abs(change) > FOCAL_CHECK]
    if far and not gps:
        names = ", ".join(sv.camera_name(c, Path(job["images"])) for c in far)
        say(f"the focal length of {names} moved more than {FOCAL_CHECK:.0%} from EXIF: adjusting again with it "
            "held there")
        try:
            held = gpu.adjust(sv, photos, rot, pos, sv.params, [(ROUGH, False), (WHOLE, centre)], share,
                              priors={**priors, **{c: (float(sv.exif[c]), HELD_SIGMA) for c in far}})
        except RuntimeError as error:
            if isinstance(error, (NotImplementedError, Stopped)):
                raise
            held = (None,) * 5 + (math.inf,)
            say(f"the photos do not align with it held ({error})")
        if held[5] <= HELD_ERROR * err:
            say(f"kept the EXIF focal length: {held[5]:.2f} px against {err:.2f} px with it free")
            r, p, k, used, seen, err = held
        else:
            say(f"the EXIF focal length is not believed: {held[5]:.2f} px with it held against {err:.2f} px free")
    peak = f", {gpu.peak_gb():.1f} GB of GPU memory used" if gpu.peak_gb() > 0 else ""
    by = getattr(gpu, "solved_by", "")
    by = f", {by}" if by else ""
    say(f"adjusted in {time.time() - t:.1f} s: {int(seen.sum()):,} observations, {err:.2f} px{peak}{by}")
    rot[photos], pos[photos] = r, p
    full = np.zeros((len(sv.params), k.shape[1]))
    full[used] = k
    if len(photos) > job["chunk_photos"] and len(photos) > capacity:
        base_rot, base_pos = rot.copy(), pos.copy()
        chunks = split(sv, photos, capacity)
        share = min(1.0, OBS_PER_PHOTO * len(photos) / have)
        for n, (own, near) in enumerate(chunks):
            t = time.time()
            cr, cp, _, _, cseen, cerr = gpu.adjust(sv, near, base_rot, base_pos, full, [(FINE, False)], share,
                                                   lens=False, gps=held)
            s, sr, st, off = similarity(cp, base_pos[near])
            mine = np.isin(near, own) & (cseen >= 10)
            pos[near[mine]] = s * cp[mine] @ sr.T + st
            rot[near[mine]] = np.einsum("nij,kj->nik", cr[mine], sr)
            say(f"chunk {n + 1} of {len(chunks)}: {len(own):,} photos + {len(near) - len(own):,} "
                f"neighbours, {cerr:.2f} px, moved {off:.3f} m, {time.time() - t:.0f} s")
    ok = seen >= 10
    if not ok.all():
        say(f"{int((~ok).sum())} photos have too few matches to place: "
            + ", ".join(sv.names[i] for i in photos[~ok][:5]))
    photos = photos[ok]
    which, cams = np.unique(sv.cameras[photos], return_inverse=True)
    cams = cams.reshape(-1)
    t = time.time()
    xyz, at, err, obs = gpu.dense_points(sv, photos, rot[photos], pos[photos], full[which], cams)
    rgb = colours(sv, at, Path(job["images"]))
    say(f"{len(xyz):,} points from {obs:,} observations, {err:.2f} px, {time.time() - t:.0f} s")
    sizes = np.array([sv.stored_sizes[np.flatnonzero(sv.cameras == c)[0]][::-1] for c in which])
    report = focal_report(sv, full, which, Path(job["images"]))
    stored = sv.stored(full[which], which)
    seen = np.full(len(which), np.nan)  # How far from its axis each fisheye camera sees, in radians.
    for k, c in enumerate(which):
        if sv.fisheyes[c]:
            from engine.sfm.fisheye import Circle, theta_max
            circle = sv.circles[c]
            seen[k] = theta_max(stored[k], *sizes[k], None if circle is None else Circle(*circle))
            say(f"lens of {sv.camera_name(int(c))}: k {', '.join(f'{v:+.4f}' for v in stored[k, 4:8])}, "
                f"sees up to {np.degrees(seen[k]):.1f} degrees from its axis")
    for entry in report:
        change = f" ({entry['change']:+.1%} from EXIF)" if entry["change"] is not None else ""
        say(f"focal length of {entry['camera']}: {entry['found']:,.1f} px{change}, started "
            f"{FOCAL_STARTS[entry['source']]}")
        if entry["change"] is not None and abs(entry["change"]) > FOCAL_WARN:
            say(f"warning: the focal length of {entry['camera']} moved {entry['change']:+.0%} from its EXIF value")
    return dict(names=np.array([sv.names[i] for i in photos]), rotations=rot[photos], centres=pos[photos],
                camera=cams, params=stored, cubes=sv.cubes[which], fisheyes=sv.fisheyes[which],
                theta_max=seen, sizes=sizes, points=xyz,
                colours=rgb, error=err, focal=report,
                adjusted=dict(photos=photos, rot=rot, pos=pos, params=full, used=used, at=at))


def focal_changes(sv: Survey, params: np.ndarray, used: np.ndarray) -> dict[int, float]:
    """camera -> f / f_exif - 1 of the ``used`` cameras with an EXIF focal length."""
    return {int(c): float(f / sv.exif[c] - 1) for c, f in zip(used, params[:, 0]) if sv.known[c]}


def focal_report(sv: Survey, params: np.ndarray, which: np.ndarray, images: Path | None = None) -> list[dict]:
    """Each camera's focal length against where it started, in stored pixels: alignment.json's
    "focal". ``source``: 35mm or focal plane (the EXIF rule), matches (focal.estimate) or guess."""
    from engine.sfm.correspondences import exif_focal
    out = []
    for c in which:
        if sv.cubes[c]:
            continue
        scale, found = float(sv.pixel[c]), float(params[c, 0])
        exif = float(sv.exif[c]) * scale if sv.known[c] else None
        source = "matches" if int(c) in sv.found else "fisheye" if sv.fisheyes[c] else "guess"
        if exif is not None:
            w, h = sv.stored_sizes[np.flatnonzero(sv.cameras == c)[0]][::-1]
            first = sv.names[np.flatnonzero(sv.cameras == c)[0]]
            source = exif_focal(images / first, int(w), int(h))[1] if images is not None else "exif"
        out.append(dict(camera=sv.camera_name(c, images), exif=None if exif is None else round(exif, 1),
                        source=source, found=round(found * scale, 1),
                        change=None if exif is None else round(found * scale / exif - 1, 4)))
    return out
