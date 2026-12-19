# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""One appearance for a whole survey (#78): each photo's exposure and white balance, solved once after
the alignment from the colours its points have in every photo that shows them.

A point has one colour, so in linear light and in stops (log2) what photo i records of point j is

    log2 y_ijc = a_ic + s_jc + k * lens_ij

with a_ic the photo's gain in channel c (exposure and white balance), s_jc the point's reflectance and
lens_ij the cos^4 falloff of the lens where the point is in the picture, of strength k (the trainer's lens
strength: 0 flat, 1 natural). It is solved by robust (Huber) least squares: up to 20 rounds of reweighting,
each an exact weighted solve (the reflectances eliminated, the photos' equations factored), as plain
alternation between gains and reflectances takes hundreds of rounds to carry a correction along a survey.
The gauge is the gain gauge of #75: the mean over photos of 2^a_ic is 1 in every channel, so the canonical
appearance is the average photo in linear light. Photos with too few samples keep a neutral gain, or, when
their EXIF records it, their exposure (#75) with the survey's mean white balance.

The survey's scene keeps no 2D observations, so which points a photo shows is found again: the points are
projected into it and those hidden behind nearer ones are left out. A scene that has its observations
(``points2D`` in ``images.bin``) uses them. Nothing here needs GPS or a coordinate system."""
from __future__ import annotations

import json
import math
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

PRIOR_FILE = "appearance-prior.json"  # Beside the scene's sparse/ folder, and copied into every tile's.
VERSION = 1
LOW, HIGH = 0.06, 0.93  # Recorded (sRGB) values outside these are in the noise or clipped: not used.
MOST_POINTS = 300  # Per photo, spread over its picture.
LEAST_PHOTOS = 3  # A point shown by fewer tells nothing reliable about the photos.
LEAST_SAMPLES = 50  # A photo with fewer keeps a neutral gain (or its EXIF exposure), flagged.
ROUNDS = 20
HUBER = 1.345 * 1.4826  # Times the median absolute residual: the Huber threshold, as for Gaussian noise.
LEAST_HUBER = 0.02  # Stops: the threshold never goes below this (about an 8-bit step of a mid grey).
EXIF_REACH = 2.0  # Stops around the median that an EXIF exposure may lie (HDR, strong tone mapping).
EXIF_NEIGHBOURS = 9  # Solved photos taken nearest in time that bring an EXIF exposure to the solve's scale.
# Median absolute residual (stops) above which the prior is not used. On a synthetic survey of 300 photos (300
# samples each, 20% outliers) the errors grow with it in proportion: at 0.25 the median photo's gains are 0.02
# stops off and the mean gain of an 80-photo tile, its anchor, at most 0.035 stops (2.4%: within the 3% of the
# worst seam #78 allows). Past it the photos disagree with "one point, one colour" (water, glass, wet roofs,
# changing light) more than the gains can say.
GOOD_RESIDUAL = 0.25
SPREAD = (20, 15)  # Cells across a picture, for points spread over it.
WANTED = 450  # Points a photo is meant to show before it is thinned to MOST_POINTS.
# A point this much farther than the nearest in its part of the picture is hidden behind it. Of 0.02, 0.05,
# 0.1 and no test, 0.02 gave the smallest residual on Charlie (0.15 stops) and Campogalliano (0.21).
DEPTH = 0.02
SOURCES = ("tracks", "exif", "neutral")
ALONE = 64  # Photos up to which sampling them in one process is quicker than starting more.
PROCESSES = 16  # At most: more only take longer to start (Frana, 648 photos: 6.4 s with 16, 6.7 with 32).


def exif_exposure(path) -> float | None:
    """log2(t ISO / N^2) of the photo at ``path`` from its EXIF exposure time, f-number and ISO; None when
    one is missing or invalid, or the file cannot be read."""
    from PIL import Image

    from engine.survey.photos import exposure_of
    try:
        with Image.open(path) as im:
            exif = im.getexif()
            return exposure_of(exif, exif.get_ifd(0x8769))
    except (OSError, ValueError, SyntaxError):
        return None


@dataclass
class PhotoPrior:
    """One photo's appearance in the survey's gauge."""
    gain_stops: tuple[float, float, float]  # r, g, b
    samples: int = 0  # Track samples the solve used for it; of a flagged photo, the usable ones it had.
    source: str = "tracks"  # One of SOURCES.

    @property
    def exposure(self) -> float:
        """Stops: the mean of the three gains."""
        return float(np.mean(self.gain_stops))

    @property
    def white_balance(self) -> tuple[float, float]:
        """The red and blue gains in stops relative to the exposure (the ISP's two white-balance stops)."""
        e = self.exposure
        return float(self.gain_stops[0] - e), float(self.gain_stops[2] - e)

    @property
    def flagged(self) -> bool:
        """Not solved from tracks: too few usable samples."""
        return self.source != "tracks"


@dataclass
class Prior:
    """Every photo's gains, the fit's median absolute residual (stops), and whether it is good enough to use."""
    photos: dict[str, PhotoPrior] = field(default_factory=dict)
    residual_stops: float = math.nan
    usable: bool = False
    lens_strength: float = 0.0
    points: int = 0  # Points the solve used.

    @property
    def flagged(self) -> int:
        return sum(p.flagged for p in self.photos.values())

    def count(self, source: str) -> int:
        return sum(p.source == source for p in self.photos.values())

    def gains(self, names) -> np.ndarray:
        """(len(names), 3) gains in stops; 0 for photos it does not know."""
        return np.array([self.photos[n].gain_stops if n in self.photos else (0.0, 0.0, 0.0) for n in names],
                        np.float64).reshape(-1, 3)

    def summary(self) -> str:
        n, solved = len(self.photos), self.count("tracks")
        flagged = f", {n - solved:,} flagged ({self.count('exif'):,} from EXIF, {self.count('neutral'):,} neutral)" \
            if solved < n else ""
        said = (f"{solved:,} of {n:,} photos from {self.points:,} points{flagged}, median residual "
                f"{self.residual_stops:.3f} stops, lens strength {self.lens_strength:.2f}")
        return said if self.usable else said + ": not used (the photos do not agree well enough)"

    def to_json(self) -> dict:
        return {"version": VERSION, "units": "stops", "gauge": "mean of 2^gain over the photos is 1 per channel",
                "residual_stops": _finite(self.residual_stops), "usable": self.usable,
                "lens_strength": self.lens_strength, "points": self.points,
                "photos": {name: {"gain_stops": [round(float(v), 6) for v in p.gain_stops],
                                  "exposure": round(p.exposure, 6),
                                  "white_balance": [round(v, 6) for v in p.white_balance],
                                  "samples": int(p.samples), "source": p.source}
                           for name, p in self.photos.items()}}

    @staticmethod
    def from_json(d: dict) -> "Prior":
        photos = {name: PhotoPrior(tuple(float(v) for v in p["gain_stops"]), int(p.get("samples", 0)),
                                   str(p.get("source", "tracks")))
                  for name, p in d["photos"].items()}
        residual = d.get("residual_stops")
        return Prior(photos, math.nan if residual is None else float(residual), bool(d.get("usable", False)),
                     float(d.get("lens_strength", 0.0)), int(d.get("points", 0)))

    def write(self, path) -> None:
        path = Path(path)
        fresh = path.with_name(path.name + ".tmp")
        fresh.write_text(json.dumps(self.to_json(), indent=1), encoding="utf-8")
        fresh.replace(path)

    @staticmethod
    def read(path) -> "Prior | None":
        """The prior written at ``path``; None when there is none, or it cannot be read or is of a later version."""
        try:
            d = json.loads(Path(path).read_text(encoding="utf-8"))
            if int(d.get("version", 0)) > VERSION or int(d.get("version", 0)) < 1:
                return None
            return Prior.from_json(d)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return None


def read(path) -> Prior | None:
    return Prior.read(path)


def _finite(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


def anchor_for_tile(prior: Prior | None, names) -> np.ndarray:
    """The mean gains (stops, r g b) a tile of these photos must keep: log2 of the mean of 2^gain over them,
    in the gain gauge. Photos the prior does not know count as 0."""
    names = list(names)
    if not names:
        return np.zeros(3)
    rows = prior.gains(names) if prior is not None else np.zeros((len(names), 3))
    return np.log2(np.mean(np.exp2(rows), axis=0))


def share(scene, targets) -> None:
    """Give each target scene folder the scene's prior: a copy, or none when the scene has none."""
    source = Path(scene) / PRIOR_FILE
    for target in targets:
        copy = Path(target) / PRIOR_FILE
        if copy.resolve() == source.resolve():
            continue
        if source.is_file():
            shutil.copyfile(source, copy)
        else:
            copy.unlink(missing_ok=True)


@dataclass
class Fit:
    """What :func:`fit` found, per photo index."""
    gains: np.ndarray  # (photos, channels) stops; 0 where not solved
    samples: np.ndarray  # (photos,) samples used; of a photo left out, the usable samples it had
    solved: np.ndarray  # (photos,) bool
    residual: float  # median absolute residual over the samples used, stops
    strength: float  # lens strength used or found
    points: int  # points used


def fit(photo, point, values, photos: int, lens=None, strength: float | None = None,
        rounds: int = ROUNDS) -> Fit:
    """Each photo's gain per channel from ``values`` (k, channels): log2 of the linear value photo ``photo[k]``
    recorded of point ``point[k]``. ``lens`` (k,): the falloff's log2 gain at strength 1 there; ``strength``
    None fits it (0 to 2). Points shown by fewer than ``LEAST_PHOTOS`` photos and photos with fewer than
    ``LEAST_SAMPLES`` samples are left out, until none is left. Within every group of photos joined by shared
    points (one group in a connected survey) the mean of 2^gain is 1 per channel."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    photo = np.asarray(photo, np.int64).ravel()
    point = np.asarray(point, np.int64).ravel()
    y = np.asarray(values, np.float64)
    y = y[:, None] if y.ndim == 1 else y
    x = np.zeros(len(photo)) if lens is None else np.asarray(lens, np.float64).ravel()
    channels = y.shape[1]
    gains = np.zeros((photos, channels))
    keep = np.isfinite(y).all(axis=1) & np.isfinite(x) & (photo >= 0) & (photo < photos)
    if keep.any():  # One sample per photo and point.
        at = np.flatnonzero(keep)
        low, high = int(point[at].min()), int(point[at].max())
        _, first = np.unique(photo[at] * (high - low + 1) + point[at] - low, return_index=True)
        keep[:] = False
        keep[at[first]] = True
    had = np.bincount(photo[keep], minlength=photos)
    while keep.any():
        at = np.flatnonzero(keep)
        per_photo = np.bincount(photo[at], minlength=photos)
        _, inverse, per_point = np.unique(point[at], return_inverse=True, return_counts=True)
        ok = (per_photo[photo[at]] >= LEAST_SAMPLES) & (per_point[inverse] >= LEAST_PHOTOS)
        if ok.all():
            break
        keep[at[~ok]] = False
    none = Fit(gains, had, np.zeros(photos, bool), math.nan, 0.0 if strength is None else float(strength), 0)
    if not keep.any():
        return none
    used, i = np.unique(photo[keep], return_inverse=True)
    points, j = np.unique(point[keep], return_inverse=True)
    y, x = y[keep], x[keep]
    n_i, n_j = len(used), len(points)
    # The gauge is free per group of photos joined by points: one photo of each is held at 0 while solving.
    graph = coo_matrix((np.ones(len(i)), (i, n_i + j)), shape=(n_i + n_j, n_i + n_j))
    groups, label = connected_components(graph, directed=False)
    label = label[:n_i]
    held = np.zeros(n_i, bool)
    held[np.unique(label, return_index=True)[1]] = True
    free = np.flatnonzero(~held)
    fitting = strength is None and np.ptp(x) > 1e-6
    k = 0.0 if strength is None else float(strength)
    system = _Normal(i, j, n_i, n_j, free)
    w, a = np.ones(len(y)), np.zeros((n_i, channels))
    for _ in range(rounds):
        before, k_before = a, k
        data = np.column_stack([y - k * x[:, None], x]) if fitting else y - k * x[:, None]
        found, rest = system.solve(w, data)
        a, r = found[:, :channels], rest[:, :channels]
        if fitting:  # Everything is linear in the strength: its best value for these weights, in one step.
            q = rest[:, channels:]
            step = np.sum(w[:, None] * q * r) / max(channels * float(np.sum(w * q[:, 0] ** 2)), 1e-12)
            step = float(np.clip(k + step, 0.0, 2.0)) - k
            k, a, r = k + step, a - step * found[:, channels:], r - step * q
        # Huber weights, one per sample: what makes a sample wrong (a hidden point, a reflection) is wrong in
        # every channel.
        delta = max(LEAST_HUBER, HUBER * float(np.median(np.abs(r))))
        w = np.minimum(1.0, delta / np.maximum(np.sqrt(np.mean(r * r, axis=1)), 1e-12))
        if np.max(np.abs(a - before)) < 1e-4 and abs(k - k_before) < 1e-4:  # Settled, far below the noise.
            break
    residual = float(np.median(np.abs(r)))
    # The gain gauge per group: one group's gains relative to another's are not seen.
    for c in range(channels):
        mean = np.bincount(label, np.exp2(a[:, c]), groups) / np.bincount(label, minlength=groups)
        a[:, c] -= np.log2(mean)[label]
    gains[used] = a
    samples = had.copy()
    samples[used] = np.bincount(i, minlength=n_i)
    solved = np.zeros(photos, bool)
    solved[used] = True
    return Fit(gains, samples, solved, residual, k, n_j)


class _Normal:
    """Weighted least squares of d_k = a_i[k] + s_j[k], for several data columns d at once: the reflectances
    s eliminated, the photos' normal equations (a weighted graph Laplacian) factored. Photos not in ``free``
    are held at 0."""

    def __init__(self, i, j, n_i, n_j, free) -> None:
        from scipy.sparse import csr_matrix
        self.i, self.j, self.n_i, self.n_j, self.free = i, j, n_i, n_j, free
        self.b = csr_matrix((np.arange(1.0, len(i) + 1.0), (i, j)), shape=(n_i, n_j))
        self.at = self.b.data.astype(np.int64) - 1  # Which sample each stored entry is.

    def solve(self, w: np.ndarray, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(a (photos, columns), residual (samples, columns)) for weights ``w`` and data ``d``."""
        from scipy.sparse import diags
        from scipy.sparse.linalg import splu
        i, j, n_i, n_j, free = self.i, self.j, self.n_i, self.n_j, self.free
        weight_j = np.bincount(j, w, n_j)
        self.b.data = w[self.at] / np.sqrt(weight_j[j[self.at]])
        a = np.zeros((n_i, d.shape[1]))
        sums = lambda index, n, v: np.stack([np.bincount(index, w * v[:, c], n) for c in range(v.shape[1])], 1)
        mean_j = sums(j, n_j, d) / weight_j[:, None]
        rhs = sums(i, n_i, d - mean_j[j])
        if len(free):
            laplacian = (diags(np.bincount(i, w, n_i)) - self.b @ self.b.T).tocsc()
            a[free] = splu(laplacian[free][:, free].tocsc(), permc_spec="MMD_AT_PLUS_A").solve(rhs[free])
        s = sums(j, n_j, d - a[i]) / weight_j[:, None]
        return a, d - a[i] - s[j]


def prior_from(names: list[str], found: Fit, exif=None, taken=None) -> Prior:
    """The prior of photos ``names`` from :func:`fit`. A photo the fit left out takes its EXIF exposure
    (``exif[name]``, stops) with the survey's mean white balance (equal gains in the gauge), else a gain of
    0. The EXIF exposure is brought to the fit's scale by photos that have both (:func:`exif_offsets`), and
    clamped to ``EXIF_REACH`` around the median. The gain gauge is then taken over every photo that is not
    neutral, so it holds over all of them."""
    gains = found.gains.copy()
    source = np.where(found.solved, "tracks", "neutral").astype(object)
    seen = np.array([np.nan if exif is None or exif.get(n) is None else float(exif[n]) for n in names])
    told = np.isfinite(seen)
    missing = ~found.solved & told
    if missing.any():
        both = found.solved & told
        if both.any():
            when = [None if taken is None else taken.get(n) for n in names]
            ev = seen + exif_offsets(gains.mean(axis=1) - seen, both, when, missing)
        else:
            ev = seen - math.log2(float(np.mean(np.exp2(seen[told]))))
        middle = float(np.median(ev[told]))
        ev = np.clip(ev, middle - EXIF_REACH, middle + EXIF_REACH)
        gains[missing] = ev[missing, None]
        source[missing] = "exif"
    moved = source != "neutral"
    if moved.any():
        gains[moved] -= np.log2(np.mean(np.exp2(gains[moved]), axis=0))
    photos = {name: PhotoPrior(tuple(float(v) for v in gains[k]), int(found.samples[k]), str(source[k]))
              for k, name in enumerate(names)}
    usable = bool(found.solved.any()) and math.isfinite(found.residual) and found.residual <= GOOD_RESIDUAL
    return Prior(photos, found.residual, usable, float(found.strength), int(found.points))


def exif_offsets(offset: np.ndarray, known: np.ndarray, taken: list, wanted=None) -> np.ndarray:
    """For the ``wanted`` photos (all by default), the solve's exposure less the EXIF one, from the other
    photos where it is ``known``: the median over the ``EXIF_NEIGHBOURS`` taken nearest in time in the same
    folder or clip, as the light changes over a day and auto exposure makes up for it, which EXIF alone does
    not see (on Campogalliano, flown from dawn to noon, the error of the exposure from EXIF drops from 2.1
    stops to 0.08); the median over all photos without a time. ``taken``: (stream, time or frame number) of
    each photo, or None."""
    out = np.full(len(offset), float(np.median(offset[known])))
    streams: dict = {}
    for k in np.flatnonzero(known):
        if taken[k] is not None:
            streams.setdefault(taken[k][0], []).append(k)
    streams = {s: (np.array(rows), np.array([float(taken[m][1]) for m in rows])) for s, rows in streams.items()}
    for k in np.flatnonzero(np.ones(len(offset), bool) if wanted is None else wanted):
        if taken[k] is None or taken[k][0] not in streams:
            continue
        rows, times = streams[taken[k][0]]
        others = rows != k
        if others.sum() >= 3:
            near = np.argsort(np.abs(times[others] - float(taken[k][1])), kind="stable")[:EXIF_NEIGHBOURS]
            out[k] = float(np.median(offset[rows[others][near]]))
    return out


def _intrinsics(kind: int, p) -> tuple[float, float, float, float]:
    return tuple(float(v) for v in (p[:4] if kind not in (0, 2, 3) else (p[0], p[0], p[1], p[2])))


class _Sight:
    """Which points a photo shows: in front of it, inside its picture, and not more than ``DEPTH`` farther
    than the nearest point in their part of the picture (what is behind a roof is hidden by it). The points
    are kept in cells of space, so a photo projects only those of the cells in its view."""

    def __init__(self, points: np.ndarray) -> None:
        self.points = points = np.asarray(points, np.float64)
        lo, hi = np.percentile(points, [1.0, 99.0], axis=0)
        size = max(float(np.max(hi - lo)) / 24.0, 1e-9)
        key = np.floor((points - lo) / size).astype(np.int64)
        key -= key.min(axis=0)
        span = key.max(axis=0) + 1
        flat = (key[:, 0] * span[1] + key[:, 1]) * span[2] + key[:, 2]
        self.order = np.argsort(flat, kind="stable")
        _, self.start, self.count = np.unique(flat[self.order], return_index=True, return_counts=True)
        inside = points[self.order]
        self.centre = np.add.reduceat(inside, self.start, axis=0) / self.count[:, None]
        far = np.linalg.norm(inside - np.repeat(self.centre, self.count, axis=0), axis=1)
        self.radius = np.maximum.reduceat(far, self.start)

    def __call__(self, rotation, centre, camera) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(indices of the points shown, their x and y in the picture, in pixels)."""
        _, kind, width, height, params = camera
        fx, fy, cx, cy = _intrinsics(kind, params)
        # Not as matrix products: OpenBLAS crashes when many threads call it at once.
        d = self.centre - centre
        x, y, z = (d[:, 0] * r[0] + d[:, 1] * r[1] + d[:, 2] * r[2] for r in rotation)
        seen = z > -self.radius
        for nx, ny, nz in ((fx, 0.0, cx), (-fx, 0.0, width - cx), (0.0, fy, cy), (0.0, -fy, height - cy)):
            seen &= (nx * x + ny * y + nz * z) / math.sqrt(nx * nx + ny * ny + nz * nz) > -self.radius
        cells = np.flatnonzero(seen)
        empty = np.zeros(0, np.int64), np.zeros(0), np.zeros(0)
        if not len(cells):
            return empty
        count = self.count[cells]
        steps = np.ones(int(count.sum()), np.int64)
        heads = np.cumsum(count)[:-1]
        steps[0] = self.start[cells[0]]
        steps[heads] = self.start[cells[1:]] - (self.start[cells[:-1]] + count[:-1] - 1)
        index = self.order[np.cumsum(steps)]
        d = self.points[index] - centre
        x, y, z = (d[:, 0] * r[0] + d[:, 1] * r[1] + d[:, 2] * r[2] for r in rotation)
        with np.errstate(divide="ignore", invalid="ignore"):
            u, v = fx * x / z + cx, fy * y / z + cy
        at = np.flatnonzero((z > 0) & (u >= 0) & (u < width) & (v >= 0) & (v < height))
        if not len(at):
            return empty
        step = max(width, height) / 64.0
        across = int(width // step + 1)
        part = (u[at] // step).astype(np.int64) + across * (v[at] // step).astype(np.int64)
        nearest = np.full(across * int(height // step + 1), np.inf)
        np.minimum.at(nearest, part, z[at])
        at = at[z[at] <= (1.0 + DEPTH) * nearest[part]]
        return index[at], u[at], v[at]


def spread(u, v, width: float, height: float, rank, most: int = MOST_POINTS) -> np.ndarray:
    """At most ``most`` of the points at (u, v), spread over the picture: the first by ``rank`` of every
    cell of a ``SPREAD`` grid, then the others by rank."""
    if len(u) <= most:
        return np.arange(len(u))
    nx, ny = SPREAD
    cell = (np.clip((np.asarray(u) * nx / width).astype(np.int64), 0, nx - 1)
            + nx * np.clip((np.asarray(v) * ny / height).astype(np.int64), 0, ny - 1))
    order = np.lexsort((rank, cell))
    first = np.r_[True, cell[order][1:] != cell[order][:-1]]
    picked, rest = order[first], order[~first]
    picked = picked[np.argsort(rank[picked], kind="stable")]
    rest = rest[np.argsort(rank[rest], kind="stable")]
    return np.concatenate([picked, rest])[:most]


def read_picture(path: Path, width: int) -> np.ndarray:
    """The picture as float32 sRGB in [0, 1], decoded at about 800 to 1600 pixels across when it is larger."""
    import cv2
    reduce = {1: cv2.IMREAD_COLOR, 2: cv2.IMREAD_REDUCED_COLOR_2, 4: cv2.IMREAD_REDUCED_COLOR_4,
              8: cv2.IMREAD_REDUCED_COLOR_8}[min(8, 1 << max(0, int(math.log2(max(width, 1) / 800))))]
    flags = reduce | cv2.IMREAD_IGNORE_ORIENTATION
    image = cv2.imread(str(path), flags)
    if image is None and path.exists():  # The ANSI file API on Windows: names outside the code page.
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), flags)
    if image is None:
        raise OSError(f"cannot read {path}")
    return cv2.multiply(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), (1.0 / 255.0,) * 4, dtype=cv2.CV_32F)


def sample(image: np.ndarray, x, y) -> tuple[np.ndarray, np.ndarray]:
    """(which of the pixel positions ``x``, ``y`` are far enough inside, their colour there): a 3 x 3
    binomial average over about 1/720 of the picture's width, as the lens fit samples."""
    import cv2
    height, width = image.shape[:2]
    pixels = np.stack([x, y], axis=1).astype(np.float32)
    radius = max(1.0, width / 720)
    inside = (np.minimum(pixels, np.array([width - 1, height - 1], np.float32) - pixels) > radius + 2).all(axis=1)
    if not inside.any():
        return inside, np.zeros((0, 3), np.float32)
    offsets = np.array([(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)], np.float32) * radius
    kernel = np.array([1, 2, 1, 2, 4, 2, 1, 2, 1], np.float32) / 16
    found = []
    # OpenCV remap addresses fewer than 32767 output rows at a time.
    for rows in np.array_split(np.flatnonzero(inside), (int(inside.sum()) + 15999) // 16000):
        uv = pixels[rows, None, :] + offsets
        rgb = cv2.remap(image, uv[:, :, 0], uv[:, :, 1], cv2.INTER_LINEAR)
        found.append(np.einsum("nkc,k->nc", rgb[..., :3], kernel))
    return inside, np.concatenate(found)


def _tracks(sparse: Path, names: list[str]):
    """Each photo's observations (xy, point ids) when the model keeps them, else None."""
    from engine.data.colmap import _parse_images_bin
    records = {r["name"]: r.get("tracks") for r in _parse_images_bin(sparse / "images.bin", set(names))}
    have = sum(records.get(n) is not None and len(records[n]) > 0 for n in names)
    return records if have >= max(1, len(names) // 2) else None


class _Survey:
    """A scene's photos and points, and which of them each photo samples (:meth:`samples`). Built again in
    every process that samples photos."""

    def __init__(self, scene: Path) -> None:
        from engine.sfm import cube
        from engine.survey import colmap_io as io
        self.scene = scene
        sparse = scene / "sparse" / "0"
        if not (sparse / "images.bin").is_file():
            raise ValueError(f"no binary COLMAP model in {sparse}")
        self.model = model = io.read_model(sparse)
        self.names = names = model.names
        self.cams = {c[0]: c for c in io.read_cameras(model.cameras_bin)}
        self.faces = np.array([cube.split_name(n)[1] is not None for n in names], bool)
        self.observed = observed = _tracks(sparse, names)
        rng = np.random.default_rng(78)
        self.sight = None
        if observed is not None:
            ids = np.unique(np.concatenate([observed[n]["id"] for n in names if observed.get(n) is not None]))
            self.dense = {n: np.searchsorted(ids, observed[n]["id"]) for n in names if observed.get(n) is not None}
            self.rank = rng.permutation(len(ids))
            self.shows = np.bincount(np.concatenate([np.unique(d) for d in self.dense.values()]), minlength=len(ids))
        else:
            if not len(model.points):
                raise ValueError("the scene has no points")
            self.rank = rng.permutation(len(model.points))
            self.sight = _Sight(model.points)
        self.chosen = float(len(self.rank))

    def choose(self) -> float:
        """Points of a lower rank than this are sampled: as many as make about ``WANTED`` in a photo."""
        if self.sight is None:
            typical = np.mean([np.sum(self.shows[d] >= LEAST_PHOTOS) for d in self.dense.values()])
        else:
            probe = np.unique(np.linspace(0, len(self.names) - 1, min(len(self.names), 24)).astype(int))
            typical = np.mean([len(self.sight(self.model.rotations[k], self.model.centres[k],
                                              self.cams[self.model.camera_ids[k]])[0]) for k in probe])
        self.chosen = min(1.0, WANTED / max(float(typical), 1.0)) * len(self.rank)
        return self.chosen

    def samples(self, k: int):
        """Photo ``k``'s samples: (point indices, log2 linear rgb, the lens's log2 gain at strength 1); None
        when it has none."""
        from engine.common.color import srgb_to_linear
        name, camera = self.names[k], self.cams[self.model.camera_ids[k]]
        _, kind, width, height, params = camera
        rank = self.rank
        if self.sight is None:
            if self.observed.get(name) is None:
                return None
            index, xy = self.dense[name], np.asarray(self.observed[name]["xy"], np.float64)
            good = (self.shows[index] >= LEAST_PHOTOS) & (rank[index] < self.chosen)
            index, u, v = index[good], xy[good, 0], xy[good, 1]
        else:
            index, u, v = self.sight(self.model.rotations[k], self.model.centres[k], camera)
            good = rank[index] < self.chosen
            index, u, v = index[good], u[good], v[good]
        pick = spread(u, v, width, height, rank[index])
        index, u, v = index[pick], u[pick], v[pick]
        if not len(index):
            return None
        try:
            image = read_picture(self.scene / "images" / name, width)
        except OSError:  # A photo that cannot be read has no samples: it is flagged.
            return None
        sx, sy = image.shape[1] / width, image.shape[0] / height
        inside, rgb = sample(image, u * sx - 0.5, v * sy - 0.5)
        clean = ((rgb > LOW) & (rgb < HIGH)).all(axis=1)
        index, u, v, rgb = index[inside][clean], u[inside][clean], v[inside][clean], rgb[clean]
        fx, fy, cx, cy = _intrinsics(kind, params)
        if self.faces[k]:  # A panorama's faces have no lens whose edges darken.
            lens = np.zeros(len(index))
        else:
            lens = -2.0 * np.log2(1.0 + ((u - cx) / fx) ** 2 + ((v - cy) / fy) ** 2)
        return index, np.log2(np.maximum(srgb_to_linear(rgb), 1e-6)), lens


_SURVEYS: dict[str, _Survey] = {}  # In a process that samples photos: the scene it was given.


def _samples_of(scene: str, chosen: float, photos: list[int]) -> list:
    if scene not in _SURVEYS:
        _SURVEYS.clear()
        _SURVEYS[scene] = _Survey(Path(scene))
    survey = _SURVEYS[scene]
    survey.chosen = chosen
    return [survey.samples(k) for k in photos]


def solve(scene_dir, exif=None, strength: float | None = None, workers: int | None = None,
          taken=None) -> Prior:
    """The appearance prior of the COLMAP scene in ``scene_dir`` (binary ``sparse/0`` and ``images/``).

    ``exif``: EXIF exposures in stops by photo name (a panorama's faces take their photo's), for the photos
    the tracks do not solve; ``taken``: (stream, time) of the photos by name, to bring those to the solve's
    scale (:func:`exif_offsets`). ``strength``: the lens's cos^4 strength, None to fit it. The photos are
    sampled in ``workers`` processes (by default one per core up to ``PROCESSES``, for more than ``ALONE``
    photos)."""
    from itertools import repeat

    from engine.sfm import cube
    from engine.sfm.workers import count, processes
    scene = Path(scene_dir)
    survey = _Survey(scene)
    chosen = survey.choose()
    names = survey.names
    workers = (count(len(names), PROCESSES) if len(names) > ALONE else 1) if workers is None else workers
    if workers <= 1:
        found = [survey.samples(k) for k in range(len(names))]
    else:
        parts = [part.tolist() for part in np.array_split(np.arange(len(names)), min(len(names), 4 * workers))]
        with processes(workers) as pool:
            found = [got for part in pool.map(_samples_of, repeat(str(scene)), repeat(chosen), parts) for got in part]
    photo, point, values, lens = [], [], [], []
    for k, got in enumerate(found):
        if got is not None:
            photo.append(np.full(len(got[0]), k))
            point.append(got[0])
            values.append(got[1])
            lens.append(got[2])
    if not photo:
        result = fit(np.zeros(0), np.zeros(0), np.zeros((0, 3)), len(names), strength=strength)
    else:
        result = fit(np.concatenate(photo), np.concatenate(point), np.concatenate(values), len(names),
                     np.concatenate(lens), strength)

    def by_name(values):
        return values and {n: values.get(n, values.get(cube.split_name(n)[0])) for n in names}
    return prior_from(names, result, by_name(exif), by_name(taken))
