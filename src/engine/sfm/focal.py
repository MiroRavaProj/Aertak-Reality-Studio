# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The focal length of cameras whose photos do not record it (video frames, edited photos), from
the matches: a pair's fundamental matrix F gives an essential matrix K^T F K, with two equal
singular values, only at the true focal length. Every pair votes, and the length that most of them
agree on wins, if random halves of the photos find it too: flat ground and steady flight fit almost
any length. Relative poses found with a wrong guess are wrong, and clips then join crooked."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

MIN_MATCHES = 50
MIN_PAIRS = 10
MAX_PAIRS = 500
EPIPOLAR_PX = 1.5
RANGE = 0.25, 5.0    # focal lengths tried, in image widths (the longer side)
SHORTEST = 0.35      # shorter (wider than 110 degrees) is no answer: no ordinary lens is, and weak matches often end there
SOFT = 0.02          # singular value mismatch beyond which a pair's vote fades
TELLING = 0.05       # what the typical length must cost: below it every length fits
DRAWS = 20           # random halves of the photos,
AGREE = 1.2          # which must find the same length, to this factor


def _fundamental(a: np.ndarray, b: np.ndarray, width: float) -> np.ndarray | None:
    """The fundamental matrix, for image widths, of matches a, b in pixels from the centre. It is sought in
    pixels: in image widths MAGSAC returns matrices tens of pixels off once some matches are false."""
    try:
        F, _ = cv2.findFundamentalMat(a, b, cv2.USAC_MAGSAC, EPIPOLAR_PX, 0.999, 2000)
    except cv2.error:
        return None
    if F is None or F.shape != (3, 3) or not np.isfinite(F).all():
        return None
    F = F * np.outer([width, width, 1.0], [width, width, 1.0])
    return F / np.linalg.norm(F)


def vote(F: np.ndarray, pairs: np.ndarray) -> float | None:
    """The focal length most of the fundamental matrices (n, 3, 3), of centred points, agree on; ``pairs``
    (n, 2) are their photos. None when they do not single one out (flat ground seen straight down, too
    little motion)."""
    def cost(lengths):
        out = []
        for f in lengths:
            K = np.array([f, f, 1.0])
            s = np.linalg.svd(K[:, None] * F * K, compute_uv=False)
            out.append(np.log1p(((s[:, 0] - s[:, 1]) / (s[:, 0] + s[:, 1]) / SOFT) ** 2))
        return np.array(out)  # (lengths, pairs)

    grid = np.geomspace(*RANGE, 128)
    each = cost(grid)
    costs = each.mean(1)
    k = int(np.argmin(costs))
    if k == len(grid) - 1 or grid[k] < SHORTEST or np.median(costs) < TELLING:
        return None
    rng, photos, found = np.random.default_rng(0), np.unique(pairs), []
    for _ in range(DRAWS):
        half = np.isin(pairs, rng.choice(photos, len(photos) // 2, replace=False)).all(1)
        if half.sum() >= MIN_PAIRS // 2:
            found.append(grid[np.argmin(each[:, half].mean(1))])
    if len(found) < DRAWS // 2 or max(found) > AGREE * min(found):
        return None
    fine = np.geomspace(grid[k - 1], grid[k + 1], 41)
    return float(fine[np.argmin(cost(fine).mean(1))])


def fundamentals(kp: list[np.ndarray], pairs: list, photos: np.ndarray, centre: np.ndarray,
                 width: float) -> tuple[np.ndarray, np.ndarray]:
    """(F (n, 3, 3) for image widths, their photos (n, 2)) of at most MAX_PAIRS of the matched pairs
    of ``photos`` (a mask)."""
    own = [p for p in pairs if photos[p[0]] and photos[p[1]] and len(p[2]) >= MIN_MATCHES]
    if len(own) > MAX_PAIRS:
        own = [own[k] for k in np.random.default_rng(0).choice(len(own), MAX_PAIRS, replace=False)]

    def one(pair):
        i, j, m = pair
        return _fundamental(kp[i][m[:, 0]] - centre, kp[j][m[:, 1]] - centre, width)

    with ThreadPoolExecutor(8) as pool:
        found = [(F, pair[:2]) for F, pair in zip(pool.map(one, own), own) if F is not None]
    return (np.stack([F for F, _ in found]) if found else np.zeros((0, 3, 3)),
            np.array([p for _, p in found], int).reshape(-1, 2))


def estimate(kp: list[np.ndarray], pairs: list, photos: np.ndarray, centre: np.ndarray, width: float,
             graph: bool = True) -> tuple[float | None, str]:
    """(focal length in px, how) of the camera that took ``photos`` (a mask), from its matched pairs:
    "vote" when the pairs single one out, else with ``graph`` "graph" from the view-graph calibration
    (:func:`calibrated`) when it holds; (None, "") when neither tells it."""
    F, own = fundamentals(kp, pairs, photos, centre, width)
    if len(F) < MIN_PAIRS:
        return None, ""
    f = vote(F, own)
    if f is not None:
        return f * width, "vote"
    f = calibrated(F, own) if graph else None
    return (None, "") if f is None else (f * width, "graph")


STARTS = np.geomspace(0.35, 3.0, 10)  # in image widths: the calibration of one start finds the nearest minimum
HALVES = 6                            # random halves of the photos,
MAJORITY = 2 / 3                      # this share of which must find the same length, to AGREE


def _least(F: np.ndarray) -> float | None:
    cameras = np.zeros((len(F), 2), int)
    tries = [calibrate(F, cameras, np.array([f0]), np.array([True])) for f0 in STARTS]
    tries = [(cost, float(f[0])) for f, done, cost in tries if done[0]]
    return min(tries)[1] if tries else None


def calibrated(F: np.ndarray, pairs: np.ndarray) -> float | None:
    """The focal length (image widths) of one camera from its pairs' F (for image widths, of the photos
    ``pairs``) by :func:`calibrate`, the least costly of those from STARTS; None when it is no ordinary
    lens, or most random halves of the photos do not find it too: as for :func:`vote`, flat ground
    and steady flight fit almost any length, and false matches some length."""
    f = _least(F)
    if f is None or not SHORTEST <= f <= RANGE[1] / 2:
        return None
    rng, photos, agree = np.random.default_rng(0), np.unique(pairs), 0
    for _ in range(HALVES):
        half = np.isin(pairs, rng.choice(photos, len(photos) // 2, replace=False)).all(1)
        g = _least(F[half]) if half.sum() >= MIN_PAIRS // 2 else None
        agree += g is not None and f / AGREE <= g <= f * AGREE
    return f if agree >= MAJORITY * HALVES else None


# View-graph calibration (#86): every pair's F constrains the focal lengths of its two cameras through
# the equal singular values of K_j^T F K_i (Fetzer et al. 2020, "Stable intrinsic auto-calibration from
# fundamental matrices of devices with uncorrelated camera parameters", in the form GLOMAP uses: Sweeney
# et al. 2015). All cameras are fitted at once, in log focal, with a robust (Cauchy) loss.
SCALE = 32.0          # the equations have a trivial solution with both focal lengths 1: work away from it
CAUCHY = 0.01
MAX_RATIO = 10.0      # how far from its start a focal length may go
MIN_EDGES = 3         # pairs a camera needs to be calibrated
ITERATIONS = 100


def _constraints(F: np.ndarray, fa: np.ndarray, fb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(ok, d01, d12): two quadratic constraints per pair (4 coefficients each) in the squared focal
    lengths of its cameras, relative to ``fa``, ``fb`` (F for centred points)."""
    Ka = np.stack([np.diag([f / SCALE, f / SCALE, 1.0]) for f in fa]) if len(F) else np.zeros((0, 3, 3))
    Kb = np.stack([np.diag([f / SCALE, f / SCALE, 1.0]) for f in fb]) if len(F) else np.zeros((0, 3, 3))
    G = np.einsum("nba,nbc,ncd->nad", Kb, F, Ka)
    big = np.abs(G).reshape(len(G), -1).max(1)
    ok = np.isfinite(G).reshape(len(G), -1).all(1) & (big > 0)
    G = G / np.where(ok, big, 1.0)[:, None, None]
    U, sv, Vt = np.linalg.svd(G)
    ok &= sv[:, 1] > 1e-7 * sv[:, 0]
    v0, v1, u0, u1 = Vt[:, 0], Vt[:, 1], U[:, :, 0], U[:, :, 1]
    s0, s1 = sv[:, 0], sv[:, 1]
    ai = np.stack([s0 * s0 * (v0[:, 0] ** 2 + v0[:, 1] ** 2), s0 * s1 * (v0[:, 0] * v1[:, 0] + v0[:, 1] * v1[:, 1]),
                   s1 * s1 * (v1[:, 0] ** 2 + v1[:, 1] ** 2)], 1)
    bi = np.stack([s0 * s0 * v0[:, 2] ** 2, s0 * s1 * v0[:, 2] * v1[:, 2], s1 * s1 * v1[:, 2] ** 2], 1)
    aj = np.stack([u1[:, 0] ** 2 + u1[:, 1] ** 2, -(u0[:, 0] * u1[:, 0] + u0[:, 1] * u1[:, 1]),
                   u0[:, 0] ** 2 + u0[:, 1] ** 2], 1)
    bj = np.stack([u1[:, 2] ** 2, -u0[:, 2] * u1[:, 2], u0[:, 2] ** 2], 1)

    def coefficients(u, v):
        return np.stack([ai[:, u] * aj[:, v] - ai[:, v] * aj[:, u], ai[:, u] * bj[:, v] - ai[:, v] * bj[:, u],
                         bi[:, u] * aj[:, v] - bi[:, v] * aj[:, u], bi[:, u] * bj[:, v] - bi[:, v] * bj[:, u]], 1)
    return ok, coefficients(1, 0), coefficients(2, 1)


def _linearize(p: np.ndarray, q: np.ndarray, la: np.ndarray, lb: np.ndarray):
    """(residuals (n, 2), d/d log fa (n, 2), d/d log fb (n, 2), ok (n,))."""
    x = SCALE * SCALE * np.exp(2 * la)
    y = SCALE * SCALE * np.exp(2 * lb)
    da, db = y * p[:, 0] + p[:, 1], x * q[:, 0] + q[:, 2]
    sa = np.maximum(np.maximum(np.abs(y * p[:, 0]), np.abs(p[:, 1])), 1e-30)
    sb = np.maximum(np.maximum(np.abs(x * q[:, 0]), np.abs(q[:, 2])), 1e-30)
    ok = (np.abs(da) >= 1e-12 * sa) & (np.abs(db) >= 1e-12 * sb)
    da, db = np.where(ok, da, 1.0), np.where(ok, db, 1.0)
    ra = (y * p[:, 2] + p[:, 3]) / (x * da)
    rb = (x * q[:, 1] + q[:, 3]) / (y * db)
    r = np.stack([1 + ra, 1 + rb], 1)
    ja = np.stack([-2 * ra, 2 * x * (q[:, 1] * q[:, 2] - q[:, 0] * q[:, 3]) / (y * db * db)], 1)
    jb = np.stack([2 * y * (p[:, 2] * p[:, 1] - p[:, 0] * p[:, 3]) / (x * da * da), -2 * rb], 1)
    ok &= np.isfinite(r).all(1) & np.isfinite(ja).all(1) & np.isfinite(jb).all(1)
    return r, ja, jb, ok


def calibrate(F: np.ndarray, cameras: np.ndarray, focal: np.ndarray, free: np.ndarray
              ) -> tuple[np.ndarray, np.ndarray, float]:
    """(focal, calibrated, cost): the focal lengths of the cameras fitted to all fundamental matrices at once.
    ``F`` (n, 3, 3) for centred points, of pairs of ``cameras`` (n, 2) (the first photo's camera first);
    ``focal`` their starts, in the units of F's points; ``free`` which may change. ``calibrated`` says
    which did: enough pairs agree on them, and they did not run into the bound."""
    focal = np.asarray(focal, float)
    cameras = np.asarray(cameras, int).reshape(-1, 2)
    ok, p, q = _constraints(np.asarray(F, float).reshape(-1, 3, 3), focal[cameras[:, 0]], focal[cameras[:, 1]])
    _, _, _, fine = _linearize(p, q, np.zeros(len(p)), np.zeros(len(p)))
    keep = ok & fine
    a, b, p, q = cameras[keep, 0], cameras[keep, 1], p[keep], q[keep]
    n = len(focal)
    edges = np.bincount(a, minlength=n) + np.bincount(b[a != b], minlength=n)
    free = np.asarray(free, bool) & (edges >= MIN_EDGES)
    c2, bound = CAUCHY * CAUCHY, np.log(MAX_RATIO)

    def cost(x):
        r, _, _, good = _linearize(p, q, x[a], x[b])
        return float(0.5 * c2 * np.log1p((r * r).sum(1) / c2).sum()) if good.all() else np.inf

    x = np.zeros(n)
    now, damping = cost(x), 1e-3
    for _ in range(ITERATIONS if free.any() else 0):
        r, ja, jb, good = _linearize(p, q, x[a], x[b])
        w = good / (1 + (r * r).sum(1) / c2)
        ja, jb = ja * free[a][:, None], jb * free[b][:, None]
        H, g = np.zeros((n, n)), np.zeros(n)
        for k in range(2):
            np.add.at(g, a, -w * ja[:, k] * r[:, k])
            np.add.at(g, b, -w * jb[:, k] * r[:, k])
            np.add.at(H, (a, a), w * ja[:, k] ** 2)
            np.add.at(H, (b, b), w * jb[:, k] ** 2)
            np.add.at(H, (a, b), w * ja[:, k] * jb[:, k])
            np.add.at(H, (b, a), w * ja[:, k] * jb[:, k])
        d = np.maximum(np.diag(H), 1e-12)
        step = np.zeros(n)
        f = np.flatnonzero(free)
        step[f] = np.linalg.solve(H[np.ix_(f, f)] + np.diag(damping * d[f]), g[f])
        trial = np.clip(x + step, -bound, bound)
        after = cost(trial)
        if np.isfinite(after) and after < now:
            change = (now - after) / max(now, 1e-30)
            x, now, damping = trial, after, max(1e-12, damping * 0.5)
            if change < 1e-6:
                break
        else:
            damping = min(1e12, damping * 4)
    r, ja, jb, good = _linearize(p, q, x[a], x[b])
    sq = (r * r).sum(1)
    use = good & (sq <= 4)
    w = use / (1 + sq / c2)
    support = np.bincount(a[use], minlength=n) + np.bincount(b[use & (a != b)], minlength=n)
    information = np.zeros(n)
    same = a == b
    np.add.at(information, a[same], (w[same, None] * (ja[same] + jb[same]) ** 2).sum(1))
    np.add.at(information, a[~same], (w[~same, None] * ja[~same] ** 2).sum(1))
    np.add.at(information, b[~same], (w[~same, None] * jb[~same] ** 2).sum(1))
    done = free & (support >= MIN_EDGES) & (information > 1e-12) & np.isfinite(x) & (np.abs(x) < bound - 1e-6)
    return np.where(done, focal * np.exp(x), focal), done, now
