# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The focal length of cameras whose photos do not record it (video frames, edited photos), from
the matches: for every length tried, how far a pair's matches are, in pixels, from the best relative
pose that length allows. Only the true length fits all pairs. Comparing in pixels matters: pairs that
fit every length (flat ground, steady straight flight) then hardly count, where a measure of the
fundamental matrix alone lets them single out a wrong, short length.

The answer counts only when random halves of the photos agree on it. Relative poses found with a wrong
length are wrong, and the model then comes out bent: no answer is better than a wrong one."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

MIN_MATCHES = 50
MIN_PAIRS = 10
MAX_PAIRS = 200
MAX_POINTS = 150     # matches of a pair that are compared
EPIPOLAR_PX = 1.5
RANGE = 0.25, 5.0    # focal lengths tried, in image widths (the longer side);
LENGTHS = 52
SHORTEST = 0.35      # below it (wider than 110 degrees) no ordinary lens is, and weak matches often end there.
NOISE_PX = 0.3       # the least error a pair's matches are taken to have
TELLING = 5.0        # what the typical length must cost a pair more than the best, in squares of its error
FADE = 30.0          # the cost beyond which a pair's say fades
DRAWS = 20           # random halves of the photos,
AGREE = 1.3          # which must find the same length, to this factor
ROUNDS = 10
SHARED = 2, 4, 6, 8   # rounds after which each length also tries the poses of the lengths beside it
TOGETHER = 25        # pairs computed at once

_TURNS = np.array([[[0, 0, 0], [0, 0, -1], [0, 1, 0]], [[0, 0, 1], [0, 0, 0], [-1, 0, 0]],
                   [[0, -1, 0], [1, 0, 0], [0, 0, 0]]], float)
_FLAT = np.diag([1.0, 1.0, 0.0])


def _fundamental(a: np.ndarray, b: np.ndarray, width: float) -> np.ndarray | None:
    """The fundamental matrix of the matches a, b, centred and in image widths. It is sought in pixels: with
    coordinates and a threshold this small MAGSAC returns matrices tens of pixels off."""
    try:
        F, _ = cv2.findFundamentalMat(a * width, b * width, cv2.USAC_MAGSAC, EPIPOLAR_PX, 0.999, 2000)
    except cv2.error:
        return None
    if F is None or F.shape != (3, 3) or not np.isfinite(F).all():
        return None
    F = F * np.outer([width, width, 1.0], [width, width, 1.0])
    return F / np.linalg.norm(F)


def _distance(E: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The matches' (..., n, 3) Sampson distance from ``E`` (..., 3, 3), with its sign, and its divisor."""
    to_b, to_a = a @ np.swapaxes(E, -1, -2), b @ E
    size = np.sqrt(to_b[..., 0] ** 2 + to_b[..., 1] ** 2 + to_a[..., 0] ** 2 + to_a[..., 1] ** 2) + 1e-12
    return (b * to_b).sum(-1) / size, size


def _turn(w: np.ndarray) -> np.ndarray:
    """Rotations (..., 3, 3) by the small vectors ``w`` (..., 3)."""
    half = np.einsum("...k,kij->...ij", w, _TURNS) / 2
    return np.linalg.solve(np.eye(3) - half, np.eye(3) + half)


def _costs(F: np.ndarray, a: np.ndarray, b: np.ndarray, real: np.ndarray, noise: np.ndarray,
           lengths: np.ndarray) -> np.ndarray:
    """What the matches a, b (pairs, n, 2; ``real`` marks those that are not padding) of each pair cost at
    each focal length with the best pose: (pairs, lengths), in squares of the pair's ``noise``."""
    def ahead(x):
        out = np.ones((len(x), len(lengths), x.shape[1], 3))
        out[..., :2] = x[:, None] / lengths[:, None, None]
        return out

    a, b = ahead(a), ahead(b)
    K = np.stack([lengths, lengths, np.ones(len(lengths))], -1)
    U, _, Vt = np.linalg.svd(K[:, :, None] * F[:, None] * K[:, None, :])
    V = np.swapaxes(Vt, -1, -2)
    unit = noise[:, None, None] / lengths[:, None]
    real = real[:, None]

    def cost(U, V):
        r, size = _distance(U @ _FLAT @ np.swapaxes(V, -1, -2), a, b)
        r = r / unit
        return r, size, (9 * np.log1p(r * r / 9) * real).sum(-1)

    r, size, best = cost(U, V)
    damping = np.full(best.shape, 1e-3)
    for k in range(ROUNDS):
        Vt = np.swapaxes(V, -1, -2)
        slopes = [U @ g @ _FLAT @ Vt for g in _TURNS] + [U @ _FLAT @ -g @ Vt for g in _TURNS]
        J = np.stack([(b * (a @ np.swapaxes(M, -1, -2))).sum(-1) / size for M in slopes], -1) / unit[..., None]
        weighted = np.swapaxes(J * (real / (1 + r * r / 9))[..., None], -1, -2)
        H, slope = weighted @ J, (weighted @ r[..., None])
        H = H + (damping * np.trace(H, axis1=-2, axis2=-1) / 6 + 1e-9)[..., None, None] * np.eye(6)
        step = np.clip(-np.linalg.solve(H, slope)[..., 0], -0.3, 0.3)
        U2, V2 = U @ _turn(step[..., :3]), V @ _turn(step[..., 3:])
        r2, size2, new = cost(U2, V2)
        better = new < best
        U, V = np.where(better[..., None, None], U2, U), np.where(better[..., None, None], V2, V)
        r, size = np.where(better[..., None], r2, r), np.where(better[..., None], size2, size)
        best, damping = np.where(better, new, best), np.where(better, damping / 10, damping * 10)
        for step in (1, -1) if k in SHARED else ():  # Else a pair can stay in a poor pose and tell a length it does not.
            U2, V2 = np.roll(U, step, 1), np.roll(V, step, 1)
            r2, size2, new = cost(U2, V2)
            better = new < best
            U, V = np.where(better[..., None, None], U2, U), np.where(better[..., None, None], V2, V)
            r, size = np.where(better[..., None], r2, r), np.where(better[..., None], size2, size)
            best, damping = np.where(better, new, best), np.where(better, 1e-3, damping)
    return best


def _total(costs: np.ndarray) -> np.ndarray:
    """What each length costs all the pairs together; one pair alone cannot decide."""
    return (FADE * np.log1p((costs - costs.min(1, keepdims=True)) / FADE)).sum(0)


def choose(costs: np.ndarray, pairs: np.ndarray, lengths: np.ndarray) -> float | None:
    """The focal length the pairs (n, 2; their photos) agree on, by their ``costs`` (n, lengths);
    None when they do not single one out."""
    total = _total(costs)
    k = int(np.argmin(total))
    if k in (0, len(lengths) - 1) or lengths[k] < SHORTEST or np.median(total) - total[k] < TELLING * len(costs):
        return None
    rng, photos, found = np.random.default_rng(0), np.unique(pairs), []
    for _ in range(DRAWS):
        half = rng.choice(photos, max(2, len(photos) // 2), replace=False)
        some = np.isin(pairs, half).any(1) & (rng.random(len(pairs)) < 0.6)
        if some.sum() >= MIN_PAIRS // 2:
            found.append(lengths[np.argmin(_total(costs[some]))])
    if len(found) < DRAWS // 2 or max(found) > AGREE * min(found):
        return None
    before, here, after = total[k - 1:k + 2]
    between = 0.5 * (before - after) / max(before - 2 * here + after, 1e-12)
    return float(lengths[k] * (lengths[k + 1] / lengths[k]) ** np.clip(between, -0.5, 0.5))


def estimate(kp: list[np.ndarray], pairs: list, photos: np.ndarray, centre: np.ndarray, width: float) -> float | None:
    """The focal length (px) of the camera that took ``photos`` (a mask), from its matched pairs; None when
    they do not tell it."""
    own = [p for p in pairs if photos[p[0]] and photos[p[1]] and len(p[2]) >= MIN_MATCHES]
    rng = np.random.default_rng(0)
    if len(own) > MAX_PAIRS:
        own = [own[k] for k in np.sort(rng.choice(len(own), MAX_PAIRS, replace=False))]

    def one(pair):
        i, j, m = pair
        a, b = (kp[i][m[:, 0]] - centre) / width, (kp[j][m[:, 1]] - centre) / width
        return a, b, _fundamental(a, b, width)

    with ThreadPoolExecutor(8) as pool:
        matched = list(pool.map(one, own))
    F, a, b, real, noise, ids = [], [], [], [], [], []
    for (i, j, _), (p, q, found) in zip(own, matched):
        if found is None:
            continue
        off = np.abs(_distance(found, np.column_stack([p, np.ones(len(p))]), np.column_stack([q, np.ones(len(q))]))[0])
        fits = np.flatnonzero(off < 2 * EPIPOLAR_PX / width)
        if len(fits) < MIN_MATCHES // 2:
            continue
        if len(fits) > MAX_POINTS:
            fits = rng.choice(fits, MAX_POINTS, replace=False)
        some = np.zeros((3, MAX_POINTS, 2))
        some[0, :len(fits)], some[1, :len(fits)], some[2, :len(fits)] = p[fits], q[fits], 1
        F.append(found)
        a.append(some[0])
        b.append(some[1])
        real.append(some[2, :, 0])
        noise.append(max(NOISE_PX / width, 1.48 * float(np.median(off[fits]))))
        ids.append((i, j))
    if len(F) < MIN_PAIRS:
        return None
    lengths = np.geomspace(*RANGE, LENGTHS)
    whole = [np.stack(x) for x in (F, a, b, real, noise)]
    costs = np.concatenate([_costs(*(x[s:s + TOGETHER] for x in whole), lengths) for s in range(0, len(F), TOGETHER)])
    f = choose(costs, np.array(ids), lengths)
    return None if f is None else f * width
