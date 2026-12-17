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


def estimate(kp: list[np.ndarray], pairs: list, photos: np.ndarray, centre: np.ndarray, width: float) -> float | None:
    """The focal length (px) of the camera that took ``photos`` (a mask), from its matched pairs."""
    own = [p for p in pairs if photos[p[0]] and photos[p[1]] and len(p[2]) >= MIN_MATCHES]
    if len(own) > MAX_PAIRS:
        own = [own[k] for k in np.random.default_rng(0).choice(len(own), MAX_PAIRS, replace=False)]

    def one(pair):
        i, j, m = pair
        return _fundamental(kp[i][m[:, 0]] - centre, kp[j][m[:, 1]] - centre, width)

    with ThreadPoolExecutor(8) as pool:
        found = [(F, pair[:2]) for F, pair in zip(pool.map(one, own), own) if F is not None]
    f = vote(np.stack([F for F, _ in found]), np.array([p for _, p in found])) if len(found) >= MIN_PAIRS else None
    return None if f is None else f * width
