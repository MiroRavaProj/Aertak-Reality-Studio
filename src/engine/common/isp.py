# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The per-photo ISP of ``shaders/losses/ppisp.slang`` in numpy, for fitting and scoring on the CPU.

A test keeps it equal to the shader. Parameters, 12 per photo: exposure in stops; 8 chroma latents
(the moved blue, red, green and neutral chromaticities, each through a fixed whitening matrix) or, in the
white-balance model, red and blue stops in the first two; then one response offset per channel."""

from __future__ import annotations

import numpy as np

PARAMS = 12
EXPOSURE = 0
CHROMA = slice(1, 9)
RESPONSE = slice(9, 12)

CHROMA_MODEL = "chroma"
WHITE_BALANCE_MODEL = "white_balance"

# Whitening of the four control points' offsets (PPISP, Deutsch et al. 2026, arXiv 2601.18336), so the
# 8 latents are decorrelated and of one scale.
ZCA = np.array([
    [[0.0480542, -0.0043631], [-0.0043631, 0.0481283]],    # blue
    [[0.0580570, -0.0179872], [-0.0179872, 0.0431061]],    # red
    [[0.0433336, -0.0180537], [-0.0180537, 0.0580500]],    # green
    [[0.0128369, -0.0034654], [-0.0034654, 0.0128158]],    # neutral
], np.float64)
CHROMA_MIN_Z = 1e-4
_SOURCE_INVERSE = np.array([[-1.0, -1.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def decode_srgb(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, np.power(np.maximum((x + 0.055) / 1.055, 0.0), 2.4))


def encode_srgb(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.maximum(x, 0.0), 1.0 / 2.4) - 0.055)


def camera_response(x: np.ndarray, offset: np.ndarray) -> np.ndarray:
    slope = np.exp2(offset)
    inside = x / np.maximum(x + (1.0 - x) * slope, 1e-30)
    return np.where(x < 0.0, x / slope, np.where(x > 1.0, 1.0 + (x - 1.0) * slope, inside))


def chroma_homography(latents: np.ndarray) -> np.ndarray:
    """The 3x3 map of (R, G, R+G+B) that moves blue (0, 0), red (1, 0), green (0, 1) and neutral (1/3, 1/3)
    by the whitened offsets; zero latents give the identity."""
    d = np.einsum("kij,kj->ki", ZCA, np.asarray(latents, np.float64).reshape(4, 2))
    tb = np.array([d[0, 0], d[0, 1], 1.0])
    tr = np.array([1.0 + d[1, 0], d[1, 1], 1.0])
    tg = np.array([d[2, 0], 1.0 + d[2, 1], 1.0])
    tn = np.array([1.0 / 3.0 + d[3, 0], 1.0 / 3.0 + d[3, 1], 1.0])
    t = np.column_stack((tb, tr, tg))
    skew = np.array([[0.0, -tn[2], tn[1]], [tn[2], 0.0, -tn[0]], [-tn[1], tn[0], 0.0]])
    m = skew @ t
    lam = np.cross(m[0], m[1])
    if lam @ lam < 1e-20:
        lam = np.cross(m[0], m[2])
    if lam @ lam < 1e-20:
        lam = np.cross(m[1], m[2])
    h = t @ np.diag(lam) @ _SOURCE_INVERSE
    return h / h[2, 2] if abs(h[2, 2]) > 1e-20 else h


def apply_chroma(linear: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Moves chromaticity by ``h`` (acting on r, g and r + g + b) and keeps R + G + B, as the shader does:
    only the light moves, negative values (a render's artefacts) pass as they are."""
    light = np.maximum(linear, 0.0)
    d = h @ np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 1.0]])  # The same map on (r, g, b),
    d = np.vstack((d, d[2] - d[0] - d[1]))                                  # and blue's own row.
    intensity = light.sum(-1)
    q = light @ d.T
    scale = intensity / np.maximum(q[..., 2], CHROMA_MIN_Z * intensity + 1e-8)
    return q[..., (0, 1, 3)] * scale[..., None] + (linear - light)


def apply_isp(rgb: np.ndarray, params: np.ndarray, model: str = CHROMA_MODEL,
              grid: np.ndarray | None = None) -> np.ndarray:
    """A render in display sRGB (..., 3) as the photo with these parameters would show it; with a bilateral
    ``grid`` (#76) the render is an image (H, W, 3) and each pixel takes its local exposure and chroma too."""
    p = np.asarray(params, np.float64)
    linear = decode_srgb(np.asarray(rgb, np.float64)) * np.exp2(p[EXPOSURE])
    if model == CHROMA_MODEL:
        linear = apply_chroma(linear, chroma_homography(p[CHROMA]))
    else:
        linear = linear * np.exp2(np.array([p[1], -p[1] - p[2], p[2]]))
    if grid is not None:
        local = slice_grid(grid, rgb)
        linear = linear * np.exp2(local[..., 0:1])
        flat, cells = linear.reshape(-1, 3), local.reshape(-1, local.shape[-1])
        linear = np.stack([apply_chroma(flat[i], chroma_homography(cells[i, 1:]))
                           for i in range(len(flat))]).reshape(linear.shape)
    return encode_srgb(camera_response(linear, p[RESPONSE]))


def slice_grid(grid: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    """Each pixel's trilinear blend of a bilateral grid (L, H, W, C) over its position, corner to corner, and
    the luma of the render ``rgb`` (H, W, 3) itself: (H, W, C)."""
    g = np.asarray(grid, np.float64)
    levels, rows, cols = g.shape[:3]
    height, width = rgb.shape[:2]
    luma = np.clip(np.asarray(rgb, np.float64) @ np.array([0.299, 0.587, 0.114]), 0.0, 1.0)
    y, x = np.meshgrid(np.arange(height) / max(height - 1, 1), np.arange(width) / max(width - 1, 1),
                       indexing="ij")
    out = np.zeros((height, width, g.shape[3]))
    coords = [luma * (levels - 1), y * (rows - 1), x * (cols - 1)]
    base = [np.minimum(np.floor(c).astype(int), n - 2) for c, n in zip(coords, (levels, rows, cols))]
    frac = [c - b for c, b in zip(coords, base)]
    for corner in range(8):
        o = ((corner >> 2) & 1, (corner >> 1) & 1, corner & 1)
        w = np.prod([f if k else 1.0 - f for f, k in zip(frac, o)], axis=0)
        out += w[..., None] * g[base[0] + o[0], base[1] + o[1], base[2] + o[2]]
    return out


def latents_for_gains(stops: np.ndarray) -> np.ndarray:
    """The 8 chroma latents whose homography is the diagonal gain 2^stops normalised to keep intensity:
    the white balance a photometric solve finds, as a start for the chroma model. Least squares on the
    four control points' moved chromaticities, which a diagonal gain maps exactly."""
    g = np.exp2(np.asarray(stops, np.float64))
    points = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0 / 3.0, 1.0 / 3.0]])
    out = np.zeros(8)
    for k, (x, y) in enumerate(points):
        rgb = np.array([x, y, 1.0 - x - y]) * g
        moved = rgb[:2] / rgb.sum()
        out[2 * k:2 * k + 2] = np.linalg.solve(ZCA[k], moved - (x, y))
    return out
