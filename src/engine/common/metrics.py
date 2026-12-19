# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Numpy-only image-quality metrics (PSNR / SSIM); the paper metric (3DGS / SAD-GS) is the
mean of per-image values over the held-out views."""

from __future__ import annotations

import math

import numpy as np


def psnr(rendered: np.ndarray, target: np.ndarray) -> float:
    """Per-image PSNR for data in [0, 1].

    Average the dB across frames; pooling MSE first gives a different, more pessimistic number.
    """
    mse = float(np.mean((rendered - target) ** 2))
    if mse <= 1e-12:
        return 99.0
    return -10.0 * math.log10(mse)


def ssim_gaussian_window(window_size: int = 11, sigma: float = 1.5) -> np.ndarray:
    """Normalized 1D Gaussian window, matching the 3DGS / SAD-GS SSIM."""
    coords = np.arange(window_size) - window_size // 2
    g = np.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    return (g / g.sum()).astype(np.float64)


# _WIN_1D is applied once per axis; _WIN_2D is the equivalent literal 11x11 window.
_WIN_1D = ssim_gaussian_window(11, 1.5)
_WIN_2D = np.outer(_WIN_1D, _WIN_1D)


def ssim(rendered: np.ndarray, target: np.ndarray) -> float:
    """Per-image SSIM for HxWxC data in [0, 1], faithful to the 3DGS / SAD-GS reference.

    Keep its 11x11 sigma=1.5 window and zero padding so results stay comparable; the
    separable application is the same operator, since zero padding factorizes per axis.
    """
    from scipy.ndimage import correlate1d  # scipy is always present

    r = rendered.astype(np.float64)
    t = target.astype(np.float64)
    if r.ndim == 2:
        r = r[..., None]
        t = t[..., None]

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    w1d = _WIN_1D

    def filt(img2d: np.ndarray) -> np.ndarray:
        # cval=0 'constant' mode == the reference's torch conv2d zero padding, once per axis.
        rows = correlate1d(img2d, w1d, axis=0, mode="constant", cval=0.0)
        return correlate1d(rows, w1d, axis=1, mode="constant", cval=0.0)

    ssim_channels = []
    for c in range(r.shape[-1]):
        x = r[..., c]
        y = t[..., c]
        mu_x = filt(x)
        mu_y = filt(y)
        mu_x2 = mu_x * mu_x
        mu_y2 = mu_y * mu_y
        mu_xy = mu_x * mu_y
        sigma_x2 = filt(x * x) - mu_x2
        sigma_y2 = filt(y * y) - mu_y2
        sigma_xy = filt(x * y) - mu_xy
        ssim_map = (((2 * mu_xy + C1) * (2 * sigma_xy + C2)) /
                    ((mu_x2 + mu_y2 + C1) * (sigma_x2 + sigma_y2 + C2)))
        ssim_channels.append(ssim_map)
    return float(np.mean(ssim_channels))


def _luma_gradient(image: np.ndarray) -> np.ndarray:
    """Sobel gradient magnitude of the Rec. 709 luma of an (H, W, 3) image in [0, 1]."""
    luma = np.asarray(image[..., :3], np.float32) @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    padded = np.pad(luma, 1, mode="edge")
    gx = ((padded[:-2, 2:] + 2 * padded[1:-1, 2:] + padded[2:, 2:])
          - (padded[:-2, :-2] + 2 * padded[1:-1, :-2] + padded[2:, :-2]))
    gy = ((padded[2:, :-2] + 2 * padded[2:, 1:-1] + padded[2:, 2:])
          - (padded[:-2, :-2] + 2 * padded[:-2, 1:-1] + padded[:-2, 2:]))
    return np.hypot(gx, gy)


def detail_kept(rendered: np.ndarray, target: np.ndarray) -> float:
    """Share of the photo's fine-detail (gradient) energy the render reproduces; 1 = as sharp
    as the photo, lower = blurrier. Not a match score: pair it with GMSD."""
    photo = float(_luma_gradient(target).mean())
    return float(_luma_gradient(rendered).mean() / photo) if photo > 0 else 1.0


def gmsd(rendered: np.ndarray, target: np.ndarray, c: float = 0.0026) -> float:
    """Gradient Magnitude Similarity Deviation (Xue et al. 2014): how unevenly the render's edges
    match the photo's. Lower is better; 0 = identical gradient structure."""
    gr, gt = _luma_gradient(rendered) / 4.0, _luma_gradient(target) / 4.0
    similarity = (2 * gr * gt + c) / (gr * gr + gt * gt + c)
    return float(similarity.std())


# ---------------------------------------------------------------- held-out scores corrected for appearance (#73)

_LIVE = 1.0 / 255.0
_LEAST_LIVE = 1000


def _quadratic(x: np.ndarray) -> np.ndarray:
    u, v, w = x.T
    return np.stack([u * u, u * v, u * w, v * v, v * w, w * w, u, v, w, np.ones_like(u)], 1)


def colour_corrected(rendered: np.ndarray, target: np.ndarray, mask: np.ndarray | None = None,
                     chunk: int = 1 << 20) -> tuple[np.ndarray, int]:
    """The render with each channel replaced by the quadratic of all three channels that best matches the
    photo: the colour-corrected metrics of Mip-NeRF 360 (Barron et al. 2022, arXiv 2111.12077). Clipped
    pixels (within 1/255 of 0 or 1 in the photo or the render) and pixels outside ``mask`` do not take part.

    Returns the corrected render and how many channels kept the raw render (too few live pixels, or a
    singular fit). The sums are float64 over chunks, so a large photo never builds its whole basis."""
    x = rendered.reshape(-1, 3)
    y = target.reshape(-1, 3)
    keep = None if mask is None else mask.reshape(-1).astype(bool)
    gram = np.zeros((3, 10, 10))
    rhs = np.zeros((3, 10))
    count = np.zeros(3, np.int64)
    for start in range(0, len(x), chunk):
        xs = x[start:start + chunk].astype(np.float64)
        ys = y[start:start + chunk].astype(np.float64)
        basis = _quadratic(xs - 0.5)
        for c in range(3):
            live = (ys[:, c] > _LIVE) & (ys[:, c] < 1 - _LIVE) & (xs[:, c] > _LIVE) & (xs[:, c] < 1 - _LIVE)
            if keep is not None:
                live &= keep[start:start + chunk]
            b = basis[live]
            gram[c] += b.T @ b
            rhs[c] += b.T @ ys[live, c]
            count[c] += int(live.sum())
    coef: list[np.ndarray | None] = []
    for c in range(3):
        if count[c] < _LEAST_LIVE:
            coef.append(None)
            continue
        try:
            solved = np.linalg.solve(gram[c] + 1e-9 * np.eye(10), rhs[c])
        except np.linalg.LinAlgError:
            solved = None
        coef.append(solved if solved is not None and np.all(np.isfinite(solved)) else None)
    out = np.empty(x.shape, np.float32)
    for start in range(0, len(x), chunk):
        xs = x[start:start + chunk].astype(np.float64)
        basis = _quadratic(xs - 0.5)
        for c in range(3):
            out[start:start + chunk, c] = xs[:, c] if coef[c] is None else basis @ coef[c]
    identity = sum(1 for k in coef if k is None)
    return np.clip(out, 0.0, 1.0).reshape(rendered.shape), identity


def _box_down(image: np.ndarray, factor: int) -> np.ndarray:
    h, w = (image.shape[0] // factor) * factor, (image.shape[1] // factor) * factor
    if factor <= 1 or h == 0 or w == 0:
        return np.asarray(image, np.float64)
    view = np.asarray(image[:h, :w], np.float64).reshape(h // factor, factor, w // factor, factor, -1)
    return view.mean(axis=(1, 3))


def isp_fit(rendered: np.ndarray, target: np.ndarray, *, model: str = "chroma", factor: int = 4,
            iterations: int = 20, most_pixels: int = 20_000, prior: float = 1e-6) -> np.ndarray:
    """The per-photo ISP parameters (``engine.common.isp``) that best map the render onto the photo:
    damped Gauss-Newton on the parameters with numerical Jacobians, on a box-downsampled copy. It can
    change exposure, colour and tone, never content. A weak pull to zero (``prior`` per parameter, against
    the mean squared pixel error) keeps parameters the picture cannot tell apart, as the chroma of a grey
    photo, from wandering."""
    from engine.common import isp

    x = _box_down(rendered[..., :3], factor).reshape(-1, 3)
    y = _box_down(target[..., :3], factor).reshape(-1, 3)
    live = np.all((y > _LIVE) & (y < 1 - _LIVE), axis=1)
    x, y = x[live], y[live]
    if len(x) > most_pixels:
        pick = np.linspace(0, len(x) - 1, most_pixels).astype(np.int64)
        x, y = x[pick], y[pick]
    params = np.zeros(isp.PARAMS)
    free = np.arange(isp.PARAMS) if model == isp.CHROMA_MODEL else np.array([0, 1, 2, 9, 10, 11])
    if len(x) < 100:
        return params

    weight = np.sqrt(prior * x.size)

    def residual(p: np.ndarray) -> np.ndarray:
        return np.concatenate(((isp.apply_isp(x, p, model) - y).ravel(), weight * p[free]))

    r = residual(params)
    cost = float(r @ r)
    damping = 1e-3
    step = 1e-6
    for _ in range(iterations):
        jac = np.empty((len(r), len(free)))
        for k, i in enumerate(free):
            d = np.zeros(isp.PARAMS)
            d[i] = step
            jac[:, k] = (residual(params + d) - r) / step
        jtj, jtr = jac.T @ jac, jac.T @ r
        while True:
            delta = np.linalg.solve(jtj + damping * (np.diag(np.diag(jtj)) + 1e-9 * np.eye(len(free))), -jtr)
            trial = params.copy()
            trial[free] += delta
            tr = residual(trial)
            trial_cost = float(tr @ tr)
            if np.isfinite(trial_cost) and trial_cost < cost:
                params, r, cost = trial, tr, trial_cost
                damping = max(damping / 3, 1e-7)
                break
            damping *= 4
            if damping > 1e6:
                return params
    return params


def isp_corrected_halves(rendered: np.ndarray, target: np.ndarray, *, model: str = "chroma"
                         ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The NeRF-in-the-Wild protocol (Martin-Brualla et al. 2021, arXiv 2008.02268) with Aertak's own ISP:
    fitted on the left half of the photo, applied to the right half. Returns the corrected right half of
    the render, the right half of the photo and the parameters."""
    from engine.common import isp

    half = rendered.shape[1] // 2
    params = isp_fit(rendered[:, :half], target[:, :half], model=model)
    right = np.clip(isp.apply_isp(rendered[:, half:, :3], params, model), 0.0, 1.0).astype(np.float32)
    return right, np.asarray(target[:, half:, :3], np.float32), params
