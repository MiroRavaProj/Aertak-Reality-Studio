# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""View-relative size of a splat (#71), mirrored from shaders/common/view_size.slang, and the debug statistics
``--view-size-stats`` prints on every densify tick.

A splat's view size is tan(theta / 2) of the angle its 1/255 sphere spans from the nearest camera that rendered
it: R / (d + sqrt(d^2 - R^2)), or 1 with the camera inside. The training keeps the nearest distance per splat
over the densify window (float bits; VIEW_DISTANCE_UNSEEN where no camera rendered it).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from engine.backend.memory.buffers import VIEW_DISTANCE_UNSEEN

if TYPE_CHECKING:
    from engine.backend.render.pipeline import TrainingPipeline

# The view sizes the statistics count splats over.
THRESHOLDS = (0.1, 0.2, 0.3)


def extent_radius(log_scales: np.ndarray, logit_opacity: np.ndarray) -> np.ndarray:
    """R = s_max * sqrt(2 ln(max(255 alpha, 1))): where the splat's Gaussian falls to 1/255."""
    log_scales = np.asarray(log_scales, dtype=np.float64).reshape(-1, 3)
    alpha = 1.0 / (1.0 + np.exp(-np.asarray(logit_opacity, dtype=np.float64).reshape(-1)))
    return np.exp(log_scales.max(axis=1)) * np.sqrt(2.0 * np.log(np.maximum(255.0 * alpha, 1.0)))


def view_size_at(radius, distance):
    """tan(theta / 2) with sin(theta) = R / d; 1 when d <= R (the camera is inside the sphere)."""
    radius = np.asarray(radius, dtype=np.float64)
    distance = np.asarray(distance, dtype=np.float64)
    outside = distance > radius
    root = np.sqrt(np.where(outside, (distance - radius) * (distance + radius), 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = np.where(outside, radius / (distance + root), 1.0)
    return rho if rho.ndim else float(rho)


def hinge_push(log_scales, logit_opacity: float, distance: float, limit: float, penalty: float) -> np.ndarray:
    """The hinge's push per log-scale axis in learning-rate steps (viewSizeHinge); 0 under the limit."""
    log_scales = np.asarray(log_scales, dtype=np.float64).reshape(3)
    rho = view_size_at(extent_radius(log_scales, np.float64(logit_opacity))[0], distance)
    if not rho > limit or not penalty > 0.0:
        return np.zeros(3)
    return penalty * np.log2(rho / limit) * np.exp(2.0 * (log_scales - log_scales.max()))


def clip_shrink(rho: float, limit: float, max_factor: float) -> float:
    """ln f, f = min(rho / limit, max_factor): what the densify tick takes off every log-scale (0 under it)."""
    if not rho > limit or max_factor <= 1.0:
        return 0.0
    return float(np.log(min(rho / limit, max_factor)))


def clip_opacity(logit: float, shrink: float) -> float:
    """A clipped splat's logit opacity: up by 3 ln f, but not beyond max(logit, 5)."""
    return min(logit + 3.0 * shrink, max(logit, 5.0))


def distances_from_bits(bits: np.ndarray) -> np.ndarray:
    """Stored distances as floats; NaN where no camera rendered the splat."""
    bits = np.asarray(bits, dtype=np.uint32)
    out = bits.view(np.float32).astype(np.float64)
    out[bits == np.uint32(VIEW_DISTANCE_UNSEEN)] = np.nan
    return out


def view_size_statistics(log_scales: np.ndarray, logit_opacity: np.ndarray,
                         distance_bits: np.ndarray) -> dict[str, Any]:
    """Share of the rendered splats over each threshold, by count and by opacity-weighted size alpha * rho^2."""
    distance = distances_from_bits(distance_bits)
    seen = ~np.isnan(distance)
    alpha = 1.0 / (1.0 + np.exp(-np.asarray(logit_opacity, dtype=np.float64).reshape(-1)))
    rho = np.zeros_like(distance)
    if seen.any():
        rho[seen] = view_size_at(extent_radius(np.asarray(log_scales)[seen], np.asarray(logit_opacity)[seen]),
                                 distance[seen])
    weight = alpha * rho * rho
    total, area = int(seen.sum()), float(weight[seen].sum())
    over = {}
    for t in THRESHOLDS:
        hit = seen & (rho > t)
        over[t] = {"count": int(hit.sum()),
                   "share": float(hit.sum()) / max(total, 1),
                   "area_share": float(weight[hit].sum()) / area if area > 0.0 else 0.0}
    return {"splats": int(seen.size), "seen": total,
            "max": float(rho[seen].max()) if total else 0.0, "over": over}


def pipeline_view_size_statistics(pipeline: TrainingPipeline) -> dict[str, Any]:
    """The statistics of the window that ends at this tick. The GPU must be idle."""
    n = pipeline.primitives.count()
    records = pipeline.primitives.read()
    window = pipeline.buffers.densification.view_distance_window.storage.to_numpy()
    bits = np.frombuffer(window.tobytes(), dtype=np.uint32)[:n]
    return view_size_statistics(records["log_scale"][:n], records["opacity"][:n], bits)


def format_view_size_statistics(step: int, stats: dict[str, Any]) -> str:
    parts = [f"r>{t:g}: {100.0 * o['share']:.3f}% ({o['count']}), {100.0 * o['area_share']:.2f}% of area"
             for t, o in stats["over"].items()]
    return (f"[view-size-stats] step {step}: {stats['seen']} of {stats['splats']} splats seen, "
            f"max r {stats['max']:.3f}; " + "; ".join(parts))
