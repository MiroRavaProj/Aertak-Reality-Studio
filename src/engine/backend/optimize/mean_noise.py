# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Exploration noise on the means of faint splats (#72): the numpy mirror of ``optimizers/mean_noise.slang``.

``adamStep`` adds ``scale * gate(opacity) * R * diag(exp(log_scale)) * eps`` to the mean of each splat the step
rendered, after the mean's Adam update. ``eps`` is a pure function of (seed, step, splat index), so a run with a
fixed seed repeats. The tests compare the shader against these functions.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from engine.config.config import MeanNoiseConfig

# Must match optimizers/mean_noise.slang.
SHARPNESS = 100.0
MIN_GATE = 1e-4
SEED_SALT = 0x6A09E667
WORD_STRIDE = 0x9E3779B9

_U32 = np.uint32


def _mix(x: np.ndarray) -> np.ndarray:
    """lowbias32, on uint32 arrays (wrapping products)."""
    x = np.asarray(x, dtype=_U32)
    with np.errstate(over="ignore"):
        x = x ^ (x >> _U32(16))
        x = x * _U32(0x7FEB352D)
        x = x ^ (x >> _U32(15))
        x = x * _U32(0x846CA68B)
        x = x ^ (x >> _U32(16))
    return x


def noise_key(seed: int, step: int, index: np.ndarray) -> np.ndarray:
    """The four hash words of each splat index, shape (n, 4) uint32."""
    index = np.asarray(index, dtype=_U32)
    seed_word = _mix(np.full(index.shape, (int(seed) & 0xFFFFFFFF) ^ SEED_SALT, _U32))
    base = _mix(_mix(seed_word ^ _U32(int(step) & 0xFFFFFFFF)) ^ index)
    with np.errstate(over="ignore"):
        return np.stack([_mix(base + _U32((k * WORD_STRIDE) & 0xFFFFFFFF)) for k in range(4)], axis=-1)


def normal_from_key(key: np.ndarray) -> np.ndarray:
    """Three standard normal numbers per key by Box-Muller, shape (n, 3) float64."""
    key = np.asarray(key, dtype=_U32)
    radius_u = ((key[..., [0, 2]] >> _U32(8)).astype(np.float64) + 1.0) / 16777216.0
    angle = 2.0 * np.pi * (key[..., [1, 3]] >> _U32(8)).astype(np.float64) / 16777216.0
    r = np.sqrt(-2.0 * np.log(radius_u))
    return np.stack([r[..., 0] * np.cos(angle[..., 0]), r[..., 0] * np.sin(angle[..., 0]),
                     r[..., 1] * np.cos(angle[..., 1])], axis=-1)


def noise_normal(seed: int, step: int, index: np.ndarray) -> np.ndarray:
    return normal_from_key(noise_key(seed, step, index))


def gate(opacity: np.ndarray | float, half_open: float) -> np.ndarray:
    """3DGS-MCMC's opacity gate: 1 for a transparent splat, 1/2 at ``half_open``, ~0 a few percent above."""
    return 1.0 / (1.0 + np.exp(SHARPNESS * (np.asarray(opacity, np.float64) - half_open)))


def rotation_matrices(quats: np.ndarray) -> np.ndarray:
    """(w, x, y, z) quaternions, normalised, to rotation matrices (n, 3, 3), as matrixFromQuaternion."""
    q = np.asarray(quats, np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def noise_step(scale: float, gates: np.ndarray, log_scales: np.ndarray, quats: np.ndarray,
               eps: np.ndarray) -> np.ndarray:
    """The displacement of each splat, (n, 3): ``scale * gate * R diag(exp(log_scale)) eps``."""
    stretched = np.exp(np.asarray(log_scales, np.float64)) * eps
    moved = np.einsum("nij,nj->ni", rotation_matrices(quats), stretched)
    out = scale * np.asarray(gates, np.float64)[:, None] * moved
    out[np.asarray(gates) <= MIN_GATE] = 0.0
    return out


def mean_noise_adam_fields(config: MeanNoiseConfig | None, scale: float = 0.0,
                           peak_scale: float = 0.0) -> dict:
    """The exploration-noise fields of AdamConfig (optimizers/adam.slang); all 0 when it is off.

    ``scale``: this step's dimensionless scale (``MeanNoiseConfig.scale_at``). ``peak_scale``: the factor from
    stored to true peak weights, 0 when the peak is not tracked; used only by the peak gate."""
    if config is None or not config.enabled or scale <= 0.0:
        return {"mean_noise": 0.0, "mean_noise_opacity": 0.0, "mean_noise_peak_scale": 0.0, "mean_noise_seed": 0}
    return {
        "mean_noise": float(scale),
        "mean_noise_opacity": float(config.opacity),
        "mean_noise_peak_scale": float(peak_scale) if config.peak_gate and peak_scale > 0.0 else 0.0,
        "mean_noise_seed": int(config.seed) & 0xFFFFFFFF,
    }
