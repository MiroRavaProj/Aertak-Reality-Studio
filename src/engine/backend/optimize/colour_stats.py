# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Debug statistics of the colour gradients Adam sees, to set the colour terms' weights from numbers.

Read between the backward and the Adam step (which clears the gradients): the base-colour gradient per
channel and the SH rest gradient per band, both after the per-pixel scaling ``adamStep`` applies, with
the 50th, 90th and 99th percentile of their magnitude over the splats this step touched. Also the share
of base colours outside [0, 1] and the size of the rest coefficients per band.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import slangpy as spy

from engine.backend.compute.fixed_point import fixed_point_format
from engine.common.sh import sh_band_of_rest_float, sh_rest_basis, sh_rest_coeffs

if TYPE_CHECKING:
    from engine.backend.compute.gpu import GpuRuntime
    from engine.backend.render.pipeline import TrainingPipeline

PERCENTILES = (50.0, 90.0, 99.0)
SH_C0 = 0.28209479177387814   # shaders/common/math.slang
# Readback in pieces, so a large model needs no large staging buffer.
_CHUNK_BYTES = 64 << 20


def parse_step_list(text: str) -> frozenset[int]:
    """``"500, 1500,3000"`` -> the steps; empty or blank text -> none."""
    steps = frozenset(int(part) for part in str(text or "").replace(";", ",").split(",") if part.strip())
    if any(step < 1 for step in steps):
        raise ValueError(f"steps must be positive: {text!r}")
    return steps


def magnitude_percentiles(values: np.ndarray) -> dict[str, float]:
    """``count`` of the non-zero entries and the PERCENTILES of their magnitude (0 when there are none).

    Zeros are left out: they are the splats this step's view did not touch.
    """
    magnitudes = np.abs(np.asarray(values, dtype=np.float64).reshape(-1))
    magnitudes = magnitudes[magnitudes > 0.0]
    out: dict[str, float] = {"count": float(magnitudes.size)}
    for q in PERCENTILES:
        out[f"p{q:g}"] = float(np.percentile(magnitudes, q)) if magnitudes.size else 0.0
    return out


def out_of_range_share(sh0: np.ndarray) -> dict[str, float]:
    """Share of splats with any base-colour channel 0.5 + SH_C0 * sh0 below 0 or above 1."""
    colour = 0.5 + SH_C0 * np.asarray(sh0, dtype=np.float64).reshape(-1, 3)
    n = max(colour.shape[0], 1)
    below = np.any(colour < 0.0, axis=1)
    above = np.any(colour > 1.0, axis=1)
    return {"below_0": float(below.sum()) / n, "above_1": float(above.sum()) / n,
            "outside": float((below | above).sum()) / n}


def band_columns(active_rest_floats: int) -> dict[int, list[int]]:
    """Rest-float columns of each band among the first ``active_rest_floats``."""
    bands: dict[int, list[int]] = {}
    for s in range(active_rest_floats):
        bands.setdefault(sh_band_of_rest_float(s), []).append(s)
    return bands


def _read_prefix(runtime: GpuRuntime, storage: spy.Buffer, nbytes: int) -> bytes:
    """The first ``nbytes`` of a device buffer, through a readback buffer of at most _CHUNK_BYTES."""
    if nbytes <= 0:
        return b""
    chunk = min(nbytes, _CHUNK_BYTES)
    stage = runtime.device.create_buffer(size=chunk, memory_type=spy.MemoryType.read_back,
                                         usage=spy.BufferUsage.copy_destination)
    parts = []
    for offset in range(0, nbytes, chunk):
        size = min(chunk, nbytes - offset)
        batch = runtime.command_batch("colour_stats_read")
        batch.encoder.copy_buffer(stage, 0, storage, offset, size)
        runtime.wait_for_submit(runtime.submit(batch))
        parts.append(stage.to_numpy().tobytes()[:size])
    return b"".join(parts)


def colour_gradient_statistics(pipeline: TrainingPipeline, sh_degree: int, view_matrix: np.ndarray) -> dict[str, Any]:
    """The statistics of the gradients the coming Adam step will use. The GPU must be idle. The rest gradient
    is not stored (#88): it is the SH basis of this step's view direction times the colour gradient."""
    runtime = pipeline.runtime
    n = pipeline.primitives.count()
    width, height = pipeline.frame
    inv_pixels = 1.0 / max(float(width * height), 1.0)
    fmt = fixed_point_format(pipeline.slang_session)
    itemsize = np.dtype(fmt.dtype).itemsize

    colour = []
    for name in ("color_r", "color_g", "color_b"):
        raw = _read_prefix(runtime, pipeline.buffers.gradients.params[name].storage, n * itemsize)
        colour.append(np.frombuffer(raw, dtype=fmt.dtype).astype(np.float64) / fmt.scale * inv_pixels)
    colour = np.stack(colour, axis=1) if n else np.zeros((0, 3))
    records = pipeline.primitives.read()
    sh = pipeline.buffers.sh
    basis = values = None
    if sh is not None and n:
        # The backward's >= 0 clamp of the colour, as shBackward or the fused step (#94) applies it.
        view = np.asarray(view_matrix, np.float64).reshape(4, 4)
        towards = np.asarray(records["mean"], np.float64) - (-view[:3, :3].T @ view[:3, 3])
        basis = sh_rest_basis(towards / np.maximum(np.linalg.norm(towards, axis=1, keepdims=True), 1e-30),
                              sh_degree)
        values = pipeline.primitives.read_features_rest(n).astype(np.float64)
        padded = np.zeros((n, 45))
        padded[:, :values.shape[1]] = values
        raw = 0.5 + SH_C0 * np.asarray(records["sh0"], np.float64) + np.einsum("nk,nkc->nc", basis,
                                                                               padded.reshape(n, 15, 3))
        colour = colour * (raw > 0.0)
    stats: dict[str, Any] = {
        "splats": n,
        "colour_grad": magnitude_percentiles(colour if n else np.zeros(0)),
        "colour_range": out_of_range_share(records["sh0"]),
        "rest_grad": {},
        "rest_value": {},
    }
    if basis is None or sh_degree <= 0:
        return stats
    active = min(sh_rest_coeffs(sh_degree) * 3, sh.rest_floats)
    grad = (basis[:, :, None] * (colour / SH_C0)[:, None, :]).reshape(n, -1)[:, :sh.rest_floats]
    for band, columns in band_columns(active).items():
        stats["rest_grad"][band] = magnitude_percentiles(grad[:, columns])
        stats["rest_value"][band] = magnitude_percentiles(values[:, columns])
    return stats


def format_colour_gradient_statistics(step: int, stats: dict[str, Any]) -> str:
    """One line per quantity, for the training log."""
    def row(label: str, p: dict[str, float]) -> str:
        quantiles = " ".join(f"p{q:g}={p[f'p{q:g}']:.3e}" for q in PERCENTILES)
        return f"[colour-grad-stats] step {step} {label}: {quantiles} (n={int(p['count'])})"

    rng = stats["colour_range"]
    lines = [row("|g_color| (sh0)", stats["colour_grad"]),
             f"[colour-grad-stats] step {step} base colour outside [0,1]: "
             f"{100.0 * rng['outside']:.3f}% (below 0 {100.0 * rng['below_0']:.3f}%, "
             f"above 1 {100.0 * rng['above_1']:.3f}%) of {stats['splats']} splats"]
    for band in sorted(stats["rest_grad"]):
        lines.append(row(f"|g_rest| band {band}", stats["rest_grad"][band]))
        lines.append(row(f"|rest| band {band}", stats["rest_value"][band]))
    return "\n".join(lines)
