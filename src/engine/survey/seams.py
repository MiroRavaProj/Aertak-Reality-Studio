# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""How much two tiles of a survey disagree in brightness and colour where they meet (#78).

A photo that two tiles both trained on was fitted by each with its own ISP: tile A as ``ISP_A(canonical_A)``
and tile B as ``ISP_B(canonical_B)``, against the same pixels. So where both see the same ground, the two
canonical models differ by what separates the two fits: for brightness, the gain 2^(e_B - e_A), and for
colour, how far apart the two fits move a grey. The median over the shared photos is the step a join of the
two tiles shows, without rendering anything; it reads the ``appearance.json`` each tile's training writes.

When the step is above the limits, :func:`corrections` fits one affine colour map per tile, in display
space (a 3 x 3 matrix and an offset, kept as a 4 x 4 matrix), that maps its canonical colours to those of the
tile with the most photos, and :func:`recolour` applies it to the tile's splats before the join. The offset
makes it exact for a difference of exposure: sRGB is a power of (x + 0.055), so a gain in linear light is a
scale and an offset in display values."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from engine.common import isp

# The limits of #78: below these the join shows no step.
MEDIAN_LUMINANCE = 0.01
WORST_LUMINANCE = 0.03
MEDIAN_CHROMATICITY = 0.002
LEAST_SHARED = 3
_GREY = np.full((1, 3), 0.5)
_LUMA = np.array([0.2126, 0.7152, 0.0722])
SH_C0 = 0.28209479177387814  # shaders/common/math.slang: base colour = 0.5 + SH_C0 * sh0.
# The display colours a colour map is fitted on: a 4 x 4 x 4 grid inside the range photos show well.
_SAMPLES = np.stack(np.meshgrid(*[np.linspace(0.15, 0.85, 4)] * 3, indexing="ij"), -1).reshape(-1, 3)


@dataclass
class Seam:
    tiles: tuple[int, int]
    shared: int
    luminance: float        # tile B's canonical model over tile A's, minus one, in linear light
    chromaticity: float     # how far apart the two canonical models' greys are in (r, g) chromaticity


@dataclass
class SeamCheck:
    seams: list[Seam] = field(default_factory=list)

    @property
    def median_luminance(self) -> float:
        return float(np.median([abs(s.luminance) for s in self.seams])) if self.seams else 0.0

    @property
    def worst_luminance(self) -> float:
        return float(max((abs(s.luminance) for s in self.seams), default=0.0))

    @property
    def median_chromaticity(self) -> float:
        return float(np.median([s.chromaticity for s in self.seams])) if self.seams else 0.0

    @property
    def passed(self) -> bool:
        return (self.median_luminance < MEDIAN_LUMINANCE and self.worst_luminance < WORST_LUMINANCE
                and self.median_chromaticity < MEDIAN_CHROMATICITY)

    def to_json(self) -> dict:
        return {"seams": [{"tiles": list(s.tiles), "shared": s.shared, "luminance": round(s.luminance, 5),
                           "chromaticity": round(s.chromaticity, 5)} for s in self.seams],
                "median_luminance": round(self.median_luminance, 5),
                "worst_luminance": round(self.worst_luminance, 5),
                "median_chromaticity": round(self.median_chromaticity, 5), "passed": self.passed}

    def summary(self) -> str:
        if not self.seams:
            return "no two tiles trained on the same photos"
        worst = max(self.seams, key=lambda s: abs(s.luminance))
        return (f"{len(self.seams)} tile edges: brightness step median {100 * self.median_luminance:.1f}%, "
                f"worst {100 * self.worst_luminance:.1f}% (tiles {worst.tiles[0] + 1} and {worst.tiles[1] + 1}), "
                f"colour median {self.median_chromaticity:.4f}")


def _affine(colours: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Display colours (..., 3) through a 4 x 4 affine colour map."""
    return colours @ matrix[:3, :3].T + matrix[:3, 3]


def _seen(params: np.ndarray, model: str, matrix: np.ndarray | None = None) -> tuple[float, np.ndarray]:
    """The linear luminance and (r, g) chromaticity a photo's ISP gives a canonical mid grey; with ``matrix``,
    of the tile's model recoloured by it, whose grey was ``matrix^-1`` grey before."""
    grey = _GREY if matrix is None else _affine(_GREY, np.linalg.inv(matrix))
    out = isp.decode_srgb(isp.apply_isp(grey, params, model))[0]
    return float(out @ _LUMA), out[:2] / max(float(out.sum()), 1e-12)


def _fits(records: list[dict | None]) -> list[dict[str, tuple[np.ndarray, str]]]:
    """Per tile, each trained photo's 12 ISP parameters and the colour model."""
    fitted = []
    for record in records:
        rows = {}
        if record:
            model = record.get("colour", isp.WHITE_BALANCE_MODEL)
            for photo in record.get("photos", []):
                params = np.zeros(isp.PARAMS)
                values = np.asarray(photo.get("params", []), np.float64)[:isp.PARAMS]
                params[:len(values)] = values
                rows[photo["name"]] = (params, model)
        fitted.append(rows)
    return fitted


def check(records: list[dict | None], matrices: list[np.ndarray] | None = None) -> SeamCheck:
    """The seams between every two tiles that share at least ``LEAST_SHARED`` trained photos; ``records`` are
    the tiles' ``appearance.json`` contents in tile order (None for a tile that has none). With ``matrices``,
    the seams left once each tile's model is recoloured by its matrix."""
    fitted = [{name: _seen(params, model, None if matrices is None else matrices[k])
               for name, (params, model) in rows.items()} for k, rows in enumerate(_fits(records))]
    result = SeamCheck()
    for a in range(len(fitted)):
        for b in range(a + 1, len(fitted)):
            shared = sorted(fitted[a].keys() & fitted[b].keys())
            if len(shared) < LEAST_SHARED:
                continue
            # The same photo: ISP_A(canonical_A) = ISP_B(canonical_B), so canonical_B / canonical_A is the
            # ratio of what each ISP makes of the same grey, inverted.
            ratio = [fitted[a][n][0] / fitted[b][n][0] for n in shared]
            apart = [np.linalg.norm(fitted[a][n][1] - fitted[b][n][1]) for n in shared]
            result.seams.append(Seam((a, b), len(shared), float(np.median(ratio)) - 1.0, float(np.median(apart))))
    return result


def colour_matrix(a: dict[str, tuple[np.ndarray, str]], b: dict[str, tuple[np.ndarray, str]]) -> np.ndarray:
    """The display-space affine map A (4 x 4) that takes tile B's canonical colours to tile A's: for every photo
    both fitted, ISP_A(A x) is what ISP_B(x) is, for display colours x across the range. Gauss-Newton from the
    identity; photos whose two fits disagree far more than the others weigh less (Huber)."""
    shared = sorted(a.keys() & b.keys())
    if len(shared) < LEAST_SHARED:
        return np.eye(4)
    target = np.stack([isp.apply_isp(_SAMPLES, *b[n]) for n in shared])            # (photos, samples, 3)

    def seen(m: np.ndarray) -> np.ndarray:
        x = _affine(_SAMPLES, m)
        return np.stack([isp.apply_isp(x, *a[n]) for n in shared])

    m, step = np.eye(4), 1e-4
    for _ in range(8):
        now = seen(m)
        residual = now - target
        jacobian = np.empty((*residual.shape, 12))
        for k in range(12):
            nudged = m.copy()
            nudged[k // 4, k % 4] += step
            jacobian[..., k] = (seen(nudged) - now) / step
        spread = np.sqrt((residual ** 2).mean(axis=(1, 2)))
        limit = 1.5 * max(float(np.median(spread)), 1e-6)
        weight = np.minimum(1.0, limit / np.maximum(spread, 1e-12))
        w = np.broadcast_to(weight[:, None, None], residual.shape).reshape(-1)
        j, r = jacobian.reshape(-1, 12), residual.reshape(-1)
        delta = np.linalg.lstsq(j * w[:, None] ** 0.5, -r * w ** 0.5, rcond=None)[0]
        m[:3] += delta.reshape(3, 4)
        if np.abs(delta).max() < 1e-7:
            break
    return m


def corrections(records: list[dict | None]) -> list[np.ndarray] | None:
    """One display-space affine colour map (4 x 4) per tile that brings every tile's model to the colours of the tile with
    the most photos, along the tile edges that share the most photos (a spanning tree of the seams). Tiles that
    share too few photos with the others keep the identity; None when no two tiles can be compared."""
    fitted = _fits(records)
    edges = [(len(fitted[a].keys() & fitted[b].keys()), a, b)
             for a in range(len(fitted)) for b in range(a + 1, len(fitted))]
    edges = [e for e in edges if e[0] >= LEAST_SHARED]
    if not edges:
        return None
    reference = max(range(len(fitted)), key=lambda k: len(fitted[k]))
    matrices = {reference: np.eye(4)}
    while True:
        reaching = [e for e in edges if (e[1] in matrices) != (e[2] in matrices)]
        if not reaching:
            break
        _, a, b = max(reaching)
        known, new = (a, b) if a in matrices else (b, a)
        matrices[new] = matrices[known] @ colour_matrix(fitted[known], fitted[new])
    return [matrices.get(k, np.eye(4)) for k in range(len(fitted))]


def recolour(data: dict, matrix: np.ndarray) -> dict:
    """The splats with every colour they show, from any direction, mapped by the affine ``matrix`` (4 x 4) in
    display space: the base colour ``0.5 + SH_C0 * sh0`` takes the whole map, and every band of the spherical
    harmonics, which adds to it linearly, the 3 x 3 part."""
    m = np.asarray(matrix, np.float64)
    if np.allclose(m, np.eye(4)):
        return data
    out = dict(data)
    base = 0.5 + SH_C0 * np.asarray(data["color_logits"], np.float64)
    out["color_logits"] = ((_affine(base, m) - 0.5) / SH_C0).astype(np.float32)
    rest = data.get("features_rest")
    if rest is not None and np.size(rest):
        n = len(rest)
        bands = np.asarray(rest, np.float64).reshape(n, -1, 3) @ m[:3, :3].T
        out["features_rest"] = bands.reshape(n, -1).astype(np.float32)
    return out
