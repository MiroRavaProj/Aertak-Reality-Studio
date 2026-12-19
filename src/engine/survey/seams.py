# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""How much two tiles of a survey disagree in brightness and colour where they meet (#78).

A photo that two tiles both trained on was fitted by each with its own ISP: tile A as ``ISP_A(canonical_A)``
and tile B as ``ISP_B(canonical_B)``, against the same pixels. So where both see the same ground, the two
canonical models differ by what separates the two fits: for brightness, the gain 2^(e_B - e_A), and for
colour, how far apart the two fits move a grey. The median over the shared photos is the step a join of the
two tiles shows, without rendering anything; it reads the ``appearance.json`` each tile's training writes."""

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


def _seen(params: np.ndarray, model: str) -> tuple[float, np.ndarray]:
    """The linear luminance and (r, g) chromaticity a photo's ISP gives a canonical mid grey."""
    out = isp.decode_srgb(isp.apply_isp(_GREY, params, model))[0]
    return float(out @ _LUMA), out[:2] / max(float(out.sum()), 1e-12)


def check(records: list[dict | None]) -> SeamCheck:
    """The seams between every two tiles that share at least ``LEAST_SHARED`` trained photos; ``records`` are
    the tiles' ``appearance.json`` contents in tile order (None for a tile that has none)."""
    fitted = []
    for record in records:
        rows = {}
        if record:
            model = record.get("colour", isp.WHITE_BALANCE_MODEL)
            for photo in record.get("photos", []):
                params = np.zeros(isp.PARAMS)
                values = np.asarray(photo.get("params", []), np.float64)[:isp.PARAMS]
                params[:len(values)] = values
                rows[photo["name"]] = _seen(params, model)
        fitted.append(rows)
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
