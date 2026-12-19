# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The seam check between survey tiles (#78), from the ISP each tile fitted to the photos they share."""

from __future__ import annotations

import numpy as np

from engine.common import isp
from engine.survey import seams


def _record(exposures: dict[str, float], colour: str = "chroma", latents: np.ndarray | None = None) -> dict:
    photos = []
    for name, e in exposures.items():
        params = np.zeros(isp.PARAMS)
        params[0] = e
        if latents is not None:
            params[1:9] = latents
        photos.append({"name": name, "params": params.tolist(), "visits": 10})
    return {"version": 1, "colour": colour, "gauge": "gain", "photos": photos}


def test_tiles_that_agree_have_no_seam() -> None:
    a = _record({"p1": 0.1, "p2": -0.2, "p3": 0.0, "a1": 0.3})
    b = _record({"p1": 0.1, "p2": -0.2, "p3": 0.0, "b1": -0.4})
    result = seams.check([a, b])
    assert len(result.seams) == 1 and result.seams[0].shared == 3
    assert abs(result.median_luminance) < 1e-9 and result.median_chromaticity < 1e-9 and result.passed


def test_a_tile_whose_model_is_darker_shows_its_step() -> None:
    """Tile B's model is a third of a stop darker: it fits the same photos with a third of a stop more."""
    shared = {"p1": 0.1, "p2": -0.2, "p3": 0.0, "p4": 0.25}
    a = _record(shared)
    b = _record({n: e + 1 / 3 for n, e in shared.items()})
    result = seams.check([a, b, None])
    assert abs(result.seams[0].luminance - (2 ** (-1 / 3) - 1)) < 0.01
    assert not result.passed and "worst 20" in result.summary()


def test_a_colour_difference_shows_in_chromaticity() -> None:
    shared = {"p1": 0.0, "p2": 0.0, "p3": 0.0}
    result = seams.check([_record(shared), _record(shared, latents=np.array([0, 0, 0, 0, 0, 0, 0.8, -0.8]))])
    assert result.median_chromaticity > 0.005 and not result.passed


def test_tiles_with_few_shared_photos_are_not_compared() -> None:
    assert seams.check([_record({"p1": 0.0, "p2": 0.0}), _record({"p1": 1.0, "p2": 1.0})]).seams == []
