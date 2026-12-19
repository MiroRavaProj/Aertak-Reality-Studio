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


def test_the_studio_joins_the_tiles_records_and_reports_their_seams(tmp_path) -> None:
    import json
    from types import SimpleNamespace

    from aertak.work.gaussians import _appearance

    shared = {"p1": 0.1, "p2": -0.2, "p3": 0.0}
    (tmp_path / "tile_1.appearance.json").write_text(json.dumps(_record({**shared, "a": 0.3})), encoding="utf-8")
    (tmp_path / "tile_2.appearance.json").write_text(
        json.dumps(_record({**{n: e + 0.5 for n, e in shared.items()}, "b": 0.0})), encoding="utf-8")
    said = []
    job = SimpleNamespace(temp=tmp_path, log=said.append)
    merged, facts, matrices = _appearance(job, [0, 1, 2])              # tile 3 has no record
    assert {p["name"] for p in merged["photos"]} == {"p1", "p2", "p3", "a", "b"}
    assert facts["seams"]["passed"] is False and "tile colours matched" in said[0]
    assert facts["seams_matched"]["passed"] is True and len(matrices) == 3
    assert np.allclose(matrices[2], np.eye(4))
    assert _appearance(job, [0]) == (json.loads((tmp_path / "tile_1.appearance.json").read_text()), {}, None)


def test_tiles_that_meet_well_are_not_recoloured(tmp_path) -> None:
    import json
    from types import SimpleNamespace

    from aertak.work.gaussians import _appearance

    shared = {"p1": 0.1, "p2": -0.2, "p3": 0.0}
    for k in (1, 2):
        (tmp_path / f"tile_{k}.appearance.json").write_text(json.dumps(_record(shared)), encoding="utf-8")
    said = []
    _, facts, matrices = _appearance(SimpleNamespace(temp=tmp_path, log=said.append), [0, 1])
    assert matrices is None and "seams_matched" not in facts and "matched" not in said[0]


def _splats(n: int = 50, degree: int = 2, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    return {"means": rng.normal(size=(n, 3)).astype(np.float32),
            "color_logits": rng.normal(scale=0.8, size=(n, 3)).astype(np.float32),
            "features_rest": rng.normal(scale=0.1, size=(n, ((degree + 1) ** 2 - 1) * 3)).astype(np.float32)}


def _shown(data: dict, direction_basis: np.ndarray) -> np.ndarray:
    """The colour of every splat seen from one direction: the base colour plus each band weighted by the basis."""
    n = len(data["means"])
    rest = data["features_rest"].reshape(n, -1, 3)
    return 0.5 + seams.SH_C0 * data["color_logits"] + np.einsum("c,ncj->nj", direction_basis, rest)


def test_recolouring_maps_the_colour_seen_from_every_direction() -> None:
    data = _splats()
    m = np.eye(4)
    m[:3] = [[1.03, 0.01, -0.02, 0.01], [0.0, 0.98, 0.01, -0.02], [0.02, -0.01, 1.05, 0.005]]
    out = seams.recolour(data, m)
    rng = np.random.default_rng(1)
    for _ in range(4):
        basis = rng.normal(size=8)
        assert np.allclose(_shown(out, basis), _shown(data, basis) @ m[:3, :3].T + m[:3, 3], atol=1e-5)
    assert out["means"] is data["means"] and data["color_logits"].dtype == out["color_logits"].dtype
    assert seams.recolour(data, np.eye(4)) is data
    no_bands = {**data, "features_rest": None}
    assert seams.recolour(no_bands, m)["features_rest"] is None


def test_a_brighter_tile_is_matched_to_its_neighbour() -> None:
    """Tile B's model is a third of a stop darker; its affine map removes the step: in display values a gain
    of linear light is a scale and an offset."""
    shared = {f"p{k}": e for k, e in enumerate(np.linspace(-0.4, 0.4, 9))}
    a = _record({**shared, "a": 0.0, "a2": 0.1})
    b = _record({n: e + 1 / 3 for n, e in shared.items()})
    before = seams.check([a, b])
    matrices = seams.corrections([a, b])
    after = seams.check([a, b], matrices)
    assert not before.passed and after.passed and after.worst_luminance < 1e-4
    assert np.allclose(matrices[0], np.eye(4))                          # the tile with more photos stays
    assert np.all(np.diag(matrices[1])[:3] > 1.1)                        # the darker one is lifted


def test_a_colour_cast_between_tiles_is_matched() -> None:
    """A cast of three times the limit. The ISP moves chromaticity in linear light, which no map of display
    values follows exactly: about a seventh of it is left (0.0069 to 0.0010)."""
    shared = {f"p{k}": 0.0 for k in range(6)}
    cast = np.array([0, 0, 0, 0, 0, 0, 0.3, -0.3])
    a, b = _record(shared), _record(shared, latents=cast)
    before = seams.check([a, b])
    after = seams.check([a, b], seams.corrections([a, b]))
    assert before.median_chromaticity > 3 * seams.MEDIAN_CHROMATICITY and not before.passed
    assert after.passed and after.median_chromaticity < before.median_chromaticity / 6


def test_three_tiles_in_a_row_are_matched_through_the_middle_one() -> None:
    """Tile C shares photos only with B: its matrix goes through B's to reach A, the tile with the most photos."""
    ab = {f"ab{k}": e for k, e in enumerate(np.linspace(-0.3, 0.3, 5))}
    bc = {f"bc{k}": e for k, e in enumerate(np.linspace(-0.3, 0.3, 5))}
    a = _record({**ab, **{f"a{k}": 0.0 for k in range(6)}})
    b = _record({**{n: e + 0.2 for n, e in ab.items()}, **{n: e + 0.2 for n, e in bc.items()}})
    c = _record({n: e + 0.5 for n, e in bc.items()})
    matrices = seams.corrections([a, b, c])
    assert np.allclose(matrices[0], np.eye(4))
    after = seams.check([a, b, c], matrices)
    assert len(after.seams) == 2 and after.passed and after.worst_luminance < 1e-4
    assert seams.corrections([_record({"x": 0.0}), _record({"y": 0.0})]) is None
