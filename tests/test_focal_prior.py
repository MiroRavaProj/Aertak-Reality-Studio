"""The focal guard: a soft prior on focal lengths in the bundle adjustment, and the focal length read
from a photo's EXIF by either rule."""
from __future__ import annotations

import numpy as np
import pytest

from engine.sfm.bundle import bundle_adjust
from engine.sfm.state import SceneState

FOCAL = 1000.0


def flat_scene(seed: int = 0, tilted: bool = False) -> dict:
    """Photos straight down on a flat ground, moving only sideways, through a lens without distortion:
    focal length and heights trade exactly (scaling every height with the focal changes no pixel), so
    the photos cannot tell the focal. ``tilted``: each photo turned a little, and then they can."""
    from engine.sfm.reference import so3_exp
    rng = np.random.default_rng(seed)
    centres = np.array([(x, y, 0.0) for x in (-3.0, 0.0, 3.0) for y in (-2.0, 2.0)])
    turns = rng.normal(0, 0.15, (len(centres), 3)) if tilted else np.zeros((len(centres), 3))
    turns[:, 2] = 0.0
    rotations = so3_exp(turns)
    points = np.column_stack([rng.uniform(-8, 8, (600, 2)), np.full(600, 10.0)])
    obs_image, obs_point, obs_xy = [], [], []
    for p, point in enumerate(points):
        for i, (rotation, centre) in enumerate(zip(rotations, centres)):
            seen = rotation @ (point - centre)
            xy = FOCAL * seen[:2] / seen[2] + 500.0
            if (0 <= xy).all() and (xy < 1000).all():
                obs_image.append(i)
                obs_point.append(p)
                obs_xy.append(xy + rng.normal(0, 0.3, 2))
    return dict(params=np.array([[FOCAL, FOCAL, 500.0, 500.0]]), image_camera=np.zeros(len(centres), int),
                rotations=rotations, translations=-np.einsum("nij,nj->ni", rotations, centres), points=points,
                obs_image=np.array(obs_image), obs_point=np.array(obs_point), obs_xy=np.array(obs_xy))


def adjusted_focal(device, start: float, focal_prior=(), **solver) -> np.ndarray:
    scene = flat_scene()
    params = scene["params"].copy()
    params[0, :2] = start
    state = SceneState(device, "PINHOLE", params, scene["image_camera"], scene["rotations"], scene["translations"],
                       scene["points"], scene["obs_image"], scene["obs_point"], scene["obs_xy"])
    constant = np.zeros(len(scene["rotations"]), bool)
    constant[0] = True
    bundle_adjust(state, [0, 1], constant, [(1, 0)], max_iterations=100, function_tolerance=1e-10,
                  focal_prior=focal_prior, **solver)
    return state.params[0, :2]


def test_without_a_prior_the_photos_cannot_tell_the_focal(gpu_device):
    assert (abs(adjusted_focal(gpu_device, 1.25 * FOCAL) / FOCAL - 1) > 0.05).all()


@pytest.mark.parametrize("solver", [{}, {"solver": "iterative"}], ids=["dense", "iterative"])
def test_the_prior_holds_the_focal_the_photos_cannot_tell(gpu_device, solver):
    found = adjusted_focal(gpu_device, 1.25 * FOCAL, [(0, FOCAL, 0.05)], **solver)
    assert (abs(found / FOCAL - 1) < 2e-3).all()


def test_a_weak_prior_gives_way_to_what_the_photos_tell(gpu_device):
    """Turned photos tell the focal: a weak prior 20 % off moves it very little."""
    scene = flat_scene(tilted=True)
    state = SceneState(gpu_device, "PINHOLE", scene["params"] * [1.1, 1.1, 1, 1], scene["image_camera"],
                       scene["rotations"], scene["translations"], scene["points"], scene["obs_image"],
                       scene["obs_point"], scene["obs_xy"])
    constant = np.zeros(len(scene["rotations"]), bool)
    constant[0] = True
    bundle_adjust(state, [0, 1], constant, [(1, 0)], max_iterations=100, function_tolerance=1e-10,
                  focal_prior=[(0, 0.8 * FOCAL, 0.15)])
    assert abs(state.params[0, 0] / FOCAL - 1) < 0.01


def _photo(path, size=(2000, 1500), **tags):
    from PIL import Image
    exif = Image.Exif()
    for tag, value in tags.items():
        (exif if tag in ("271", "272") else exif.get_ifd(0x8769))[int(tag)] = value
    Image.new("L", size).save(path, exif=exif)
    return path


@pytest.mark.parametrize("unit, resolution", [(2, 25.4 / 0.004), (3, 10 / 0.004), (4, 1 / 0.004)],
                         ids=["inch", "cm", "mm"])
def test_the_focal_length_from_the_focal_plane_resolution(tmp_path, unit, resolution):
    """4.5 mm on a sensor of 4 micrometre pixels: 1125 px, whatever unit the resolution is in."""
    from engine.sfm.correspondences import camera_prior, exif_focal
    path = _photo(tmp_path / "a.jpg", **{"37386": 4.5, "41486": resolution, "41488": unit})
    focal, source = exif_focal(path, 2000, 1500)
    assert source == "focal plane" and focal == pytest.approx(1125.0)
    params, prior = camera_prior(path, 2000, 1500)
    assert prior and params[0] == pytest.approx(1125.0)


def test_a_resized_photo_scales_its_focal_plane_focal_length(tmp_path):
    from engine.sfm.correspondences import exif_focal
    path = _photo(tmp_path / "a.jpg", (1000, 750), **{"37386": 4.5, "41486": 250.0, "41488": 4, "40962": 2000})
    assert exif_focal(path, 1000, 750) == (pytest.approx(562.5), "focal plane")


def test_the_35mm_value_comes_first_and_neither_rule_is_believed_outside_the_band(tmp_path):
    from engine.sfm.correspondences import camera_prior, exif_focal
    both = _photo(tmp_path / "both.jpg", **{"41989": 24, "37386": 4.5, "41486": 250.0, "41488": 4})
    assert exif_focal(both, 2000, 1500) == (pytest.approx(1386.64201525), "35mm")
    absurd = _photo(tmp_path / "absurd.jpg", **{"41989": 24000, "37386": 0.001, "41486": 250.0, "41488": 4})
    assert exif_focal(absurd, 2000, 1500) == (0.0, "guess")
    params, prior = camera_prior(absurd, 2000, 1500)
    assert not prior and params[0] == 2400
    unknown_unit = _photo(tmp_path / "unit.jpg", **{"37386": 4.5, "41486": 250.0, "41488": 7})
    assert exif_focal(unknown_unit, 2000, 1500) == (0.0, "guess")


def test_the_maker_is_part_of_the_camera(tmp_path):
    from engine.survey.photos import _camera
    from pathlib import Path

    def key(maker, model):
        exif = {271: maker, 272: model}
        return _camera(Path("site/a.jpg"), exif, {37386: 4.5}, 4000, 3000)

    assert key("DJI", "FC3411") != key("Hasselblad", "FC3411")
    assert key("DJI", "FC3411") == "site|DJI FC3411|4.5|4000x3000"
    assert key("Canon", "Canon EOS R5") == "site|Canon EOS R5|4.5|4000x3000"
    assert key("", "FC3411") == "site|FC3411|4.5|4000x3000"
