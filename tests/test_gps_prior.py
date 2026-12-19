"""Each photo held softly to its GPS (#125): the centre prior of the bundle adjustment, the GPS brought into the
model before each adjustment, and the photos that lie far from their GPS."""
from __future__ import annotations

import numpy as np
import pytest

from engine.sfm.bundle import bundle_adjust
from engine.sfm.state import SceneState

FOCAL = 1000.0
PIECE = np.array([[28.0, 0.0, 0.0], [32.0, 0.0, 0.0]])  # Two photos that see only each other's points.


def two_pieces(seed: int = 0) -> dict:
    """Six photos straight down on a flat ground, and two more further on that share none of their points: a
    piece the matches do not join to the rest, so the photos alone cannot tell where it is."""
    rng = np.random.default_rng(seed)
    centres = np.vstack([[(x, y, 0.0) for x in (-3.0, 0.0, 3.0) for y in (-2.0, 2.0)], PIECE])
    points = np.vstack([np.column_stack([rng.uniform(-8, 8, (600, 2)), np.full(600, 10.0)]),
                        np.column_stack([rng.uniform(25, 35, 300), rng.uniform(-4, 4, 300), np.full(300, 10.0)])])
    obs_image, obs_point, obs_xy = [], [], []
    for p, point in enumerate(points):
        for i, centre in enumerate(centres):
            seen = point - centre
            xy = FOCAL * seen[:2] / seen[2] + 500.0
            if (0 <= xy).all() and (xy < 1000).all():
                obs_image.append(i)
                obs_point.append(p)
                obs_xy.append(xy + rng.normal(0, 0.3, 2))
    rotations = np.tile(np.eye(3), (len(centres), 1, 1))
    return dict(centres=centres, rotations=rotations, points=points, obs_image=np.array(obs_image),
                obs_point=np.array(obs_point), obs_xy=np.array(obs_xy))


def adjusted(device, scene, shift, centre_prior=None, **solver) -> np.ndarray:
    """The centres after the adjustment, the piece and its points started ``shift`` away."""
    centres, points = scene["centres"].copy(), scene["points"].copy()
    centres[6:] += shift
    points[600:] += shift
    state = SceneState(device, "PINHOLE", np.array([[FOCAL, FOCAL, 500.0, 500.0]]), np.zeros(len(centres), int),
                       scene["rotations"], -centres, points, scene["obs_image"], scene["obs_point"], scene["obs_xy"])
    constant = np.zeros(len(centres), bool)
    constant[0] = True
    bundle_adjust(state, [], constant, [(1, 0)], max_iterations=100, function_tolerance=1e-10,
                  centre_prior=centre_prior, **solver)
    return -np.einsum("nji,nj->ni", state.rotations, state.translations)


def test_without_gps_a_loose_piece_keeps_a_wrong_place(gpu_device):
    scene = two_pieces()
    found = adjusted(gpu_device, scene, np.array([-10.0, 0.0, 0.0]))
    assert np.linalg.norm(found[6:] - PIECE, axis=1).min() > 9.0


@pytest.mark.parametrize("solver", [{}, {"solver": "iterative"}], ids=["dense", "iterative"])
def test_held_to_its_gps_a_loose_piece_is_placed_by_it(gpu_device, solver):
    """Two metres off at 0.3 m, in the Huber loss's straight part most of the way, and still brought home. A piece
    nothing joins is the hardest case: its whole move costs the points nothing, so only the GPS says where."""
    scene = two_pieces()
    images = np.arange(len(scene["centres"]))
    found = adjusted(gpu_device, scene, np.array([-2.0, 0.0, 0.0]), (images, scene["centres"], 0.3), **solver)
    assert np.linalg.norm(found[6:] - PIECE, axis=1).max() < 0.05
    assert np.linalg.norm(found[:6] - scene["centres"][:6], axis=1).max() < 0.05


def test_a_wrong_gps_fix_gives_way_to_what_the_points_hold(gpu_device):
    """One photo of the rest with its GPS a metre off, at one sigma: the points it shares hold it, where a piece
    the points leave loose follows its GPS all the way."""
    scene = two_pieces()
    images = np.arange(len(scene["centres"]))
    gps = scene["centres"].copy()
    gps[3] += [1.0, 0.0, 0.0]
    found = adjusted(gpu_device, scene, np.zeros(3), (images, gps, 1.0))
    assert np.linalg.norm(found[3] - scene["centres"][3]) < 0.2


def test_the_gps_is_brought_into_the_model():
    """The prior's centres are the GPS taken into the model's own frame by the similarity that fits it best."""
    from types import SimpleNamespace

    from engine.sfm.reference import so3_exp
    from engine.sfm.refine import Refinement
    rng = np.random.default_rng(1)
    model = rng.normal(0, 5, (12, 3))
    turn = so3_exp(np.array([[0.1, -0.3, 0.7]]))[0]
    gps = 3.0 * model @ turn.T + [100.0, -40.0, 7.0]
    gps[2] += [60.0, 0.0, 0.0]  # Placed wrong: its GPS does not spoil the fit, and it is held to it.
    gps[5] = np.nan  # Without GPS: not held.
    refinement = Refinement.__new__(Refinement)
    refinement.state = SimpleNamespace(rotations=np.tile(np.eye(3), (12, 1, 1)), translations=-model)
    refinement.gps = (gps, 6.0)
    images, centres, sigma = refinement.centre_prior()
    assert list(images) == [k for k in range(12) if k != 5]
    expected = np.delete(model, 5, 0)
    expected[2] += turn.T @ [20.0, 0.0, 0.0]
    assert np.allclose(centres, expected, atol=1e-9) and sigma == pytest.approx(2.0)


def test_off_and_held_sigma():
    from engine.survey import align
    fit = align.Fit(scale=1.0, rotation=np.eye(3), shift=np.zeros(3), gps_rms=1.5, anchor_rms=None, used=10,
                    anchors=0, degenerate=False, tolerance=4.0)
    centres = np.array([[0.0, 0, 0], [7.9, 0, 0], [8.1, 0, 0], [0, 0, 20.0], [50, 0, 0]])
    gps = np.zeros((5, 3))
    gps[4] = np.nan
    assert list(align.off(fit, centres, gps)) == [False, False, True, False, False]  # The height counts a third.
    assert align.held_sigma(fit) == pytest.approx(3.0)
    assert align.held_sigma(align.Fit(**{**vars(fit), "gps_rms": 0.5})) == pytest.approx(2.4)
