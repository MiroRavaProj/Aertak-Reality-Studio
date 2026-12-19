"""Photos the start leaves out, placed by PnP against the adjusted points (#85), gated on the share of
the points the pose could see."""
from __future__ import annotations

import cv2
import numpy as np
from scipy.sparse import csr_matrix

from engine.sfm import register

PARAMS = np.array([800.0, 800.0, 400.0, 300.0, 0.01, -0.005, 0.0, 0.0])
SIZE = (600, 800)  # height, width


def _camera(rng):
    R = cv2.Rodrigues(rng.normal(size=3) * 0.1)[0]
    c = np.array([0.0, 0.0, -10.0])
    return R, c, -R @ c


def _seen(rng, R, c, n):
    """n points in front of the camera, inside the frame, and their keypoints."""
    K, dist = register.matrix(PARAMS)
    pix = rng.uniform([0, 0], [800, 600], (n, 2))
    ray = np.column_stack([(pix - K[:2, 2]) / 800, np.ones(n)])
    X = c + (rng.uniform(5, 15, n)[:, None] * ray) @ R  # camera to world: R^T d
    x = cv2.projectPoints(X, cv2.Rodrigues(R)[0], -R @ c, K, dist)[0].reshape(-1, 2)
    return X, x


def test_a_pose_is_found_from_right_points():
    rng = np.random.default_rng(0)
    R, c, _ = _camera(rng)
    X, x = _seen(rng, R, c, 200)
    x[:60] = rng.uniform([0, 0], [800, 600], (60, 2))  # 30 % wrong matches
    pose, why = register.find_pose(X, x + rng.normal(0, 0.3, x.shape), PARAMS, SIZE)
    assert why == "" and pose is not None
    assert np.linalg.norm(pose.centre - c) < 0.05 and pose.inliers >= 130 and pose.pool >= 190


def test_a_look_alike_is_refused_by_the_share_of_the_points_it_could_see():
    """20 points agree with the pose, 180 others it would see do not: a rival room."""
    rng = np.random.default_rng(1)
    R, c, _ = _camera(rng)
    X, x = _seen(rng, R, c, 200)
    x[20:] = rng.uniform([0, 0], [800, 600], (180, 2))
    pose, why = register.find_pose(X, x, PARAMS, SIZE)
    assert pose is None and why.startswith("ratio 0.1")
    pose, why = register.find_pose(X, x, PARAMS, SIZE, min_ratio=0.0)  # Without the gate, it would pass.
    assert pose is not None


def test_points_behind_the_camera_are_not_counted_against_it():
    """40 agree; 200 are behind the camera (a wall seen from the other side): the pose stands."""
    rng = np.random.default_rng(2)
    R, c, t = _camera(rng)
    X, x = _seen(rng, R, c, 40)
    behind = c - (rng.uniform(4, 8, (200, 1)) * (R.T @ np.array([0, 0, 1.0])) + rng.normal(0, 0.5, (200, 3)))
    assert ((behind @ R.T + t)[:, 2] < 0).all()
    pool = register.visible(np.vstack([X, behind]), R, t, PARAMS, SIZE)
    assert pool.sum() == 40
    pose, why = register.find_pose(np.vstack([X, behind]), np.vstack([x, rng.uniform(0, 600, (200, 2))]),
                                   PARAMS, SIZE)
    assert why == "" and pose.inliers >= 38 and pose.pool <= 41


def test_too_few_points_are_told():
    rng = np.random.default_rng(3)
    R, c, _ = _camera(rng)
    X, x = _seen(rng, R, c, 10)
    assert register.find_pose(X, x, PARAMS, SIZE) == (None, "too few points")
    assert register.summary(1, 3, {5: "too few points", 6: "ratio 0.18"}) == (
        "1 of 3 photos left out by the start placed from the points they see; 2 not "
        "(ratio below 0.25: 1, too few points: 1)")


def test_a_photo_without_a_pose_does_not_join_the_groups_it_links():
    """Two posed groups linked only through a photo without a pose stay two groups; it goes with the one
    it shares more matches with."""
    from engine.sfm.align import posed_groups
    n = 17
    chain = [(i, i + 1, 100) for i in range(7)] + [(i, i + 1, 100) for i in range(8, 15)]
    rows, cols, vals = zip(*chain, (16, 3, 50), (16, 12, 80))
    links = csr_matrix((vals, (rows, cols)), shape=(n, n))
    sv = type("Sv", (), {})()
    sv.links = (links + links.T).tocsr()
    sv.rot = np.tile(np.eye(3), (n, 1, 1))
    sv.pos = np.zeros((n, 3))
    sv.rot[16] = np.nan
    sv.groups = [np.arange(n)]
    got = posed_groups(sv)
    assert [g.tolist() for g, _ in got] == [list(range(8)), list(range(8, 16))]
    assert [r.tolist() for _, r in got] == [[], [16]]
