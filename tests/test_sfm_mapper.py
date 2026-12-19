# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Starting poses from the matches alone: rotation averaging, the GPS frame, and LiGT positions,
on synthetic cameras with known answers."""
from __future__ import annotations

import numpy as np

from engine.sfm import mapper
from engine.sfm import reference as ref


def _cameras(n: int, seed: int = 0):
    """World-to-camera rotations and centres of cameras around a scene at the origin."""
    rng = np.random.default_rng(seed)
    centres = np.c_[rng.uniform(-20, 20, (n, 2)), rng.uniform(25, 35, n)]
    R = ref.so3_exp(np.c_[rng.normal(0, 0.1, (n, 2)), rng.uniform(-np.pi, np.pi, n)])
    flip = np.diag([1.0, -1.0, -1.0])  # looking down
    return np.einsum("ab,nbc->nac", flip, R), centres


def _edges(R, C, noise_deg: float, outliers: int = 0, seed: int = 1):
    rng = np.random.default_rng(seed)
    n, edges = len(R), []
    for i in range(n):
        for j in range(i + 1, min(n, i + 6)):
            Rij = R[j] @ R[i].T
            Rij = ref.so3_exp(rng.normal(0, np.radians(noise_deg), (1, 3)))[0] @ Rij
            t = R[j] @ (C[i] - C[j])
            edges.append(mapper.Edge(i, j, Rij, t / np.linalg.norm(t), 100, np.zeros((0, 2), int)))
    for k in rng.choice(len(edges), outliers, replace=False):
        edges[k].rotation = ref.so3_exp(rng.normal(0, 1.0, (1, 3)))[0] @ edges[k].rotation
    return edges


def _angle(A, B):
    r = mapper._log(np.einsum("nab,ncb->nac", A, B))
    return np.degrees(np.linalg.norm(r, axis=1))


def _gauge(R, truth):
    """``R`` turned by the one world rotation that best matches ``truth``."""
    u, _, vt = np.linalg.svd(np.einsum("nba,nbc->ac", R, truth))
    G = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt
    return R @ G


def test_averaged_rotations_shrug_off_noise_and_wrong_pairs() -> None:
    R, C = _cameras(30)
    edges = _edges(R, C, noise_deg=0.5, outliers=8)
    got, reached, kept = mapper.average_rotations(30, edges)
    assert reached.all()
    pair_error = np.median(_angle(np.stack([e.rotation for e in edges]),
                                  np.stack([R[e.j] @ R[e.i].T for e in edges])))
    assert np.median(_angle(_gauge(got, R), R)) < 0.5 * pair_error
    assert (~kept).sum() >= 8  # the wrong pairs are found


def test_the_gps_frame_turns_the_rotations_onto_the_world() -> None:
    R, C = _cameras(30)
    edges = _edges(R, C, noise_deg=0.0)
    turn = ref.so3_exp(np.array([[0.3, -1.2, 2.0]]))[0]
    got = mapper.align_to_gps(np.einsum("nab,bc->nac", R, turn.T), edges,
                              np.ones(len(edges), bool), C)
    assert _angle(got, R).max() < 1e-6


def test_ligt_finds_the_centres_from_rays_alone() -> None:
    R, C = _cameras(12, seed=3)
    rng = np.random.default_rng(4)
    points = np.c_[rng.uniform(-15, 15, (400, 2)), rng.uniform(-2, 2, 400)]
    photo, track, rays = [], [], []
    for t, X in enumerate(points):
        for p in rng.choice(12, 5, replace=False):
            ray = X - C[p]
            photo.append(p)
            track.append(t)
            rays.append(ray / np.linalg.norm(ray))
    got = mapper.ligt(np.array(photo), np.array(track), np.array(rays), 12)
    rel = C - C[0]
    scale = np.linalg.norm(rel) / np.linalg.norm(got)
    assert np.abs(got * scale - rel).max() < 1e-6 * np.abs(rel).max()


def _photos_of_a_scene(n: int = 8, seed: int = 0):
    """A survey-like object of n photos of a scene with depth, every pair matched (0.3 px of noise)."""
    from types import SimpleNamespace
    rng = np.random.default_rng(seed)
    R, C = _cameras(n, seed)
    points = np.c_[rng.uniform(-25, 25, (3000, 2)), rng.uniform(-6, 6, 3000)]
    f, c = 1000.0, 500.0
    kp, seen = [], []
    for k in range(n):
        x = (points - C[k]) @ R[k].T
        uv = f * x[:, :2] / x[:, 2:] + c + rng.normal(0, 0.3, (len(points), 2))
        seen.append((x[:, 2] > 0) & (np.abs(uv - c) < 500).all(1))
        kp.append(uv)
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            both = np.flatnonzero(seen[i] & seen[j])
            if len(both) >= 50:
                pairs.append((i, j, np.column_stack([both, both])))
    sv = SimpleNamespace(names=[f"p{k}" for k in range(n)], kp=kp, pairs=pairs, faces=[None] * n,
                         cameras=np.zeros(n, int), params=np.array([[f, f, c, c, 0, 0, 0, 0]]),
                         bearings=lambda p: np.column_stack([(kp[p] - c) / f, np.ones(len(kp[p]))]))
    return sv, R, C


def test_pair_poses_from_rays_are_as_close_as_the_essential_matrix():
    """#86: the GPU route's poses (here its processor twin) on ordinary photos, against OpenCV's."""
    sv, R, C = _photos_of_a_scene()
    photos = np.arange(len(sv.names))
    errors = {}
    for route in ("opencv", "rays"):
        edges = mapper.relative_poses(sv, photos, route=route)
        assert len(edges) == len(sv.pairs) and not any(e.rotation_only for e in edges)
        turn = _angle(np.stack([e.rotation for e in edges]), np.stack([R[e.j] @ R[e.i].T for e in edges]))
        t = np.stack([R[e.j] @ (C[e.i] - C[e.j]) for e in edges])
        t /= np.linalg.norm(t, axis=1, keepdims=True)
        way = np.degrees(np.arccos(np.clip((np.stack([e.direction for e in edges]) * t).sum(1), -1, 1)))
        errors[route] = turn, way
    turn, way = errors["rays"]
    assert turn.max() < 1.0 and way.max() < 0.5
    assert np.median(turn) <= np.median(errors["opencv"][0]) and np.median(way) <= np.median(errors["opencv"][1])
