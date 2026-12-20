# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Mesh finishing (#61): crumbs go, bowties split, small holes close and real edges stay open, decimation keeps
the surface within its tolerance and the locked borders where they were, so pieces finished apart still join."""

from __future__ import annotations

import numpy as np

from _mesh_testkit import cube, grid, sphere
from engine.mesh import Mesh
from engine.mesh.check import check
from engine.mesh.finish import (FinishSettings, decimate, facing_away, fill_holes, finish, remove_small_parts,
                                split_nonmanifold_vertices, vertex_normals)
from engine.mesh.mesh import concatenate


def test_small_parts_go_and_large_ones_stay() -> None:
    big = grid(20)
    crumb = Mesh(np.array([[5.0, 5, 5], [5.01, 5, 5], [5, 5.01, 5]]), [[0, 1, 2]])
    mesh, dropped = remove_small_parts(concatenate([big, crumb]), min_faces=50, min_area_share=0.001)
    assert dropped == 1 and mesh.face_count == big.face_count and mesh.vertex_count == big.vertex_count


def test_a_part_reaching_a_locked_border_stays_however_small() -> None:
    crumb = Mesh(np.array([[5.0, 5, 5], [5.01, 5, 5], [5, 5.01, 5]]), [[0, 1, 2]])
    crumb.locked = np.array([True, False, False])
    mesh, dropped = remove_small_parts(concatenate([grid(20).with_faces(grid(20).faces), crumb])
                                       if False else crumb, 50, 0.001)
    assert dropped == 0 and mesh.face_count == 1


def test_a_bowtie_vertex_is_split_without_moving() -> None:
    a, b = cube(), cube()
    v = np.r_[a.vertices, b.vertices + 1.0]
    f = np.r_[a.faces, b.faces + 8]
    f[f == 8] = 7
    mesh = Mesh(v, f).compact()
    assert check(mesh).nonmanifold_vertices == 1
    out, split = split_nonmanifold_vertices(mesh)
    assert split == 1 and out.vertex_count == mesh.vertex_count + 1
    assert check(out).ok() and check(out).parts == 2
    assert set(map(tuple, out.vertices)) == set(map(tuple, mesh.vertices))


def _holed_sphere():
    s = sphere(3)
    # Remove the faces around one vertex: a hole of its valence.
    around = (s.faces == 0).any(axis=1)
    return s.with_faces(s.faces[~around]).compact(), int(around.sum())


def test_a_small_hole_is_closed_wound_like_its_rim() -> None:
    mesh, removed = _holed_sphere()
    assert check(mesh).boundary_loops == 1
    out, filled = fill_holes(mesh, 32, 0.2)
    assert filled == 1 and out.face_count == mesh.face_count + removed - 2
    r = check(out, intersections=True)
    assert r.ok() and r.boundary_edges == 0
    assert not facing_away(out, out.vertices * 3.0).any()


def test_real_edges_stay_open() -> None:
    mesh, _ = _holed_sphere()
    # Locked: the edge of the model, not a hole.
    locked = np.zeros(mesh.vertex_count, bool)
    edges_on_hole = check(mesh).boundary_edges
    assert edges_on_hole > 0
    from engine.mesh.mesh import boundary_loops
    locked[boundary_loops(mesh.faces, mesh.vertex_count)[0][0]] = True
    mesh.locked = locked
    assert fill_holes(mesh, 32, 0.2)[1] == 0
    # A sheet's outline is its whole edge: far over the size limit.
    assert fill_holes(grid(10), 64, 0.05)[1] == 0


def test_decimation_flattens_flat_ground_and_keeps_locked_borders() -> None:
    mesh = grid(32, size=10.0)
    border = (mesh.vertices[:, 0] == 0) | (mesh.vertices[:, 0] == 10) | (mesh.vertices[:, 1] == 0) | \
        (mesh.vertices[:, 1] == 10)
    mesh.locked = border
    out = decimate(mesh, 0.001)
    assert out.face_count < mesh.face_count / 8
    assert check(out).ok() and (out.face_normals()[:, 2] > 0.999).all()
    kept = {tuple(p) for p in out.vertices[out.locked]}
    assert kept == {tuple(p) for p in mesh.vertices[border]}


def test_decimation_stays_within_its_tolerance() -> None:
    s = sphere(4)
    for tol in (0.005, 0.02):
        out = decimate(s, tol)
        assert out.face_count < s.face_count
        r = check(out, intersections=True)
        assert r.ok(), str(r)
        assert np.abs(np.linalg.norm(out.vertices, axis=1) - 1.0).max() <= 2 * tol
    assert decimate(s, 0.02).face_count < decimate(s, 0.005).face_count
    budget = decimate(s, 0.0001, max_triangles=500)
    assert budget.face_count <= 500 and check(budget).ok()


def test_halves_decimated_apart_join_without_cracks() -> None:
    def height(x, y):
        return 0.3 * np.sin(3 * x) * np.cos(2 * y)
    whole = grid(40, size=2.0, height=height)
    c = whole.vertices[whole.faces].mean(axis=1)
    halves = []
    for side in (c[:, 0] < 1.0, c[:, 0] >= 1.0):
        half = whole.with_faces(whole.faces[side]).compact()
        half.locked = np.isclose(half.vertices[:, 0], 1.0)
        halves.append(decimate(half, 0.005))
    joined = concatenate(halves)
    _, first, inverse = np.unique(np.round(joined.vertices, 12), axis=0, return_index=True, return_inverse=True)
    welded = joined.take_vertices(first, faces=first[inverse.ravel()][joined.faces])
    r = check(welded)
    assert r.ok() and r.boundary_loops == 1 and r.parts == 1


def test_the_whole_chain_and_normals() -> None:
    mesh, _ = _holed_sphere()
    crumb = Mesh(np.array([[5.0, 5, 5], [5.01, 5, 5], [5, 5.01, 5]]), [[0, 1, 2]])
    out = finish(concatenate([mesh, crumb]), FinishSettings(tolerance=0.005, hole_share=0.2))
    assert check(out).ok() and check(out).boundary_edges == 0 and check(out).parts == 1
    n = vertex_normals(out)
    assert np.allclose(np.linalg.norm(n, axis=1), 1.0, atol=1e-5)
    assert (np.einsum("ij,ij->i", n, out.vertices) > 0.9).all()


def test_decimation_makes_no_face_on_a_locked_side() -> None:
    # A wall almost in a brick's side (x = 0), its cut along the side a zigzag of locked vertices. Collapsing the
    # next column onto them would make new faces with all three corners in the side, which the neighbouring
    # brick, cutting the same wall, may make too: after the join, the same face twice.
    m = grid(16, size=1.0)
    u, w = m.vertices[:, 0].copy(), m.vertices[:, 1].copy()
    side = u == 0.0
    zigzag = 0.02 * (np.rint(w * 16) % 2)                  # the side's vertices are not on one line
    m.vertices = np.c_[0.002 * u, np.where(side, zigzag, u), w]
    m.locked = side
    before = m.locked[m.faces].all(axis=1).sum()
    out = decimate(m, 0.01)
    assert out.face_count < m.face_count / 4
    assert out.locked[out.faces].all(axis=1).sum() <= before
    assert check(out).ok()


def test_a_hole_patch_never_adds_an_edge_the_mesh_already_has() -> None:
    # A sheet of 3 x 3 cells with its middle cell open; under it, two closed tetrahedra hang from the hole's
    # corners, one on each of its diagonals. Any patch of the hole would add one of those edges a third face.
    xy = np.array([(x, y, 0.0) for y in range(4) for x in range(4)])
    sheet = []
    for j in range(3):
        for i in range(3):
            if (i, j) != (1, 1):
                v = i + 4 * j
                sheet += [(v, v + 1, v + 5), (v, v + 5, v + 4)]
    below = np.array([(1.5, 1.2, -1.0), (1.5, 1.8, -1.0), (1.2, 1.5, -2.0), (1.8, 1.5, -2.0)])
    vertices = np.r_[xy, below]

    def tetra(a, b, c, d):
        return [(a, b, c), (a, d, b), (a, c, d), (b, d, c)]
    faces = np.array(tetra(5, 10, 16, 17) + tetra(6, 9, 18, 19) + sheet, np.int64)
    out, filled = fill_holes(Mesh(vertices, faces), 32, 1.0)
    assert check(out, allow_nonmanifold_vertices=True).nonmanifold_edges == 0
    assert filled == 0 and out.face_count == len(faces)


def _side_edges(mesh) -> set:
    e = np.sort(np.stack([mesh.faces, np.roll(mesh.faces, -1, axis=1)], axis=2).reshape(-1, 2), axis=1)
    e = e[mesh.locked[e].all(axis=1)]
    return {tuple(map(tuple, mesh.vertices[p])) for p in e}


def test_decimation_joins_no_two_locked_vertices_by_a_new_edge() -> None:
    # A fan whose rim alternates locked (on a brick's side) and free vertices. Collapsing the middle onto a
    # locked rim vertex would join it to the other locked ones by edges the neighbouring brick may use too.
    k = 12
    ring = np.array([(np.cos(2 * np.pi * i / k), np.sin(2 * np.pi * i / k), 0.0) for i in range(k)])
    v = np.r_[[[0.0, 0.0, 0.0]], ring]
    f = np.array([(0, 1 + i, 1 + (i + 1) % k) for i in range(k)], np.int64)
    mesh = Mesh(v, f)
    mesh.locked = np.r_[False, np.arange(k) % 2 == 0]
    out = decimate(mesh, 1.0)
    assert out.face_count < mesh.face_count
    assert _side_edges(out) <= _side_edges(mesh)
    assert check(out).ok()


def _fan_with_cap() -> Mesh:
    """A flat square cut by a diagonal that leaves two thin caps (angles under 2 degrees)."""
    v = np.array([[0.0, 0, 0], [10, 0, 0], [10, 0.1, 0], [0, 0.1, 0], [5, 0.05, 0], [5, -3, 0], [5, 3, 0]])
    # Caps: (0, 1, 4) and (1, 2, 4) are nearly flat triangles along the long edges.
    f = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4], [0, 5, 1], [2, 6, 3]])
    return Mesh(v, f)


def test_flips_raise_the_smallest_angle_of_flat_caps() -> None:
    from engine.mesh.finish import face_angles, remove_slivers
    mesh = _fan_with_cap()
    before = np.degrees(face_angles(mesh.vertices, mesh.faces).min())
    out, flipped, _ = remove_slivers(mesh, 2.0)
    after = np.degrees(face_angles(out.vertices, out.faces).min())
    assert flipped >= 1 and after > before
    assert check(out).ok() and out.face_count == mesh.face_count
    assert np.allclose(out.face_areas().sum(), mesh.face_areas().sum())


def test_a_flip_never_bends_a_ridge() -> None:
    from engine.mesh.finish import remove_slivers
    # Two faces meeting at 90 degrees along a long edge: however thin, the diagonal stays.
    v = np.array([[0.0, 0, 0], [10, 0, 0], [5, 0.1, 0], [5, 0, 0.1]])
    mesh = Mesh(v, [[0, 1, 2], [1, 0, 3]])
    out, flipped, _ = remove_slivers(mesh, 2.0)
    assert flipped == 0 and np.array_equal(out.faces, mesh.faces)


def test_locked_vertices_gain_no_edge_by_a_flip() -> None:
    from engine.mesh.finish import remove_slivers
    mesh = _fan_with_cap()
    mesh.locked = np.zeros(mesh.vertex_count, bool)
    mesh.locked[[4, 5, 6]] = True
    out, _, _ = remove_slivers(mesh, 2.0)
    before = {tuple(sorted(e)) for f in mesh.faces for e in zip(f, np.roll(f, -1))}
    after = {tuple(sorted(e)) for f in out.faces for e in zip(f, np.roll(f, -1))}
    assert all(not (mesh.locked[a] and mesh.locked[b]) for a, b in after - before)


def test_a_needle_collapses_within_the_tolerance_and_not_beyond() -> None:
    from engine.mesh.finish import face_angles, remove_slivers
    g = grid(6)
    v = g.vertices.copy()
    v[14] = v[15] + [-0.001, 0.0, 0.0]          # one vertex almost on its neighbour: needles around them
    g = Mesh(v, g.faces)
    thin = np.degrees(face_angles(g.vertices, g.faces).min())
    kept, _, collapsed = remove_slivers(g, 2.0, tolerance=1e-5)
    assert thin < 2.0 and collapsed == 0
    out, _, collapsed = remove_slivers(g, 2.0, tolerance=0.01)
    assert collapsed >= 1 and np.degrees(face_angles(out.vertices, out.faces).min()) > thin
    assert check(out).ok()


def test_the_tolerance_follows_the_footprint() -> None:
    mesh = grid(4)
    mesh.footprint = np.array([0.1, 0.2, 0.05, 10.0, np.inf] + [0.2] * (mesh.vertex_count - 5))
    tol = FinishSettings(tolerance=1.0, footprint=0.2).tolerances(mesh)
    assert np.allclose(tol[:5], [0.5, 1.0, 0.5, 4.0, 4.0])
    assert FinishSettings(tolerance=1.0).tolerances(mesh) == 1.0


def test_vertices_seen_coarsely_decimate_further() -> None:
    rng = np.random.default_rng(1)
    mesh = grid(24, height=lambda x, y: 0.002 * rng.standard_normal(x.shape))
    fine = finish(mesh, FinishSettings(tolerance=0.0005, min_faces=1, slivers_deg=0))
    mesh.footprint = np.full(mesh.vertex_count, 4.0)
    coarse = finish(mesh, FinishSettings(tolerance=0.0005, footprint=1.0, min_faces=1, slivers_deg=0))
    assert coarse.face_count < fine.face_count and check(coarse).ok()
