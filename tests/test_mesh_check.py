# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The mesh checker (#61) finds every kind of broken mesh, and passes good ones."""

from __future__ import annotations

import numpy as np

from _mesh_testkit import cube, grid, sphere
from engine.mesh import Mesh
from engine.mesh.check import check, intersecting_pairs
from engine.mesh.mesh import boundary_loops, fans_per_vertex


def test_good_meshes_pass() -> None:
    for mesh, loops in ((cube(), 0), (sphere(2), 0), (grid(6), 1)):
        report = check(mesh, intersections=True)
        assert report.ok(), str(report)
        assert report.parts == 1 and report.boundary_loops == loops


def test_grid_boundary_runs_one_loop_the_way_the_faces_run_it() -> None:
    mesh = grid(4)
    loops = boundary_loops(mesh.faces, mesh.vertex_count)
    assert len(loops) == 1 and len(loops[0]) == 16
    # The faces face +z, so seen from above the boundary runs counter-clockwise.
    p = mesh.vertices[loops[0], :2]
    area = 0.5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])
    assert area > 0


def test_broken_indexing_is_found() -> None:
    m = cube()
    assert check(Mesh(m.vertices, np.r_[m.faces, [[0, 1, 99]]])).bad_index == 1
    assert check(Mesh(m.vertices, np.r_[m.faces, [[0, 1, 1]]])).repeated_index == 1
    v = m.vertices.copy()
    v[3, 0] = np.nan
    assert check(Mesh(v, m.faces)).nonfinite == 1
    assert check(Mesh(np.r_[m.vertices, [[5.0, 5, 5]]], m.faces)).unused_vertices == 1
    r = check(m, box=(np.zeros(3), np.full(3, 0.5)))
    assert r.outside_box == 7


def test_topology_defects_are_found() -> None:
    m = cube()
    # One face wound the wrong way: its three edges are run the same way by both faces.
    f = m.faces.copy()
    f[0] = f[0, [0, 2, 1]]
    assert check(Mesh(m.vertices, f)).misoriented_edges == 3
    # A duplicate face makes its edges carry three faces.
    r = check(Mesh(m.vertices, np.r_[m.faces, m.faces[:1, [0, 2, 1]]]))
    assert r.duplicate_faces == 1 and r.nonmanifold_edges == 3
    # Two cubes touching at one corner: a bowtie vertex.
    c2 = cube()
    v = np.r_[m.vertices, c2.vertices + 1.0]
    f = np.r_[m.faces, c2.faces + 8]
    f[f == 8] = 7      # the second cube's corner (1, 1, 1) is the first cube's corner 7
    bowtie = Mesh(v, f).compact()
    r = check(bowtie)
    assert r.nonmanifold_vertices == 1 and r.parts == 2
    assert fans_per_vertex(bowtie.faces, bowtie.vertex_count).max() == 2


def test_zero_area_and_crossing_faces_are_found() -> None:
    v = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 1, 0]], float)
    assert check(Mesh(v, [[0, 1, 2], [0, 1, 3]])).zero_area == 1
    # Two triangles through each other, sharing nothing.
    v = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [0.5, 0.5, -1], [0.5, 0.5, 1], [1.5, 1.5, 0.5]], float)
    mesh = Mesh(v, [[0, 1, 2], [3, 4, 5]])
    assert len(intersecting_pairs(mesh)) == 1
    assert check(mesh, intersections=True).intersecting_pairs == 1
    # Neighbours of a sphere touch at corners and edges only.
    assert len(intersecting_pairs(sphere(2))) == 0
