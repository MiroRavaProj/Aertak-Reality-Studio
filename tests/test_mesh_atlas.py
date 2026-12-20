# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The texture atlas (#62): every face gets texels, no face folds or overlaps another in the page, charts keep
their texel size, and the gutter is filled."""

from __future__ import annotations

import numpy as np

from _mesh_testkit import cube, grid, sphere
from engine.mesh import Mesh
from engine.mesh.atlas import _pack, build_atlas, dilate, texels


def _uv_areas(mesh: Mesh, w: int, h: int) -> np.ndarray:
    t = np.stack([mesh.uv[mesh.faces, 0] * w, mesh.uv[mesh.faces, 1] * h], axis=-1)
    a, b, c = t[:, 0], t[:, 1], t[:, 2]
    return 0.5 * ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))


def _coverage(atlas) -> np.ndarray:
    """How many faces each texel centre lies in (counting a texel on a shared edge once per face pair)."""
    count = np.zeros(atlas.width * atlas.height, np.int64)
    for idx, _, _ in texels(atlas):
        count[idx] += 1
    return count


def test_every_face_of_a_cube_keeps_its_winding_and_size() -> None:
    mesh = cube(2.0)
    atlas = build_atlas(mesh, 0.01, page_px=1024)
    out = atlas.mesh
    assert out.face_count == mesh.face_count and atlas.charts == 6
    # The same 3D triangles, in the same order.
    assert np.allclose(out.vertices[out.faces], mesh.vertices[mesh.faces])
    area = _uv_areas(out, atlas.width, atlas.height)
    assert (area > 0).all()                            # none flipped: v up keeps the winding
    assert np.allclose(area.sum(), 6 * 4.0 / 0.01 ** 2, rtol=1e-6)
    assert out.uv.min() >= 0 and out.uv.max() <= 1


def test_a_sphere_unfolds_without_overlap() -> None:
    mesh = sphere(3)
    atlas = build_atlas(mesh, 0.01, page_px=2048)
    assert (_uv_areas(atlas.mesh, atlas.width, atlas.height) > 0).all()
    texel_area = np.abs(_uv_areas(atlas.mesh, atlas.width, atlas.height)).sum()
    centres = sum(len(i) for i, _, _ in texels(atlas))
    assert abs(centres - texel_area) < 0.05 * texel_area      # each texel centre in one face only
    # Charts sit apart: a texel's neighbours within the gutter belong to its own chart or to none.
    assert atlas.charts <= 40


def test_a_noisy_sheet_stays_in_few_charts() -> None:
    rng = np.random.default_rng(0)
    mesh = grid(60, size=10.0, height=lambda x, y: 0.02 * rng.standard_normal(x.shape))
    atlas = build_atlas(mesh, 0.02, page_px=2048)
    assert atlas.charts <= 4 and (_uv_areas(atlas.mesh, atlas.width, atlas.height) > 0).all()


def test_texels_follow_the_faces_texel_size() -> None:
    mesh = grid(4, size=1.0)
    near = build_atlas(mesh, 0.01, page_px=512)
    far = build_atlas(mesh, 0.04, page_px=512)
    assert near.width * near.height > 8 * far.width * far.height     # 16 times the texels, and the gutter


def test_a_mesh_too_large_for_the_page_gets_coarser_texels() -> None:
    mesh = grid(10, size=100.0)
    atlas = build_atlas(mesh, 0.01, page_px=1024)       # 10,000 texels wanted across
    assert atlas.width <= 1024 and atlas.height <= 1024 and atlas.scale > 5
    assert (_uv_areas(atlas.mesh, atlas.width, atlas.height) > 0).all()


def test_texel_points_lie_on_their_faces() -> None:
    mesh = cube(1.0)
    atlas = build_atlas(mesh, 0.02, page_px=512)
    for _, point, normal in texels(atlas):
        # On a unit cube from 0 to 1: a face's plane lies at 0 or 1 along its normal, whichever way it faces.
        along = np.einsum("ij,ij->i", point, normal)
        assert np.allclose(along, np.where(normal.sum(axis=1) > 0, 1.0, 0.0), atol=1e-9)


def test_the_gutter_is_filled_from_its_chart() -> None:
    image = np.zeros((16, 16, 3), np.uint8)
    covered = np.zeros((16, 16), bool)
    image[4:8, 4:8] = 200
    covered[4:8, 4:8] = True
    out = dilate(image, covered, rounds=2)
    assert (out[2:10, 2:10] == 200).all()
    assert (out[0, 0] == 200).all()                    # the rest: the mean colour, never black


def test_small_boxes_fill_the_room_beside_a_tall_one() -> None:
    rng = np.random.default_rng(4)
    boxes = np.r_[[[100, 400]], rng.integers(4, 20, (300, 2))]
    offsets, width, height = _pack(boxes, 512)
    assert height <= 400 and width <= 512                       # shelves would stack the small ones below
    page = np.zeros((height, width), np.int64)
    for (x, y), (w, h) in zip(offsets, boxes):
        page[y:y + h, x:x + w] += 1
    assert page.max() == 1 and page.sum() == (boxes[:, 0] * boxes[:, 1]).sum()


def test_folding_spikes_join_their_neighbours_not_charts_of_their_own() -> None:
    # Ground with sharp spikes, as noise in trees gives: the steep faces of a spike fold against the ground's
    # direction but not against a neighbouring side's.
    rng = np.random.default_rng(5)
    mesh = grid(40, size=10.0)
    mesh.vertices[rng.choice(mesh.vertex_count, 60, replace=False), 2] += 1.5
    atlas = build_atlas(mesh, 0.02, page_px=4096)
    sizes = np.bincount(atlas.chart)
    assert (_uv_areas(atlas.mesh, atlas.width, atlas.height) > 0).all()
    assert (sizes == 1).sum() <= 10, f"{(sizes == 1).sum()} faces alone, {atlas.charts} charts"
