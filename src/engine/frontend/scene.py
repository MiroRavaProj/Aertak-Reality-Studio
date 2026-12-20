# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The loaded scene of a run: COLMAP data, resolution, and the train/test split."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from engine.backend.densify.morton import morton_bounds
from engine.data.colmap import ColmapDataset, ColmapImageEntry, load_colmap
from engine.data.dataset import Camera
from engine.sfm.cube import photo_groups, split_name


@dataclass(frozen=True)
class CameraSet:
    """Named dataset poses under one label, as the viewer's camera picker lists them."""

    label: str
    cameras: tuple[tuple[str, Camera], ...]


@dataclass(frozen=True)
class SceneContext:
    colmapScene: ColmapDataset
    width: int    # the largest view's width and height: the size GPU frames are allocated at
    height: int
    camera_count: int
    initial_gaussian_count: int
    extent: float
    train_indices: list[int]
    test_indices: list[int]
    holdout_stride: int
    morton_min: np.ndarray
    morton_max: np.ndarray

    def camera_center(self) -> np.ndarray:
        """The middle of the cameras, in the frame the model is trained in."""
        views = np.stack([np.asarray(image.camera.view_matrix, np.float64) for image in self.colmapScene.images])
        return -np.einsum("nji,nj->ni", views[:, :3, :3], views[:, :3, 3]).mean(axis=0)

    def camera_sets(self) -> tuple[CameraSet, CameraSet]:
        return split_camera_sets(self.colmapScene.images, self.test_indices, self.train_indices)

    def pixels(self, indices: Sequence[int]) -> int:
        """The pixels of these views together; each view has its own size (#53)."""
        images = self.colmapScene.images
        return sum(images[i].camera.image_size[0] * images[i].camera.image_size[1] for i in indices)

    def mean_pixels(self, indices: Sequence[int] | None = None) -> float:
        """The pixels of one of these views (all the training views by default), on average."""
        indices = self.train_indices if indices is None else indices
        return self.pixels(indices) / max(1, len(indices)) if len(indices) else float(self.width * self.height)


def split_camera_sets(images: Sequence[ColmapImageEntry], test_indices: Sequence[int],
                      train_indices: Sequence[int]) -> tuple[CameraSet, CameraSet]:
    """The held-out eval views, then the training views."""
    def named(indices: Sequence[int]) -> tuple[tuple[str, Camera], ...]:
        return tuple((images[i].image_name, images[i].camera) for i in indices)
    return CameraSet("eval", named(test_indices)), CameraSet("train", named(train_indices))


def holdout_split(camera_count: int, stride: int, holdout: bool,
                  names: Sequence[str] | None = None, train_sets: int = 2,
                  test_set: int = 0) -> tuple[list[int], list[int]]:
    """``(test, train)`` indices: every ``stride``-th photo is held out (3DGS
    llffhold), a panorama with all its faces (known by ``names``); without holdout every camera is both trained and
    evaluated. A held-out panorama is scored on its faces of set ``test_set`` alone (the first, as with one set;
    the turned one shows it in directions no set of a trained panorama is cut at), a trained one trains on its
    first ``train_sets`` sets (#57)."""
    face_set = (lambda i: 0) if names is None else (lambda i: (split_name(names[i])[1] or 0) // 6)
    if not holdout:
        every = [i for i in range(camera_count) if face_set(i) < train_sets]
        return every, every
    groups = [[i] for i in range(camera_count)] if names is None else photo_groups(names)
    return (sorted(i for k, g in enumerate(groups) if k % stride == 0 for i in g if face_set(i) == test_set),
            sorted(i for k, g in enumerate(groups) if k % stride != 0 for i in g if face_set(i) < train_sets))


def largest_frame(images: Sequence[ColmapImageEntry]) -> tuple[int, int]:
    """The frame that holds every view: the largest width and the largest height."""
    return (max(im.camera.image_size[0] for im in images), max(im.camera.image_size[1] for im in images))


def load_scene_context(args: argparse.Namespace, prepared: ColmapDataset | None = None) -> SceneContext:
    if prepared is None:
        colmap_scene = load_colmap(args.scene, width=args.width, height=args.height,
                                  downsample=args.downsample, init_opacity=args.init_opacity,
                                  face_sets=max(int(getattr(args, "face_sets", 1)),
                                                1 + int(getattr(args, "eval_face_set", 0))),
                                  common_size=getattr(args, "common_size", False))
    else:
        # Stereo appends by replacing arrays in this dictionary. Each run starts from the imported cloud.
        colmap_scene = replace(prepared, initial_points=prepared.initial_points.copy())
    camera_count = len(colmap_scene.images)
    initial_count = colmap_scene.initial_points["means"].shape[0]
    width, height = largest_frame(colmap_scene.images)
    print(f"loaded {camera_count} cameras, {initial_count} init points, "
          f"scene_extent={colmap_scene.scene_extent:.3f}")

    stride = max(args.eval_holdout_stride, 1)
    test_indices, train_indices = holdout_split(camera_count, stride, bool(args.eval_holdout),
                                                [im.image_name for im in colmap_scene.images],
                                                int(getattr(args, "face_sets", 1)),
                                                int(getattr(args, "eval_face_set", 0)))
    if getattr(args, "stereo_init", False) and initial_count < args.max_splats:
        from engine.data.stereo import DEFAULT_SEED_LIMIT, seed_from_stereo
        limit = min(DEFAULT_SEED_LIMIT, args.max_splats - initial_count)
        initial_count += seed_from_stereo(colmap_scene, train_indices, limit=limit)
    if args.eval_holdout:
        print(f"[eval] holdout protocol ON (stride={stride}): "
              f"{len(train_indices)} train / {len(test_indices)} test cameras. "
              f"Training samples train views only; PSNR reported on test views "
              f"as mean-of-per-image dB (paper metric).")
    else:
        print(f"[eval] holdout protocol OFF: training on all {camera_count} cameras, "
              f"reporting over all cameras (internal metric).")
    morton_min, morton_max = morton_bounds(colmap_scene.initial_points["means"])
    print(f"schedule: densify [{args.densify_from}, {args.densify_to}] every {args.densify_every}")

    return SceneContext(
        colmapScene=colmap_scene,
        width=width,
        height=height,
        camera_count=camera_count,
        initial_gaussian_count=initial_count,
        extent=(float(args.scene_extent) if getattr(args, "scene_extent", 0.0) > 0
                else colmap_scene.scene_extent),
        train_indices=train_indices,
        test_indices=test_indices,
        holdout_stride=stride,
        morton_min=morton_min,
        morton_max=morton_max,
    )
