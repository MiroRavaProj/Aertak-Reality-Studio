# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The training targets of a scene: decoded images, linear copies, ground-truth PNGs."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from PIL import Image

from engine.common.color import srgb_to_linear
from engine.data.colmap import ColmapDataset, read_colmap_image, unit_float
from engine.data.panoramas import forget
from engine.data.parallel import default_workers_numbers, map_ordered
from engine.sfm.cube import split_name


class UnitImages:
    """Decoded images, read as float32 in [0, 1]; None stays None."""

    def __init__(self, images: list[np.ndarray | None]) -> None:
        self._images = images

    def __len__(self) -> int:
        return len(self._images)

    def __getitem__(self, index: int) -> np.ndarray | None:
        image = self._images[index]
        return None if image is None else unit_float(image)

    def __iter__(self):
        return (self[i] for i in range(len(self)))


class TargetDataset:
    """Owns target loading, lazy linear conversion, and ground-truth images."""

    def __init__(self, scene: ColmapDataset, width: int, height: int, use_alpha: bool,
                 only=None) -> None:
        """``only``: the camera indices to decode (a region refinement trains on a few photos
        of a large dataset; the others stay None instead of filling the RAM). ``width`` and
        ``height``: the size to read at when the views share one camera size; in a scene with
        several, each view is read at its own camera's size (#53)."""
        self._scene = scene
        self._width = width
        self._height = height
        self._use_alpha = use_alpha
        wanted = None if only is None else {int(i) for i in only}
        # Decoding is startup's long pole and OpenCV releases the GIL, so decode on threads.
        started = time.time()
        entries = [(i, entry) for i, entry in enumerate(scene.images)
                   if wanted is None or i in wanted]
        # A panorama's faces one after the other: all of its sets are cut from one decode, and kept until taken (#57).
        entries.sort(key=lambda pair: split_name(pair[1].image_name)[0])
        workers = default_workers_numbers(max(1, len(entries)))
        sizes = {tuple(entry.camera.image_size) for entry in scene.images}
        own = len(sizes) > 1
        decoded = list(map_ordered(
            lambda pair: read_colmap_image(
                pair[1], scene.image_dir, *(pair[1].camera.image_size if own else (width, height)),
                load_alpha=use_alpha),
            entries, workers=workers))
        # As decoded, not as float32: a run keeps all of them, and float32 took 4 times the memory.
        self._srgb: list[np.ndarray | None] = [None] * len(scene.images)
        for (i, _), image in zip(entries, decoded):
            self._srgb[i] = image
        forget(scene.image_dir)  # Faces cut with the others and not trained on.
        size = f"{len(sizes)} sizes up to {width}x{height}" if own else f"{width}x{height}"
        print(f"[data] loaded {len(entries)} of {len(scene.images)} targets at {size} "
              f"in {time.time() - started:.1f}s ({workers} decode threads)", flush=True)
        self._linear_cache: dict[int, np.ndarray] = {}

    @property
    def srgb(self) -> "UnitImages":
        """Each photo as float32 sRGB in [0, 1], made when it is read."""
        return UnitImages(self._srgb)

    def host_image_bytes(self) -> dict[str, int]:
        return {"decoded_images_bytes": sum(image.nbytes for image in self._srgb
                                            if image is not None),
                "linear_cache_bytes": sum(image.nbytes for image in self._linear_cache.values())}

    def linear(self, camera_index: int) -> np.ndarray:
        target = self._linear_cache.get(camera_index)
        if target is None:
            target = srgb_to_linear(self._srgb[camera_index][..., :3])
            self._linear_cache[camera_index] = target
        return target

    def write_ground_truths(self, cameras_dir: Path) -> None:
        """One ``cam_XX/gt.png`` per camera, skipping those already written."""
        started = time.time()
        written = sum(map_ordered(
            lambda pair: self._write_ground_truth(cameras_dir, *pair),
            [(i, image) for i, image in enumerate(self.srgb) if image is not None]))
        if written:
            print(f"[data] wrote {written} ground-truth PNGs in "
                  f"{time.time() - started:.1f}s", flush=True)

    def _write_ground_truth(self, cameras_dir: Path, camera_index: int,
                            target: np.ndarray) -> int:
        camera_dir = cameras_dir / f"cam_{camera_index:02d}"
        camera_dir.mkdir(parents=True, exist_ok=True)
        path = camera_dir / "gt.png"
        if path.exists():
            return 0
        if self._use_alpha and target.shape[-1] == 4:
            pixels = (target * 255 + 0.5).clip(0, 255).astype(np.uint8)
            Image.fromarray(pixels, mode="RGBA").save(path)
        else:
            pixels = (target[..., :3] * 255 + 0.5).clip(0, 255).astype(np.uint8)
            Image.fromarray(pixels, mode="RGB").save(path)
        return 1
