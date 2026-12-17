# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Turn a folder of images into a COLMAP dataset ``load_colmap`` can open, on the GPU: SIFT features and matches (:mod:`engine.sfm.correspondences`), starting poses
from the matches alone (:mod:`engine.sfm.mapper`), the refinement rounds (:mod:`engine.sfm.align`),
then undistortion to pinhole (:mod:`engine.sfm.undistort`). Source images are never modified."""
from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image

from engine.data.colmap import _find_sparse_dir
from engine.survey.photos import PHOTO_SUFFIXES

ProgressCallable = Callable[[str], None]

_IMAGE_EXTS = set(PHOTO_SUFFIXES)
MATCHERS = ("exhaustive", "sequential")
SEQUENTIAL_OVERLAP = 10  # COLMAP's sequential_matcher: each image with the next ten.


def _has_images(d: Path) -> bool:
    return d.is_dir() and any(f.suffix.lower() in _IMAGE_EXTS for f in d.iterdir())


def classify_dataset(path: str | Path) -> str:
    """``"colmap"`` (a sparse model ``load_colmap`` can read), ``"images"``, or ``"unknown"``."""
    p = Path(path)
    if not p.is_dir():
        return "unknown"
    if _find_sparse_dir(p)[0] is not None:
        return "colmap"
    return "images" if _has_images(p) or _has_images(p / "images") else "unknown"


def _fresh(d: Path) -> Path:
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True, exist_ok=True)
    return d


def list_images(images: Path) -> list[str]:
    """Image paths below ``images``, relative and sorted (as COLMAP names them)."""
    return sorted(p.relative_to(images).as_posix() for p in images.rglob("*")
                  if p.is_file() and p.suffix.lower() in _IMAGE_EXTS)


def camera_key(images: Path, name: str) -> str:
    """Photos with the same key share one lens: same folder, camera model, focal length, size."""
    with Image.open(images / name) as im:
        exif = im.getexif()
        size = im.size
    sub = exif.get_ifd(0x8769)
    model = str(exif.get(272) or "").replace("\0", "").strip()
    try:
        focal = f"{float(sub.get(37386) or 0.0):.1f}"
    except (TypeError, ValueError, ZeroDivisionError):
        focal = ""
    return f"{Path(name).parent.as_posix()}|{model}|{focal}|{size[0]}x{size[1]}"


def pairs_for(names: list[str], matcher: str) -> list[tuple[str, str]]:
    if matcher == "sequential":
        return [(a, b) for i, a in enumerate(names) for b in names[i + 1:i + 1 + SEQUENTIAL_OVERLAP]]
    return [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]


def _looks(centres: np.ndarray) -> np.ndarray:
    """2D positions for splitting large scenes into chunks: the centres on their two main axes."""
    spread = centres - centres.mean(0)
    axes = np.linalg.svd(spread, full_matrices=False)[2][:2]
    return spread @ axes.T


def reconstruct(dataset_dir: str | Path, out_dir: str | Path, matcher: str = "exhaustive",
                progress: ProgressCallable = lambda _m: None, backend: str = "vulkan",
                stopped: Callable[[], bool] = lambda: False) -> Path | None:
    """images -> ``<out_dir>/sparse/0`` + ``<out_dir>/images``; None on failure.
    Idempotent: an ``out_dir`` that already holds a sparse model is returned as is."""
    from engine.sfm.correspondences import Correspondences
    from engine.sfm.gpu import Gpu
    from engine.sfm.undistort import undistort_model
    from engine.survey.aligner import AlignError, Aligner

    out, dataset = Path(out_dir), Path(dataset_dir)
    if classify_dataset(out) == "colmap":
        progress(f"[recon] {out} already reconstructed; skipping")
        return out
    images = dataset / "images" if (dataset / "images").is_dir() else dataset
    names = list_images(images)
    if len(names) < 3:
        progress(f"[recon] {len(names)} images in {images}: at least 3 are needed")
        return None
    if matcher not in MATCHERS:
        progress(f"[recon] no {matcher} matcher: matching every pair")
        matcher = "exhaustive"
    work = _fresh(out / "_recon_work")
    database, sparse = work / "database.db", work / "sparse"
    progress("[stage] start")
    progress(f"[recon] images={images} out={out} matcher={matcher}; {len(names)} images")

    def counter(done: int, total: int) -> None:
        progress(f"[{done}/{total}]")

    gpu = Gpu.create(backend)
    try:
        found = Correspondences(gpu, database, images, progress=counter, stopped=stopped)
        progress("[stage] features")
        found.extract({n: camera_key(images, n) for n in names})
        missing = found.missing(names)
        if missing:
            progress(f"[recon] {len(missing)} images gave no features")
        progress("[stage] matching")
        found.match(pairs_for(names, matcher))
        found.close()
        progress("[stage] mapping")
        aligner = Aligner(work, images, database, progress)
        aligner.gpu = gpu
        try:
            got = aligner.align_from_matches(
                names, None, lambda got, rots, centres: (rots, centres, _looks(centres)), sparse)
            progress(f"[recon] {len(got)} of {len(names)} images joined by the matches")
        except (AlignError, RuntimeError) as error:
            progress(f"[recon] mapping failed: {error}")
            return None
    finally:
        gpu.close()
    model_dir = sparse / "0"
    if not (model_dir / "images.bin").is_file():
        progress("[recon] mapping produced no reconstruction")
        return None

    progress("[stage] undistort")
    undist = _fresh(work / "undistort")
    undistort_model(model_dir, images, undist, 0, counter, stopped)

    progress("[stage] arrange")
    final_sparse, final_images = _fresh(out / "sparse" / "0"), _fresh(out / "images")
    for f in (undist / "sparse").iterdir():
        shutil.copy2(f, final_sparse / f.name)
    n = 0
    for f in (undist / "images").rglob("*"):
        if f.is_file():
            target = final_images / f.relative_to(undist / "images")
            target.parent.mkdir(parents=True, exist_ok=True)
            f.replace(target)
            n += 1
    shutil.rmtree(work, ignore_errors=True)
    progress("[stage] done")
    progress(f"[recon] DONE -> {final_sparse} ({n} images)")
    return out
