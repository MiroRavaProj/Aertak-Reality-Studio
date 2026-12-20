# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""COLMAP's image_undistorter (COLMAP output, no blank pixels): every camera becomes the PINHOLE
camera COLMAP computes, each photo is warped to it, and the model is written with the new cameras.
A panorama becomes the six faces of its cube, each a photo of its own at the same place, cut from
the original so that none of its sharpness is lost.

Each training picture is made once from the photo's original file (#53): the lens is removed at
the original's resolution with cubic sampling, then one area filter takes it to the training size,
and it is stored once in the photo's format: a JPEG at quality 95 with full colour resolution (4:4:4),
a lossless photo lossless. A camera without lens distortion is only area-filtered. With a GPU both
steps run there (:mod:`engine.sfm.pictures`, OpenCV's weights and order) while threads read and write
the files, and only the small picture comes back; without one, OpenCV does them in threads."""
from __future__ import annotations

import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from engine.sfm import cube
from engine.sfm import reference as ref
from engine.sfm.cutting import Cut, _device, cut_all
from engine.sfm.pictures import GpuPictures, make_on_gpu
from engine.survey import colmap_io as io

MODEL_NAMES = {0: "SIMPLE_PINHOLE", 1: "PINHOLE", 2: "SIMPLE_RADIAL", 3: "RADIAL", 4: "OPENCV",
               5: "OPENCV_FISHEYE", 6: "FULL_OPENCV"}
PINHOLE = 1
OPENCV_FISHEYE = 5
FULL_OPENCV = 6
JPEG_QUALITY = 95
# Full colour resolution: a 4:2:0 file halves it, and the splats would learn the loss (#53).
JPEG_SAMPLING = cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444
THREADS = 8
THREAD_PIXELS = 200_000_000  # Fewer threads for very large photos: each holds a few copies of one.


@dataclass
class Pinhole:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    def rescale(self, width: int, height: int) -> "Pinhole":
        """COLMAP's Camera::Rescale to this size."""
        sx, sy = width / self.width, height / self.height
        return Pinhole(width, height, self.fx * sx, self.fy * sy, self.cx * sx, self.cy * sy)


def _focal_centre(model: str, params: np.ndarray) -> tuple[float, float, float, float]:
    f, c, _ = ref.full_params(model, np.asarray(params, float)[None])
    return float(f[0, 0]), float(f[0, 1]), float(c[0, 0]), float(c[0, 1])


def undistorted_camera(model: str, params, width: int, height: int, max_size: int = 0,
                       min_scale: float = 0.2, max_scale: float = 2.0) -> Pinhole:
    """COLMAP's UndistortCamera with blank_pixels 0: the largest view with no blank pixels."""
    fx, fy, cx, cy = _focal_centre(model, params)
    cam = Pinhole(width, height, fx, fy, cx, cy)
    if model not in ("SIMPLE_PINHOLE", "PINHOLE"):
        ys, xs = np.arange(height) + 0.5, np.arange(width) + 0.5

        def undistorted(pixels):
            normalised, _ = ref.undistort(model, np.repeat(np.asarray(params, float)[None], len(pixels), 0), pixels)
            return normalised * [fx, fy] + [cx, cy]

        left = undistorted(np.column_stack([np.full(height, 0.5), ys]))[:, 0]
        right = undistorted(np.column_stack([np.full(height, width - 0.5), ys]))[:, 0]
        top = undistorted(np.column_stack([xs, np.full(width, 0.5)]))[:, 1]
        bottom = undistorted(np.column_stack([xs, np.full(width, height - 0.5)]))[:, 1]
        max_scale_x = max(cx / (cx - left.max()), (width - 0.5 - cx) / (right.min() - cx))
        max_scale_y = max(cy / (cy - top.max()), (height - 0.5 - cy) / (bottom.min() - cy))
        scale_x = float(np.clip(1.0 / max_scale_x, min_scale, max_scale))
        scale_y = float(np.clip(1.0 / max_scale_y, min_scale, max_scale))
        w, h = int(max(1.0, scale_x * width)), int(max(1.0, scale_y * height))
        cam = Pinhole(w, h, fx, fy, cx * w / width, cy * h / height)
    return capped(cam, max_size)


def capped(cam: Pinhole, max_size: int) -> Pinhole:
    """``cam`` reduced so that its longer side is at most ``max_size`` (0: as it is)."""
    if max_size > 0:
        scale = min(max_size / cam.width, max_size / cam.height)
        if scale < 1.0:
            cam = cam.rescale(round(scale * cam.width), round(scale * cam.height))
    return cam


def has_lens(model: str, params) -> bool:
    """Whether the camera bends its picture: any distortion coefficient not zero."""
    _, _, k = ref.full_params(model, np.asarray(params, float)[None])
    return bool(np.any(k != 0.0))


def scaled_params(model: str, params, sx: float, sy: float) -> tuple[float, ...]:
    """``params`` for the same lens on pictures scaled by ``sx``, ``sy`` (COLMAP's Camera::Rescale):
    focal and principal point scale, distortion coefficients (on normalised coordinates) do not."""
    nf = ref.model_info(model).num_focal
    head = (sx, sx, sy) if nf == 1 else (sx, sy, sx, sy)
    return tuple(float(p) * k for p, k in zip(params, head)) + tuple(float(p) for p in params[len(head):])


def remap_table(model: str, params, target: Pinhole) -> tuple[np.ndarray, np.ndarray]:
    """Where each pixel of ``target`` samples the photo (OpenCV's pixel-centre convention). Computed in
    bands of rows on THREADS threads: the same numbers, each element on its own."""
    f, c, k = (a[0] for a in ref.full_params(model, np.asarray(params, float)[None]))
    u = ((np.arange(target.width) + 0.5 - target.cx) / target.fx)[None, :]
    k1, k2, p1, p2, k3, k4, k5, k6 = k
    map_x = np.empty((target.height, target.width), np.float32)
    map_y = np.empty_like(map_x)

    def band(rows: range) -> None:
        v = ((np.arange(rows.start, rows.stop) + 0.5 - target.cy) / target.fy)[:, None]
        r2 = u * u + v * v
        radial = (1 + r2 * (k1 + r2 * (k2 + r2 * k3))) / (1 + r2 * (k4 + r2 * (k5 + r2 * k6)))
        x = u * radial + 2 * p1 * u * v + p2 * (r2 + 2 * u * u)
        y = v * radial + 2 * p2 * u * v + p1 * (r2 + 2 * v * v)
        map_x[rows.start:rows.stop] = f[0] * x + c[0] - 0.5
        map_y[rows.start:rows.stop] = f[1] * y + c[1] - 0.5

    step = max(1, -(-target.height // THREADS))
    with ThreadPoolExecutor(THREADS) as pool:
        list(pool.map(band, (range(r, min(r + step, target.height)) for r in range(0, target.height, step))))
    return map_x, map_y


def read_photo(path: Path) -> np.ndarray:
    """The photo's pixels as stored (EXIF orientation ignored, as the cameras are), 8-bit BGR."""
    photo = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if photo is None and path.exists():
        # cv2.imread uses the ANSI file API on Windows; decode the bytes for non-code-page paths.
        photo = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if photo is None:
        raise OSError(f"cannot read {path}")
    return photo


def fast_table(table: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """``table`` in OpenCV's fixed-point form: a third of the memory, a faster remap, 1/32 pixel steps."""
    return cv2.convertMaps(table[0], table[1], cv2.CV_16SC2)


def training_picture(photo: np.ndarray, table: tuple[np.ndarray, np.ndarray] | None,
                     size: tuple[int, int]) -> np.ndarray:
    """``photo`` at ``size`` (width, height): its lens removed by ``table`` when given, at the photo's
    own resolution, then one area filter. Remapping first and reducing after avoids the aliasing of a
    remap straight to a smaller size, which samples without a pre-filter."""
    if table is not None:
        photo = cv2.remap(photo, table[0], table[1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    if (photo.shape[1], photo.shape[0]) != tuple(size):
        shrinking = size[0] <= photo.shape[1] and size[1] <= photo.shape[0]
        photo = cv2.resize(photo, tuple(size), interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_CUBIC)
    return photo


def write_training_picture(path: Path, picture: np.ndarray) -> None:
    """``picture`` in the format its name says, as the photo was: a JPEG at quality 95 with full colour
    resolution, a lossless photo (PNG, TIFF) lossless."""
    jpeg = path.suffix.lower() in (".jpg", ".jpeg")
    how = [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, JPEG_SAMPLING] if jpeg else []
    ok, data = cv2.imencode(path.suffix or ".png", picture, how)
    if not ok:
        raise OSError(f"cannot write {path}")
    data.tofile(str(path))


def photo_size(path: Path) -> tuple[int, int]:
    """(width, height) as stored, from the file's header."""
    from PIL import Image
    with Image.open(path) as im:
        return im.size


def _into_faces(model: io.Model, cameras: set[int]) -> io.Model:
    """``model`` with every photo of these cameras replaced by its six faces."""
    rows = [(i, k) for i, c in enumerate(model.camera_ids)
            for k in (range(len(cube.FACES)) if c in cameras else (None,))]
    photo = np.array([i for i, _ in rows])
    turn = np.array([np.eye(3) if k is None else cube.ROTATIONS[k] for _, k in rows])
    return io.Model(names=[model.names[i] if k is None else cube.face_name(model.names[i], k) for i, k in rows],
                    image_ids=list(range(1, len(rows) + 1)), camera_ids=[model.camera_ids[i] for i in photo],
                    rotations=turn @ model.rotations[photo], centres=model.centres[photo],
                    points=model.points, colours=model.colours, cameras_bin=model.cameras_bin)


def _picture_maker(gpu, plans: dict, say: Callable[[str], None]):
    """(the GPU's picture maker, a device of its own to close after) when there is a GPU and every
    picture is a reduction, else (None, None): the CPU makes them."""
    def reduced(full, size, photo) -> bool:
        source = (full.width, full.height) if full is not None else photo
        return size[0] <= source[0] and size[1] <= source[1]

    if gpu is None or not all(reduced(full, size, photo) for _, _, full, size, _, photo in plans.values()):
        return None, None
    try:
        where, own = _device(gpu)
        try:
            return GpuPictures(where), where if own else None
        except BaseException:
            if own:
                where.close()
            raise
    except RuntimeError as error:
        say(f"the graphics card could not make the training pictures ({error}): using the processor")
        return None, None


def undistort_model(model_dir: Path, images: Path, out: Path, max_size: int,
                    progress: Callable[[int, int], None] = lambda done, total: None,
                    stopped: Callable[[], bool] = lambda: False,
                    originals: dict[str, Path] | None = None, gpu=None,
                    say: Callable[[str], None] = print,
                    sources: dict[str, Path] | None = None, keep_lens: bool = False) -> io.Model:
    """``out/images`` and ``out/sparse`` from the model in ``model_dir`` and its photos.
    ``originals``: the panoramas' own files, by name, cut on ``gpu`` when there is one
    (:func:`engine.sfm.cutting.cut_all`). ``sources``: the photos' own files, by name; a camera
    whose photos all have one is made from them at their resolution, the model's intrinsics
    scaled to it, instead of from the reduced copies in ``images`` (#53). ``keep_lens``: a camera
    with a lens keeps it, written as FULL_OPENCV, and its pictures are only reduced: training draws
    through the lens on every pixel the photo has (#54). A fisheye always keeps its lens, past 90
    degrees no pinhole holds it (#55), with the aligner's ``fisheye.json`` beside the model. Panorama
    faces stay pinholes."""
    model = io.read_model(model_dir)
    sources = sources or {}
    cameras, faces, plans = [], {}, {}
    names_of: dict[int, list[str]] = {}
    for name, cid in zip(model.names, model.camera_ids):
        names_of.setdefault(cid, []).append(name)
    for cid, mid, w, h, params in io.read_cameras(model.cameras_bin):
        if mid == cube.CUBE:
            width = cube.width_of(originals[model.names[model.camera_ids.index(cid)]])
            faces[cid] = size = cube.face_size(width, max_size if max_size > 0 else width)
            cameras.append((cid, PINHOLE, size, size, (size / 2, size / 2, size / 2, size / 2)))
            continue
        name = MODEL_NAMES.get(mid)
        if name is None:
            raise ValueError(f"camera model {mid} cannot be undistorted")
        members = names_of.get(cid, [])
        if members and all(n in sources for n in members):
            files = {n: Path(sources[n]) for n in members}
            sw, sh = photo_size(files[members[0]])
            params = scaled_params(name, params, sw / w, sh / h)
            w, h = sw, sh
        else:
            files = {n: images / n for n in members}
        lens = has_lens(name, params)
        if mid == OPENCV_FISHEYE or (lens and keep_lens):
            # The lens kept: the pictures are only reduced, the camera scaled with them.
            target = capped(Pinhole(w, h, *_focal_centre(name, params)), max_size)
            sx, sy = target.width / w, target.height / h
            if mid == OPENCV_FISHEYE:
                kept_model, kept = OPENCV_FISHEYE, scaled_params(name, params, sx, sy)
            else:
                f, c, k = (a[0] for a in ref.full_params(name, np.asarray(params, float)[None]))
                kept_model, kept = FULL_OPENCV, scaled_params("FULL_OPENCV", (*f, *c, *k), sx, sy)
            plans[cid] = (name, params, None, (target.width, target.height), files, (w, h))
            cameras.append((cid, kept_model, target.width, target.height, kept))
            continue
        # The full view at the photo's resolution; the training camera is it reduced to the training
        # size, so that the picture is one area filter of the full-resolution remap.
        full = (undistorted_camera(name, params, w, h) if lens
                else Pinhole(w, h, *_focal_centre(name, params)))
        target = capped(full, max_size)
        plans[cid] = (name, params, full if lens else None, (target.width, target.height), files, (w, h))
        cameras.append((cid, PINHOLE, target.width, target.height, (target.fx, target.fy, target.cx, target.cy)))
    (out / "images").mkdir(parents=True, exist_ok=True)

    total = len(model.names)
    done = 0

    def counted() -> None:
        nonlocal done
        done += 1
        progress(done, total)

    maker, device = _picture_maker(gpu, plans, say)
    try:
        for cid, (name, params, full, size, files, photo) in plans.items():
            table = None if full is None else fast_table(remap_table(name, params, full))

            def store(photo_name: str, picture: np.ndarray) -> None:
                target = out / "images" / photo_name
                target.parent.mkdir(parents=True, exist_ok=True)
                write_training_picture(target, picture)

            if maker is not None:
                make_on_gpu(maker, photo, table, size, files, read_photo, store, counted, stopped, THREADS)
                continue

            def make(item: tuple[str, Path], table=table, size=size, store=store) -> None:
                photo_name, path = item
                if stopped():
                    raise RuntimeError("stopped")
                store(photo_name, training_picture(read_photo(path), table, size))

            pixels = (full.width * full.height) if full is not None else max(1, size[0] * size[1])
            threads = max(1, min(THREADS, THREAD_PIXELS // max(1, pixels)))
            with ThreadPoolExecutor(threads) as pool:
                for _ in pool.map(make, files.items()):
                    counted()
            del table
    finally:
        if device is not None:
            device.close()
    ordinary = done
    jobs = [Cut(originals[name], faces[cid], faces[cid] / 2,
                tuple(out / "images" / cube.face_name(name, k) for k in range(len(cube.FACES))))
            for name, cid in zip(model.names, model.camera_ids) if cid in faces]
    cut_all(jobs, gpu, lambda done: progress(ordinary + done, total), stopped, say)
    if stopped():
        raise RuntimeError("stopped")
    model.cameras_bin = io.write_cameras(cameras)
    if faces:
        model = _into_faces(model, set(faces))
    io.write_model(model, out / "sparse")
    if (Path(model_dir) / "fisheye.json").is_file():
        # Angles from the axis: the same at any picture size.
        shutil.copyfile(Path(model_dir) / "fisheye.json", out / "sparse" / "fisheye.json")
    return model
