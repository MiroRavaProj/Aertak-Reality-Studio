"""What the training pictures lose on their way from the photo (#53): the old chain (a reduced JPEG copy,
then a bilinear undistortion to the training size and a second JPEG at quality 98, 4:2:0) against the
new one (the lens removed from the original at its own resolution, one area filter, one JPEG at quality
95, 4:4:4). Each is scored against the same picture made without any JPEG, so the numbers are the
generation loss alone.

    python scripts/image_chain.py PHOTOS SPARSE [--size 1600] [--every 4]

PHOTOS holds the original photos; SPARSE is an aligned model whose cameras are for the reduced copies
(``_survey/sparse/0`` of an alignment). Nothing is written next to the photos."""
from __future__ import annotations

import argparse
import io as bytes_io
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from engine.sfm.undistort import (  # noqa: E402
    MODEL_NAMES,
    capped,
    fast_table,
    has_lens,
    photo_size,
    read_photo,
    remap_table,
    scaled_params,
    training_picture,
    undistorted_camera,
)
from engine.survey import colmap_io as io  # noqa: E402

COPY_SIZE = 2000


def old_copy(path: Path) -> np.ndarray:
    """The working copy as ``survey/shrink.py`` makes it: DCT scaling, Lanczos, JPEG quality 94."""
    from PIL import Image
    with Image.open(path) as im:
        scale = COPY_SIZE / max(im.size)
        if scale >= 1.0:
            return read_photo(path)
        target = (round(im.size[0] * scale), round(im.size[1] * scale))
        im.draft("RGB", target)
        small = im.convert("RGB").resize(target, Image.Resampling.LANCZOS, reducing_gap=2.0)
    data = bytes_io.BytesIO()
    small.save(data, "JPEG", quality=94)
    return cv2.imdecode(np.frombuffer(data.getvalue(), np.uint8), cv2.IMREAD_COLOR)


def jpeg(picture: np.ndarray, quality: int, sampling: int | None) -> tuple[np.ndarray, int]:
    params = [cv2.IMWRITE_JPEG_QUALITY, quality]
    if sampling is not None:
        params += [cv2.IMWRITE_JPEG_SAMPLING_FACTOR, sampling]
    ok, data = cv2.imencode(".jpg", picture, params)
    assert ok
    return cv2.imdecode(data, cv2.IMREAD_COLOR), len(data)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10.0 * np.log10(255.0 ** 2 / mse)


def chroma_psnr(a: np.ndarray, b: np.ndarray) -> float:
    ya, yb = (cv2.cvtColor(x, cv2.COLOR_BGR2YCrCb)[..., 1:] for x in (a, b))
    return psnr(ya, yb)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("photos", type=Path)
    parser.add_argument("sparse", type=Path)
    parser.add_argument("--size", type=int, default=1600, help="training photo size (long side)")
    parser.add_argument("--every", type=int, default=4, help="score every n-th photo")
    args = parser.parse_args()

    model = io.read_model(args.sparse)
    cameras = {c[0]: c for c in io.read_cameras(model.cameras_bin)}
    rows = []
    plans = {}
    for name, cid in list(zip(model.names, model.camera_ids))[::args.every]:
        _, mid, w, h, params = cameras[cid]
        kind = MODEL_NAMES[mid]
        original = args.photos / name
        if cid not in plans:
            sw, sh = photo_size(original)
            lens = scaled_params(kind, params, sw / w, sh / h)
            full = undistorted_camera(kind, lens, sw, sh)
            target = capped(full, args.size)
            plans[cid] = (lens, full, target,
                          fast_table(remap_table(kind, lens, full)) if has_lens(kind, lens) else None,
                          remap_table(kind, lens, full) if has_lens(kind, lens) else None,
                          remap_table(kind, params, target))
        lens, full, target, table, exact, old_table = plans[cid]
        size = (target.width, target.height)
        started = time.perf_counter()
        photo = read_photo(original)
        new = training_picture(photo, table, size)
        new_seconds = time.perf_counter() - started
        new_jpeg, new_bytes = jpeg(new, 95, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444)
        # The references: the same full-resolution undistortion in float, cubic and Lanczos, area-filtered.
        source = photo.astype(np.float32)
        refs = []
        for interpolation in (cv2.INTER_CUBIC, cv2.INTER_LANCZOS4):
            flat = source if exact is None else cv2.remap(source, *exact, interpolation, borderMode=cv2.BORDER_REFLECT)
            refs.append(np.clip(cv2.resize(flat, size, interpolation=cv2.INTER_AREA) + 0.5, 0, 255).astype(np.uint8))
        started = time.perf_counter()
        copy = old_copy(original)
        old = cv2.remap(copy, *old_table, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        old_seconds = time.perf_counter() - started
        old_jpeg, old_bytes = jpeg(old, 98, None)
        rows.append((name, psnr(old_jpeg, refs[0]), psnr(new_jpeg, refs[0]), psnr(old_jpeg, refs[1]),
                     psnr(new_jpeg, refs[1]), chroma_psnr(old_jpeg, refs[0]), chroma_psnr(new_jpeg, refs[0]),
                     old_bytes, new_bytes, old_seconds, new_seconds))
        print(f"{name}: old {rows[-1][1]:.2f} dB, new {rows[-1][2]:.2f} dB", flush=True)

    a = np.array([r[1:] for r in rows], dtype=np.float64)
    m = a.mean(0)
    print(f"\n{len(rows)} photos, training size {args.size}")
    print("| | old chain | new chain |\n|---|---|---|")
    print(f"| PSNR vs cubic reference (dB) | {m[0]:.2f} | {m[1]:.2f} |")
    print(f"| PSNR vs Lanczos reference (dB) | {m[2]:.2f} | {m[3]:.2f} |")
    print(f"| chroma PSNR vs cubic reference (dB) | {m[4]:.2f} | {m[5]:.2f} |")
    print(f"| file size (MB) | {m[6] / 1e6:.2f} | {m[7] / 1e6:.2f} |")
    print(f"| seconds per photo, decode to picture, one thread | {m[8]:.2f} | {m[9]:.2f} |")


if __name__ == "__main__":
    main()
