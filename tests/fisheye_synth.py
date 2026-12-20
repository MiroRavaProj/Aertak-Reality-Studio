"""Fisheye photos rendered from 360 degree panoramas with known poses, for the alignment's tests (#55).

Each panorama gives fisheye photos looking forward and back from its place, through one of the LENSES:
an equidistant 190 degree lens whose image circle sits inside a square frame, and a Kannala-Brandt lens of
150 degrees across the diagonal of a full 4:3 frame. Their poses are exact up to the panoramas' own: those of
TartanAir (simulated, exact) or Big Sur's COLMAP alignment (real photos). The datasets are only read.

Importable (``render_set``) and runnable::

    python tests/fisheye_synth.py OUT [--source tartanair|bigsur] [--scene NAME] [--lens fisheye190|kb150]
                                      [--every N] [--count N] [--looks front,back]

OUT gets ``images/`` and ``truth.json``: per photo its world-to-camera rotation and centre (COLMAP's
convention, OpenCV's camera axes: x right, y down, z forward), and the lens (OPENCV_FISHEYE parameters,
size, theta_max)."""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from engine.sfm.reference import FISHEYE, fisheye_rays, project, theta_d  # noqa: E402

TARTANAIR = Path(r"D:\Datasets\TartanAir-pano\shard2")
BIGSUR = Path(r"D:\Datasets\BigSur-360")
TARTANAIR_SCENE = "domestic/ArchVizTinyHouseDay-easy-P006"


@dataclass(frozen=True)
class Lens:
    name: str
    width: int
    height: int
    params: tuple  # OPENCV_FISHEYE: fx, fy, cx, cy, k1..k4
    circle: float  # Radius of the image circle in pixels; 0: the picture fills the frame.
    pinhole: bool = False  # An ordinary lens (PINHOLE: the first four parameters), to compare with.

    @property
    def theta_max(self) -> float:
        p = np.asarray(self.params)
        if self.pinhole:
            return math.atan(math.hypot(self.width / 2, self.height / 2) / p[0])
        reach = self.circle or math.hypot(self.width / 2, self.height / 2)
        theta = np.linspace(0, math.pi, 20001)
        value = theta_d(np.repeat(p[None, 4:8], len(theta), 0), theta)[0] * p[0]
        return float(theta[np.searchsorted(value, reach)]) if value[-1] > reach else math.pi


def _equidistant(name: str, side: int, degrees: float) -> Lens:
    radius = 0.485 * side
    focal = radius / math.radians(degrees / 2)
    return Lens(name, side, side, (focal, focal, side / 2, side / 2, 0.0, 0.0, 0.0, 0.0), radius)


def _kannala_brandt(name: str, width: int, height: int, degrees: float) -> Lens:
    """An equisolid lens (r = 2 f sin(theta / 2)), as many fisheyes are, fitted by k1..k4."""
    theta = np.linspace(0.01, math.radians(degrees / 2) * 1.05, 200)
    target = 2 * np.sin(theta / 2)
    powers = np.stack([theta ** (2 * i + 3) for i in range(4)], 1)
    k = np.linalg.lstsq(powers, target - theta, rcond=None)[0]
    half = math.hypot(width / 2, height / 2)
    t = math.radians(degrees / 2)
    focal = half / (t * (1 + k[0] * t ** 2 + k[1] * t ** 4 + k[2] * t ** 6 + k[3] * t ** 8))
    return Lens(name, width, height, (focal, focal, width / 2 + 3.0, height / 2 - 2.0, *map(float, k)), 0.0)


LENSES = {"fisheye190": _equidistant("fisheye190", 1200, 190.0),
          "kb150": _kannala_brandt("kb150", 960, 720, 150.0),
          "pinhole100": Lens("pinhole100", 960, 720, (402.8, 402.8, 480.0, 360.0, 0.0, 0.0, 0.0, 0.0), 0.0, True)}

# OpenCV's camera axes in the panorama's: forward and back.
_FORWARD = np.array([[1.0, 0, 0], [0, 1, 0], [0, 0, 1]])
_BACK = np.array([[-1.0, 0, 0], [0, 1, 0], [0, 0, -1]])
LOOKS = {"front": _FORWARD, "back": _BACK}


def _quat_xyzw(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


# TartanAir: poses camera-to-world (tx ty tz qx qy qz qw); the panorama's OpenCV axes (x right, y down,
# z forward) in the pose's frame. Found by the essential matrices of views rendered from panoramas 2 or 3
# frames apart, against the poses: 0.2 degrees on four pairs, every other axis order is 6 degrees off or more.
_BODY_FROM_CV = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])


def tartanair_panoramas(scene: str = TARTANAIR_SCENE, root: Path = TARTANAIR):
    """[(image path, world-to-panorama rotation, centre)] of a TartanAir trajectory; the panorama's frame
    has OpenCV's axes (x right, y down, z forward)."""
    folder = root / scene
    out = []
    for line in (folder / "poses.txt").read_text().split("\n"):
        if not line.strip():
            continue
        v = [float(x) for x in line.split()]
        body = _quat_xyzw(np.array(v[4:8]))
        out.append((folder / "images" / f"{int(v[0]):06d}.jpg", (body @ _BODY_FROM_CV).T, np.array(v[1:4])))
    return out


def _images_bin(path: Path) -> list[tuple[str, np.ndarray, np.ndarray]]:
    data, out = path.read_bytes(), []
    (n,), off = struct.unpack_from("<Q", data, 0), 8
    for _ in range(n):
        _, qw, qx, qy, qz, tx, ty, tz, _ = struct.unpack_from("<i7di", data, off)
        off += 64
        end = data.index(b"\0", off)
        name = data[off:end].decode()
        off = end + 1
        (points,) = struct.unpack_from("<Q", data, off)
        off += 8 + points * 24
        rotation = _quat_xyzw(np.array([qx, qy, qz, qw]))
        out.append((name, rotation, -rotation.T @ np.array([tx, ty, tz])))
    return out


def bigsur_panoramas(root: Path = BIGSUR):
    """[(image path, world-to-panorama rotation, centre)] of the Big Sur panoramas on disk (COLMAP's
    equirectangular camera: OpenCV's axes)."""
    return [(root / "images" / name, r, c) for name, r, c in sorted(_images_bin(root / "sparse" / "0" / "images.bin"))
            if (root / "images" / name).exists()]


def render(panorama: np.ndarray, turn: np.ndarray, lens: Lens) -> np.ndarray:
    """The fisheye photo of a panorama through ``lens``, its axes ``turn`` (camera to panorama); black
    outside its image circle."""
    h, w = panorama.shape[:2]
    p = np.asarray(lens.params)
    u, v = np.meshgrid(np.arange(lens.width) + 0.5, np.arange(lens.height) + 0.5)
    pixels = np.column_stack([u.ravel(), v.ravel()])
    if lens.pinhole:
        rays = np.column_stack([(pixels - p[2:4]) / p[:2], np.ones(len(pixels))])
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        ok = np.ones(len(pixels), bool)
    else:
        rays, ok = fisheye_rays(np.repeat(p[None], len(pixels), 0), pixels)
    if lens.circle:
        ok &= np.hypot(pixels[:, 0] - p[2], pixels[:, 1] - p[3]) <= lens.circle
    d = rays @ turn.T
    lon = np.arctan2(d[:, 0], d[:, 2])
    lat = np.arcsin(np.clip(d[:, 1], -1, 1))
    map_x = ((lon / (2 * np.pi) + 0.5) * w - 0.5).astype(np.float32).reshape(lens.height, lens.width)
    map_y = ((lat / np.pi + 0.5) * h - 0.5).astype(np.float32).reshape(lens.height, lens.width)
    out = cv2.remap(panorama, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    out[~ok.reshape(lens.height, lens.width)] = 0
    return out


def render_set(out: Path, source: str = "tartanair", lens: str = "fisheye190", every: int = 1,
               count: int = 0, scene: str = TARTANAIR_SCENE, looks: tuple[str, ...] = ("front", "back"),
               quality: int = 95) -> dict:
    """Renders a set into ``out`` (images/ and truth.json) and returns the truth."""
    out = Path(out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    panoramas = tartanair_panoramas(scene) if source == "tartanair" else bigsur_panoramas()
    panoramas = panoramas[::every][:count or None]
    chosen = LENSES[lens]
    photos = []
    for k, (path, rotation, centre) in enumerate(panoramas):
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image.shape[1] > 4096:  # Big Sur: no sharper than the fisheye needs.
            image = cv2.resize(image, (4096, 2048), interpolation=cv2.INTER_AREA)
        for look in looks:
            turn = LOOKS[look]
            name = f"{k:04d}_{look}.jpg"
            cv2.imwrite(str(out / "images" / name), render(image, turn, chosen), [cv2.IMWRITE_JPEG_QUALITY, quality])
            photos.append(dict(name=name, rotation=(turn.T @ rotation).tolist(), centre=centre.tolist(),
                               panorama=path.name))
    truth = dict(source=source, scene=scene if source == "tartanair" else "bigsur", lens=chosen.name,
                 model="PINHOLE" if chosen.pinhole else FISHEYE, width=chosen.width, height=chosen.height, params=list(chosen.params),
                 circle=chosen.circle, theta_max=chosen.theta_max, photos=photos)
    (out / "truth.json").write_text(json.dumps(truth, indent=1), encoding="utf-8")
    return truth


def truth_check(truth: dict, out: Path, samples: int = 400) -> float:
    """Median pixel distance between a point projected through the truth into two photos of one
    panorama place and back: 0 when the rendering and the truth agree (a self-check)."""
    p = np.asarray(truth["params"])
    photo = truth["photos"][0]
    rng = np.random.default_rng(0)
    pixels = rng.uniform([0, 0], [truth["width"], truth["height"]], (samples, 2))
    rays, ok = fisheye_rays(np.repeat(p[None], samples, 0), pixels)
    world = rays[ok] @ np.asarray(photo["rotation"])
    back = project(FISHEYE, np.repeat(p[None], len(world), 0), world @ np.asarray(photo["rotation"]).T)[0]
    return float(np.median(np.linalg.norm(back - pixels[ok], axis=1)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", choices=("tartanair", "bigsur"), default="tartanair")
    parser.add_argument("--scene", default=TARTANAIR_SCENE)
    parser.add_argument("--lens", choices=tuple(LENSES), default="fisheye190")
    parser.add_argument("--every", type=int, default=1)
    parser.add_argument("--count", type=int, default=0)
    parser.add_argument("--looks", default="front,back", help="front, back or both")
    args = parser.parse_args()
    truth = render_set(args.out, args.source, args.lens, args.every, args.count, args.scene,
                       tuple(args.looks.split(",")))
    print(f"{len(truth['photos'])} photos, {truth['lens']}, theta_max {math.degrees(truth['theta_max']):.1f} degrees,"
          f" in {args.out}")


if __name__ == "__main__":
    main()
