"""Check this computer's alignment and training against the Charlie baseline (docs/baseline.md).

    python scripts/baseline.py align   PHOTOS OUT [--api vulkan|d3d12|metal] [--keep-lens] [--lens fisheye]
    python scripts/baseline.py compare REFERENCE RUN [--json FILE]
    python scripts/baseline.py train   SCENE OUT [--api ...]
    python scripts/baseline.py lenses  MODEL PHOTOS OUT [--api ...]
    python scripts/baseline.py faces   FISHEYE_SCENE OUT [--api ...]
    python scripts/baseline.py rig     LENS_SCENE PHOTOS OUT [--api ...]

lenses: one aligned model with its distortion (OPENCV, FULL_OPENCV), made into a scene with the lens kept and
one with it removed, both trained the same way, and both models scored on the removed scene's held-out
pictures (the undistorted ones): one reference for both (#54).

faces: a fisheye scene trained as it is, against five pinhole faces cut from the same pictures (front, and four
tilted 55 degrees, all at the fisheye's own focal length) trained as photos; the held-out fisheyes' faces are
left out, and both models are scored on the held-out fisheye pictures inside their image circle (#55).

rig: a two-lens 360° recording's scene of rig frames (each lens a Mei camera, #56), trained as it is, against the
panorama's six cube faces cut from the same frames stitched, at the same poses; both models are scored on the
held-out frames' lens pictures (inside their circle) and on their faces.

REFERENCE and RUN are COLMAP models, text or binary, from any program: photos are paired by name and the two
frames fitted by a similarity (seven numbers), so neither the origin, the axes nor the scale have to agree."""
from __future__ import annotations

import argparse
import json
import platform
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from engine.data.colmap import _parse_images, _parse_images_bin, _quat_wxyz_to_rotmat  # noqa: E402
from engine.survey.align import umeyama  # noqa: E402


def model_folder(path: Path) -> Path:
    """The folder under ``path`` that holds images.bin or images.txt."""
    for sub in ("", "sparse/0", "sparse", "0", "scene/sparse/0", "_survey/scene/sparse/0"):
        if any((path / sub / name).is_file() for name in ("images.bin", "images.txt")):
            return path / sub
    raise SystemExit(f"no COLMAP model (images.bin or images.txt) in {path}")


def read_poses(path: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Each photo's rotation (world to camera) and centre, by its file name without folder and suffix."""
    folder = model_folder(Path(path))
    binary = folder / "images.bin"
    records = _parse_images_bin(binary) if binary.is_file() else _parse_images(folder / "images.txt")
    poses = {}
    for r in records:
        rotation = _quat_wxyz_to_rotmat(np.array([r["qw"], r["qx"], r["qy"], r["qz"]], float))
        centre = -rotation.T @ np.array([r["tx"], r["ty"], r["tz"]], float)
        key = Path(r["name"].replace("\\", "/")).stem.lower()
        if key in poses:
            raise SystemExit(f"two photos are called {key} in {folder}")
        poses[key] = rotation, centre
    return poses


def angles(turns: np.ndarray) -> np.ndarray:
    """Each rotation's angle in degrees, from its sine and cosine: the cosine alone cannot tell small ones from none."""
    sine = np.linalg.norm(turns - turns.transpose(0, 2, 1), axis=(1, 2)) / np.sqrt(8.0)
    return np.degrees(np.arctan2(sine, (np.trace(turns, axis1=1, axis2=2) - 1.0) / 2.0))


def compare(reference: Path, run: Path) -> dict:
    """How far the run's cameras are from the reference's, in the reference's units and in degrees."""
    ref, got = read_poses(reference), read_poses(run)
    names = sorted(ref.keys() & got.keys())
    if len(names) < 3:
        raise SystemExit(f"only {len(names)} photos are in both models")
    target, source = (np.array([p[n][1] for n in names]) for p in (ref, got))
    scale, rotation, shift = umeyama(source, target, np.ones(len(names)))
    apart = np.linalg.norm(scale * source @ rotation.T + shift - target, axis=1)
    turned = np.array([got[n][0] @ rotation.T @ ref[n][0].T for n in names])
    # What every photo has in common is the lens, not the alignment: a program that puts the lens's centre a
    # few pixels aside turns all its cameras by the same angle.
    u, _, vt = np.linalg.svd(turned.mean(axis=0))
    common = u @ np.diag([1.0, 1.0, np.linalg.det(u @ vt)]) @ vt

    def spread(values: np.ndarray) -> dict:
        return {"median": float(np.median(values)), "rms": float(np.sqrt(np.mean(values ** 2))),
                "max": float(values.max()), "worst": names[int(values.argmax())]}
    return {"photos_reference": len(ref), "photos_run": len(got), "photos_compared": len(names),
            "missing": sorted(ref.keys() - got.keys()), "scale": float(scale),
            "position": spread(apart), "rotation_deg": spread(angles(turned)),
            "rotation_common_deg": float(angles(common[None])[0]),
            "rotation_rest_deg": spread(angles(turned @ common.T))}


def show(result: dict) -> str:
    p, r = result["position"], result["rotation_deg"]
    lines = [f"photos    {result['photos_compared']} of {result['photos_reference']} compared"
             + (f", missing: {', '.join(result['missing'])}" if result["missing"] else ""),
             f"position  median {p['median']:.4f}  rms {p['rms']:.4f}  max {p['max']:.4f} ({p['worst']})"
             "  in the reference's units",
             f"rotation  median {r['median']:.5f}  rms {r['rms']:.5f}  max {r['max']:.5f} ({r['worst']})  degrees",
             f"          the same turn in every photo (the lens) {result['rotation_common_deg']:.5f}, "
             f"without it median {result['rotation_rest_deg']['median']:.5f}",
             f"scale     {result['scale']:.6f}"]
    return "\n".join(lines)


def setup(api: str) -> dict:
    import slangpy

    from aertak import __version__
    return {"aertak": __version__, "slangpy": slangpy.__version__, "api": api, "system": platform.platform()}


def align(photos: Path, out: Path, api: str, keep_lens: bool = False, lens: str = "ordinary") -> dict:
    """The GPS-guided alignment with its default settings, from nothing: an older run in ``out`` is refused.
    ``keep_lens``: the scene keeps the cameras' lenses instead of undistorting (#54)."""
    from engine.survey.engine import SurveyEngine, SurveyOptions
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty: use a new folder, so that nothing is reused")
    out.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []

    def log(message: str) -> None:
        print(message, flush=True)
        lines.append(message)
    engine = SurveyEngine([photos], out, SurveyOptions(backend=api, keep_lens=keep_lens, lens=lens), log)
    engine.run()
    (out / "log.txt").write_text("\n".join(lines), encoding="utf-8")
    if engine.error is not None:
        raise SystemExit(f"the alignment failed: {engine.error}")
    keep = ("registered", "photos", "points", "pairs", "aligner", "frame", "sites", "timings")
    result = {**setup(api), **{k: engine.result[k] for k in keep}}
    (out / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def train(scene: Path, out: Path, api: str, extra: tuple[str, ...] = ()) -> dict:
    """Balanced training on a ready scene, scored on every 8th photo, which it never trains on."""
    out.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "engine.frontend.app", "--scene", str(scene), "--backend", api,
               "--preset", "balanced", "--downsample", "1", "--eval", "1", "--eval-holdout-stride", "8",
               "--seed", "0", "--stbn-source", "white", "--no-viewer", "--run-report", *extra]
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                          errors="replace") as process:
        lines = []
        for line in process.stdout:
            print(line, end="", flush=True)
            lines.append(line)
    text = "".join(lines)
    (out / "log.txt").write_text(text, encoding="utf-8")
    found = re.search(r"^\[run-report\].*-> (.+)$", text, re.MULTILINE)
    if process.returncode or not found:
        raise SystemExit(f"the training failed (exit code {process.returncode}): see {out / 'log.txt'}")
    report = json.loads(Path(found[1].strip()).read_text(encoding="utf-8"))
    (out / "run_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _photos_by_name(photos: Path) -> dict[str, Path]:
    from engine.survey.photos import is_photo
    return {p.name: p for p in sorted(photos.rglob("*")) if p.is_file() and is_photo(p)}


def held_out_score(model_ply: Path, scene: Path, api: str) -> dict:
    """PSNR and SSIM of ``model_ply`` rendered through the held-out cameras of ``scene`` (every 8th photo),
    against that scene's pictures: the same pixels for any model in the same frame."""
    import math

    from engine.backend.compute.device import create_device
    from engine.backend.render.pipeline import TrainingPipeline
    from engine.common.metrics import psnr, ssim
    from engine.config.config import AppearanceConfig, RasterConfig
    from engine.data.colmap import load_colmap, load_colmap_image
    from engine.data.ply import load_ply
    from engine.frontend.scene import holdout_split, largest_frame
    data = load_ply(model_ply)
    dataset = load_colmap(scene)
    test, _train = holdout_split(len(dataset.images), 8, True, [e.image_name for e in dataset.images])
    rest = data.get("features_rest")
    degree = (int(round(math.sqrt(rest.shape[1] / 3 + 1))) - 1) if rest is not None else 0
    mip = data.get("filter_3d") is not None and "mip_kernel_size" in data
    width, height = largest_frame(dataset.images)
    device = create_device(api)
    pipeline = TrainingPipeline(device=device, width=width, height=height, max_splats=len(data["means"]),
                                viewer_only=True, appearance_config=AppearanceConfig(sh_degree=degree),
                                raster_config=RasterConfig(mip_enabled=mip,
                                                           kernel_size=float(data.get("mip_kernel_size", 0.3))))
    pipeline.load_snapshot(means=np.asarray(data["means"], np.float32), log_scales=data["log_scales"],
                           rot_quats=data["rot_quats"], opacities=data["opacities"],
                           color_logits=data["color_logits"], features_rest=rest,
                           filter_3d=data.get("filter_3d") if mip else None,
                           natural_vignetting=float(data.get("natural_vignetting", 0.0) or 0.0),
                           active_sh_degree=degree, opacity_logits=data.get("opacity_logits"))
    pipeline.set_extinction_hardness(1.0)
    from engine.data.distortion import image_circle
    psnrs, ssims = [], []
    for i in test:
        entry = dataset.images[i]
        pipeline.render(entry.camera)
        rendered = np.clip(pipeline.read_output_image()[..., :3], 0.0, 1.0)
        target = load_colmap_image(entry, dataset.image_dir, *entry.camera.image_size)[..., :3]
        circle = image_circle(entry.camera, *entry.camera.image_size)
        if circle is None:
            psnrs.append(psnr(rendered, target))
        else:   # a fisheye: only its image circle is the scene
            mse = float(np.mean((rendered[circle] - target[circle]) ** 2))
            psnrs.append(10.0 * math.log10(1.0 / max(mse, 1e-20)))
        ssims.append(ssim(rendered, target))
    return {"views": len(test), "psnr": float(np.mean(psnrs)), "ssim": float(np.mean(ssims))}


def train_with_model(scene: Path, out: Path, api: str, extra: tuple[str, ...] = ()) -> tuple[dict, Path]:
    """:func:`train` with the model saved: its report and its PLY."""
    import os
    os.environ["AERTAK_RUN_DIR"] = str(out / "runs")
    report = train(scene, out, api, ("--save-ply", *extra))
    return report, sorted((out / "runs").rglob("output.ply"), key=lambda p: p.stat().st_mtime)[-1]


def lenses(model: Path, photos: Path, out: Path, api: str, size: int = 1600) -> dict:
    """The lens kept against removed on one alignment, scored on the same pictures (module docstring)."""
    import shutil

    from engine.sfm.undistort import undistort_model
    sources = _photos_by_name(photos)
    result: dict = {**setup(api), "model": str(model)}
    for kind in ("remove", "keep"):
        scene = out / kind / "scene"
        if not (scene / "sparse" / "0").is_dir():
            shutil.rmtree(scene, ignore_errors=True)
            undistort_model(model_folder(model), photos, scene, size, sources=sources, keep_lens=kind == "keep")
            (scene / "sparse").rename(scene / "sparse-0")
            (scene / "sparse").mkdir()
            (scene / "sparse-0").rename(scene / "sparse" / "0")
        report, ply = train_with_model(scene, out / kind, api)
        result[kind] = {"own": {k: report["quality"].get(k) for k in ("psnr_srgb", "ssim_srgb")},
                        "train_s": report.get("timing", {}).get("train_active_s"), "ply": ply}
    for kind in ("remove", "keep"):
        result[kind]["on_removed"] = held_out_score(result[kind].pop("ply"), out / "remove" / "scene", api)
    (out / "lenses.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def fisheye_faces(scene: Path, out: Path, size_scale: float = 1.0) -> Path:
    """A pinhole scene of five faces per fisheye picture of ``scene``, but those of its held-out photos."""
    import cv2

    from engine.data.colmap import load_colmap
    from engine.data.distortion import fisheye_theta_d
    from engine.frontend.scene import holdout_split
    from engine.survey import colmap_io as io
    model = io.read_model(scene / "sparse" / "0")
    cams = {cid: p for cid, _mid, _w, _h, p in io.read_cameras(model.cameras_bin)}
    names = [e.image_name for e in load_colmap(scene).images]
    test, _ = holdout_split(len(names), 8, True, names)
    held = {names[i] for i in test}
    tilt = np.radians(55.0)

    def turn(axis: int, angle: float) -> np.ndarray:
        c, s_ = np.cos(angle), np.sin(angle)
        return {0: np.array([[1, 0, 0], [0, c, -s_], [0, s_, c]]), 1: np.array([[c, 0, s_], [0, 1, 0], [-s_, 0, c]])}[axis]

    # Face -> camera (rotation of the face's axes in the fisheye's), field of view.
    faces = [(np.eye(3), 90.0), (turn(1, tilt), 70.0), (turn(1, -tilt), 70.0), (turn(0, tilt), 70.0),
             (turn(0, -tilt), 70.0)]
    (out / "images").mkdir(parents=True, exist_ok=True)
    names_out, cids, rots, cents, cameras, maps = [], [], [], [], {}, {}
    for name, cid, rot, centre in zip(model.names, model.camera_ids, model.rotations, model.centres):
        if name in held:
            continue
        fx, fy, cx, cy, *k = cams[cid]
        picture = cv2.imread(str(scene / "images" / name), cv2.IMREAD_COLOR)
        for f, (turned, fov) in enumerate(faces):
            focal = 0.5 * (fx + fy) * size_scale
            size = int(round(2 * focal * np.tan(np.radians(fov / 2))))
            key = (cid, f)
            if key not in maps:
                u, v = np.meshgrid(np.arange(size) + 0.5 - size / 2, np.arange(size) + 0.5 - size / 2)
                d = np.stack([u / focal, v / focal, np.ones_like(u)], -1) @ turned.T     # in the fisheye's axes
                rho = np.hypot(d[..., 0], d[..., 1])
                scale = fisheye_theta_d(np.arctan2(rho, d[..., 2]), k) / np.maximum(rho, 1e-12)
                maps[key] = ((fx * scale * d[..., 0] + cx - 0.5).astype(np.float32),
                             (fy * scale * d[..., 1] + cy - 0.5).astype(np.float32))
                cameras[key] = (len(cameras) + 1, 1, size, size, (focal, focal, size / 2, size / 2))
            face_name = f"{Path(name).stem}_f{f}.jpg"
            cv2.imwrite(str(out / "images" / face_name), cv2.remap(picture, *maps[key], cv2.INTER_CUBIC,
                                                                   borderMode=cv2.BORDER_CONSTANT),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            names_out.append(face_name)
            cids.append(cameras[key][0])
            rots.append(turned.T @ rot)
            cents.append(centre)
    faced = io.Model(names=names_out, image_ids=list(range(1, len(names_out) + 1)), camera_ids=cids,
                     rotations=np.array(rots), centres=np.array(cents), points=model.points, colours=model.colours,
                     cameras_bin=io.write_cameras(list(cameras.values())))
    io.write_model(faced, out / "sparse" / "0")
    return out


def faces(scene: Path, out: Path, api: str) -> dict:
    """The fisheye trained as it is against five pinhole faces of it (module docstring)."""
    import shutil
    result: dict = {**setup(api), "scene": str(scene)}
    face_scene = out / "faces" / "scene"
    if not (face_scene / "sparse" / "0").is_dir():
        shutil.rmtree(face_scene, ignore_errors=True)
        fisheye_faces(scene, face_scene)
    runs = {}
    for kind, where, extra in (("fisheye", scene, ()), ("faces", face_scene, ("--eval", "0"))):
        report, ply = train_with_model(where, out / kind, api, extra)
        runs[kind] = {"views": len(list((where / "images").iterdir())),
                      "train_s": report.get("timing", {}).get("train_active_s"),
                      "splats": report.get("model", {}).get("n_gaussians"),
                      "on_held_out_fisheyes": held_out_score(ply, scene, api)}
    result.update(runs)
    (out / "faces.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def rig_faces(scene: Path, photos: Path, out: Path, size: int = 1600) -> Path:
    """The panorama's six faces of each rig frame of ``scene``, from its first lens's pose, cut from the frame stitched
    (``photos``: the rig frames), as the scene of a panorama would have them."""
    import cv2

    from engine.sfm import cube
    from engine.sfm.cutting import _panorama
    from engine.survey import colmap_io as io
    from engine.survey import insta360
    model = io.read_model(model_folder(scene))
    sources = _photos_by_name(photos)
    rig = insta360.rig_of(next(iter(sources.values())))
    (out / "images").mkdir(parents=True, exist_ok=True)
    rows = {}
    for name, rot, centre in zip(model.names, model.rotations, model.centres):
        frame, lens = cube.split_name(name)
        rows.setdefault(frame, {})[lens - len(cube.FACES)] = (rot, centre)
    names, rots, cents = [], [], []
    for frame, lenses in sorted(rows.items()):
        (r0, c0), (_, c1) = lenses[0], lenses[1]
        turn, centre = insta360.lens_place(rig, 0, np.linalg.norm(c1 - c0) / rig.apart)
        rot = turn.T @ r0
        middle = c0 - rot.T @ centre
        width = cube.width_of(sources[cube.original_name(Path(frame).name)])
        face = cube.face_size(width, size)
        for k, picture in enumerate(cube.cut(_panorama(sources[cube.original_name(Path(frame).name)]), face, face / 2)):
            names.append(cube.face_name(frame, k))
            target = out / "images" / names[-1]
            target.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(target), picture, [cv2.IMWRITE_JPEG_QUALITY, 95, cv2.IMWRITE_JPEG_SAMPLING_FACTOR,
                                               cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
            rots.append(cube.ROTATIONS[k] @ rot)
            cents.append(middle)
    faced = io.Model(names=names, image_ids=list(range(1, len(names) + 1)), camera_ids=[1] * len(names),
                     rotations=np.array(rots), centres=np.array(cents), points=model.points, colours=model.colours,
                     cameras_bin=io.write_cameras([(1, 1, face, face, (face / 2, face / 2, face / 2, face / 2))]))
    io.write_model(faced, out / "sparse" / "0")
    return out


def rig(scene: Path, photos: Path, out: Path, api: str) -> dict:
    """Each lens against the stitched panorama's faces, at the same poses (module docstring)."""
    import shutil
    result: dict = {**setup(api), "scene": str(scene)}
    face_scene = out / "faces" / "scene"
    if not (face_scene / "sparse" / "0").is_dir():
        shutil.rmtree(face_scene, ignore_errors=True)
        rig_faces(scene, photos, face_scene)
    runs, models = {}, {}
    for kind, where in (("lenses", scene), ("faces", face_scene)):
        report, models[kind] = train_with_model(where, out / kind, api)
        runs[kind] = {"views": len(load_names(where)), "train_s": report.get("timing", {}).get("train_active_s"),
                      "splats": report.get("model", {}).get("n_gaussians"),
                      "own": {k: report["quality"].get(k) for k in ("psnr_srgb", "ssim_srgb")}}
    for kind in runs:
        runs[kind]["on_held_out_lenses"] = held_out_score(models[kind], scene, api)
        runs[kind]["on_held_out_faces"] = held_out_score(models[kind], face_scene, api)
    result.update(runs)
    (out / "rig.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def load_names(scene: Path) -> list[str]:
    from engine.survey import colmap_io as io
    return io.read_model(model_folder(scene)).names


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="do", required=True)
    for name, first in (("align", "photos"), ("train", "scene")):
        c = sub.add_parser(name)
        c.add_argument(first, type=Path)
        c.add_argument("out", type=Path)
        c.add_argument("--api", choices=("vulkan", "d3d12", "metal"),
                       default="metal" if sys.platform == "darwin" else "vulkan")
        if name == "align":
            c.add_argument("--keep-lens", action="store_true", help="keep the cameras' lenses (#54)")
            c.add_argument("--lens", choices=("ordinary", "fisheye"), default="ordinary",
                           help="fisheye: photos taken through a fisheye lens (#55)")
    c = sub.add_parser("lenses")
    c.add_argument("model", type=Path)
    c.add_argument("photos", type=Path)
    c.add_argument("out", type=Path)
    c.add_argument("--api", choices=("vulkan", "d3d12", "metal"), default="metal" if sys.platform == "darwin" else "vulkan")
    c = sub.add_parser("faces")
    c.add_argument("scene", type=Path)
    c.add_argument("out", type=Path)
    c.add_argument("--api", choices=("vulkan", "d3d12", "metal"), default="metal" if sys.platform == "darwin" else "vulkan")
    c = sub.add_parser("rig")
    c.add_argument("scene", type=Path)
    c.add_argument("photos", type=Path)
    c.add_argument("out", type=Path)
    c.add_argument("--api", choices=("vulkan", "d3d12", "metal"), default="metal" if sys.platform == "darwin" else "vulkan")
    c = sub.add_parser("compare")
    c.add_argument("reference", type=Path)
    c.add_argument("run", type=Path)
    c.add_argument("--json", type=Path, help="also write the numbers here")
    a = parser.parse_args()
    if a.do == "align":
        result = align(a.photos, a.out, a.api, a.keep_lens, a.lens)
        print(f"{result['registered']} of {result['photos']} photos aligned, {result['points']:,} points: {a.out}")
    elif a.do == "train":
        q = train(a.scene, a.out, a.api)["quality"]
        if q.get("psnr_cc") is not None:
            print(f"held-out PSNR {q['psnr_srgb']:.3f} dB, SSIM {q['ssim_srgb']:.4f}; with each photo's colour "
                  f"taken out: {q['psnr_cc']:.3f} dB, SSIM {q['ssim_cc']:.4f} (cc), {q['psnr_isp']:.3f} dB (isp)")
    elif a.do == "faces":
        print(json.dumps(faces(a.scene, a.out, a.api), indent=2))
    elif a.do == "rig":
        print(json.dumps(rig(a.scene, a.photos, a.out, a.api), indent=2))
    elif a.do == "lenses":
        print(json.dumps(lenses(a.model, a.photos, a.out, a.api), indent=2))
    else:
        result = compare(a.reference, a.run)
        print(show(result))
        if a.json:
            a.json.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
