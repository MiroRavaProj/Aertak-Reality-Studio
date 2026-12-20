"""Training and refining Gaussian splats with PERF-GS, without a window."""
from __future__ import annotations

import contextlib
import json
import shutil
import sys
import threading
import time
from pathlib import Path

import numpy as np

from aertak.work.job import Job, Stopped

PREVIEW_S = 4.0
PREVIEW_SPLATS = 1_500_000
ENOUGH = {"quality": 0.57, "quality+": 0.57}  # Of a quality's most splats: smaller tiles to fit more cost detail.
SMALL_GPU = 8.0 * 1024**3  # bytes a program can use; with no more than this, tiles get smaller


def _session(job: Job):
    """The trainer's link to the outside: stop requests in, progress and previews out."""
    from engine.frontend.viewer.viewer_control import ViewerSession

    class Link(ViewerSession):
        def __init__(self) -> None:
            super().__init__(None)
            self.before, self.share, self.detail = 0.0, 1.0, ""
            self.shown = self.counted = time.monotonic()
            self.number = 0
            self.training = False
            self.origin = (0.0, 0.0, 0.0)

        def stop_requested(self) -> bool:
            return job.stop.is_set()

        def set_training_active(self, active: bool = True) -> None:
            self.training = active
            super().set_training_active(active)

        def push_snapshot(self, pipeline) -> None:
            now = time.monotonic()
            if now - self.counted > 1.0:
                self.counted = now
                with pipeline.runtime.queue_scope():
                    self.state.publish_training(gaussians=pipeline.primitives.count())
            if job.watch.is_set() and now - self.shown > PREVIEW_S:
                self.preview(pipeline)
                self.shown = time.monotonic()

        def preview(self, pipeline) -> None:
            from engine.backend.errors import out_of_memory
            with pipeline.runtime.queue_scope():
                pipeline.runtime.wait_for_idle()
                try:
                    splats = pipeline.primitives.read()
                except RuntimeError as error:
                    if not out_of_memory(error):
                        raise
                    print("[memory] too little memory was free to read a preview; "
                          "the training goes on and the next preview tries again", flush=True)
                    return
            splats = splats[::max(1, -(-len(splats) // PREVIEW_SPLATS))]
            self.number += 1
            path = job.temp / f"preview_{self.number}.npy"
            np.save(path, splats)
            job.emit("preview", path=str(path), origin=list(self.origin))
            for k in range(max(1, self.number - 4), self.number - 1):
                with contextlib.suppress(OSError):
                    (job.temp / f"preview_{k}.npy").unlink(missing_ok=True)

        def tell(self) -> None:
            while True:
                if self.training:
                    s = self.state.snapshot().stats
                    job.progress(self.before + self.share * s.fraction, self.detail, step=s.step,
                                 steps=s.total, splats=s.gaussians, rate=round(s.it_per_s, 1))
                time.sleep(0.5)

    link = Link()
    threading.Thread(target=link.tell, daemon=True, name="aertak-progress").start()
    return link


OPACITY_CHOICES = ("auto", "reset", "reg", "both")  # The train step's opacity control; see tools/perfgs.py.


def opacity_settings(choice: str | None) -> dict:
    """The run arguments of the train step's opacity control: "auto" leaves the scene presets' (today the
    resets, see LARGE_SCENE_OPACITY_DEFAULT); none, as in steps saved before it was a setting and in
    a refinement, means the resets those trained with."""
    from engine.frontend.settings import LARGE_SCENE_OPACITY, SETTINGS_MAP
    if choice == "auto":
        return {}
    if choice in OPACITY_CHOICES[2:]:
        return {**LARGE_SCENE_OPACITY, "opacity_control": choice}
    return {dest: SETTINGS_MAP[dest].default for dest in LARGE_SCENE_OPACITY}


def training_setup(settings: dict, args):
    """The step's settings as the trainer's store: the Large scene presets at its quality, and the
    values the step fixes (applied after the store's, see ``apply_setup``)."""
    from engine.frontend.settings import LARGE, PRESET, SCENE_SIZE, SETTINGS_MAP, TrainingSetup
    setup = TrainingSetup.from_args(args)
    setup.set(SCENE_SIZE, LARGE)
    s = dict(settings)
    quality = s.pop("quality", "balanced")
    opacity = s.pop("opacity_control", None)
    setup.set_index(PRESET, SETTINGS_MAP[PRESET].choice_index(quality))
    fixed = {k: v for k, v in s.items() if k in SETTINGS_MAP and v} | opacity_settings(opacity)
    return setup, fixed, quality


def apply_setup(setup, fixed: dict, args, photos: int, points: int) -> None:
    """Size ``setup`` to a scene and put it, then the fixed values, on ``args``."""
    from engine.frontend.settings import SceneScale
    setup.set_scene(SceneScale(images=photos, points=points))
    setup.apply_to(args)
    for key, value in fixed.items():
        setattr(args, key, value)


class Trainer:
    """PERF-GS on one GPU device, for as many scenes as the step trains."""

    def __init__(self, job: Job) -> None:
        from engine.frontend.app import TrainingApplication
        from engine.frontend.cli import parse_args
        self.job = job
        sys.argv = sys.argv[:1]
        from aertak import config, sky
        args = parse_args(["--no-viewer", "--backend", config.gpu_api()])
        self.setup, self.fixed, quality = training_setup(job.settings, args)
        self.enough = ENOUGH.get(quality, 1.0)
        self.app = TrainingApplication(args)
        self.run_dir: Path | None = None  # The last training's folder: its appearance.json (#75).
        self.link = self.app.viewer = _session(job)
        self.app._create_device()
        self._noise()
        self.sky = None
        if found := sky.wanted(job):
            from engine.data.sky import SkyFinder
            self.sky = SkyFinder(found)

    def memory(self) -> tuple[int, int] | None:
        """Bytes of video memory this program may use in all, and may still take; None when unknown."""
        from engine.backend.memory.budget import available_bytes
        from engine.backend.platform import query_video_memory
        name = self.app.device.info.adapter_name
        measured, free = query_video_memory(name), available_bytes(0.0, name)
        return None if measured is None or free is None else (measured[0], free)

    def needs(self, photos: int, points: int) -> int:
        """Bytes of video memory for a scene of this size with enough splats for its quality."""
        from copy import copy

        from engine.backend.render.pipeline import _module_for_reflection, estimate_pipeline_bytes
        from engine.config.config import DeadSplatConfig, tracking_buffers
        args = copy(self.app.args)
        apply_setup(self.setup, self.fixed, args, photos, points)
        dead = DeadSplatConfig(weight=float(args.dead_weight), after_epochs=float(args.dead_after_epochs),
                               stats=bool(args.dead_splat_stats))
        tracking = tracking_buffers(dead, float(args.opacity_reg),
                                    depth_loss=float(args.depth_points) > 0.0,
                                    depth_distortion=float(args.depth_distortion) > 0.0,
                                    depth_normals=float(args.normal_consistency) > 0.0)
        tracking["view_size"] = (float(getattr(args, "max_view_size", 0.0)) > 0.0
                                 or bool(getattr(args, "view_size_stats", False)))
        return estimate_pipeline_bytes(_module_for_reflection(self.app.device), structure_aware=True,
                                       max_splats=int(self.enough * args.max_splats), sh_degree=args.sh_degree,
                                       max_sort_pairs=args.max_sort_pairs, width=1600, height=1200,
                                       tracking=tracking)

    def _noise(self) -> None:
        """The licence-free noise pattern, where the published one is not wanted or not there."""
        from aertak import config
        from engine.backend.render import stbn_table
        from engine.frontend.stbn_download import is_valid_nvidia_volume
        if config.settings()["free_noise"] or not is_valid_nvidia_volume(stbn_table.nvidia_volume_path()):
            self.app.args.stbn_source = stbn_table.SOURCE_WHITE

    def train(self, scene: str, photos: int, points: int, seed: dict | None = None,
              overrides: dict | None = None, outside=None) -> dict:
        """The splats trained on ``scene`` in its site frame; ``seed`` continues a model.

        Every photo trains on all it shows, whatever the reconstruction region: the region only cuts the
        finished model. A model already cut to it has nothing outside, so its refinement starts there from
        the alignment's points ``outside`` the region, else the splats inside would imitate what the photos
        show around them."""
        from engine.data.colmap import load_colmap
        from engine.data.stereo import DEFAULT_SEED_LIMIT
        from engine.frontend.hub import _pipeline_model
        from engine.frontend.refine import overridden, with_points
        from engine.survey import products as P
        app = self.app
        with contextlib.ExitStack() as stack:
            prepared = None
            if seed is not None:
                prepared = load_colmap(scene, init_opacity=app.args.init_opacity,
                                       face_sets=int(getattr(app.args, "face_sets", 1)),
                                       common_size=getattr(app.args, "common_size", False))
                seed = P.shifted(seed, -np.asarray(prepared.origin))
                if outside is not None:
                    found = prepared.initial_points
                    away = ~outside.moved(-np.asarray(prepared.origin)).contains(np.asarray(found["means"]))
                    if away.any():
                        seed = with_points(seed, {k: np.asarray(v)[away] for k, v in found.items()})
                        overrides = {**(overrides or {})}
                        overrides["max_splats"] = int(overrides.get("max_splats", 0)) + int(away.sum())
                        self.job.log(f"{int(away.sum()):,} points outside the region show around it")

            def end() -> None:
                app.refine_seed = app.refine_cameras = app.sky = None
            stack.callback(end)
            if self.sky is not None:
                from engine.data.sky import SkyTargets
                app.sky = SkyTargets(self.sky, self.job.folder("alignment") / "_survey" / "sky")
            if getattr(app.args, "stereo_init", False):
                points += DEFAULT_SEED_LIMIT
            app._begin_repeat_run()
            self.link.state.reset_for_new_run()
            apply_setup(self.setup, self.fixed, app.args, photos, points)
            app.args.downsample, app.args.eval_holdout = 1, 0
            if seed is not None:
                stack.enter_context(overridden(app.args, overrides))
                app.refine_seed = seed
            app.prepare_run(scene, prepared)
            self.link.origin = getattr(app.scene_context.colmapScene, "origin", (0.0, 0.0, 0.0))
            self.job.check()
            summary = app.run_training_and_post(hold_viewer=False)
            self.link.training = False
            if summary is None or self.job.stop.is_set():
                raise Stopped("stopped")
            self.run_dir = Path(summary.run_dir)
            data = _pipeline_model(app._pipeline)
            origin = self.link.origin
            app._release_run_resources()
        return P.shifted(data, origin) if any(origin) else data


def _margin(result: dict) -> float:
    """How far around the region to train, so that its edge looks like the rest (metres)."""
    return min(10.0, 0.05 * float(result.get("height") or 20.0))


def _crop(data: dict, region) -> dict:
    from engine.survey import tiles as T
    return data if region is None else T.crop(data, region.contains(np.asarray(data["means"])))


def tiles_of(result: dict):
    from engine.survey import tiles as T
    return [T.Tile.from_json(t) for t in result.get("tiles") or []] or [
        T.Tile((-T.INF, -T.INF), (T.INF, T.INF), *(2 * [result.get("pictures", result["registered"])]),
               result.get("points", 0), result["scene"])]


def _tiles(job: Job, result: dict, trainer: Trainer) -> tuple[list, dict]:
    """The tiles to train and how they overlap: the alignment's (divided again if by an older version), or
    on a graphics card of 8 GB or less smaller ones, down to ``LEAST_PHOTOS`` photos, until what the
    quality wants fits its memory."""
    from engine.survey import tiles as T
    had = tiles_of(result), result.get("tiling") or {}
    memory, count = trainer.memory(), int(result.get("tile_load", result["registered"]))
    small = memory is not None and memory[0] <= SMALL_GPU and count >= 2 * T.LEAST_PHOTOS

    def fits(tiles: list, room: float) -> bool:
        return not small or max(trainer.needs(t.photos, t.points) for t in tiles) <= room * memory[1]

    folder, region = job.temp / "tiles", job.region
    saved, same = folder / "plan.json", [result["scene"], count, result.get("points"), job.get("region"), T.BY, small]

    def keep(tiles: list, info: dict) -> tuple[list, dict]:
        folder.mkdir(parents=True, exist_ok=True)
        saved.write_text(json.dumps({"of": same, "tiles": [t.to_json() for t in tiles], "tiling": info}), encoding="utf-8")
        return tiles, info

    with contextlib.suppress(OSError, ValueError, KeyError):  # Started before: its finished tiles still count,
        plan = json.loads(saved.read_text(encoding="utf-8"))  # also when the free memory has changed since.
        tiles = [T.Tile.from_json(t) for t in plan["tiles"]]
        if plan["of"][:-1] == same[:-1] and (any(job.temp.glob("tile_*.ply"))
                                             or plan["of"] == same and fits(tiles, 1.0)):
            return tiles, plan["tiling"]
    if not small and (count <= T.TILE_PHOTOS or had[1].get("by") == T.BY):
        return keep(*had)
    job.progress(0.0, "dividing the survey into tiles")
    area = region and region.grown(_margin(result)).covers
    cap = max(T.LEAST_PHOTOS, int(T.TILE_PHOTOS * min(1.0, memory[1] / SMALL_GPU))) if small else T.TILE_PHOTOS
    def divided(cap: int, around: float = T.MOST_AROUND):
        return T.plan(Path(result["scene"]), folder, cap, area, around)

    tiles, info = divided(cap)
    while cap > T.LEAST_PHOTOS and not fits(tiles, 0.9):
        cap = max(T.LEAST_PHOTOS, int(0.75 * cap))
        tiles, info = divided(cap)
    if not fits(tiles, 0.9):  # As small as they get: without the photos that add the least, if that helps.
        for around in (0.6, 0.3):
            tiles, info = divided(cap, around)
            if fits(tiles, 0.9):
                break
        else:
            tiles, info = divided(cap)  # The trainer then holds fewer splats than the quality may want.
    room = f"{memory[1] / 1024**3:.1f} GB of video memory: " if small else ""
    job.log(f"[tiles] {room}{len(tiles)} tiles of at most "
            f"{max(t.core for t in tiles)} photos, and those around that show them: "
            + ", ".join(f"{t.core}+{t.photos - t.core}" for t in tiles))
    return keep(tiles, info)


def _parts(job: Job, jobs: list, keep, train) -> list[tuple[int, dict]]:
    """Every tile's splats: those finished before a restart read back, the others from ``train``."""
    from engine.data.ply import load_ply, write_snapshot_ply
    parts = []
    stamp = job.temp / "tiles.json"
    want = json.dumps([job.settings, job.get("source"), job.get("region"), [(k, t.photos) for k, t, *_ in jobs]], default=str)
    if not (stamp.is_file() and stamp.read_text(encoding="utf-8") == want):
        for old in [*job.temp.glob("tile_*.ply"), *job.temp.glob("tile_*.appearance.json")]:
            old.unlink()
        stamp.write_text(want, encoding="utf-8")
    for i, (k, tile, *more) in enumerate(jobs):
        path = job.temp / f"tile_{k + 1}.ply"
        if len(jobs) > 1 and path.is_file():
            job.log(f"tile {i + 1} of {len(jobs)} was finished before")
            parts.append((k, load_ply(path)))
            continue
        job.check()
        data = keep(k, train(i, k, tile, *more))
        if len(jobs) > 1:
            fresh = path.with_name("saving.ply")
            write_snapshot_ply(data, fresh)
            fresh.replace(path)
        parts.append((k, data))
        job.log(f"tile {i + 1} of {len(jobs)}: {len(data['means']):,} splats")
    return parts


def _save(job: Job, data: dict, origin, appearance: dict | None = None, **facts) -> None:
    from engine.data.ply import write_snapshot_ply
    from engine.frontend.appearance import beside_model, write_appearance
    from engine.frontend.project_hub import _write_origin
    folder = job.folder("model")
    folder.mkdir(parents=True, exist_ok=True)
    job.progress(1.0, "saving the model")
    fresh = folder / "saving.ply"
    write_snapshot_ply(data, fresh)
    fresh.replace(folder / "model.ply")
    _write_origin(folder / "model.ply", origin)
    kept = beside_model(folder / "model.ply")
    if appearance is not None:  # Each photo's colours as training fitted them, for the viewer (#75).
        write_appearance(appearance, folder, kept)
    else:
        kept.unlink(missing_ok=True)
    for old in [*job.temp.glob("tile_*.ply"), *job.temp.glob("tile_*.appearance.json")]:
        old.unlink()
    shutil.rmtree(job.temp / "tiles", ignore_errors=True)  # Its photos are links: they stay.
    for old in job.temp.glob("preview_*.npy"):
        with contextlib.suppress(OSError):
            old.unlink()
    job.result(splats=int(len(data["means"])), **facts)


def train(job: Job) -> None:
    """The aligned photos to a model, tile by tile."""
    from engine.survey import tiles as T
    result = json.loads((job.folder("alignment") / "survey.json").read_text(encoding="utf-8"))
    job.progress(0.0, "starting the trainer")
    trainer = Trainer(job)
    tiles, _ = _tiles(job, result, trainer)
    region = job.region
    jobs = [(k, t) for k, t in enumerate(tiles) if region is None or region.meets(t.lo, t.hi)]
    if not jobs:
        raise RuntimeError("nothing of the survey lies in the reconstruction region")
    n = len(jobs)
    started = time.perf_counter()

    def one(i: int, k: int, tile) -> dict:
        trainer.link.before, trainer.link.share = i / n, 1.0 / n
        trainer.link.detail = f"tile {i + 1} of {n}" if n > 1 else "training"
        job.progress(i / n, f"tile {i + 1} of {n}: loading {tile.photos} photos" if n > 1
                     else f"loading {tile.photos} photos")
        data = trainer.train(tile.scene, tile.photos, tile.points)
        if trainer.run_dir is not None and (trainer.run_dir / "appearance.json").is_file():
            shutil.copyfile(trainer.run_dir / "appearance.json", job.temp / f"tile_{k + 1}.appearance.json")
        return data

    def keep(k: int, data: dict) -> dict:
        data = _crop(data, region)
        return T.crop(data, T.owner(np.asarray(data["means"])[:, :2], tiles) == k) if len(tiles) > 1 else data

    parts = _parts(job, jobs, keep, one)
    appearance, facts, matrices = _appearance(job, [k for k, _ in jobs])
    if matrices is not None:  # The tiles' models brought to one colour where they meet (#78).
        from engine.survey.seams import recolour
        parts = [(k, recolour(p, m)) for (k, p), m in zip(parts, matrices)]
    data = T.concat([p for _, p in parts])
    if not len(data["means"]):
        raise RuntimeError("nothing was found in the reconstruction region")
    _save(job, data, result["frame"]["origin"], appearance, seconds=round(time.perf_counter() - started, 1),
          **facts)


def _appearance(job: Job, tiles: list[int]) -> tuple[dict | None, dict, list | None]:
    """The tiles' fitted photo colours as one record, how far the tiles disagree where they meet (#78), and,
    when that is above the limits, the colour matrix of each tile that brings them together (else None)."""
    from engine.frontend.appearance import merge_appearance, read_appearance
    from engine.survey import seams
    records = [read_appearance(job.temp / f"tile_{k + 1}.appearance.json") for k in tiles]
    facts, matrices = {}, None
    if len(tiles) > 1:
        found = seams.check(records)
        facts["seams"] = found.to_json()
        if found.passed or not found.seams:
            job.log(f"[seams] {found.summary()}")
        else:
            fitted = seams.corrections(records)
            after = fitted and seams.check(records, fitted)
            if after and after.worst_luminance < found.worst_luminance:
                matrices = fitted
                job.log(f"[seams] {found.summary()}; tile colours matched: {after.summary()}")
                facts["seams_matched"] = {**after.to_json(),
                                          "matrices": [np.round(m, 6).tolist() for m in fitted]}
            else:
                job.log(f"[seams] {found.summary()}: a step may show")
    return merge_appearance(records), facts, matrices


def refine(job: Job) -> None:
    """A trained model continued on sharper photos, tile by tile."""
    from engine.data.ply import load_ply
    from engine.frontend.app import host_memory_bytes
    from engine.frontend.refine import RefineOptions, merge_models, refine_overrides
    from engine.frontend.survey_hub import sh_degree
    from engine.survey import colmap_io as io
    from engine.survey import sharp
    from engine.survey import tiles as T
    from aertak import config
    from engine.survey.engine import folders_of
    out = job.folder("alignment")
    result = json.loads((out / "survey.json").read_text(encoding="utf-8"))
    trainer = Trainer(job)
    tiles, info = _tiles(job, result, trainer)
    folders = folders_of(result)
    s = job.settings
    size = sharp.size_for(s.get("photos", "2x"), max(t.photos for t in tiles),
                          sharp.largest_photo(folders), host_memory_bytes())
    prepared = 0.12

    def preparing(what: str, part: float | None) -> None:
        job.progress(prepared * (part or 0.0), f"{what.lower()} ({size:,} px)")
        if job.stop.is_set():
            raise Stopped("stopped")

    photos = sharp.SharpPhotos(out, size, folders, preparing, config.gpu_api())
    try:
        photos.prepare()
    except RuntimeError:
        job.check()
        raise
    job.progress(prepared, "reading the model")
    region = job.region
    data = _crop(load_ply(Path(job["source"])), region)
    if not len(data["means"]):
        raise RuntimeError("the model has nothing in the reconstruction region")
    means = np.asarray(data["means"])
    mine = T.owner(means[:, :2], tiles)
    margin, half = float(info.get("margin", 0.0)), 0.5 * float(info.get("footprint", 0.0))
    opts = RefineOptions(resolution=s.get("photos", "2x"), steps=int(s.get("steps", 4000)),
                         growth=float(s.get("growth", 1.6)))
    jobs = []
    for k, tile in enumerate(tiles):
        names = set(io.read_model(Path(tile.scene) / "sparse" / "0").names)
        if names and (mine == k).any():
            jobs.append((k, tile, names))
    started, n = time.perf_counter(), len(jobs)

    def one(i: int, k: int, tile, names: set[str]) -> dict:
        share = (1.0 - prepared) / n
        trainer.link.before, trainer.link.share = prepared + i * share, share
        trainer.link.detail = f"refining tile {i + 1} of {n}" if n > 1 else "refining"
        job.progress(trainer.link.before, f"{trainer.link.detail}: loading {len(names)} photos")
        scene = photos.part(f"tile_{k + 1}", names, tile.scene)
        for reach in (margin + half, margin + 0.4 * half, margin):
            seed = T.crop(data, T.inside(means[:, :2], tile.lo, tile.hi, reach))
            over = refine_overrides(opts, current_splats=len(seed["means"]), downsample=1)
            over["max_splats"] = len(seed["means"]) + int((mine == k).sum() * max(0.0, opts.growth - 1.0))
            over |= {"image_residency": "stream", "sh_degree": sh_degree(data)}
            try:
                return trainer.train(scene, tile.photos, tile.points, seed, over, region)
            except RuntimeError as error:
                if "Not enough video memory" not in str(error) or reach == margin:
                    raise
                job.log("too many splats around this tile for the GPU: using fewer")

    def keep(k: int, new: dict) -> dict:
        new = _crop(new, region)
        return T.crop(new, T.owner(np.asarray(new["means"])[:, :2], tiles) == k)

    parts = _parts(job, jobs, keep, one)
    new = merge_models(data, [(mine == k, p) for k, p in parts])
    _save(job, new, result["frame"]["origin"], photo_px=size,
          seconds=round(time.perf_counter() - started, 1))
