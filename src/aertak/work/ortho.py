"""The orthophoto, and the surface model, of a trained model, made without a window."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from aertak.work.geotiff import GeoTiff
from aertak.work.job import Job

STANDARD_PX = 16384
FULL_PX = 100_000
PREVIEW_PX = 2048
DSM_CELLS = 4
SOURCES = {"rendered": "rendered", "centres": "centres", "splat centres": "centres"}
# Rendered heights: 3 x 3 pixels per cell and the highest of them, the visible top. On Charlie against
# Metashape's tie points as close as the splat centres (median 0.394 against 0.396 m) with more cells
# filled (#51), at about five times the time: an option, the centres stay the default.
RENDER_SAMPLES = 3
LOCAL_NOTE = ("Not georeferenced: the photos have no usable GPS. Level, but its place, its size and its north are "
              "arbitrary; lengths and heights are in the model's own units, not metres.")


def _renderer(data: dict, depth: bool = False):
    """A function drawing the model from a camera, off screen: its RGBA, or with ``depth`` its median
    view depth (NaN where the model hides less than half the light)."""
    from engine.frontend.cli import parse_args
    from engine.frontend.factory import create_training_device
    from engine.frontend.viewer.viewer import Viewer
    from aertak import config
    device = create_training_device(parse_args(["--no-viewer", "--backend", config.gpu_api()]))
    mip = data.get("filter_3d") is not None
    rest = data.get("features_rest")
    degree = 0 if rest is None or not rest.size else int(round((rest.shape[1] / 3 + 1) ** 0.5)) - 1
    viewer = Viewer(device, width=1024, height=1024, max_splats=len(data["means"]), sh_degree=degree,
                    mip_enabled=mip, mip_kernel_size=float(data.get("mip_kernel_size", 0.3)))
    viewer.show_model(data)
    if depth:
        def median(cam, w, h, origin):
            out = viewer.render_depth(cam, w, h, origin)
            return None if out is None else out[2]
        return median
    return lambda cam, w, h: viewer.render_image(cam, w, h, alpha=True)


def _pixel(result: dict, settings: dict, photo_px: int) -> float:
    """Metres (without GPS: model units) per orthophoto pixel."""
    if settings.get("pixel_cm"):
        return float(settings["pixel_cm"]) / 100.0
    photo = float(result["gsd"])
    detail = settings.get("detail", "standard")
    if detail == "full":
        return photo * 1600.0 / max(1600, photo_px)
    return photo * (2.5 if detail == "draft" else 1.5)


def _row(render, X, frame, extent, pixel: float, width: int, top: int, rows: int, stop) -> np.ndarray:
    x0, _, _, y1, zmin, zmax = extent
    out = np.zeros((rows, width, 4), np.uint8)
    for tx in range(0, width, X.TILE_PX):
        stop()
        tw = min(X.TILE_PX, width - tx)
        cam = X.topdown_camera(frame, x0 + (tx + tw * 0.5) * pixel, y1 - (top + rows * 0.5) * pixel,
                               zmax, zmin, tw * pixel, rows * pixel, tw, rows)
        rgba = np.clip(render(cam, tw, rows), 0.0, 1.0)
        a = rgba[..., 3:4]
        rgb = np.where(a > 1e-4, rgba[..., :3] / np.maximum(a, 1e-4), 0.0)
        out[:, tx:tx + tw] = (np.concatenate([np.clip(rgb, 0, 1), a], axis=2) * 255.0 + 0.5).astype(np.uint8)
    return out


class _Scene:
    """The model, and the area of each site the photos look at."""

    def __init__(self, job: Job) -> None:
        from engine.data.ply import load_ply
        from engine.frontend.viewer import exports as X
        from engine.survey import tiles as T
        from engine.survey.engine import EngineProcess
        engine = EngineProcess.saved(job.folder("alignment"), job.log)
        if engine is None:
            raise RuntimeError("the alignment of this model is missing")
        job.progress(0.0, "reading the model")
        self.data = load_ply(Path(job["source"]))
        self.region = job.region
        if self.region is not None:
            inside = self.region.contains(np.asarray(self.data["means"]))
            if not inside.any():
                raise RuntimeError("the model has nothing in the reconstruction region")
            self.data = T.crop(self.data, inside)
        self.result, self.frame = engine.result, engine.frame
        self.local = self.frame.local
        self.epsg = None if self.local else (32700 if self.frame.south else 32600) + self.frame.zone
        self.note = LOCAL_NOTE if self.local else ""
        self.settings = dict(job.settings)
        if self.local:
            job.log("The photos have no usable GPS: what is made is not georeferenced, and its units are not metres.")
            if any([self.settings.pop(key, 0) for key in ("pixel_cm", "cell_cm")]):
                job.log("A size in cm needs GPS: the detail sets it instead.")
        self.plan = X.PlanFrame.of((0.0, 0.0, 1.0), True)
        self.means = np.asarray(self.data["means"], dtype=np.float64)
        zlo, zhi = self.result["zrange"]
        reach = max(2.0, 0.3 * self.result["height"])
        sites = []
        for k in range(len(self.result["sites"])):
            look = engine.looks[engine.site_of == k]
            if not len(look):
                continue
            lo, hi = np.percentile(look, 1, axis=0), np.percentile(look, 99, axis=0)
            pad = max(reach, 0.1 * float(np.max(hi - lo)))
            (x0, y0), (x1, y1) = lo - pad, hi + pad
            if self.region is not None:
                a0, a1, b0, b1 = self.region.bounds()
                if len(self.result["sites"]) == 1:
                    (x0, y0), (x1, y1) = self.means[:, :2].min(axis=0), self.means[:, :2].max(axis=0)
                x0, x1, y0, y1 = max(x0, a0), min(x1, a1), max(y0, b0), min(y1, b1)
                if x1 <= x0 or y1 <= y0:
                    continue
            here = ((self.means[:, 0] >= x0) & (self.means[:, 0] <= x1)
                    & (self.means[:, 1] >= y0) & (self.means[:, 1] <= y1))
            if here.any():
                sites.append((k, (float(x0), float(x1), float(y0), float(y1), zlo, zhi), here))
        if not sites:
            raise RuntimeError("the model has no splats where the photos look")
        self.sites = [("orthophoto" if len(sites) == 1 else f"site_{k + 1}", extent, here)
                      for k, extent, here in sites]

    def trim(self, strip: np.ndarray, extent, pixel: float, top: int) -> None:
        """Make what lies outside the region see-through."""
        if self.region is None:
            return
        rows, width = strip.shape[:2]
        x = extent[0] + (np.arange(width) + 0.5) * pixel
        for row in range(rows):
            y = extent[3] - (top + row + 0.5) * pixel
            strip[row, ~self.region.covers(np.c_[x, np.full(width, y)])] = 0

    def place(self, path: Path, extent, size: float, width: int, height: int) -> dict:
        """Write what tells where a raster lies, next to it."""
        from engine.frontend.viewer import exports as X
        from engine.survey import products as P
        x0, y1 = extent[0] + self.frame.origin[0], extent[3] + self.frame.origin[1]
        P.write_prj(path, self.frame.zone, self.frame.south)
        X.world_file(path, x0, y1, size)
        return {"path": str(path), "x0": x0, "y1": y1, "gsd": size, "width": width, "height": height}

    def size(self, length: float) -> str:
        return f"{length:.4g} units" if self.local else f"{length * 100:.1f} cm"


def outside_scene(z: np.ndarray, scene: _Scene, extent, log) -> np.ndarray:
    """The cells of ``z`` (heights in the model's frame, NaN for none) far outside what the alignment saw:
    floaters, or a rendered median far behind the surface (0.5.16 wrote cells hundreds of metres under Charlie's
    ground). No surface there, in the surface model and the surface mesh alike. The margin is the one the site's
    box has."""
    reach = max(2.0, 0.3 * float(scene.result.get("height", 0.0)))
    outside = (z < extent[4] - reach) | (z > extent[5] + reach)
    if outside.any():
        oz = scene.frame.origin[2]
        log(f"{int(outside.sum()):,} cells with heights outside the scene ({extent[4] + oz:.1f} to "
            f"{extent[5] + oz:.1f}, give or take {reach:.1f}) left without a surface.")
    return outside


def _open_map(job: Job, rasters: list[dict]) -> None:
    from aertak import maptiles
    job.progress(0.93, "preparing the map")
    for raster in rasters:
        maptiles.build(Path(raster["path"]), job.folder("model") / "levels", job.check)


def ortho(job: Job) -> None:
    """The orthophoto of a model."""
    from PIL import Image
    from engine.frontend.viewer import exports as X
    from engine.survey import products as P
    started = time.perf_counter()
    scene = _Scene(job)
    pixel = _pixel(scene.result, scene.settings, int(job.get("photo_px") or 1600))
    limit = FULL_PX if scene.settings.get("detail") == "full" or scene.settings.get("pixel_cm") else STANDARD_PX
    render = _renderer(scene.data)
    folder = job.folder("model") / "ortho"
    folder.mkdir(parents=True, exist_ok=True)
    tiles, (ox, oy, _) = [], scene.frame.origin
    for n, (name, extent, _here) in enumerate(scene.sites):
        x0, x1, y0, y1 = extent[:4]
        gsd = max(pixel, max(x1 - x0, y1 - y0) / limit)
        width, height = math.ceil((x1 - x0) / gsd), math.ceil((y1 - y0) / gsd)
        path = folder / f"{name}.tif"
        shrink = max(1, math.ceil(max(width, height) / PREVIEW_PX))
        small = []
        with GeoTiff(path, width, height, 4, "u1", x0 + ox, y1 + oy, gsd, scene.epsg, note=scene.note) as tif:
            for top in range(0, height, X.TILE_PX):
                rows = min(X.TILE_PX, height - top)
                strip = _row(render, X, scene.plan, extent, gsd, width, top, rows, job.check)
                scene.trim(strip, extent, gsd, top)
                tif.add(strip)
                small.append(strip[(-top) % shrink::shrink, ::shrink])
                job.progress((n + (top + rows) / height) / len(scene.sites) * 0.92,
                             f"orthophoto {width:,} x {height:,} px")
        Image.fromarray(np.concatenate(small), "RGBA").save(folder / f"{name}_preview.png")
        tiles.append(scene.place(path, extent, gsd, width, height))
        job.log(f"{path.name}: {width:,} x {height:,} px, {scene.size(gsd)} per pixel")
    files = [Path(t["path"]).name for t in tiles]
    if len(tiles) > 1:
        P.write_mosaic(folder / "orthophoto.vrt", tiles, scene.frame.zone, scene.frame.south)
        files.append("orthophoto.vrt")
    _open_map(job, tiles)
    (folder / "ortho.json").write_text(json.dumps({"files": files, "pixel": tiles[0]["gsd"], "epsg": scene.epsg,
                                                   "rasters": tiles}, default=float), encoding="utf-8")
    job.result(ortho=files, ortho_seconds=round(time.perf_counter() - started, 1))


def surface(job: Job) -> None:
    """The surface model (DSM) of a model."""
    from engine.frontend.viewer import exports as X
    from engine.survey import products as P
    started = time.perf_counter()
    scene = _Scene(job)
    given = float(scene.settings.get("cell_cm") or 0.0) / 100.0
    cell = given or _pixel(scene.result, scene.settings, int(job.get("photo_px") or 1600)) * DSM_CELLS
    limit = (FULL_PX if given or scene.settings.get("detail") == "full" else STANDARD_PX) // DSM_CELLS
    folder = job.folder("model") / "ortho"
    folder.mkdir(parents=True, exist_ok=True)
    # The 90th percentile of the splat centres in each cell; or (#51) the top the model shows from above,
    # rendered as the orthophoto is.
    source = SOURCES.get(scene.settings.get("source", "centres"), "centres")
    render = _renderer(scene.data, depth=True) if source == "rendered" else None
    keep = None
    if scene.region is not None:
        region = scene.region
        keep = lambda x, y: region.covers(np.c_[x.ravel(), y.ravel()]).reshape(x.shape)  # noqa: E731
    dems, (ox, oy, oz) = [], scene.frame.origin
    for n, (name, extent, here) in enumerate(scene.sites):
        job.check()
        job.progress(0.1 + 0.8 * n / len(scene.sites), "measuring heights")
        x0, x1, y0, y1 = extent[:4]
        size = max(cell, max(x1 - x0, y1 - y0) / limit)
        if render is not None:
            dem = X.render_surface(render, scene.plan, extent, size, keep=keep, cancelled=job.stop.is_set,
                                   samples=RENDER_SAMPLES, top=100.0)
            job.check()
        else:
            dem = X.elevation_model(scene.means[here], scene.plan, extent, size)
        outside = outside_scene(np.where(dem == X.NODATA, np.nan, dem), scene, extent, job.log)
        dem = np.where((dem == X.NODATA) | outside, X.NODATA, dem + oz).astype(np.float32)
        height, width = dem.shape
        path = folder / f"{name}_dsm.tif"
        with GeoTiff(path, width, height, 1, "f4", x0 + ox, y1 + oy, size, scene.epsg, X.NODATA,
                     scene.note) as tif:
            tif.add(dem)
        dems.append(scene.place(path, extent, size, width, height))
        empty = float(np.mean(dem == X.NODATA))
        job.log(f"{path.name}: {width:,} x {height:,} cells of {scene.size(size)}, "
                f"{'rendered' if render is not None else 'from the splat centres'}"
                + (f", {empty:.0%} without a surface" if empty >= 0.005 else ""))
    files = [Path(d["path"]).name for d in dems]
    if len(dems) > 1:
        P.write_mosaic(folder / "dsm.vrt", dems, scene.frame.zone, scene.frame.south, bands=1, dtype="Float32",
                       nodata=X.NODATA)
        files.append("dsm.vrt")
    _open_map(job, dems)
    job.result(dsm=files, dsm_source=source, dsm_seconds=round(time.perf_counter() - started, 1))
