"""The mesh of a trained model, made without a window (#59, #60, #61).

``surface``: the 2.5D mesh of the surface model, with the orthophoto as its texture: for surveys seen from above.
``volume``: the 3D mesh fused from the model's depth seen from the training cameras: walls, arches, overhangs.

Positions are site-local, like the model's: the site origin and the coordinate system are in ``mesh.json`` (and a
``.prj`` beside the files when the photos have GPS); without GPS the mesh is in the model's own units and has no
coordinate system."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from aertak.work.job import Job
from aertak.work.ortho import DSM_CELLS, LOCAL_NOTE, RENDER_SAMPLES, STANDARD_PX, _pixel, _row, _Scene

TEXTURE_PX = 4096          # the longest side of the texture of one surface tile
SURFACE_LEVELS = 10        # a surface tile is at most 2^10 cells across
DEPTH_PX = 960             # the longest side of the depth rendered from each training camera
MAX_VOXELS_ACROSS = 16384  # the volume's grid at most this many voxels across (x or y)
FORMATS = ("glb", "obj", "ply")


def _viewer(data: dict):
    """The model in an off-screen viewer (the one GPU runtime of this process)."""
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
    return viewer, device


def _formats(settings: dict) -> tuple[str, ...]:
    chosen = str(settings.get("formats", "all"))
    return FORMATS if chosen == "all" else (chosen,)


def _write(folder: Path, name: str, mesh, scene: _Scene, formats, extras: dict) -> list[str]:
    from engine.mesh.files import write_glb, write_obj, write_ply
    from engine.survey import products as P
    files = []
    if "glb" in formats:
        files.append(write_glb(folder / f"{name}.glb", mesh, extras).name)
    if "obj" in formats:
        files += [p.name for p in write_obj(folder / f"{name}.obj", mesh)]
    if "ply" in formats:
        files.append(write_ply(folder / f"{name}.ply", mesh).name)
    prj = P.write_prj(folder / f"{name}.mesh", scene.frame.zone, scene.frame.south)
    if prj is not None:
        files.append(prj.name)
    return files


def _extras(scene: _Scene, method: str) -> dict:
    """What the files and mesh.json say about where the mesh lies."""
    out = {"method": method, "origin": [float(v) for v in scene.frame.origin],
           "axes": "east, north, up (glTF: east, up, south)"}
    if scene.local:
        out.update(units="model units", epsg=None, note=LOCAL_NOTE)
    else:
        out.update(units="metres", epsg=scene.epsg,
                   note="Positions are relative to the origin: add it for UTM coordinates in the EPSG given.")
    return out


def _box(mesh) -> list[list[float]]:
    return [[float(v) for v in corner] for corner in mesh.box()]


def _report(report) -> dict:
    import dataclasses
    return {k: (int(v) if isinstance(v, (int, np.integer)) else v) for k, v in dataclasses.asdict(report).items()}


# ---- surface (#59) ----

def _heights(scene: _Scene, viewer, extent, cell: float, here, stop, log=print) -> tuple[np.ndarray, str]:
    """The surface model's heights (site-local, NaN where none), rows north to south, from the source the
    settings choose: the top of the splat centres per cell (``centres``, the default), or the rendered model
    (``rendered``) when this version renders depth."""
    from engine.frontend.viewer import exports as X
    render_surface = getattr(X, "render_surface", None)
    rendered = str(scene.settings.get("source", "centres")) == "rendered"
    if rendered and (render_surface is None or not hasattr(viewer, "render_depth")):
        log("Heights from the rendered model need depth rendering, which this version lacks: splat centres instead.")
        rendered = False
    if rendered:
        def median(cam, w, h, origin):
            out = viewer.render_depth(cam, w, h, origin)
            return None if out is None else out[2]
        keep = None
        if scene.region is not None:
            region = scene.region
            keep = lambda x, y: region.covers(np.c_[x.ravel(), y.ravel()]).reshape(x.shape)  # noqa: E731
        # As the surface model makes them: the highest of RENDER_SAMPLES^2 pixels per cell.
        z = render_surface(median, scene.plan, extent, cell, keep=keep, cancelled=lambda: (stop(), False)[1],
                           samples=RENDER_SAMPLES, top=100.0)
    else:
        z = X.elevation_model(scene.means[here], scene.plan, extent, cell)
    z = np.asarray(z, np.float64)
    return np.where((z == X.NODATA) | ~np.isfinite(z), np.nan, z), "rendered" if rendered else "centres"


def _texture(scene: _Scene, viewer, extent, size: int, job: Job) -> tuple[np.ndarray, float]:
    """The orthophoto of ``extent`` as an RGB image at most ``size`` pixels across, its top-left corner at the
    extent's (x0, y1) (outside the model: black), and its pixel size."""
    from engine.frontend.viewer import exports as X
    x0, x1, y0, y1 = extent[:4]
    scale = max(x1 - x0, y1 - y0) / size
    width, height = max(1, math.ceil((x1 - x0) / scale)), max(1, math.ceil((y1 - y0) / scale))
    px = scale
    render = lambda cam, w, h: viewer.render_image(cam, w, h, alpha=True)   # noqa: E731
    out = np.zeros((height, width, 3), np.uint8)
    sx = (x0, x0 + width * px, y1 - height * px, y1, extent[4], extent[5])
    for top in range(0, height, X.TILE_PX):
        rows = min(X.TILE_PX, height - top)
        strip = _row(render, X, scene.plan, sx, px, width, top, rows, job.check)
        out[top:top + rows] = strip[..., :3]
    return out, px


def _surface(job: Job, scene: _Scene, viewer, folder: Path) -> list[dict]:
    """Per site, the 2.5D mesh in tiles of at most 1024 x 1024 cells: one file set per tile, each with the
    orthophoto under it as its texture. Neighbouring tiles have the same border vertices: no cracks."""
    from engine.mesh.check import check
    from engine.mesh.finish import vertex_normals
    from engine.mesh.finish import split_nonmanifold_vertices
    from engine.mesh.surface import fill_small_holes, surface_tiles, weld_tiles
    settings = scene.settings
    given = float(settings.get("cell_cm") or 0.0) / 100.0 if not scene.local else 0.0
    pixel = _pixel(scene.result, settings, int(job.get("photo_px") or 1600))
    cell = given or pixel * DSM_CELLS
    tolerance = float(settings.get("tolerance_cm") or 0.0) / 100.0 or cell
    out = []
    for n, (site, extent, here) in enumerate(scene.sites):
        share = 1.0 / len(scene.sites)
        x0, x1, y0, y1 = extent[:4]
        size = max(cell, max(x1 - x0, y1 - y0) / (STANDARD_PX // DSM_CELLS))
        job.progress(n * share, "measuring heights")
        z, source = _heights(scene, viewer, extent, size, here, job.check, job.log)
        # Heights far outside what the alignment saw are floaters (near the cameras, or under the ground): no
        # surface there. The margin is the one the site's box has.
        reach = max(2.0, 0.3 * float(scene.result.get("height", 0.0)))
        outside = (z < extent[4] - reach) | (z > extent[5] + reach)
        if outside.any():
            job.log(f"{int(outside.sum()):,} cells with heights outside the scene ({extent[4]:.1f} to "
                    f"{extent[5]:.1f}, give or take {reach:.1f}) left without a surface.")
            z = np.where(outside, np.nan, z)
        z, filled = fill_small_holes(z, int(settings.get("hole_cells", 64)))
        job.progress((n + 0.3) * share, "meshing the surface")
        tiles = [t for t in surface_tiles(z, x0, y1, size, tolerance, levels=SURFACE_LEVELS) if t.mesh.face_count]
        if not tiles:
            job.log(f"{site}: no surface to mesh")
            continue
        # Normals of the whole site, so that shading does not break at tile borders.
        # Where two triangles meet at a corner only (beside a hole), the vertex is split into one per fan.
        # The copies get node ids of their own (negative), so that welding the tiles keeps them apart.
        copies = 0
        for tile in tiles:
            tile.mesh, split = split_nonmanifold_vertices(tile.mesh)
            more = tile.mesh.vertex_count - len(tile.nodes)
            if more:
                tile.nodes = np.r_[tile.nodes, -1 - copies - np.arange(more)]
                copies += more
        whole = weld_tiles(tiles)
        whole_normals = vertex_normals(whole)
        _, first = np.unique(np.concatenate([t.nodes for t in tiles]), return_index=True)
        node_ids = np.sort(np.concatenate([t.nodes for t in tiles])[first])
        prefix = "mesh" if len(scene.sites) == 1 else f"mesh_{site}"
        texel = max(pixel, size / 4.0)
        report = check(whole)
        written, triangles, texture_px = [], 0, 0
        for k, tile in enumerate(tiles):
            job.check()
            job.progress((n + 0.4 + 0.6 * k / len(tiles)) * share, f"tile {k + 1} of {len(tiles)}")
            mesh = tile.mesh
            mesh.normals = whole_normals[np.searchsorted(node_ids, tile.nodes)]
            lo, hi = mesh.vertices[:, :2].min(axis=0) - size / 2, mesh.vertices[:, :2].max(axis=0) + size / 2
            box = (lo[0], hi[0], lo[1], hi[1], extent[4], extent[5])
            texture, px = _texture(scene, viewer, box, min(TEXTURE_PX, math.ceil(max(hi - lo) / texel)), job)
            h, w = texture.shape[:2]
            mesh.uv = np.c_[(mesh.vertices[:, 0] - lo[0]) / (w * px), 1.0 - (hi[1] - mesh.vertices[:, 1]) / (h * px)]
            mesh.texture = texture
            name = prefix if len(tiles) == 1 else f"{prefix}_r{tile.row}_c{tile.col}"
            files = _write(folder, name, mesh, scene, _formats(settings), _extras(scene, "surface"))
            written.append({"name": name, "files": files, "row": tile.row, "col": tile.col,
                            "triangles": mesh.face_count, "vertices": mesh.vertex_count, "texture_px": [w, h],
                            "box": _box(mesh)})
            triangles += mesh.face_count
            texture_px = max(texture_px, w, h)
        job.log(f"{prefix}: {triangles:,} triangles in {len(tiles)} tiles (a full grid: {2 * np.isfinite(z).sum():,}), "
                f"cells of {scene.size(size)}, within {scene.size(tolerance)} of them; {filled} small holes "
                f"filled; textures up to {texture_px:,} px; check: {'clean' if report.ok() else report.defects()}")
        out.append({"name": prefix, "site": site, "files": [f for t in written for f in t["files"]],
                    "tiles": written, "triangles": triangles, "vertices": whole.vertex_count, "cell": size,
                    "tolerance": tolerance, "holes_filled": filled,
                    "heights_from": source, "box": _box(whole), "check": _report(report)})
    return out


# ---- volume (#60, #61) ----

def model_origin(ply: Path) -> tuple[float, float, float]:
    """How far training moved the model from its scene (its ``.origin.json``); none when there is no sidecar."""
    from engine.backend.export import origin_sidecar
    try:
        return tuple(float(v) for v in json.loads(origin_sidecar(ply).read_text(encoding="utf-8"))["origin"])
    except (OSError, ValueError, KeyError):
        return (0.0, 0.0, 0.0)


def _training_views(scene_dir: Path, longest: int, origin=(0.0, 0.0, 0.0)):
    """The training cameras (world to view, focal, centre, size) at ``longest`` pixels on their longer side, in the
    model's frame: the scene's, moved by ``origin`` as training moved it (the model's ``.origin.json``)."""
    from engine.data.colmap import _parse_cameras_bin, _parse_images_bin, _view_matrix
    sparse = Path(scene_dir) / "sparse" / "0"
    cams = _parse_cameras_bin(sparse / "cameras.bin")
    out = []
    for rec in sorted(_parse_images_bin(sparse / "images.bin"), key=lambda r: r["name"]):
        cam = cams[rec["camera_id"]]
        s = min(1.0, longest / max(cam["width"], cam["height"]))
        w, h = max(1, round(cam["width"] * s)), max(1, round(cam["height"] * s))
        sx, sy = w / cam["width"], h / cam["height"]
        view = _view_matrix(rec["qw"], rec["qx"], rec["qy"], rec["qz"], rec["tx"], rec["ty"], rec["tz"])
        view[:3, 3] += view[:3, :3] @ np.asarray(origin, np.float64)
        out.append((rec["name"], view, cam["fx"] * sx, cam["fy"] * sy, cam["cx"] * sx, cam["cy"] * sy, w, h, sx))
    return out


def _volume(job: Job, scene: _Scene, viewer, device, folder: Path) -> list[dict]:
    from engine.backend.compute.gpu import CommandRecorder
    from engine.backend.compute.kernels import KernelLibrary
    from engine.data.colmap import _projection_matrix
    from engine.data.dataset import Camera
    from engine.mesh.check import check
    from engine.mesh.finish import FinishSettings, split_nonmanifold_vertices, vertex_normals
    from engine.mesh.tsdf import DepthView, Grid, TsdfFusion, fuse_volume, view_sees_box
    from engine.mesh.volume import BrickFinisher, color_vertices, decimate_seams, join_finished
    if not hasattr(viewer, "render_depth"):
        raise RuntimeError("the 3D mesh needs the model's depth, which this version cannot render yet")
    settings = scene.settings
    longest = int(settings.get("depth_px") or DEPTH_PX)
    cams = _training_views(Path(scene.result["scene"]), longest, model_origin(Path(job["source"])))
    lo = np.min([e[[0, 2, 4]] for e in (np.asarray(s[1]) for s in scene.sites)], axis=0)
    hi = np.max([e[[1, 3, 5]] for e in (np.asarray(s[1]) for s in scene.sites)], axis=0)
    diag = float(np.linalg.norm(hi - lo))
    # The voxel: what one to four depth pixels cover at the photos' usual distance, by the detail, unless given.
    # (``gsd`` is per pixel of the scene's cameras; a depth pixel is 1 / scale of them.)
    footprint = float(scene.result["gsd"]) / float(np.median([c[8] for c in cams]))
    voxel = float(settings.get("voxel_cm") or 0.0) / 100.0 if not scene.local else 0.0
    each = {"draft": 4.0, "standard": 2.0, "full": 1.0}.get(str(settings.get("detail", "standard")), 2.0)
    voxel = max(voxel or each * footprint, float(np.max(hi[:2] - lo[:2])) / MAX_VOXELS_ACROSS)
    grid = Grid.covering(lo, hi, voxel)
    views, temp = [], Path(job["temp"])
    temp.mkdir(parents=True, exist_ok=True)
    seeing = [c[:8] for c in cams if view_sees_box(DepthView(c[1], c[2], c[3], c[4], c[5], c[6], c[7], None), lo, hi)]
    if not seeing:
        raise RuntimeError("no training camera sees the model")
    pixels = sum(c[6] * c[7] for c in seeing)
    # Depth and colour of every camera on disk, read back brick by brick: they may not fit in RAM.
    store = {"depth": np.lib.format.open_memmap(temp / "mesh_depth.npy", "w+", np.float32, (pixels,)),
             "colour": np.lib.format.open_memmap(temp / "mesh_colour.npy", "w+", np.uint8, (pixels, 3))}
    depth_store, colour_store = store["depth"], store["colour"]
    offset, places = 0, []
    started = time.perf_counter()
    for k, (name, view, fx, fy, cx, cy, w, h) in enumerate(seeing):
        job.check()
        job.progress(0.3 * k / len(seeing), f"depth from camera {k + 1:,} of {len(seeing):,}")
        proj = _projection_matrix(fx, fy, cx, cy, w, h, z_near=1e-3 * diag, z_far=10.0 * diag + 1.0)
        cam = Camera(view_matrix=view.astype(np.float32), proj_matrix=proj, image_size=(int(w), int(h)))
        rgba, _expected, median = viewer.render_depth(cam, w, h, 0.0)
        depth_store[offset:offset + w * h] = np.nan_to_num(median, nan=0.0).astype(np.float32).ravel()
        rgb = np.clip(rgba[..., :3] / np.maximum(rgba[..., 3:4], 1e-4), 0.0, 1.0)
        colour_store[offset:offset + w * h] = (rgb * 255.0 + 0.5).astype(np.uint8).reshape(-1, 3)
        start = offset
        views.append(DepthView(view, fx, fy, cx, cy, w, h,
                               (lambda a=start, n=w * h, hh=h, ww=w: np.asarray(store["depth"][a:a + n]).reshape(hh, ww)),
                               name))
        places.append((start, w, h))
        offset += w * h
    render_s = time.perf_counter() - started
    depth_store.flush()
    colour_store.flush()
    job.log(f"depth from {len(views):,} cameras at {longest} px in {render_s:.0f} s; voxels of {scene.size(voxel)}, "
            f"grid {grid.hi - grid.lo} blocks")
    tolerance = float(settings.get("tolerance_cm") or 0.0) / 100.0 if not scene.local else 0.0
    finish_settings = FinishSettings(tolerance=tolerance or 0.5 * voxel, normals=False)
    finisher = BrickFinisher(finish_settings)
    fusion = TsdfFusion(CommandRecorder(viewer.runtime), KernelLibrary(device))
    bricks = grid.bricks(32)
    done = [0]

    def on_brick(raw) -> None:
        done[0] += 1
        job.progress(0.3 + 0.5 * min(1.0, done[0] / max(1, len(bricks))), f"fusing brick {done[0]:,}")
        finisher.add(raw)

    started = time.perf_counter()
    try:
        fuse_volume(fusion, grid, views, brick_blocks=32, on_brick=on_brick,
                    cancelled=lambda: (job.check(), False)[1])
        fuse_s = time.perf_counter() - started
        job.progress(0.8, "finishing the bricks")
        meshes = finisher.results(lambda: (job.check(), False)[1])
    finally:
        finisher.close()
        peak = fusion.peak_bytes
        fusion.release()
    joined = join_finished(meshes)
    job.progress(0.85, "the seams between bricks")
    mesh = decimate_seams(joined, finish_settings.tolerance)
    # Bricks cleaned apart may leave two fans meeting at one vertex of a side: split it there.
    mesh, _ = split_nonmanifold_vertices(mesh)
    if not mesh.face_count:
        raise RuntimeError("the depth of the model gave no surface")
    mesh.normals = vertex_normals(mesh)
    job.progress(0.9, "colours")
    def colours(i: int) -> np.ndarray:
        a, w, h = places[i]
        return np.asarray(store["colour"][a:a + w * h]).reshape(h, w, 3)

    mesh.colors = color_vertices(mesh, views, colours, lambda i, v=views: v[i].load_depth(), 2.0 * voxel)
    mesh.keys = None
    report = check(mesh)
    files = _write(folder, "mesh", mesh, scene, _formats(settings), _extras(scene, "volume"))
    raw = sum(rows[0]["faces"] for rows in finisher.logs if rows)
    job.log(f"mesh: {raw:,} triangles fused, {joined.face_count:,} after finishing the bricks, "
            f"{mesh.face_count:,} after the seams; {mesh.vertex_count:,} vertices from {len(bricks)} bricks "
            f"(fused in {fuse_s:.0f} s, card memory {peak / 2**20:.0f} MiB, finished in {finisher.workers} "
            f"processes); check: {'clean' if report.ok() else report.defects()}")
    count = len(views)
    del depth_store, colour_store, views
    store.clear()
    for name in ("mesh_depth.npy", "mesh_colour.npy"):
        (temp / name).unlink(missing_ok=True)
    return [{"name": "mesh", "files": files, "raw_triangles": raw, "triangles": mesh.face_count, "vertices": mesh.vertex_count,
             "voxel": voxel, "tolerance": finish_settings.tolerance, "views": count, "box": _box(mesh),
             "card_bytes": int(peak), "check": _report(report)}]


def mesh(job: Job) -> None:
    """The mesh of a model, by the method its settings choose."""
    started = time.perf_counter()
    scene = _Scene(job)
    method = str(scene.settings.get("method", "surface"))
    if scene.local:
        for key in ("tolerance_cm", "voxel_cm", "cell_cm"):
            if scene.settings.pop(key, 0):
                job.log("A size in cm needs GPS: the mesh sets it from the model instead.")
    viewer, device = _viewer(scene.data)
    folder = job.folder("model") / "mesh"
    folder.mkdir(parents=True, exist_ok=True)
    parts = (_volume(job, scene, viewer, device, folder) if method == "volume" else
             _surface(job, scene, viewer, folder))
    if not parts:
        raise RuntimeError("the model gave no mesh")
    index = {**_extras(scene, method), "meshes": parts,
             "files": [f for p in parts for f in p["files"]], "seconds": round(time.perf_counter() - started, 1)}
    (folder / "mesh.json").write_text(json.dumps(index, indent=1, default=float), encoding="utf-8")
    job.result(mesh=index["files"] + ["mesh.json"], mesh_seconds=index["seconds"])
