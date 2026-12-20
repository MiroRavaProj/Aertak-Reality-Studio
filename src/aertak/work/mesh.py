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
from aertak.work.ortho import DSM_CELLS, LOCAL_NOTE, RENDER_SAMPLES, STANDARD_PX, _pixel, _row, _Scene, outside_scene

TEXTURE_PX = 4096          # the longest side of the texture of one surface tile
SURFACE_LEVELS = 10        # a surface tile is at most 2^10 cells across
DEPTH_PX = 960             # the longest side of the depth rendered from each training camera
MAX_VOXELS_ACROSS = 16384  # the volume's grid at most this many voxels across (x or y)
FORMATS = ("glb", "obj", "ply")        # "all"; STL only when chosen (no colour, and large)
PAGE_PX = {"draft": 2048, "standard": 4096, "full": 8192}   # the texture of one volume tile, at most
BAKE_SHRINK = {"draft": 2.5, "standard": 1.5, "full": 1.0}   # the bake's renders: the scene's photos shrunk so
MAX_BAKE_PX = 4096                                           # (texels as the orthophoto's pixels), at most this
MAX_TILE_FACES = 1_000_000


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
    formats = FORMATS if chosen == "all" else (chosen,)
    if _absolute(settings) and "glb" in formats:
        formats = tuple(f for f in formats if f != "glb") or ("obj",)    # GLB holds float32 only: never absolute
    return formats


def _absolute(settings: dict) -> bool:
    return str(settings.get("coordinates", "relative")) == "absolute"


def _write(folder: Path, name: str, mesh, scene: _Scene, formats, extras: dict, double_sided: bool = False
           ) -> list[str]:
    """One tile's files, the coordinate system beside them (only with GPS), and the site origin beside them
    (for files relative to it, as the splat model's)."""
    from engine.backend.export import origin_sidecar
    from engine.mesh.files import write_glb, write_obj, write_ply, write_stl
    from engine.survey import products as P
    offset = np.asarray(scene.frame.origin, np.float64) if extras.get("coordinates") == "absolute" else None
    comment = f"{extras['note']}\nPositions {extras['positions']}."
    files = []
    if "glb" in formats:
        files.append(write_glb(folder / f"{name}.glb", mesh, extras, double_sided).name)
    if "obj" in formats:
        files += [p.name for p in write_obj(folder / f"{name}.obj", mesh, offset, comment)]
    if "ply" in formats:
        files.append(write_ply(folder / f"{name}.ply", mesh, offset).name)
    if "stl" in formats:
        files.append(write_stl(folder / f"{name}.stl", mesh).name)
    prj = P.write_prj(folder / f"{name}.mesh", scene.frame.zone, scene.frame.south)
    if prj is not None:
        files.append(prj.name)
    sidecar = origin_sidecar(folder / f"{name}.mesh")
    if offset is None and not scene.local and any(scene.frame.origin):
        sidecar.write_text(json.dumps({"origin": [float(v) for v in scene.frame.origin],
                                       "note": "add to every position to georeference"}), encoding="utf-8")
        files.append(sidecar.name)
    else:
        sidecar.unlink(missing_ok=True)
    return files


def _extras(scene: _Scene, method: str) -> dict:
    """What the files and mesh.json say about where the mesh lies."""
    absolute = _absolute(scene.settings) and not scene.local
    out = {"method": method, "origin": [float(v) for v in scene.frame.origin],
           "axes": "east, north, up (glTF: east, up, south)",
           "coordinates": "absolute" if absolute else "relative",
           "vertical": "heights as the photos' GPS gives them, the same as the surface model's; not converted"}
    if scene.local:
        out.update(units="model units", epsg=None, note=LOCAL_NOTE, vertical=None,
                   positions="in the model's own frame")
    elif absolute:
        out.update(units="metres", epsg=scene.epsg, positions="absolute (UTM) in OBJ and PLY; relative to the "
                   "origin in STL", note="OBJ and PLY hold UTM coordinates in the EPSG given.")
    else:
        out.update(units="metres", epsg=scene.epsg, positions="relative to the origin",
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
        z = np.where(outside_scene(z, scene, extent, job.log), np.nan, z)     # the surface model's rule
        z, filled = fill_small_holes(z, int(settings.get("hole_cells", 64)))
        job.progress((n + 0.3) * share, "meshing the surface")
        most = int(float(settings.get("max_triangles") or 0.0) * 1e6)
        while True:
            tiles = [t for t in surface_tiles(z, x0, y1, size, tolerance, levels=SURFACE_LEVELS) if t.mesh.face_count]
            if not most or sum(t.mesh.face_count for t in tiles) <= most or tolerance > 1e3 * size:
                break
            tolerance *= 1.5        # within the most triangles asked for: a looser fit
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
        colour = str(settings.get("colour", "texture"))
        report = check(whole)
        written, triangles, texture_px = [], 0, 0
        for k, tile in enumerate(tiles):
            job.check()
            job.progress((n + 0.4 + 0.6 * k / len(tiles)) * share, f"tile {k + 1} of {len(tiles)}")
            mesh = tile.mesh
            mesh.normals = whole_normals[np.searchsorted(node_ids, tile.nodes)]
            lo, hi = mesh.vertices[:, :2].min(axis=0) - size / 2, mesh.vertices[:, :2].max(axis=0) + size / 2
            box = (lo[0], hi[0], lo[1], hi[1], extent[4], extent[5])
            w = h = 0
            if colour in ("texture", "vertex"):
                texture, px = _texture(scene, viewer, box, min(TEXTURE_PX, math.ceil(max(hi - lo) / texel)), job)
                h, w = texture.shape[:2]
                mesh.uv = np.c_[(mesh.vertices[:, 0] - lo[0]) / (w * px),
                                1.0 - (hi[1] - mesh.vertices[:, 1]) / (h * px)]
                mesh.texture = texture
            if colour == "vertex":          # the orthophoto's colour under each vertex
                mesh.colors = texture[np.clip(((1.0 - mesh.uv[:, 1]) * h).astype(int), 0, h - 1),
                                      np.clip((mesh.uv[:, 0] * w).astype(int), 0, w - 1)]
                mesh.uv = mesh.texture = None
            name = prefix if len(tiles) == 1 else f"{prefix}_r{tile.row}_c{tile.col}"
            files = _write(folder, name, mesh, scene, _formats(settings), _extras(scene, "surface"), True)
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


def _render_views(viewer, cams, temp: Path, stem: str, diag: float, job: Job, share: tuple[float, float]):
    """The model's colour and depth from each camera, on disk (they may not fit in RAM), as views that read them
    back when asked; and where each view's depth starts in the depth file."""
    from engine.data.colmap import _projection_matrix
    from engine.data.dataset import Camera
    from engine.mesh.bake import ColourView
    pixels = sum(c[6] * c[7] for c in cams)
    depth_file, colour_file = temp / f"{stem}_depth.npy", temp / f"{stem}_colour.npy"
    depth = np.lib.format.open_memmap(depth_file, "w+", np.float32, (max(pixels, 1),))
    colour = np.lib.format.open_memmap(colour_file, "w+", np.uint8, (max(pixels, 1), 3))
    views, offsets, offset = [], [], 0
    for k, (name, view, fx, fy, cx, cy, w, h) in enumerate(cams):
        job.check()
        job.progress(share[0] + share[1] * k / len(cams), f"the model from camera {k + 1:,} of {len(cams):,}")
        proj = _projection_matrix(fx, fy, cx, cy, w, h, z_near=1e-3 * diag, z_far=10.0 * diag + 1.0)
        cam = Camera(view_matrix=view.astype(np.float32), proj_matrix=proj, image_size=(int(w), int(h)))
        rgba, _expected, median = viewer.render_depth(cam, w, h, 0.0)
        depth[offset:offset + w * h] = np.nan_to_num(median, nan=0.0).astype(np.float32).ravel()
        rgb = np.clip(rgba[..., :3] / np.maximum(rgba[..., 3:4], 1e-4), 0.0, 1.0)
        colour[offset:offset + w * h] = (rgb * 255.0 + 0.5).astype(np.uint8).reshape(-1, 3)
        a, n = offset, w * h
        views.append(ColourView(view, fx, fy, cx, cy, w, h,
                                (lambda a=a, n=n, h=h, w=w: np.asarray(np.load(depth_file, mmap_mode="r")[a:a + n])
                                 .reshape(h, w)), name,
                                colour=(lambda a=a, n=n, h=h, w=w: np.asarray(
                                    np.load(colour_file, mmap_mode="r")[a:a + n]).reshape(h, w, 3))))
        offsets.append(offset)
        offset += n
    depth.flush()
    colour.flush()
    del depth, colour
    return views, offsets, (depth_file, colour_file)


def _volume_tiles(mesh, texel: np.ndarray, max_faces: int, page_px: int) -> list[tuple[int, int, np.ndarray]]:
    """The faces of each tile: square cells across x and y, halved until each holds at most ``max_faces`` faces
    and texels for about half a page. (row from the north, column from the west, face ids)."""
    centre = mesh.vertices[mesh.faces].mean(axis=1)
    need = mesh.face_areas() / np.maximum(texel, 1e-12) ** 2
    lo, hi = centre[:, :2].min(axis=0), centre[:, :2].max(axis=0)
    side = float(np.max(hi - lo)) + 1e-9
    while True:
        col = np.floor((centre[:, 0] - lo[0]) / side).astype(np.int64)
        row = np.floor((hi[1] - centre[:, 1]) / side).astype(np.int64)
        key = row * (col.max() + 1) + col
        faces = np.bincount(key)
        texels = np.bincount(key, need)
        if (faces.max() <= max_faces and texels.max() <= 0.5 * page_px ** 2) or side < 1e-6 * (float(np.max(hi - lo)) + 1):
            break
        side /= 2
    order = np.argsort(key, kind="stable")
    cuts = np.flatnonzero(np.diff(key[order])) + 1
    return [(int(row[g[0]]), int(col[g[0]]), g) for g in np.split(order, cuts)]


def _volume(job: Job, scene: _Scene, viewer, device, folder: Path) -> list[dict]:
    from engine.backend.compute.gpu import CommandRecorder
    from engine.backend.compute.kernels import KernelLibrary
    from engine.mesh.bake import Baker
    from engine.mesh.check import check
    from engine.mesh.finish import FinishSettings, decimate, split_nonmanifold_vertices, vertex_normals
    from engine.mesh.tsdf import DepthView, Grid, TsdfFusion, fuse_volume, view_sees_box
    from engine.mesh.volume import BrickFinisher, Sight, decimate_seams, join_finished
    if not hasattr(viewer, "render_depth"):
        raise RuntimeError("the 3D mesh needs the model's depth, which this version cannot render yet")
    settings = scene.settings
    detail = str(settings.get("detail", "standard"))
    colour = str(settings.get("colour", "texture"))
    longest = int(settings.get("depth_px") or DEPTH_PX)
    origin = model_origin(Path(job["source"]))
    cams = _training_views(Path(scene.result["scene"]), longest, origin)
    lo = np.min([e[[0, 2, 4]] for e in (np.asarray(s[1]) for s in scene.sites)], axis=0)
    hi = np.max([e[[1, 3, 5]] for e in (np.asarray(s[1]) for s in scene.sites)], axis=0)
    diag = float(np.linalg.norm(hi - lo))
    # The voxel: what one to four depth pixels cover at the photos' usual distance, by the detail, unless given.
    # (``gsd`` is per pixel of the scene's cameras; a depth pixel is 1 / scale of them.)
    footprint = float(scene.result["gsd"]) / float(np.median([c[8] for c in cams]))
    voxel = float(settings.get("voxel_cm") or 0.0) / 100.0 if not scene.local else 0.0
    each = {"draft": 4.0, "standard": 2.0, "full": 1.0}.get(detail, 2.0)
    voxel = max(voxel or each * footprint, float(np.max(hi[:2] - lo[:2])) / MAX_VOXELS_ACROSS)
    grid = Grid.covering(lo, hi, voxel)
    temp = Path(job["temp"])
    temp.mkdir(parents=True, exist_ok=True)
    seeing = [c[:8] for c in cams if view_sees_box(DepthView(c[1], c[2], c[3], c[4], c[5], c[6], c[7], None), lo, hi)]
    if not seeing:
        raise RuntimeError("no training camera sees the model")
    started = time.perf_counter()
    views, offsets, stores = _render_views(viewer, seeing, temp, "mesh", diag, job, (0.0, 0.25))
    render_s = time.perf_counter() - started
    job.log(f"depth from {len(views):,} cameras at {longest} px in {render_s:.0f} s; voxels of {scene.size(voxel)}, "
            f"grid {grid.hi - grid.lo} blocks")
    tolerance = float(settings.get("tolerance_cm") or 0.0) / 100.0 if not scene.local else 0.0
    # The tolerance holds at the usual footprint; where the sharpest view saw a vertex more coarsely it may move
    # further (and less far where it was seen closer), unless a tolerance is given.
    finish_settings = FinishSettings(tolerance=tolerance or 0.5 * voxel, footprint=0.0 if tolerance else footprint,
                                     normals=False)
    sight = Sight([(v.world_to_view, v.fx, v.fy, v.cx, v.cy, v.width, v.height) for v in views], offsets,
                  str(stores[0]), 2.0 * voxel)
    finisher = BrickFinisher(finish_settings, sight=sight if finish_settings.footprint else None)
    fusion = TsdfFusion(CommandRecorder(viewer.runtime), KernelLibrary(device))
    bricks = grid.bricks(32)
    done = [0]

    def on_brick(raw) -> None:
        done[0] += 1
        job.progress(0.25 + 0.4 * min(1.0, done[0] / max(1, len(bricks))), f"fusing brick {done[0]:,}")
        finisher.add(raw)

    started = time.perf_counter()
    try:
        fuse_volume(fusion, grid, views, brick_blocks=32, on_brick=on_brick,
                    cancelled=lambda: (job.check(), False)[1])
        fuse_s = time.perf_counter() - started
        job.progress(0.65, "finishing the bricks")
        meshes = finisher.results(lambda: (job.check(), False)[1])
    finally:
        finisher.close()
        peak = fusion.peak_bytes
        fusion.release()
    joined = join_finished(meshes)
    job.progress(0.7, "the seams between bricks")
    mesh = decimate_seams(joined, finish_settings.tolerances(joined))
    # Bricks cleaned apart may leave two fans meeting at one vertex of a side: split it there.
    mesh, _ = split_nonmanifold_vertices(mesh)
    most = int(float(settings.get("max_triangles") or 0.0) * 1e6)
    if most and mesh.face_count > most:
        mesh = decimate(mesh, finish_settings.tolerances(mesh), max_triangles=most)
        mesh, _ = split_nonmanifold_vertices(mesh)
    if not mesh.face_count:
        raise RuntimeError("the depth of the model gave no surface")
    mesh.normals = vertex_normals(mesh)
    mesh.keys = mesh.locked = None
    raw = sum(rows[0]["faces"] for rows in finisher.logs if rows)
    report = check(mesh)
    job.log(f"mesh: {raw:,} triangles fused, {joined.face_count:,} after finishing the bricks, "
            f"{mesh.face_count:,} after the seams; {mesh.vertex_count:,} vertices from {len(bricks)} bricks "
            f"(fused in {fuse_s:.0f} s, card memory {peak / 2**20:.0f} MiB, finished in {finisher.workers} "
            f"processes); check: {'clean' if report.ok() else report.defects()}")
    baker = Baker(CommandRecorder(viewer.runtime), KernelLibrary(device), near=2.0 * voxel)
    stats = {"name": "mesh", "raw_triangles": raw, "triangles": mesh.face_count, "vertices": mesh.vertex_count,
             "voxel": voxel, "tolerance": finish_settings.tolerance, "views": len(views), "box": _box(mesh),
             "card_bytes": int(peak), "check": _report(report), "colour": colour}
    try:
        if colour == "vertex":
            job.progress(0.8, "colours")
            mesh.colors, seen = baker.bake(mesh.vertices, mesh.normals, views, lambda: (job.check(), False)[1])
            mesh.colors[~seen] = 128
            tiles = [(0, 0, mesh)]
        elif colour == "texture":
            tiles = _textures(job, scene, viewer, baker, mesh, seeing, origin, diag, detail, temp, footprint)
            stats["texture_px"] = max(max(t[2].texture.shape[:2]) for t in tiles)
        else:
            tiles = [(0, 0, mesh)]
    finally:
        baker.release()
        del views
        for path in stores:
            path.unlink(missing_ok=True)
    written = []
    for row, col, part in tiles:
        name = "mesh" if len(tiles) == 1 else f"mesh_r{row}_c{col}"
        files = _write(folder, name, part, scene, _formats(settings), _extras(scene, "volume"))
        written.append({"name": name, "files": files, "row": row, "col": col, "triangles": part.face_count,
                        "vertices": part.vertex_count, "box": _box(part)})
    return [{**stats, "files": [f for t in written for f in t["files"]], "tiles": written}]


def _textures(job: Job, scene: _Scene, viewer, baker, mesh, seeing, origin, diag: float, detail: str, temp: Path,
              footprint: float) -> list:
    """The mesh in tiles, each with its atlas baked from the model rendered at the texture's resolution."""
    from engine.mesh.atlas import build_atlas, dilate, texels
    from engine.mesh.mesh import Mesh
    scene_longest = max(max(c[6], c[7]) for c in _training_views(Path(scene.result["scene"]), 1 << 30, origin))
    longest = int(min(MAX_BAKE_PX, round(scene_longest / BAKE_SHRINK.get(detail, 1.5))))
    names = {c[0] for c in seeing}
    cams = [c[:8] for c in _training_views(Path(scene.result["scene"]), longest, origin) if c[0] in names]
    started = time.perf_counter()
    views, _, stores = _render_views(viewer, cams, temp, "mesh_bake", diag, job, (0.75, 0.1))
    render_s = time.perf_counter() - started
    try:
        # A texel: one pixel of those renders, seen by the sharpest view (within 0.5 to 4 times the usual one).
        scale = longest / float(np.median([max(c[6], c[7]) for c in _training_views(Path(scene.result["scene"]),
                                                                                     DEPTH_PX, origin)]))
        usual = footprint / scale
        corner = np.where(np.isfinite(mesh.footprint), mesh.footprint, np.nan) / scale \
            if mesh.footprint is not None else np.full(mesh.vertex_count, usual)
        seen = np.isfinite(corner[mesh.faces])                    # faces no view saw take the usual texel
        texel = np.where(seen, corner[mesh.faces], 0.0).sum(axis=1) / np.maximum(seen.sum(axis=1), 1)
        texel = np.clip(np.where(seen.any(axis=1), texel, usual), 0.5 * usual, 4.0 * usual)
        page = PAGE_PX.get(detail, 4096)
        groups = _volume_tiles(mesh, texel, MAX_TILE_FACES, page)
        out, pages = [], []
        started = time.perf_counter()
        for k, (row, col, faces) in enumerate(groups):
            job.check()
            job.progress(0.85 + 0.15 * k / len(groups), f"texture {k + 1} of {len(groups)}")
            used = np.unique(mesh.faces[faces])
            part: Mesh = mesh.take_vertices(used, faces=mesh.faces[faces])
            atlas = build_atlas(part, texel[faces], page)
            pages.append(f"{atlas.width}x{atlas.height} ({atlas.charts:,} charts"
                         + (f", texels {atlas.scale:.2f}x coarser)" if atlas.scale > 1 else ")"))
            ids, points, normals = [], [], []
            for i, p, n in texels(atlas):
                ids.append(i)
                points.append(p.astype(np.float32))
                normals.append(n.astype(np.float32))
            ids = np.concatenate(ids) if ids else np.zeros(0, np.int64)
            image = np.zeros((atlas.height * atlas.width, 3), np.uint8)
            covered = np.zeros(atlas.height * atlas.width, bool)
            if len(ids):
                rgb, seen = baker.bake(np.concatenate(points), np.concatenate(normals), views,
                                       lambda: (job.check(), False)[1])
                image[ids[seen]] = rgb[seen]
                covered[ids[seen]] = True
            atlas.mesh.texture = dilate(image.reshape(atlas.height, atlas.width, 3),
                                        covered.reshape(atlas.height, atlas.width))
            atlas.mesh.footprint = None
            out.append((row, col, atlas.mesh))
        job.log(f"textures: {len(out)} tiles, the model rendered from {len(views):,} cameras at {longest} px in "
                f"{render_s:.0f} s, baked in {time.perf_counter() - started:.0f} s (card memory "
                f"{baker.peak_bytes / 2**20:.0f} MiB); pages {', '.join(pages)}")
        return out
    finally:
        del views
        for path in stores:
            path.unlink(missing_ok=True)


def mesh(job: Job) -> None:
    """The mesh of a model, by the method its settings choose."""
    started = time.perf_counter()
    scene = _Scene(job)
    method = str(scene.settings.get("method", "surface"))
    if scene.local:
        for key in ("tolerance_cm", "voxel_cm", "cell_cm"):
            if scene.settings.pop(key, 0):
                job.log("A size in cm needs GPS: the mesh sets it from the model instead.")
        if _absolute(scene.settings):
            scene.settings["coordinates"] = "relative"
            job.log("Absolute coordinates need GPS: the mesh is written in the model's own frame.")
    viewer, device = _viewer(scene.data)
    folder = job.folder("model") / "mesh"
    folder.mkdir(parents=True, exist_ok=True)
    parts = (_volume(job, scene, viewer, device, folder) if method == "volume" else
             _surface(job, scene, viewer, folder))
    if not parts:
        raise RuntimeError("the model gave no mesh")
    if not scene.local:      # every box also in UTM, so a tile can be found without reading it
        o = np.asarray(scene.frame.origin, np.float64)
        for item in parts + [t for p in parts for t in p.get("tiles", [])]:
            item["box_utm"] = [[float(v) for v in np.asarray(c) + o] for c in item["box"]]
    index = {"version": 2, **_extras(scene, method), "meshes": parts, "settings": dict(scene.settings),
             "files": [f for p in parts for f in p["files"]], "seconds": round(time.perf_counter() - started, 1)}
    (folder / "mesh.json").write_text(json.dumps(index, indent=1, default=float), encoding="utf-8")
    job.result(mesh=index["files"] + ["mesh.json"], mesh_seconds=index["seconds"])
