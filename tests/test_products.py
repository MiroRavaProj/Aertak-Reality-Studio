"""The orthophoto and the surface model of photos with GPS, and of photos without it."""
import json
import math

import numpy as np
import pytest
from PIL import Image

from aertak import maptiles
from aertak.maptiles import Raster, Tiles
from aertak.work import ortho as O
from aertak.work.job import Job
from engine.data.ply import write_snapshot_ply
from engine.survey import align as A
from engine.survey.frame import SiteFrame

NODATA = -9999.0
UTM = SiteFrame(32, False, (645000.0, 4950000.0, 100.0))


def _scene():
    """A field of 40 x 40 with a block 6 high to the east, seen from 30 above: (points, centres, rotations)."""
    x, y = (v.ravel() for v in np.meshgrid(np.arange(-20, 20, 0.2) + 0.1, np.arange(-20, 20, 0.2) + 0.1))
    z = np.where((x > 4) & (x < 10) & (np.abs(y) < 4), 6.0, 0.0)
    ex, ey = (v.ravel() for v in np.meshgrid(np.arange(-15, 16, 5.0), np.arange(-15, 16, 5.0)))
    rotations = []
    for a in np.linspace(0, 5, len(ex)):
        turn = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
        rotations.append(np.diag([1.0, -1.0, -1.0]) @ turn)
    return np.c_[x, y, z], np.c_[ex, ey, np.full(len(ex), 30.0)], np.array(rotations)


def _job(tmp_path, frame, points, centres, floaters=None, **settings) -> Job:
    """``floaters``: splats in the model only, not points the alignment saw."""
    align, model = tmp_path / "align", tmp_path / "model"
    (align / "_survey").mkdir(parents=True)
    model.mkdir()
    result = {"folders": [], "photos": len(centres), "used": len(centres), "pairs": 1, "sites": [{"label": "site 1"}],
              "zrange": [float(points[:, 2].min()) - 2, float(points[:, 2].max()) + 2], "gsd": 0.1,
              "height": float(np.median(centres[:, 2]) - np.median(points[:, 2])), "frame": frame.to_json()}
    (align / "survey.json").write_text(json.dumps(result))
    n = len(centres)
    np.savez(align / "_survey" / "cameras.npz", looks=centres[:, :2], dirs=np.tile([0, 0, -1.0], (n, 1)),
             site_of=np.zeros(n, int), eyes=centres)
    if floaters is not None:
        points = np.r_[points, floaters]
    m = len(points)
    write_snapshot_ply({"means": points, "rot_quats": np.tile([1.0, 0.0, 0.0, 0.0], (m, 1)),
                        "log_scales": np.full((m, 3), -2.0), "opacities": np.full(m, 0.9),
                        "color_logits": np.full((m, 3), 0.5)}, model / "model.ply")
    path = tmp_path / "job.json"
    path.write_text(json.dumps({"settings": settings, "alignment": str(align), "model": str(model),
                                "source": str(model / "model.ply"), "temp": str(tmp_path / "temp"), "photo_px": 1600}))
    return Job(path)


def _height(raster: Raster, x, y) -> float:
    """The middle height in a rectangle of the raster's own coordinates."""
    block = raster.window(int((x[0] - raster.x0) / raster.pixel), int((raster.y1 - y[1]) / raster.pixel),
                          int((x[1] - raster.x0) / raster.pixel), int((raster.y1 - y[0]) / raster.pixel))
    return float(np.median(block[block != NODATA]))


def _tags(path) -> dict:
    with Image.open(path) as image:
        return dict(image.tag_v2)


@pytest.fixture
def painted(monkeypatch):
    """Stands in for the GPU: every pixel half grey."""
    monkeypatch.setattr(O, "_renderer", lambda data, depth=False: lambda cam, w, h: np.full((h, w, 4), (0.5, 0.5, 0.5, 1.0)))


def _flat_at(height: float, hole=None, deep=None):
    """Stands in for the GPU's depth: a flat top at ``height`` (plan z) seen from each top-down camera,
    with no surface where ``hole(x, y)`` holds and one 200 under the ground where ``deep(x, y)`` holds."""
    def renderer(data, depth=False):
        assert depth

        def median(cam, w, h, origin):
            view = np.asarray(cam.view_matrix, np.float64)
            rotation, shift = view[:3, :3], view[:3, 3]
            eye = -rotation.T @ shift
            out = np.full((h, w), eye[2] - height)
            if hole is not None or deep is not None:
                # pixel centres in plan coordinates: the camera looks down, north up the image
                tan_y = 1.0 / float(np.asarray(cam.proj_matrix)[1, 1])
                half_h = (eye[2] - height) * tan_y
                cell = 2 * half_h / h
                x = eye[0] + (np.arange(w) + 0.5 - w / 2) * cell
                y = eye[1] - (np.arange(h) + 0.5 - h / 2) * cell
                gx, gy = np.meshgrid(x, y)
                if hole is not None:
                    out[hole(gx, gy)] = np.nan
                if deep is not None:
                    out[deep(gx, gy)] = eye[2] - height + 200.0
            return out
        return median
    return renderer


def test_with_gps_the_products_are_in_utm(tmp_path, painted):
    points, centres, _ = _scene()
    job = _job(tmp_path, UTM, points, centres, cell_cm=50.0)
    O.surface(job)
    job.settings = {"pixel_cm": 10.0}
    O.ortho(job)
    out = tmp_path / "model" / "ortho"
    dsm, picture = Raster(out / "orthophoto_dsm.tif"), Raster(out / "orthophoto.tif")
    assert dsm.epsg == picture.epsg == 32632 and (dsm.pixel, picture.pixel) == (0.5, 0.1)
    assert (picture.x0, picture.y1) == pytest.approx((645000.0 - 24.0, 4950000.0 + 24.0))
    assert _height(dsm, np.add((5, 9), 645000.0), np.add((-3, 3), 4950000.0)) == pytest.approx(106.0)
    assert "UTM zone 32N" in (out / "orthophoto.prj").read_text() and 270 not in _tags(out / "orthophoto.tif")
    about = Tiles().about([out / "orthophoto.tif"], tmp_path / "levels")
    assert about["georeferenced"] and 10 < about["bounds"][0] < 12 and "box" not in about
    assert json.loads((out / "ortho.json").read_text())["epsg"] == 32632


def test_without_gps_the_products_are_level_and_in_no_place(tmp_path, painted, capsys):
    points, centres, rotations = _scene()
    # What the matches alone give: the same scene tipped over, at another scale and place.
    a = math.radians(70)
    tip = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    points, centres, rotations = 0.3 * points @ tip.T + 4, 0.3 * centres @ tip.T + 4, rotations @ tip.T
    fit = A.level(centres, rotations, ground=points)
    points, centres = fit.apply(points), fit.apply(centres)
    job = _job(tmp_path, SiteFrame.unplaced(), points, centres, cell_cm=5.0)
    O.surface(job)
    job.settings = {"pixel_cm": 5.0}
    O.ortho(job)
    out = tmp_path / "model" / "ortho"
    dsm, picture = Raster(out / "orthophoto_dsm.tif"), Raster(out / "orthophoto.tif")
    cells = dsm.window(0, 0, dsm.width, dsm.height)
    heights = np.unique(cells[cells != NODATA].round(3))
    assert heights.tolist() == pytest.approx([0.0, 1.8])  # Two flat levels: nothing of the tilt is left.
    assert dsm.epsg == picture.epsg == 0 and not list(out.glob("*.prj"))
    assert picture.pixel == pytest.approx(0.15) and dsm.pixel == pytest.approx(0.6)  # 5 cm means nothing here
    for name in ("orthophoto.tif", "orthophoto_dsm.tif"):
        tags = _tags(out / name)
        assert 34735 not in tags and tags[270].startswith("Not georeferenced")
    assert json.loads((out / "ortho.json").read_text())["epsg"] is None
    said = capsys.readouterr().out
    assert "not georeferenced" in said and "skipped" not in said and " cm per pixel" not in said


def test_the_map_of_a_raster_in_no_place(tmp_path):
    from io import BytesIO

    from aertak.work.geotiff import GeoTiff
    picture = np.full((900, 1200, 4), (20, 60, 20, 255), np.uint8)
    picture[395:406, 795:806] = (255, 0, 0, 255)
    with GeoTiff(tmp_path / "o.tif", 1200, 900, 4, "u1", -60.0, 45.0, 0.1, None) as tif:
        tif.add(picture)
    tiles, path = Tiles(), [tmp_path / "o.tif"]
    about = tiles.about(path, tmp_path / "levels")
    assert about["georeferenced"] is False and "bounds" not in about
    west, north, east, south = about["box"]
    assert ((east - west) * about["width"], (south - north) * about["width"]) == pytest.approx((120.0, 90.0))
    x, y = 0.5 + 20.05 / maptiles.WORLD, 0.5 - 4.95 / maptiles.WORLD  # the red square, in the model's units
    for z in (about["maxzoom"], about["maxzoom"] - 1):
        at = x * 2 ** z, y * 2 ** z
        seen = np.asarray(Image.open(BytesIO(tiles.png(path, tmp_path / "levels", z, int(at[0]), int(at[1])))))
        red, _, _, alpha = seen[int(at[1] % 1 * 256), int(at[0] % 1 * 256)]
        assert red > 150 and alpha == 255


def test_a_mosaic_names_no_system_without_gps(tmp_path):
    from engine.survey import products as P
    (tmp_path / "a.tif").write_bytes(b"x")
    (tmp_path / "a.prj").write_text("old")
    tile = {"path": str(tmp_path / "a.tif"), "x0": 0.0, "y1": 0.0, "gsd": 1.0, "width": 4, "height": 4}
    assert "UTM zone 32N" in P.write_mosaic(tmp_path / "m.vrt", [tile], 32, False).read_text()
    assert "<SRS>" not in P.write_mosaic(tmp_path / "m.vrt", [tile], 0, False).read_text()
    assert P.write_prj(tmp_path / "a.tif", 0, False) is None and not (tmp_path / "a.prj").exists()


def test_a_scale_bar_without_gps_is_not_in_metres():
    from aertak.studio.flat import nice_length
    assert nice_length(130.0) == (100.0, "100 m")
    assert nice_length(130.0, True) == (100.0, "100 units")


def test_the_surface_model_is_from_the_splat_centres_by_default(tmp_path, painted, capsys):
    """#51: rendered heights were no closer to Metashape's on Charlie, so the centres stay the default."""
    points, centres, _ = _scene()
    O.surface(_job(tmp_path, UTM, points, centres, cell_cm=50.0))
    out = capsys.readouterr().out
    assert '"dsm_source": "centres"' in out and "from the splat centres" in out


def test_the_surface_model_can_be_rendered(tmp_path, monkeypatch, capsys):
    """#51: asked to, the DSM job takes its heights from the rendered depth: here a flat top 7.5 above the
    frame's origin, with a hole where nothing hides the ground (NODATA there, not a guess)."""
    points, centres, _ = _scene()
    monkeypatch.setattr(O, "_renderer", _flat_at(7.5, hole=lambda x, y: (x > 6) & (x < 8)))
    job = _job(tmp_path, UTM, points, centres, cell_cm=50.0, source="rendered")
    O.surface(job)
    dsm = Raster(tmp_path / "model" / "ortho" / "orthophoto_dsm.tif")
    cells = dsm.window(0, 0, dsm.width, dsm.height)
    oz = UTM.origin[2]
    assert np.unique(cells[cells != NODATA].round(3)).tolist() == pytest.approx([7.5 + oz])
    x = dsm.x0 + (np.arange(dsm.width) + 0.5) * dsm.pixel - UTM.origin[0]
    holes = (cells == NODATA).any(axis=0)
    assert holes[(x > 6.3) & (x < 7.7)].all() and not holes[(x < 5.7) | (x > 8.3)].any()
    out = capsys.readouterr().out
    assert '"dsm_source": "rendered"' in out and "cells of 50.0 cm, rendered" in out


def test_rendered_heights_far_under_the_ground_are_left_empty(tmp_path, monkeypatch, capsys):
    """0.5.16 wrote cells hundreds of metres under Charlie's ground, where the rendered model's median lay
    far behind the surface. Heights outside what the alignment saw, give or take the site box's margin,
    are no surface."""
    points, centres, _ = _scene()
    monkeypatch.setattr(O, "_renderer", _flat_at(7.5, deep=lambda x, y: (x > -8) & (x < -6)))
    O.surface(_job(tmp_path, UTM, points, centres, cell_cm=50.0, source="rendered"))
    dsm = Raster(tmp_path / "model" / "ortho" / "orthophoto_dsm.tif")
    cells = dsm.window(0, 0, dsm.width, dsm.height)
    assert np.unique(cells[cells != NODATA].round(3)).tolist() == pytest.approx([7.5 + UTM.origin[2]])
    x = dsm.x0 + (np.arange(dsm.width) + 0.5) * dsm.pixel - UTM.origin[0]
    holes = (cells == NODATA).all(axis=0)
    assert holes[(x > -7.7) & (x < -6.3)].all() and not (cells == NODATA).any(axis=0)[(x < -8.3) | (x > -5.7)].any()
    assert "outside the scene" in capsys.readouterr().out


def test_a_splat_centre_far_under_the_ground_leaves_its_cell_empty(tmp_path, painted):
    """The same rule for the default heights, from the splat centres: a lone floater 300 under the ground."""
    points, centres, _ = _scene()
    floater = np.array([[-21.05, 0.05, -300.0]])   # just west of the field, alone in its cell
    job = _job(tmp_path, UTM, points, centres, floaters=floater, cell_cm=50.0)
    O.surface(job)
    dsm = Raster(tmp_path / "model" / "ortho" / "orthophoto_dsm.tif")
    cells = dsm.window(0, 0, dsm.width, dsm.height)
    found = cells[cells != NODATA] - UTM.origin[2]
    assert found.min() > -1.0, found.min()


def test_only_rendered_heights_reserve_the_graphics_card():
    """The queue asks each tool for its memory with the step's settings: the surface model from splat
    centres needs no graphics card, rendered heights reserve what the orthophoto does."""
    from aertak.tools import tool
    assert tool("dsm").gpu_gb({}) == 0.0 and tool("dsm").gpu_gb({"source": "centres"}) == 0.0
    assert tool("dsm").gpu_gb({"source": "rendered"}) == tool("ortho").gpu_gb({}) > 0.0
