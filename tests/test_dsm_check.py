"""scripts/dsm_check.py reads Aertak's own DSM GeoTIFFs and measures them against reference points (#51)."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from aertak.work.geotiff import GeoTiff
from engine.frontend.viewer import exports as X

ROOT = Path(__file__).resolve().parents[1]


def _script():
    spec = importlib.util.spec_from_file_location("dsm_check", ROOT / "scripts" / "dsm_check.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_dsm_is_read_back_and_measured_against_points(tmp_path) -> None:
    check = _script()
    rng = np.random.default_rng(0)
    width, height, cell, x0, y1 = 700, 600, 0.5, 1000.0, 2000.0  # more than one 512 tile each way
    dem = rng.uniform(10, 20, (height, width)).astype(np.float32)
    dem[:, :70] = X.NODATA                      # a tenth without a height
    path = tmp_path / "site_dsm.tif"
    with GeoTiff(path, width, height, 1, "f4", x0, y1, cell, 32632, X.NODATA) as tif:
        tif.add(dem)
    X.world_file(path, x0, y1, cell)
    assert np.array_equal(check.read_tif(path), dem)
    col, row = rng.integers(0, width, 5000), rng.integers(0, height, 5000)
    x, y = x0 + (col + 0.5) * cell, y1 - (row + 0.5) * cell
    z = dem[row, col] - 0.25 + rng.normal(0, 0.01, 5000)  # the model 0.25 high, 1 cm of noise
    (tmp_path / "points3D.txt").write_text("# header\n" + "".join(
        f"{k} {a} {b} {c} 0 0 0 0\n" for k, (a, b, c) in enumerate(zip(x, y, z))))
    r = check.check(path, tmp_path)
    assert r["points_inside"] == 5000 and r["cells_with_height"] == pytest.approx(0.9)
    assert r["reference_cells_with_height"] == pytest.approx(0.9, abs=0.02)
    assert r["shift"] == pytest.approx(0.25, abs=0.002) and r["dh_median"] < 0.01 and r["dh_p90"] < 0.02
