"""Check a surface model (DSM) against reference heights (#51).

    python scripts/dsm_check.py DSM.tif REFERENCE [--json FILE]

DSM.tif is a surface model as Aertak writes it (float32 GeoTIFF, NODATA -9999, with its .tfw beside it).
REFERENCE is a COLMAP points3D.txt or .bin, or a folder holding one, in the same coordinates as the DSM:
for Charlie, the tie points of the reference alignment (``reference/metashape/sparse`` of the baseline
set, in UTM 32N metres). Each point lands in a cell; points whose cell has a height give Δh = DSM - z.

It reports the share of those cells that have a height, the median Δh (a shift of the whole model: the
two georeferences need not agree to the centimetre) and |Δh| after that shift, as median and 90th
percentile. Tie points sit on what the photos see from above, so a DSM that follows the visible top is
close to them and one that averages roofs with streets, or keeps haze, is not.
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
import zlib
from pathlib import Path

import numpy as np

NODATA = -9999.0


def read_tif(path: Path) -> np.ndarray:
    """A one-band float32 tiled GeoTIFF as Aertak writes it (classic TIFF, deflate)."""
    data = Path(path).read_bytes()
    if data[:4] != b"II*\0":
        raise SystemExit(f"{path}: not a little-endian classic TIFF")
    (ifd,) = struct.unpack_from("<I", data, 4)
    (count,) = struct.unpack_from("<H", data, ifd)
    sizes = {1: 1, 2: 1, 3: 2, 4: 4, 12: 8, 16: 8}
    codes = {1: "B", 2: "s", 3: "H", 4: "I", 12: "d", 16: "Q"}
    tags = {}
    for k in range(count):
        tag, kind, n = struct.unpack_from("<HHI", data, ifd + 2 + 12 * k)
        size = sizes[kind] * n
        at = ifd + 2 + 12 * k + 8 if size <= 4 else struct.unpack_from("<I", data, ifd + 2 + 12 * k + 8)[0]
        tags[tag] = (data[at:at + size] if kind == 2 else struct.unpack_from(f"<{n}{codes[kind]}", data, at))
    width, height, tile = tags[256][0], tags[257][0], tags[322][0]
    if tags[258][0] != 32 or tags[339][0] != 3 or tags[259][0] != 8:
        raise SystemExit(f"{path}: expected float32, deflate")
    out = np.empty((height, width), np.float32)
    across = -(-width // tile)
    for k, (at, size) in enumerate(zip(tags[324], tags[325])):
        y, x = divmod(k, across)
        cell = np.frombuffer(zlib.decompress(data[at:at + size]), np.float32).reshape(tile, tile)
        h, w = min(tile, height - y * tile), min(tile, width - x * tile)
        out[y * tile:y * tile + h, x * tile:x * tile + w] = cell[:h, :w]
    return out


def read_world(path: Path) -> tuple[float, float, float]:
    """(pixel size, x of the upper-left corner, y of the upper-left corner) from the .tfw."""
    a, _, _, e, c, f = (float(v) for v in path.with_suffix(".tfw").read_text().split())
    if abs(a + e) > 1e-9 * abs(a):
        raise SystemExit(f"{path}: cells are not square")
    return a, c - a / 2, f - e / 2


def read_points(path: Path) -> np.ndarray:
    path = Path(path)
    if path.is_dir():
        for sub in ("", "sparse/0", "0"):
            for name in ("points3D.txt", "points3D.bin"):
                if (path / sub / name).is_file():
                    return read_points(path / sub / name)
        raise SystemExit(f"no points3D in {path}")
    if path.suffix == ".bin":
        data = path.read_bytes()
        (n,) = struct.unpack_from("<Q", data, 0)
        at, xyz = 8, np.empty((n, 3))
        for k in range(n):
            xyz[k] = struct.unpack_from("<3d", data, at + 8)
            (track,) = struct.unpack_from("<Q", data, at + 43)
            at += 51 + 8 * track
        return xyz
    rows = [line.split()[1:4] for line in path.read_text().splitlines() if line and not line.startswith("#")]
    return np.array(rows, float)


def check(dsm_path: Path, reference: Path) -> dict:
    dem = read_tif(dsm_path)
    size, x0, y1 = read_world(dsm_path)
    pts = read_points(reference)
    col = np.floor((pts[:, 0] - x0) / size).astype(np.int64)
    row = np.floor((y1 - pts[:, 1]) / size).astype(np.int64)
    inside = (col >= 0) & (col < dem.shape[1]) & (row >= 0) & (row < dem.shape[0])
    col, row, z = col[inside], row[inside], pts[inside, 2]
    cells = np.unique(row * dem.shape[1] + col)
    have = dem.reshape(-1)[cells] != NODATA
    h = dem[row, col].astype(np.float64)
    ok = h != NODATA
    dh = h[ok] - z[ok]
    shift = float(np.median(dh)) if len(dh) else float("nan")
    rest = np.abs(dh - shift)
    return {"dsm": str(dsm_path), "cell": size, "cells": int(dem.size),
            "cells_with_height": float(np.mean(dem != NODATA)),
            "points": int(len(pts)), "points_inside": int(inside.sum()),
            "reference_cells": int(len(cells)), "reference_cells_with_height": float(np.mean(have)),
            "shift": shift, "dh_median": float(np.median(rest)) if len(rest) else float("nan"),
            "dh_p90": float(np.percentile(rest, 90)) if len(rest) else float("nan"),
            "dh_over_1m": float(np.mean(rest > 1.0)) if len(rest) else float("nan")}


def show(r: dict) -> str:
    return (f"{Path(r['dsm']).name}: {r['cell']:.3f} per cell, {r['cells_with_height']:.1%} of cells have a height\n"
            f"  reference: {r['points_inside']:,} of {r['points']:,} points inside, in {r['reference_cells']:,} cells, "
            f"{r['reference_cells_with_height']:.1%} of them with a height\n"
            f"  shift {r['shift']:+.3f}; |dh| after it: median {r['dh_median']:.3f}, 90th percentile "
            f"{r['dh_p90']:.3f}, over 1: {r['dh_over_1m']:.1%}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dsm", type=Path)
    ap.add_argument("reference", type=Path)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    result = check(a.dsm, a.reference)
    print(show(result))
    if a.json:
        a.json.write_text(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
