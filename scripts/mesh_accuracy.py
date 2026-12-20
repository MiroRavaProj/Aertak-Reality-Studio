"""How close a mesh is to a reference surface (#65): the yardstick for choosing between mesh methods and presets.

    python scripts/mesh_accuracy.py MESH_FOLDER ALIGNMENT REFERENCE [--dense CLOUD.ply] [--json FILE]

MESH_FOLDER holds the mesh step's mesh.json and the PLY of each tile (relative coordinates, the alignment's frame).
ALIGNMENT is the COLMAP model the mesh was made in (the alignment's folder will do); REFERENCE is another
program's COLMAP model of the same photos, with its points (Charlie's: reference/metashape in the baseline).
The two frames are fitted by a similarity from the cameras, as in baseline.py, and the reference's points moved
into the mesh's frame.

Accuracy: the distance from each reference point to the nearest triangle, and the share within 5 and 10 cm (in the
alignment's units: metres with GPS). Tie points are sparse but independent and sharp; points far from the mesh
are holes or the parts the mesh leaves out (the reference sees what the model never trained on).
With ``--dense`` (a dense cloud from an independent program, in the reference's frame), also precision: the share
of points sampled on the mesh within the threshold of the cloud; and the F-score of both."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from baseline import model_folder, read_poses  # noqa: E402
from engine.data.colmap import _parse_points3d, _parse_points3d_bin  # noqa: E402
from engine.mesh.files import read_ply  # noqa: E402
from engine.mesh.mesh import Mesh, concatenate  # noqa: E402
from engine.survey.align import umeyama  # noqa: E402

THRESHOLDS = (0.05, 0.10)
NEAREST = 16       # faces whose centres are nearest to a point; the nearest triangle is among them


def read_mesh(folder: Path) -> Mesh:
    index = json.loads((folder / "mesh.json").read_text(encoding="utf-8"))
    if index.get("coordinates", "relative") != "relative":
        raise SystemExit("the mesh was written in absolute coordinates: make it again with relative ones")
    tiles = [read_ply(folder / name) for name in index["files"] if name.lower().endswith(".ply")]
    if not tiles:
        raise SystemExit(f"no PLY in {folder}: make the mesh with the ply format")
    return concatenate(tiles)


def read_points(path: Path) -> np.ndarray:
    folder = model_folder(path)
    binary = folder / "points3D.bin"
    return (_parse_points3d_bin(binary) if binary.is_file() else _parse_points3d(folder / "points3D.txt"))[0]


def to_mesh_frame(alignment: Path, reference: Path) -> tuple[float, np.ndarray, np.ndarray, dict]:
    """The similarity from the reference's frame to the alignment's, and how well the cameras fit it."""
    ours, theirs = read_poses(alignment), read_poses(reference)
    names = sorted(ours.keys() & theirs.keys())
    if len(names) < 3:
        raise SystemExit(f"only {len(names)} photos are in both models")
    source, target = (np.array([p[n][1] for n in names]) for p in (theirs, ours))
    scale, rotation, shift = umeyama(source, target, np.ones(len(names)))
    apart = np.linalg.norm(scale * source @ rotation.T + shift - target, axis=1)
    return scale, rotation, shift, {"photos": len(names), "camera_median": float(np.median(apart)),
                                    "camera_max": float(apart.max())}


def triangle_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Distance from each point to its triangle (Ericson, Real-Time Collision Detection, 5.1.5)."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = np.einsum("ij,ij->i", ab, ap), np.einsum("ij,ij->i", ac, ap)
    bp, cp = p - b, p - c
    d3, d4 = np.einsum("ij,ij->i", ab, bp), np.einsum("ij,ij->i", ac, bp)
    d5, d6 = np.einsum("ij,ij->i", ab, cp), np.einsum("ij,ij->i", ac, cp)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = va + vb + vc
        v, w = vb / denom, vc / denom                                     # inside the face
        q = a + ab * v[:, None] + ac * w[:, None]
        edges = [                                                         # (region, closest point)
            ((d1 <= 0) & (d2 <= 0), a),
            ((d3 >= 0) & (d4 <= d3), b),
            ((d6 >= 0) & (d5 <= d6), c),
            ((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + ab * (d1 / (d1 - d3))[:, None]),
            ((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + ac * (d2 / (d2 - d6))[:, None]),
            ((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0),
             b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)))[:, None]),
        ]
    for region, closest in reversed(edges):  # the first region that holds wins, as in the book's order
        q = np.where(region[:, None], closest, q)
    return np.linalg.norm(p - q, axis=1)


def to_surface(points: np.ndarray, mesh: Mesh, chunk: int = 200_000) -> np.ndarray:
    """Each point's distance to the mesh: exact to the nearest of the triangles whose centres are nearest."""
    from scipy.spatial import cKDTree
    corners = mesh.vertices[mesh.faces]
    tree = cKDTree(corners.mean(axis=1))
    out = np.empty(len(points))
    k = min(NEAREST, mesh.face_count)
    for start in range(0, len(points), chunk):
        p = points[start:start + chunk]
        near = tree.query(p, k=k)[1].reshape(len(p), k)
        rep = np.repeat(p, k, axis=0)
        tri = corners[near.ravel()]
        out[start:start + chunk] = triangle_distance(rep, tri[:, 0], tri[:, 1], tri[:, 2]).reshape(-1, k).min(1)
    return out


def sample(mesh: Mesh, spacing: float, rng: np.random.Generator) -> np.ndarray:
    """Points on the mesh, about one per spacing squared."""
    area = mesh.face_areas()
    counts = rng.poisson(area / spacing ** 2)
    face = np.repeat(np.arange(mesh.face_count), counts)
    r1, r2 = np.sqrt(rng.random(len(face))), rng.random(len(face))
    c = mesh.vertices[mesh.faces[face]]
    return c[:, 0] * (1 - r1)[:, None] + c[:, 1] * (r1 * (1 - r2))[:, None] + c[:, 2] * (r1 * r2)[:, None]


def shares(distance: np.ndarray) -> dict:
    out = {"points": int(len(distance)), "median": float(np.median(distance)),
           "p90": float(np.percentile(distance, 90))}
    out.update({f"within_{round(t * 100)}cm": float(np.mean(distance <= t)) for t in THRESHOLDS})
    return out


def measure(mesh_folder: Path, alignment: Path, reference: Path, dense: Path | None = None) -> dict:
    mesh = read_mesh(mesh_folder)
    scale, rotation, shift, fit = to_mesh_frame(alignment, reference)
    points = scale * read_points(reference) @ rotation.T + shift
    result = {"triangles": mesh.face_count, "fit": fit, "accuracy": shares(to_surface(points, mesh))}
    if dense is not None:
        from scipy.spatial import cKDTree
        cloud = scale * read_ply(dense).vertices @ rotation.T + shift
        recall = to_surface(cloud, mesh)
        precision = cKDTree(cloud).query(sample(mesh, min(THRESHOLDS) / 2, np.random.default_rng(0)))[0]
        result["completeness"], result["precision"] = shares(recall), shares(precision)
        for t in THRESHOLDS:
            r, p = np.mean(recall <= t), np.mean(precision <= t)
            result[f"f_score_{round(t * 100)}cm"] = float(2 * r * p / max(r + p, 1e-12))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mesh", type=Path)
    parser.add_argument("alignment", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--dense", type=Path)
    parser.add_argument("--json", type=Path)
    a = parser.parse_args()
    result = measure(a.mesh, a.alignment, a.reference, a.dense)
    text = json.dumps(result, indent=2)
    print(text)
    if a.json:
        a.json.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
