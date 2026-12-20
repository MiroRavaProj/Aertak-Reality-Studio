# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The texture atlas of a 3D mesh (#62): charts, their flattening, their packing into one page, and the texels
each face covers, for the bake.

Charts: faces grouped by the nearest of the six axis directions of their smoothed normal (noise at the scale of
a triangle would otherwise shatter them), joined by shared edges; parts of a few faces join their neighbour.
Each chart is projected onto the plane across its mean normal. A face that would fold there (facing more than
about 75 degrees away from that normal) joins the neighbouring chart it faces best if it does not fold there,
or else leaves for a chart of its own direction, where it cannot fold, and the charts are formed again; so no
face is ever flipped in the atlas. Small charts join a neighbour only where none of their faces would fold. A
chart wider than the page is cut by a grid. Each chart turns to its main axes (a tight box), and the boxes are packed on shelves, tallest first, with a gutter
between them. Texel size follows the views: a face's texel is the footprint of the sharpest view that saw it.

Plain numpy and scipy: per tile of a mesh, in a worker process if need be. A library (xatlas) flattens better,
but took 69 s for 180,000 faces; meshes here have millions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from engine.mesh.mesh import Edges, Mesh

AXES = np.array([[1.0, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]])
FOLD_COS = 0.25        # a face this far from its chart's normal (about 75 degrees) would stretch or fold
SMALL_CHART = 8        # charts of fewer faces join a neighbour
GUTTER = 4             # texels between charts, filled by dilation so filtering never reads another chart


@dataclass
class Atlas:
    """``mesh``: the mesh with vertices split along chart seams and ``uv`` set (v up, [0, 1] across the page);
    ``width``, ``height``: the page in texels; ``charts``: their count; ``chart``: the chart of each face;
    ``scale``: how much coarser than asked the texels had to be for the page to hold them."""

    mesh: Mesh
    width: int
    height: int
    charts: int
    chart: np.ndarray
    scale: float


def _components(faces_count: int, f: np.ndarray, g: np.ndarray, key: np.ndarray) -> np.ndarray:
    """Charts: faces of one key joined through the edges they share."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    same = key[f] == key[g]
    graph = coo_matrix((np.ones(int(same.sum()), bool), (f[same], g[same])), shape=(faces_count, faces_count))
    return connected_components(graph, directed=False)[1].astype(np.int64)


def _smoothed(normal: np.ndarray, area: np.ndarray, f: np.ndarray, g: np.ndarray, rounds: int = 3) -> np.ndarray:
    s = normal * area[:, None]
    for _ in range(rounds):
        t = s.copy()
        np.add.at(t, f, s[g])
        np.add.at(t, g, s[f])
        s = t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-300)
    return s


def _merge_small(chart: np.ndarray, f: np.ndarray, g: np.ndarray, normal: np.ndarray, area: np.ndarray,
                 rounds: int = 3) -> np.ndarray:
    """Charts of fewer than SMALL_CHART faces take, of the neighbouring charts where none of their faces would
    fold, the one they share most edges with."""
    for _ in range(rounds):
        sizes = np.bincount(chart)
        cross = chart[f] != chart[g]
        a, b = np.r_[chart[f][cross], chart[g][cross]], np.r_[chart[g][cross], chart[f][cross]]
        small = sizes[a] < SMALL_CHART
        a, b = a[small], b[small]
        if not len(a):
            break
        pairs, counts = np.unique(np.c_[a, b], axis=0, return_counts=True)     # sorted by the small chart
        direction = np.zeros((len(sizes), 3))
        np.add.at(direction, chart, normal * area[:, None])
        direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-300)
        # Each face of a small chart against every chart its own could join: the worst decides the pair.
        faces = np.flatnonzero(sizes[chart] < SMALL_CHART)
        start = np.searchsorted(pairs[:, 0], chart[faces], "left")
        n = np.searchsorted(pairs[:, 0], chart[faces], "right") - start
        pair = np.repeat(start, n) + np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
        worst = np.full(len(pairs), np.inf)
        np.minimum.at(worst, pair, np.einsum("ij,ij->i", normal[np.repeat(faces, n)], direction[pairs[pair, 1]]))
        ok = worst >= FOLD_COS
        pairs, counts = pairs[ok], counts[ok]
        if not len(pairs):
            break
        order = np.lexsort((-sizes[pairs[:, 1]], -counts, pairs[:, 0]))
        pairs = pairs[order]
        first = np.r_[True, pairs[1:, 0] != pairs[:-1, 0]]
        to = np.arange(len(sizes))
        to[pairs[first, 0]] = pairs[first, 1]
        # A small chart merging into another that merges back keeps the larger id: no swaps.
        swap = to[to] == np.arange(len(sizes))
        to[swap & (to < np.arange(len(sizes)))] = np.flatnonzero(swap & (to < np.arange(len(sizes))))
        chart = to[chart]
    return np.unique(chart, return_inverse=True)[1].astype(np.int64)


def _frames(direction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors across each direction, making a right-handed frame with it (so a face facing along it
    keeps its winding in the plane)."""
    up = np.where(np.abs(direction[:, 2:3]) < 0.9, [[0.0, 0, 1]], [[1.0, 0, 0]])
    t1 = np.cross(up, direction)
    t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
    return t1, np.cross(direction, t1)


def charts(mesh: Mesh) -> tuple[np.ndarray, np.ndarray]:
    """The chart of each face, and each chart's projection direction (unit)."""
    m = mesh.face_count
    normal = mesh.face_normals()
    area = mesh.face_areas()
    f, g = Edges(mesh.faces, mesh.vertex_count).face_pairs()
    label = np.argmax(_smoothed(normal, area, f, g) @ AXES.T, axis=1)
    chart = _merge_small(_components(m, f, g, label), f, g, normal, area)
    own = np.argmax(normal @ AXES.T, axis=1)         # the direction no face can fold in: its own
    for attempt in range(4):
        direction = np.zeros((chart.max() + 1, 3))
        np.add.at(direction, chart, normal * area[:, None])
        length = np.linalg.norm(direction, axis=1, keepdims=True)
        fallback = AXES[np.argmax(np.abs(direction) @ np.abs(AXES.T), axis=1)]
        direction = np.where(length > 1e-12 * max(area.sum(), 1e-300), direction / np.maximum(length, 1e-300),
                             fallback)
        bad = np.einsum("ij,ij->i", normal, direction[chart]) < FOLD_COS
        if not bad.any():
            break
        if attempt == 3:
            # Whatever still folds is its own chart, flat on its own plane.
            singles = np.flatnonzero(bad)
            chart = chart.copy()
            chart[singles] = chart.max() + 1 + np.arange(len(singles))
            direction = np.r_[direction, np.where(np.linalg.norm(normal[singles], axis=1, keepdims=True) > 0,
                                                  normal[singles], AXES[4])]
            break
        # A folding face first joins the neighbouring chart it faces best, if it does not fold there; the rest
        # group by their own direction. Most folds are a face or two of noise, which would otherwise each be
        # a chart, a box and a gutter of their own.
        chart = _to_neighbour(chart, bad, normal, direction, f, g)
        bad = np.einsum("ij,ij->i", normal, direction[chart]) < FOLD_COS
        key = np.where(bad, chart.max() + 1 + own, chart)
        chart = _merge_small(_components(m, f, g, key), f, g, normal, area)
    return chart, direction


def _to_neighbour(chart: np.ndarray, bad: np.ndarray, normal: np.ndarray, direction: np.ndarray,
                  f: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Each folding face takes the chart of the neighbour across an edge whose direction it faces best, when it
    does not fold there."""
    a, b = np.r_[f, g], np.r_[g, f]
    keep = bad[a]
    a, b = a[keep], chart[b[keep]]
    score = np.einsum("ij,ij->i", normal[a], direction[b])
    order = np.lexsort((-score, a))
    a, b, score = a[order], b[order], score[order]
    first = np.r_[True, a[1:] != a[:-1]] & (score >= FOLD_COS)
    chart = chart.copy()
    chart[a[first]] = b[first]
    return chart


def _corners(mesh: Mesh, chart: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vertices split along chart seams: (old vertex of each new one, new faces)."""
    pairs = np.c_[mesh.faces.ravel(), np.repeat(chart, 3)]
    unique, inverse = np.unique(pairs, axis=0, return_inverse=True)
    return unique[:, 0], inverse.reshape(-1, 3)


def build_atlas(mesh: Mesh, texel: float | np.ndarray, page_px: int = 4096, gutter: int = GUTTER) -> Atlas:
    """An atlas of ``mesh`` on one page at most ``page_px`` texels wide, a texel the size ``texel`` (one, or
    one per face, in the mesh's units) where it fits; uniformly coarser where it does not."""
    m = mesh.face_count
    texel = np.broadcast_to(np.asarray(texel, np.float64), (m,))
    good = np.isfinite(texel) & (texel > 0)
    texel = np.where(good, texel, texel[good].max() if good.any() else 1.0)
    chart, direction = charts(mesh)
    area = np.maximum(mesh.face_areas(), 1e-300)
    limit = page_px - 2 * gutter - 2
    scale = 1.0
    while True:
        count = chart.max() + 1
        per_chart = np.bincount(chart, area * texel, count) / np.bincount(chart, area, count)
        source, faces = _corners(mesh, chart)
        vchart = np.zeros(len(source), np.int64)
        vchart[faces.ravel()] = np.repeat(chart, 3)
        t1, t2 = _frames(direction)
        p = mesh.vertices[source]
        size = per_chart[vchart] * scale
        # Texel rows run down the page, against v: (u, -v) keeps the winding of the faces in (u, v).
        uv = np.c_[np.einsum("ij,ij->i", p, t1[vchart]), -np.einsum("ij,ij->i", p, t2[vchart])] / size[:, None]
        uv = _turn_to_main_axes(uv, vchart, count)
        lo = np.full((count, 2), np.inf)
        hi = np.full((count, 2), -np.inf)
        np.minimum.at(lo, vchart, uv)
        np.maximum.at(hi, vchart, uv)
        extent = hi - lo
        wide = np.flatnonzero((extent > limit).any(axis=1))
        if len(wide):
            # Cut charts wider than the page by a grid of half pages, on the faces' centres, and form them again.
            centre = uv[faces].mean(axis=1)
            cell = np.floor((centre - lo[chart]) / (limit / 2)).astype(np.int64)
            cut = np.isin(chart, wide)
            cell[~cut] = -1
            key = np.unique(np.c_[chart, cell], axis=0, return_inverse=True)[1].reshape(-1)
            f, g = Edges(mesh.faces, mesh.vertex_count).face_pairs()
            chart_dir = direction[chart]
            cut_chart = _components(m, f, g, key)
            if cut_chart.max() + 1 == count:
                scale *= 1.15                # a face alone wider than the page: coarser texels
                continue
            chart = cut_chart
            direction = np.zeros((chart.max() + 1, 3))
            direction[chart] = chart_dir
            continue
        # A chart's gutter grows with it, up to ``gutter``: one texel is all bilinear filtering needs, and the
        # coarse mip levels that read further blur a small chart whole anyway.
        margin = np.clip(np.ceil(extent.max(axis=1) / 16), 1, gutter).astype(np.int64)
        placed = _pack(np.ceil(extent).astype(np.int64) + 1 + 2 * margin[:, None], page_px)
        if placed is None:
            scale *= 1.15
            continue
        offsets, width, height = placed
        xy = uv - lo[vchart] + offsets[vchart] + margin[vchart, None] + 0.5
        out = mesh.take_vertices(source, faces=np.zeros((0, 3), np.int64))
        out.faces = faces
        out.uv = np.c_[xy[:, 0] / width, 1.0 - xy[:, 1] / height]
        return Atlas(out, width, height, int(count), chart, scale)


def _turn_to_main_axes(uv: np.ndarray, chart: np.ndarray, count: int) -> np.ndarray:
    """Each chart turned so its main axis lies along u: a tighter box to pack."""
    n = np.maximum(np.bincount(chart, minlength=count), 1)
    mean = np.c_[np.bincount(chart, uv[:, 0], count), np.bincount(chart, uv[:, 1], count)] / n[:, None]
    d = uv - mean[chart]
    sxx = np.bincount(chart, d[:, 0] ** 2, count)
    syy = np.bincount(chart, d[:, 1] ** 2, count)
    sxy = np.bincount(chart, d[:, 0] * d[:, 1], count)
    angle = 0.5 * np.arctan2(2 * sxy, sxx - syy)
    c, s = np.cos(angle)[chart], np.sin(angle)[chart]
    return np.c_[c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]]


def _pack(boxes: np.ndarray, page_px: int) -> tuple[np.ndarray, int, int] | None:
    """Boxes (w, h) across a page ``page_px`` wide, tallest first, each where the skyline of those before it is
    lowest (then leftmost), so small boxes fill the room beside tall ones: (offsets, width, height), or None when
    they need a taller page than ``page_px``."""
    from numpy.lib.stride_tricks import sliding_window_view
    order = np.lexsort((-boxes[:, 0], -boxes[:, 1]))
    offsets = np.zeros_like(boxes)
    sky = np.zeros(page_px, np.int64)
    for i in order:
        w, h = int(boxes[i, 0]), int(boxes[i, 1])
        if w > page_px:
            return None
        rest = sliding_window_view(sky, w).max(axis=1)        # the height a box at each x would sit on
        x = int(np.argmin(rest))
        y = int(rest[x])
        if y + h > page_px:
            return None
        offsets[i] = (x, y)
        sky[x:x + w] = y + h
    width, height = int(np.flatnonzero(sky).max(initial=-1)) + 1, int(sky.max())
    # Pages a multiple of 4 texels: what texture compressors and some viewers want.
    return offsets, -(-max(width, 1) // 4) * 4, -(-max(height, 1) // 4) * 4


def texels(atlas: Atlas, chunk: int = 1 << 20):
    """The texels whose centres lie in a face of the atlas, chunk by chunk: (texel index y * width + x, its
    point on the face, the face's unit normal). A texel shared by two faces comes once."""
    mesh = atlas.mesh
    w, h = atlas.width, atlas.height
    tri = np.stack([mesh.uv[mesh.faces, 0] * w, (1.0 - mesh.uv[mesh.faces, 1]) * h], axis=-1)   # (m, 3, 2)
    normal = mesh.face_normals()
    lo = np.floor(tri.min(axis=1) - 0.5).astype(np.int64)
    hi = np.ceil(tri.max(axis=1) - 0.5).astype(np.int64)
    span = np.maximum(hi - lo + 1, 0)
    cells = span[:, 0] * span[:, 1]
    done = np.zeros(w * h, bool)
    start = 0
    ends = np.cumsum(cells)
    while start < mesh.face_count:
        stop = max(start + 1, int(np.searchsorted(ends, (ends[start - 1] if start else 0) + chunk)))
        faces = np.arange(start, stop)
        start = stop
        face = np.repeat(faces, cells[faces])
        k = np.arange(len(face)) - np.repeat(np.cumsum(cells[faces]) - cells[faces], cells[faces])
        x = lo[face, 0] + k % span[face, 0]
        y = lo[face, 1] + k // span[face, 0]
        p = np.c_[x + 0.5, y + 0.5]
        a, b, c = tri[face, 0], tri[face, 1], tri[face, 2]
        den = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
        ok = np.abs(den) > 1e-12
        den = np.where(ok, den, 1.0)
        l1 = ((b[:, 1] - c[:, 1]) * (p[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (p[:, 1] - c[:, 1])) / den
        l2 = ((c[:, 1] - a[:, 1]) * (p[:, 0] - c[:, 0]) + (a[:, 0] - c[:, 0]) * (p[:, 1] - c[:, 1])) / den
        l3 = 1.0 - l1 - l2
        inside = ok & (l1 >= -1e-6) & (l2 >= -1e-6) & (l3 >= -1e-6) & (x >= 0) & (y >= 0) & (x < w) & (y < h)
        idx = y * w + x
        inside &= ~done[np.where(inside, idx, 0)]
        sel = np.flatnonzero(inside)
        idx, first = np.unique(idx[sel], return_index=True)
        sel = sel[first]
        done[idx] = True
        f = mesh.faces[face[sel]]
        v = mesh.vertices
        point = v[f[:, 0]] * l1[sel, None] + v[f[:, 1]] * l2[sel, None] + v[f[:, 2]] * l3[sel, None]
        yield idx, point, normal[face[sel]]


def dilate(image: np.ndarray, covered: np.ndarray, rounds: int = GUTTER) -> np.ndarray:
    """The covered texels' colours spread ``rounds`` texels into the gutter (each new texel the mean of its
    covered neighbours), and the rest of the page the mean colour: filtering at chart edges reads no black."""
    img = image.astype(np.float32)
    have = covered.copy()
    h, w = have.shape
    for _ in range(rounds):
        total = np.zeros_like(img)
        count = np.zeros((h, w), np.float32)
        pad_i = np.pad(img * have[..., None], ((1, 1), (1, 1), (0, 0)))
        pad_c = np.pad(have.astype(np.float32), 1)
        for dy in (0, 1, 2):
            for dx in (0, 1, 2):
                if dy == 1 and dx == 1:
                    continue
                total += pad_i[dy:dy + h, dx:dx + w]
                count += pad_c[dy:dy + h, dx:dx + w]
        grow = ~have & (count > 0)
        if not grow.any():
            break
        img[grow] = total[grow] / count[grow, None]
        have = have | grow
    if have.any() and not have.all():
        img[~have] = img[have].mean(axis=0)
    return np.clip(img + 0.5, 0, 255).astype(np.uint8)
