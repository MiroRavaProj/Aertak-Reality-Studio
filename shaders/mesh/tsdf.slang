// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// TSDF fusion of rendered depth and its zero level as triangles, one brick at a time (#60).
//
// The volume is a grid of voxels (grid point g at grid_origin + g * voxel, g a global integer coordinate) cut
// into blocks of 8^3. A brick is a box of blocks, plus one apron block on +x and +y whose first voxel plane the
// brick fuses so the cubes on its +x and +y faces can be extracted. Only blocks near a surface are kept:
//
//   markBands      every pixel with a depth marks the blocks its band [d - mu, d + mu] passes through
//   compactBlocks  after an exclusive scan of the marks, the live blocks get a slot each
//   clearVoxels / fuseVoxels    a thread per voxel, the brick's views in a fixed order: no atomics on values
//   countTriangles / emitTriangles   marching tetrahedra, six per cube (Kuhn split); a workgroup per block
//
// Every value depends only on the global grid coordinate and the views, never on the brick: two bricks give a
// shared voxel the same bits, mark the same blocks around it, and name a cut edge the same way, so the bricks of
// a volume join by key without stitching. Depth is view depth (the camera's z), as the rasterizer renders it.

static const uint BLOCK = 8u;
static const uint BLOCK_VOXELS = 512u;
static const uint NO_SLOT = 0xffffffffu;

// One view: the rows of world -> view, then (fx, fy, cx, cy) in pixels.
struct View
{
    float4 r0;
    float4 r1;
    float4 r2;
    float4 lens;
};

View loadView(StructuredBuffer<float4> views, uint v)
{
    View out;
    out.r0 = views[v * 4u + 0u];
    out.r1 = views[v * 4u + 1u];
    out.r2 = views[v * 4u + 2u];
    out.lens = views[v * 4u + 3u];
    return out;
}

float3 toView(View v, float3 x)
{
    return float3(dot(v.r0.xyz, x) + v.r0.w, dot(v.r1.xyz, x) + v.r1.w, dot(v.r2.xyz, x) + v.r2.w);
}

float3 toWorld(View v, float3 q)
{
    float3 p = q - float3(v.r0.w, v.r1.w, v.r2.w);
    return v.r0.xyz * p.x + v.r1.xyz * p.y + v.r2.xyz * p.z;
}

uint3 blockOfLinear(uint i, uint3 dims)
{
    return uint3(i % dims.x, (i / dims.x) % dims.y, i / (dims.x * dims.y));
}

uint3 voxelInBlock(uint l)
{
    return uint3(l % BLOCK, (l / BLOCK) % BLOCK, l / (BLOCK * BLOCK));
}

// ---- allocation ----

[shader("compute")]
[numthreads(256, 1, 1)]
void markBands(
    uint3 id: SV_DispatchThreadID,
    StructuredBuffer<float4> views,
    StructuredBuffer<uint4> view_size,        // crop width, height, first depth value, crop origin x | y << 16
    StructuredBuffer<float> depth,
    RWStructuredBuffer<uint> marks,
    uniform uint view_count,
    uniform uint max_pixels,
    uniform float3 grid_origin,
    uniform float voxel,
    uniform int3 brick_block,                 // global block coordinate of the brick's first block
    uniform uint3 dims,                       // the brick's blocks, apron included
    uniform float mu_vox,
    uniform float mu_px)
{
    uint p = id.x;
    uint v = id.y;
    if (v >= view_count || p >= max_pixels)
        return;
    uint4 size = view_size[v];
    if (p >= size.x * size.y)
        return;
    float d = depth[size.z + p];
    if (!(d > 0.0))
        return;
    View view = loadView(views, v);
    // Pixels of the view's crop, named in the whole image: the same ray whatever the crop.
    uint2 crop = uint2(size.w & 0xffffu, size.w >> 16u);
    float2 pixel = float2(float(crop.x + p % size.x) + 0.5, float(crop.y + p / size.x) + 0.5);
    float3 dir = float3((pixel - view.lens.zw) / view.lens.xy, 1.0);
    float len = length(dir);
    float foot = d / view.lens.x;
    float mu = max(mu_vox * voxel, mu_px * foot);
    float block_w = voxel * float(BLOCK);
    // The band along the ray in steps of at most half a block, so a band crossing a block lands in it.
    uint steps = uint(ceil(2.0 * mu / (0.5 * block_w))) + 1u;
    float r0 = d * len - mu;
    float dr = 2.0 * mu / float(steps);
    for (uint s = 0u; s <= steps; ++s)
    {
        float r = r0 + dr * float(s);
        if (r <= 0.0)
            continue;
        float3 x = toWorld(view, dir * (r / len));
        int3 b = int3(floor((x - grid_origin) / block_w)) - brick_block;
        if (any(b < 0) || any(b >= int3(dims)))
            continue;
        uint i = (uint(b.z) * dims.y + uint(b.y)) * dims.x + uint(b.x);
        InterlockedOr(marks[i], 1u);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void compactBlocks(
    uint3 id: SV_DispatchThreadID,
    StructuredBuffer<uint> marks,
    RWStructuredBuffer<uint> slots,           // the exclusive scan of marks, made NO_SLOT where unmarked
    RWStructuredBuffer<uint> live,
    uniform uint block_count)
{
    uint i = id.x;
    if (i >= block_count)
        return;
    if (marks[i] != 0u)
        live[slots[i]] = i;
    else
        slots[i] = NO_SLOT;
}

// ---- fusion ----

[shader("compute")]
[numthreads(256, 1, 1)]
void clearVoxels(
    uint3 id: SV_DispatchThreadID,
    RWStructuredBuffer<float2> tsdf,
    uniform uint voxel_count)
{
    if (id.x < voxel_count)
        tsdf[id.x] = float2(0.0, 0.0);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void fuseVoxels(
    uint3 id: SV_DispatchThreadID,
    StructuredBuffer<float4> views,
    StructuredBuffer<uint4> view_size,
    StructuredBuffer<float> depth,
    StructuredBuffer<uint> live,
    RWStructuredBuffer<float2> tsdf,          // (mean of the truncated distance in bands, weight)
    uniform uint view_count,
    uniform uint live_count,
    uniform float3 grid_origin,
    uniform float voxel,
    uniform int3 brick_block,
    uniform uint3 dims,
    uniform float mu_vox,
    uniform float mu_px)
{
    uint slot = id.x / BLOCK_VOXELS;
    if (slot >= live_count)
        return;
    uint3 b = blockOfLinear(live[slot], dims);
    uint3 l = voxelInBlock(id.x % BLOCK_VOXELS);
    // Of an apron block only the first plane is ever read.
    if ((b.x == dims.x - 1u && l.x != 0u) || (b.y == dims.y - 1u && l.y != 0u))
        return;
    int3 g = (brick_block + int3(b)) * int(BLOCK) + int3(l);
    float3 x = grid_origin + float3(g) * voxel;
    float2 dw = tsdf[id.x];
    for (uint v = 0u; v < view_count; ++v)        // a fixed order: the same bits in every brick
    {
        View view = loadView(views, v);
        float3 q = toView(view, x);
        if (!(q.z > 0.0))
            continue;
        float2 pf = q.xy / q.z * view.lens.xy + view.lens.zw;
        if (!(pf.x >= 0.0) || !(pf.y >= 0.0) || pf.x >= 65536.0 || pf.y >= 65536.0)
            continue;
        uint4 size = view_size[v];
        // The pixel in the whole image, then in the crop sent for this brick (which holds every pixel the
        // brick's voxels project to): the same pixel whatever the crop.
        int2 pi = int2(uint2(pf)) - int2(size.w & 0xffffu, size.w >> 16u);
        if (any(pi < 0) || pi.x >= int(size.x) || pi.y >= int(size.y))
            continue;
        float d = depth[size.z + uint(pi.y) * size.x + uint(pi.x)];
        if (!(d > 0.0))
            continue;
        float along = length(q) / q.z;              // ray length per unit of view depth
        float sd = (d - q.z) * along;               // signed distance along the ray, + in front of the surface
        float foot = q.z / view.lens.x;
        float mu = max(mu_vox * voxel, mu_px * foot);
        if (sd < -mu)
            continue;                               // far behind the surface: this view says nothing
        float w = 1.0 / foot;                       // sharper views count more
        float s = clamp(sd / mu, -1.0, 1.0);
        dw = float2((dw.y * dw.x + w * s) / (dw.y + w), dw.y + w);
    }
    tsdf[id.x] = dw;
}

// ---- extraction: marching tetrahedra ----

// The six tetrahedra of a cube along its main diagonal, corners as bit sets (1 = +x, 2 = +y, 4 = +z): each a
// monotone path from corner 0 to corner 7, so neighbouring cubes split their shared faces the same way.
static const uint4 KUHN[6] = { uint4(0, 1, 3, 7), uint4(0, 1, 5, 7), uint4(0, 2, 3, 7),
                               uint4(0, 2, 6, 7), uint4(0, 4, 5, 7), uint4(0, 4, 6, 7) };

struct Cube
{
    float s[8];
    bool seen[8];
    int3 g;            // global coordinate of corner 0
    uint3 local;       // brick voxel coordinate of corner 0
    bool owned;
};

// A voxel by its brick coordinate: (value, weight); weight 0 where nothing was fused.
float2 voxelAt(StructuredBuffer<uint> slots, StructuredBuffer<float2> tsdf, uint3 dims, uint3 c)
{
    uint3 b = c / BLOCK;
    if (any(b >= dims))
        return float2(0.0, 0.0);
    uint slot = slots[(b.z * dims.y + b.y) * dims.x + b.x];
    if (slot == NO_SLOT)
        return float2(0.0, 0.0);
    uint3 l = c % BLOCK;
    return tsdf[slot * BLOCK_VOXELS + (l.z * BLOCK + l.y) * BLOCK + l.x];
}

Cube loadCube(StructuredBuffer<uint> slots, StructuredBuffer<float2> tsdf, StructuredBuffer<uint> live,
              uint slot, uint local_index, uint3 dims, int3 brick_block)
{
    Cube c;
    uint3 b = blockOfLinear(live[slot], dims);
    uint3 l = voxelInBlock(local_index);
    c.local = b * BLOCK + l;
    c.g = (brick_block + int3(b)) * int(BLOCK) + int3(l);
    // A brick owns the cubes whose corner 0 is inside it, not in its apron.
    c.owned = b.x < dims.x - 1u && b.y < dims.y - 1u;
    for (uint k = 0u; k < 8u; ++k)
    {
        float2 dw = c.owned ? voxelAt(slots, tsdf, dims, c.local + uint3(k & 1u, (k >> 1u) & 1u, (k >> 2u) & 1u))
                            : float2(0.0, 0.0);
        // Exactly zero counts as free, a hair off the surface, so no cut lands on a grid point.
        c.s[k] = dw.x == 0.0 ? 1.0e-6 : dw.x;
        c.seen[k] = dw.y > 0.0;
    }
    return c;
}

uint tetCode(Cube c, uint4 t, out bool seen)
{
    seen = c.seen[t.x] && c.seen[t.y] && c.seen[t.z] && c.seen[t.w];
    return (c.s[t.x] > 0.0 ? 1u : 0u) | (c.s[t.y] > 0.0 ? 2u : 0u) | (c.s[t.z] > 0.0 ? 4u : 0u) |
           (c.s[t.w] > 0.0 ? 8u : 0u);
}

uint trianglesOf(uint code)
{
    uint n = countbits(code);
    return n == 0u || n == 4u ? 0u : (n == 2u ? 2u : 1u);
}

uint cubeTriangles(Cube c)
{
    if (!c.owned)
        return 0u;
    uint n = 0u;
    for (uint t = 0u; t < 6u; ++t)
    {
        bool seen;
        uint code = tetCode(c, KUHN[t], seen);
        if (seen)
            n += trianglesOf(code);
    }
    return n;
}

groupshared uint g_sum[BLOCK_VOXELS];

// Exclusive scan of g_sum over the workgroup; returns the total.
uint scanGroup(uint lid)
{
    for (uint offset = 1u; offset < BLOCK_VOXELS; offset <<= 1u)
    {
        GroupMemoryBarrierWithGroupSync();
        uint add = lid >= offset ? g_sum[lid - offset] : 0u;
        GroupMemoryBarrierWithGroupSync();
        g_sum[lid] += add;
    }
    GroupMemoryBarrierWithGroupSync();
    uint total = g_sum[BLOCK_VOXELS - 1u];
    uint mine = lid == 0u ? 0u : g_sum[lid - 1u];
    GroupMemoryBarrierWithGroupSync();
    g_sum[lid] = mine;
    GroupMemoryBarrierWithGroupSync();
    return total;
}

[shader("compute")]
[numthreads(512, 1, 1)]
void countTriangles(
    uint3 group: SV_GroupID,
    uint lid: SV_GroupIndex,
    StructuredBuffer<uint> slots,
    StructuredBuffer<float2> tsdf,
    StructuredBuffer<uint> live,
    RWStructuredBuffer<uint> block_triangles,
    uniform uint live_count,
    uniform int3 brick_block,
    uniform uint3 dims)
{
    uint slot = group.x;
    bool here = slot < live_count;
    Cube c = loadCube(slots, tsdf, live, here ? slot : 0u, lid, dims, brick_block);
    g_sum[lid] = here ? cubeTriangles(c) : 0u;
    uint total = scanGroup(lid);
    if (here && lid == 0u)
        block_triangles[slot] = total;
}

// The cut on the edge from corner a to corner b of the cube (a a subset of b): its key, from its lower grid point
// and direction, and its position. The same edge in any cube, tetrahedron or brick gives the same key and point.
void cutEdge(Cube c, uint a, uint b, float3 grid_origin, float voxel, uint3 key_dims,
             out uint key, out float3 p)
{
    uint lo = (a & b) == a ? a : b;
    uint hi = lo == a ? b : a;
    uint dir = lo ^ hi;
    uint3 lo_off = uint3(lo & 1u, (lo >> 1u) & 1u, (lo >> 2u) & 1u);
    uint3 step = uint3(dir & 1u, (dir >> 1u) & 1u, (dir >> 2u) & 1u);
    uint3 l = c.local + lo_off;
    key = ((l.z * key_dims.y + l.y) * key_dims.x + l.x) * 8u + dir;
    float s0 = c.s[lo];
    float s1 = c.s[hi];
    // Never on a grid point: two edges meeting there would cut at the same place and make a triangle of no
    // area (and no direction to wind it by). Clamped per edge, so both bricks of a shared edge agree.
    float t = clamp(s0 / (s0 - s1), 0.01, 0.99);
    float3 p0 = grid_origin + float3(c.g + int3(lo_off)) * voxel;
    float3 p1 = grid_origin + float3(c.g + int3(lo_off + step)) * voxel;
    p = p0 + (p1 - p0) * t;
}

void writeTriangle(RWStructuredBuffer<uint> keys, RWStructuredBuffer<float> points, uint at,
                   uint3 k, float3 p0, float3 p1, float3 p2, float3 outward)
{
    // Wound towards the free side: counter-clockwise seen from where the cameras are.
    if (dot(cross(p1 - p0, p2 - p0), outward) < 0.0)
    {
        k = k.xzy;
        float3 swap = p1;
        p1 = p2;
        p2 = swap;
    }
    keys[at * 3u + 0u] = k.x;
    keys[at * 3u + 1u] = k.y;
    keys[at * 3u + 2u] = k.z;
    points[at * 9u + 0u] = p0.x; points[at * 9u + 1u] = p0.y; points[at * 9u + 2u] = p0.z;
    points[at * 9u + 3u] = p1.x; points[at * 9u + 4u] = p1.y; points[at * 9u + 5u] = p1.z;
    points[at * 9u + 6u] = p2.x; points[at * 9u + 7u] = p2.y; points[at * 9u + 8u] = p2.z;
}

float3 cornerOffset(uint k)
{
    return float3(float(k & 1u), float((k >> 1u) & 1u), float((k >> 2u) & 1u));
}

[shader("compute")]
[numthreads(512, 1, 1)]
void emitTriangles(
    uint3 group: SV_GroupID,
    uint lid: SV_GroupIndex,
    StructuredBuffer<uint> slots,
    StructuredBuffer<float2> tsdf,
    StructuredBuffer<uint> live,
    StructuredBuffer<uint> block_first,       // exclusive scan of block_triangles
    RWStructuredBuffer<uint> keys,            // 3 per triangle: brick-local edge keys
    RWStructuredBuffer<float> points,         // 9 per triangle
    uniform uint live_count,
    uniform int3 brick_block,
    uniform uint3 dims,
    uniform float3 grid_origin,
    uniform float voxel)
{
    uint slot = group.x;
    bool here = slot < live_count;
    Cube c = loadCube(slots, tsdf, live, here ? slot : 0u, lid, dims, brick_block);
    g_sum[lid] = here ? cubeTriangles(c) : 0u;
    scanGroup(lid);
    if (!here || !c.owned)
        return;
    uint at = block_first[slot] + g_sum[lid];
    uint3 key_dims = dims * BLOCK;
    for (uint t = 0u; t < 6u; ++t)
    {
        uint4 tet = KUHN[t];
        bool seen;
        uint code = tetCode(c, tet, seen);
        uint n = countbits(code);
        if (!seen || n == 0u || n == 4u)
            continue;
        uint corner[4] = { tet.x, tet.y, tet.z, tet.w };
        // Free side minus solid side: the direction the faces must face.
        float3 free_c = float3(0.0), solid_c = float3(0.0);
        for (uint k = 0u; k < 4u; ++k)
        {
            if (((code >> k) & 1u) != 0u) free_c += cornerOffset(corner[k]);
            else solid_c += cornerOffset(corner[k]);
        }
        float3 outward = free_c / float(n) - solid_c / float(4u - n);
        if (n != 2u)
        {
            // One corner alone on its side: a triangle on its three edges.
            uint alone = 0u;
            for (uint k = 0u; k < 4u; ++k)
                if (((code >> k) & 1u) == (n == 1u ? 1u : 0u)) alone = k;
            uint3 k3;
            float3 p[3];
            uint m = 0u;
            for (uint k = 0u; k < 4u; ++k)
            {
                if (k == alone) continue;
                uint key;
                cutEdge(c, corner[alone], corner[k], grid_origin, voxel, key_dims, key, p[m]);
                k3[m] = key;
                ++m;
            }
            writeTriangle(keys, points, at, k3, p[0], p[1], p[2], outward);
            at += 1u;
        }
        else
        {
            // Two against two: the quad on the four edges between the sides, cut along (a,c)-(b,d).
            uint a = 4u, b = 4u, s0 = 4u, s1 = 4u;
            for (uint k = 0u; k < 4u; ++k)
            {
                if (((code >> k) & 1u) != 0u) { if (a == 4u) a = k; else b = k; }
                else { if (s0 == 4u) s0 = k; else s1 = k; }
            }
            uint kac, kad, kbd, kbc;
            float3 pac, pad, pbd, pbc;
            cutEdge(c, corner[a], corner[s0], grid_origin, voxel, key_dims, kac, pac);
            cutEdge(c, corner[a], corner[s1], grid_origin, voxel, key_dims, kad, pad);
            cutEdge(c, corner[b], corner[s1], grid_origin, voxel, key_dims, kbd, pbd);
            cutEdge(c, corner[b], corner[s0], grid_origin, voxel, key_dims, kbc, pbc);
            writeTriangle(keys, points, at, uint3(kac, kad, kbd), pac, pad, pbd, outward);
            writeTriangle(keys, points, at + 1u, uint3(kac, kbd, kbc), pac, pbd, pbc, outward);
            at += 2u;
        }
    }
}
