// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// The calibration warp (#77): a small smooth warp of each training photo onto the render, so a camera that is a
// little off (rolling shutter, gimbal motion, focus breathing, a residual pose error) does not blur the model.
// Per view an n x n grid of control points spans the image corner to corner, each a displacement in
// milliradians (pixels = mrad * f / 1000), bilinear between them. The photo is resampled through it before the
// loss; the rasterizer, its backward and the loss are unchanged. The table is fitted by one damped Gauss-Newton
// step per visit (Lucas-Kanade on a smooth warp), with the loss's own gradient as the residual.

#include "../common/fixed_point.slang"
#include "target_alpha.slang"

static const uint WARP_MAX_POINTS = 256;    // n up to 16
// Per control point: the gradient (2), then the lumped Hessian's 2 x 2 block (3).
static const uint WARP_SUMS = 5;
// Copies of the sums, one per group in turn: every group of the frame adds to the same 81 points, and atomics
// on so few addresses would queue behind each other. Python: engine/backend/memory/buffers.py.
static const uint WARP_SHARDS = 32;
// Robust (Charbonnier) scale of a residual in sRGB.
static const float WARP_ROBUST_EPS = 0.03;
// The solve is invariant to a common scale of the sums; this keeps small sums above the fixed-point step.
static const float WARP_SUM_SCALE = 256.0;

struct WarpCell
{
    uint2 base;
    float2 f;
};

// Control points sit on the image corners: pixel x's cell coordinate is (x + 0.5) (n - 1) / W.
WarpCell warpCell(float2 pixel, uint2 frame_dim, uint n)
{
    float2 u = (pixel + 0.5) * float(n - 1u) / float2(frame_dim);
    uint2 base = uint2(clamp(floor(u), 0.0, float(n - 2u)));
    WarpCell c;
    c.base = base;
    c.f = u - float2(base);
    return c;
}

float4 warpWeights(WarpCell c)
{
    return float4((1.0 - c.f.x) * (1.0 - c.f.y), c.f.x * (1.0 - c.f.y), (1.0 - c.f.x) * c.f.y, c.f.x * c.f.y);
}

uint warpCorner(WarpCell c, uint k, uint n)
{
    return (c.base.y + (k >> 1u)) * n + c.base.x + (k & 1u);
}

// The displacement at a pixel, in pixels.
float2 warpFlow(StructuredBuffer<float2> table, uint view, uint n, WarpCell c, float2 px_per_mrad)
{
    float4 w = warpWeights(c);
    uint base = view * n * n;
    float2 d = w.x * table[base + warpCorner(c, 0u, n)] + w.y * table[base + warpCorner(c, 1u, n)]
             + w.z * table[base + warpCorner(c, 2u, n)] + w.w * table[base + warpCorner(c, 3u, n)];
    return d * px_per_mrad;
}

float4 catmullRom(float t)
{
    float t2 = t * t, t3 = t2 * t;
    return 0.5 * float4(-t3 + 2.0 * t2 - t, 3.0 * t3 - 5.0 * t2 + 2.0, -3.0 * t3 + 4.0 * t2 + t, t3 - t2);
}

float4 tap(Texture2D<float4> image, int2 p, uint2 frame_dim)
{
    return image.Load(int3(clamp(p, int2(0), int2(frame_dim) - 1), 0));
}

// Catmull-Rom by explicit loads (no sampler state), clamped to the range of the 4 nearest taps so it cannot
// ring; bilinear at half-pixel offsets would halve the contrast the loss sees, and teach the model that blur.
// The alpha codes (1 learn, 0 ignore, 1/2 sky) are labels: the nearest tap's.
float4 sampleTarget(Texture2D<float4> target, float2 s, uint2 frame_dim)
{
    float2 fl = floor(s);
    int2 p0 = int2(fl);
    float2 f = s - fl;
    float4 wx = catmullRom(f.x), wy = catmullRom(f.y);
    float3 sum = 0.0, lo = 1e30, hi = -1e30;
    [unroll]
    for (int j = 0; j < 4; ++j)
    {
        [unroll]
        for (int i = 0; i < 4; ++i)
        {
            float3 t = tap(target, p0 + int2(i - 1, j - 1), frame_dim).rgb;
            sum += wx[i] * wy[j] * t;
            if ((i == 1 || i == 2) && (j == 1 || j == 2))
            {
                lo = min(lo, t);
                hi = max(hi, t);
            }
        }
    }
    float alpha = tap(target, int2(floor(s + 0.5)), frame_dim).a;
    return float4(clamp(sum, lo, hi), alpha);
}

bool insideFrame(float2 s, uint2 frame_dim, float margin)
{
    return all(s >= margin) && all(s <= float2(frame_dim) - 1.0 - margin);
}

// The photo through the warp. A sample off the photo takes the render's own colour, so it adds no loss and no
// gradient: its alpha says "ignore", or with alpha supervision it is the render's own alpha.
[shader("compute")]
[numthreads(8, 8, 1)]
void warpTarget(
    uint3 dtid: SV_DispatchThreadID,
    Texture2D<float4> target,
    Texture2D<float4> rendered,
    StructuredBuffer<float2> table,
    RWTexture2D<float4> warped,
    uniform uint2 frame_dim,
    uniform uint view,
    uniform uint n,
    uniform float2 px_per_mrad,
    uniform uint alpha_supervised)
{
    uint2 pixel = dtid.xy;
    if (any(pixel >= frame_dim)) return;
    float2 s = float2(pixel) + warpFlow(table, view, n, warpCell(float2(pixel), frame_dim, n), px_per_mrad);
    if (insideFrame(s, frame_dim, 0.0))
        warped[pixel] = sampleTarget(target, s, frame_dim);
    else
    {
        float4 own = rendered.Load(int3(pixel, 0));
        warped[pixel] = float4(own.rgb, alpha_supervised != 0u ? own.a : 0.0);
    }
}

void accumulateWarpSum(RWStructuredBuffer<fixed_t> sums, uint index, float value)
{
    if (!isfinite(value) || value == 0.0) return;
#ifdef FIXED_POINT_INT32
    int current;
    InterlockedOr(sums[index], 0, current);
    [allow_uav_condition]
    while (true)
    {
        int previous;
        InterlockedCompareExchange(sums[index], current, asint(asfloat(current) + value), previous);
        if (previous == current) return;
        current = previous;
    }
#else
    InterlockedAdd(sums[index], toFixed(value));
#endif
}

// Per pixel: the residual is the loss's own gradient on the photo's colour (after the ISP, before its
// backward), scaled to a Charbonnier residual's units; the photo's derivative is a central difference on the
// warped copy, per milliradian. Each pixel adds w_k J^T r and w_k rho J^T J to its 4 control points: the
// lumped Hessian bounds the true one from above (the weights sum to one), so the step cannot overshoot. Pixels
// whose neighbours are off the photo or not learned are left out, so the differences stay valid.
[shader("compute")]
[numthreads(8, 8, 1)]
void warpAccumulate(
    uint3 dtid: SV_DispatchThreadID,
    uint3 gid: SV_GroupID,
    Texture2D<float4> warped,
    Texture2D<float4> rendered,
    Texture2D<float4> image_gradient,
    StructuredBuffer<float2> table,
    RWStructuredBuffer<fixed_t> sums,
    uniform uint2 frame_dim,
    uniform uint view,
    uniform uint n,
    uniform float2 px_per_mrad,
    uniform float loss_scale)
{
    uint2 pixel = dtid.xy;
    if (any(pixel >= frame_dim)) return;
    WarpCell cell = warpCell(float2(pixel), frame_dim, n);
    float2 s = float2(pixel) + warpFlow(table, view, n, cell, px_per_mrad);
    int2 p = int2(pixel);
    bool valid = insideFrame(s, frame_dim, 1.0) && insideFrame(float2(pixel), frame_dim, 1.0);
    float4 centre = tap(warped, p, frame_dim);
    float4 right = tap(warped, p + int2(1, 0), frame_dim), left = tap(warped, p - int2(1, 0), frame_dim);
    float4 down = tap(warped, p + int2(0, 1), frame_dim), up = tap(warped, p - int2(0, 1), frame_dim);
    valid = valid && isLearned(centre.a) && isLearned(right.a) && isLearned(left.a) && isLearned(down.a)
            && isLearned(up.a);
    float values[WARP_SUMS] = { 0.0, 0.0, 0.0, 0.0, 0.0 };
    if (valid)
    {
        float3 gx = (right.rgb - left.rgb) * (0.5 * px_per_mrad.x);
        float3 gy = (down.rgb - up.rgb) * (0.5 * px_per_mrad.y);
        float3 r = centre.rgb - rendered.Load(int3(pixel, 0)).rgb;
        float rho = WARP_ROBUST_EPS * rsqrt(dot(r, r) / 3.0 + WARP_ROBUST_EPS * WARP_ROBUST_EPS);
        float3 residual = -loss_scale * image_gradient.Load(int3(pixel, 0)).rgb;
        values[0] = dot(gx, residual);
        values[1] = dot(gy, residual);
        values[2] = rho * dot(gx, gx);
        values[3] = rho * dot(gx, gy);
        values[4] = rho * dot(gy, gy);
    }
    // The lanes of a wave that share a cell sum first: a cell is over 100 pixels wide, so a wave adds once or
    // twice per control point, not once per pixel.
    uint key = cell.base.y * n + cell.base.x;
    uint shard = (gid.x + gid.y * ((frame_dim.x + 7u) / 8u)) % WARP_SHARDS;
    float4 w = warpWeights(cell);
    bool pending = true;
    while (pending)
    {
        if (key == WaveReadLaneFirst(key))
        {
            [unroll]
            for (uint k = 0u; k < 4u; ++k)
            {
                uint point = warpCorner(cell, k, n);
                [unroll]
                for (uint q = 0u; q < WARP_SUMS; ++q)
                {
                    float sum = WaveActiveSum(w[k] * values[q] * WARP_SUM_SCALE);
                    if (WaveIsFirstLane())
                        accumulateWarpSum(sums, (shard * n * n + point) * WARP_SUMS + q, sum);
                }
            }
            pending = false;
        }
    }
}

// One sum over the shards, which it clears for the next visit.
float readWarpSum(RWStructuredBuffer<fixed_t> sums, uint points, uint index)
{
    float total = 0.0;
    for (uint shard = 0u; shard < WARP_SHARDS; ++shard)
    {
        uint at = shard * points * WARP_SUMS + index;
#ifdef FIXED_POINT_INT32
        total += asfloat(sums[at]);
#else
        total += fromFixed(sums[at]);
#endif
        sums[at] = fixed_t(0);
    }
    return total;
}

groupshared float warp_trace[WARP_MAX_POINTS];

// One group, one thread per control point: a Jacobi step in which the smoothness reads the neighbours' old
// values, with a diagonal of 2 x degree so the step bounds the Laplacian from above. Smoothness, the pull to
// zero and the damping are relative to this photo's mean curvature, so they mean the same at any resolution
// and contrast. A step is capped at what the linearization holds; the total at what is still a calibration
// residual (beyond, it is a pose error, the alignment's job).
[shader("compute")]
[numthreads(WARP_MAX_POINTS, 1, 1)]
void warpSolve(
    uint3 tid: SV_GroupThreadID,
    RWStructuredBuffer<float2> table,
    RWStructuredBuffer<fixed_t> sums,
    uniform uint view,
    uniform uint n,
    uniform float2 px_per_mrad,
    uniform float step_fraction,
    uniform float smooth,
    uniform float prior,
    uniform float damping,
    uniform float max_step_px,
    uniform float max_total_px)
{
    uint k = tid.x;
    uint points = n * n;
    bool active = k < points;
    float2 g = 0.0;
    float3 h = 0.0;
    if (active)
    {
        g = float2(readWarpSum(sums, points, k * WARP_SUMS), readWarpSum(sums, points, k * WARP_SUMS + 1u));
        h = float3(readWarpSum(sums, points, k * WARP_SUMS + 2u), readWarpSum(sums, points, k * WARP_SUMS + 3u),
                   readWarpSum(sums, points, k * WARP_SUMS + 4u));
    }
    warp_trace[k] = active ? h.x + h.z : 0.0;
    GroupMemoryBarrierWithGroupSync();
    for (uint half = WARP_MAX_POINTS / 2u; half > 0u; half >>= 1u)
    {
        if (k < half) warp_trace[k] += warp_trace[k + half];
        GroupMemoryBarrierWithGroupSync();
    }
    float tau = warp_trace[0] / (2.0 * float(points));

    uint base = view * points;
    float2 d = active ? table[base + k] : float2(0.0);
    float2 next = d;
    if (active && tau > 0.0)
    {
        int2 at = int2(k % n, k / n);
        float2 lap = 0.0;
        uint degree = 0u;
        int2 offsets[4] = { int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1) };
        [unroll]
        for (uint i = 0u; i < 4u; ++i)
        {
            int2 o = at + offsets[i];
            if (any(o < 0) || any(o >= int(n))) continue;
            lap += d - table[base + uint(o.y) * n + uint(o.x)];
            ++degree;
        }
        float2 rhs = g + smooth * tau * lap + prior * tau * d;
        float diagonal = tau * (2.0 * smooth * float(degree) + prior + damping);
        float a = h.x + diagonal, b = h.y, c = h.z + diagonal;
        float det = a * c - b * b;
        if (det > 0.0)
        {
            float2 delta = float2(c * rhs.x - b * rhs.y, a * rhs.y - b * rhs.x) / det;
            float pixels = length(delta * px_per_mrad);
            if (isfinite(pixels))
            {
                delta *= min(1.0, max_step_px / max(pixels, 1e-12));
                next = d - step_fraction * delta;
                float total = length(next * px_per_mrad);
                next *= min(1.0, max_total_px / max(total, 1e-12));
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();      // every neighbour read above happens before any write
    if (active)
        table[base + k] = next;
}
