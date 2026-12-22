// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// The per-photo ISP keeps Adam's default epsilon: --adam-eps (ADAM_EPS) is the splats' alone.
#undef ADAM_EPS
#define ADAM_EPS 1e-8
#include "optimizers/adam.slang"

// Per view: exposure in stops; 8 chroma latents (or, in the white-balance model, red and blue stops in the
// first two); one response parameter per channel. engine/common/isp.py is the same maths in numpy.
static const uint PPISP_PARAMS = 12;
static const uint PPISP_GRADIENT_SHARDS = 64;
// Rows after the views: the running mean (of the gain 2^e for exposure in the gain gauge), then the anchor
// the centred values are moved to (zero, or the survey-wide appearance of a tile's photos).
static const uint PPISP_EXTRA_ROWS = 2;

static const uint COLOUR_WHITE_BALANCE = 0;
static const uint COLOUR_CHROMA = 1;
static const uint GAUGE_STOPS = 0;
static const uint GAUGE_GAIN = 1;

// Whitening of the four control points' offsets (PPISP, Deutsch et al. 2026, arXiv 2601.18336).
static const float2x2 CHROMA_ZCA_BLUE = float2x2(0.0480542, -0.0043631, -0.0043631, 0.0481283);
static const float2x2 CHROMA_ZCA_RED = float2x2(0.0580570, -0.0179872, -0.0179872, 0.0431061);
static const float2x2 CHROMA_ZCA_GREEN = float2x2(0.0433336, -0.0180537, -0.0180537, 0.0580500);
static const float2x2 CHROMA_ZCA_NEUTRAL = float2x2(0.0128369, -0.0034654, -0.0034654, 0.0128158);
// Floor on the renormalising denominator, as a share of |intensity|: binds only near the pole line of an
// extreme map, and caps the chroma gain at its reciprocal.
static const float CHROMA_MIN_Z = 1e-4;

struct IspParams : IDifferentiable
{
    float exposure;
    float4 chroma_a;    // blue xy, red xy; white balance: red and blue stops in xy
    float4 chroma_b;    // green xy, neutral xy
    float3 response;
};

// The per-photo bilateral grid (#76): cells over x, y and the render's brightness, each holding an exposure
// and the 8 chroma latents, applied in linear light after the global exposure and colour. A zero cell is
// the identity. Python: engine/backend/memory/buffers.py and engine/common/isp.py.
static const uint GRID_LEVELS = 8;                     // brightness levels
static const uint3 GRID = uint3(16, 16, GRID_LEVELS);
static const uint GRID_CELLS = GRID.x * GRID.y * GRID.z;
static const uint GRID_CHANNELS = 9;
static const uint GRID_VALUES = GRID_CELLS * GRID_CHANNELS;
// Per cell: the 9 gradients, then the weight of the supervised pixels it drives (the gauge's weights).
static const uint GRID_SUMS = GRID_CHANNELS + 1u;
static const uint GRID_GRADIENT_SHARDS = 4;

struct LocalParams : IDifferentiable
{
    float exposure;
    float4 chroma_a;
    float4 chroma_b;
};

// The 8 cells around a pixel and their trilinear weights. The guide is the luma of the render itself,
// before any correction, so moving a mean exposure between the grid and the global ISP changes no lookup.
struct GridSlice
{
    uint cell[8];
    float weight[8];
};

// A pixel's position in the grid: the lower corner cell and the fractions towards the next.
void gridPosition(uint2 pixel, uint2 frame_dim, float3 rendered, out uint3 base, out float3 f)
{
    float guide = saturate(dot(rendered, float3(0.299, 0.587, 0.114)));
    float2 uv = float2(pixel) / float2(max(frame_dim, uint2(2u)) - 1u);
    float3 g = float3(saturate(uv), guide) * float3(GRID - 1u);
    base = min(uint3(g), GRID - 2u);
    f = g - float3(base);
}

GridSlice gridSlice(uint2 pixel, uint2 frame_dim, float3 rendered)
{
    uint3 base;
    float3 f;
    gridPosition(pixel, frame_dim, rendered, base, f);
    GridSlice s;
    [unroll]
    for (uint i = 0u; i < 8u; ++i)
    {
        uint3 o = uint3(i & 1u, (i >> 1u) & 1u, i >> 2u);
        float3 w = select(o != 0u, f, 1.0 - f);
        uint3 c = base + o;
        s.cell[i] = (c.z * GRID.y + c.y) * GRID.x + c.x;
        s.weight[i] = w.x * w.y * w.z;
    }
    return s;
}

LocalParams sliceGrid(StructuredBuffer<float> cells, uint view_slot, GridSlice s)
{
    float v[GRID_CHANNELS];
    [unroll]
    for (uint c = 0u; c < GRID_CHANNELS; ++c)
        v[c] = 0.0;
    uint base = view_slot * GRID_VALUES;
    [unroll]
    for (uint i = 0u; i < 8u; ++i)
    {
        [unroll]
        for (uint c = 0u; c < GRID_CHANNELS; ++c)
            v[c] += s.weight[i] * cells[base + s.cell[i] * GRID_CHANNELS + c];
    }
    LocalParams p;
    p.exposure = v[0];
    p.chroma_a = float4(v[1], v[2], v[3], v[4]);
    p.chroma_b = float4(v[5], v[6], v[7], v[8]);
    return p;
}

LocalParams noLocal()
{
    LocalParams p;
    p.exposure = 0.0;
    p.chroma_a = float4(0.0);
    p.chroma_b = float4(0.0);
    return p;
}

// The chroma map as its three columns, acting on (R, G, R + G + B).
struct ChromaMap : IDifferentiable
{
    float3 c0;
    float3 c1;
    float3 c2;
};

[Differentiable]
float decodeSRGB(float x)
{
    return x <= 0.04045 ? x / 12.92 : pow((x + 0.055) / 1.055, 2.4);
}

[Differentiable]
float encodeSRGB(float x)
{
    return x <= 0.0031308 ? 12.92 * x : 1.055 * pow(x, 1.0 / 2.4) - 0.055;
}

[Differentiable]
float cameraResponse(float x, float offset)
{
    float slope = exp2(offset);
    // Extend by the endpoint tangents so out-of-gamut splat colors retain a gradient.
    if (x < 0.0) return x / slope;
    if (x > 1.0) return 1.0 + (x - 1.0) * slope;
    return x / (x + (1.0 - x) * slope);
}

[Differentiable]
float3 cross3(float3 a, float3 b)
{
    return float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}

[Differentiable]
float2 whiten(float2x2 m, float2 v)
{
    return float2(m[0][0] * v.x + m[0][1] * v.y, m[1][0] * v.x + m[1][1] * v.y);
}

// The homography that moves blue (0, 0), red (1, 0), green (0, 1) and neutral (1/3, 1/3) by the whitened
// offsets; zero latents give the identity. Built without an inverse: the moved primaries times diag(lambda),
// with lambda the nullspace of [neutral]x times the moved primaries, then times the inverse of the source
// basis, normalised so that its corner is 1.
[Differentiable]
ChromaMap chromaHomography(float4 chroma_a, float4 chroma_b)
{
    float2 bd = whiten(CHROMA_ZCA_BLUE, chroma_a.xy);
    float2 rd = whiten(CHROMA_ZCA_RED, chroma_a.zw);
    float2 gd = whiten(CHROMA_ZCA_GREEN, chroma_b.xy);
    float2 nd = whiten(CHROMA_ZCA_NEUTRAL, chroma_b.zw);
    float3 tb = float3(bd, 1.0);
    float3 tr = float3(1.0 + rd.x, rd.y, 1.0);
    float3 tg = float3(gd.x, 1.0 + gd.y, 1.0);
    float3 tn = float3(1.0 / 3.0 + nd.x, 1.0 / 3.0 + nd.y, 1.0);
    float3 a = cross3(tn, tb);
    float3 b = cross3(tn, tr);
    float3 c = cross3(tn, tg);
    float3 row0 = float3(a.x, b.x, c.x);
    float3 row1 = float3(a.y, b.y, c.y);
    float3 row2 = float3(a.z, b.z, c.z);
    float3 lambda = cross3(row0, row1);
    if (dot(lambda, lambda) < 1e-20) lambda = cross3(row0, row2);
    if (dot(lambda, lambda) < 1e-20) lambda = cross3(row1, row2);
    float3 p0 = lambda.x * tb;
    float3 p1 = lambda.y * tr;
    float3 p2 = lambda.z * tg;
    // Times the inverse of the source basis (blue, red, green at intensity 1).
    ChromaMap h;
    h.c0 = p1 - p0;
    h.c1 = p2 - p0;
    h.c2 = p0;
    float corner = p0.z;
    if (abs(corner) > 1e-20)
    {
        float inv = 1.0 / corner;
        h.c0 = h.c0 * inv;
        h.c1 = h.c1 * inv;
        h.c2 = h.c2 * inv;
    }
    return h;
}

[Differentiable]
float3 applyChroma(float3 rgb, ChromaMap h)
{
    // Only the light moves: a render's negative values (artefacts) pass as they are. Where the channels had
    // mixed signs summing to about zero, the chromaticity would be undefined, and rounding would blow up.
    float3 light = max(rgb, float3(0.0));
    // The homography acts on (r, g, r + g + b); taken on (r, g, b) instead, with blue's own row, so a small
    // channel beside large ones keeps its precision rather than being what is left of the intensity.
    float3 d0 = h.c0 + h.c2, d1 = h.c1 + h.c2, d2 = h.c2;
    float intensity = light.r + light.g + light.b;
    float3 q = d0 * light.r + d1 * light.g + d2 * light.b;
    float blue = (d0.z - d0.x - d0.y) * light.r + (d1.z - d1.x - d1.y) * light.g + (d2.z - d2.x - d2.y) * light.b;
    float scale = intensity / max(q.z, CHROMA_MIN_Z * intensity + 1e-8);
    return float3(q.x, q.y, blue) * scale + (rgb - light);     // r + g + b = q.z * scale: the intensity is kept
}

// The ISP with the grid's local correction between the global colour and the response (``grid`` off: the
// global ISP alone).
[Differentiable]
float3 applyCorrection(float3 rgb, IspParams p, uint colour_model, LocalParams local, no_diff bool grid)
{
    float3 linear;
    [unroll]
    for (uint c = 0u; c < 3u; ++c)
        linear[c] = decodeSRGB(rgb[c]);
    linear = linear * exp2(p.exposure);
    if (colour_model == COLOUR_CHROMA)
        linear = applyChroma(linear, chromaHomography(p.chroma_a, p.chroma_b));
    else
    {
        // Unit geometric mean for the chromatic gains leaves the common gain in EV.
        float3 wb = float3(p.chroma_a.x, -p.chroma_a.x - p.chroma_a.y, p.chroma_a.y);
        linear = linear * exp2(wb);
    }
    if (grid)
        linear = applyChroma(linear * exp2(local.exposure), chromaHomography(local.chroma_a, local.chroma_b));
    float3 result;
    [unroll]
    for (uint c = 0u; c < 3u; ++c)
        result[c] = encodeSRGB(cameraResponse(linear[c], p.response[c]));
    return result;
}

[Differentiable]
float3 applyISP(float3 rgb, IspParams p, uint colour_model)
{
    return applyCorrection(rgb, p, colour_model, no_diff noLocal(), false);
}

// One parameter of a view as the ISP uses it: minus the views' mean (in the gain gauge, exposure minus log2
// of the mean gain, so the canonical model is as bright as the average photo in linear light), plus the
// anchor.
float centredValue(float value, float mean, float anchor, uint c, uint gauge)
{
    if (c == 0u && gauge == GAUGE_GAIN) return value - log2(max(mean, 1e-30)) + anchor;
    return value - mean + anchor;
}

float centredParam(StructuredBuffer<float> params, uint view_slot, uint num_views, uint c, uint gauge)
{
    return centredValue(params[view_slot * PPISP_PARAMS + c], params[num_views * PPISP_PARAMS + c],
                        params[(num_views + 1u) * PPISP_PARAMS + c], c, gauge);
}

IspParams centredParams(StructuredBuffer<float> params, uint view_slot, uint num_views, uint gauge)
{
    float v[PPISP_PARAMS];
    [unroll]
    for (uint c = 0u; c < PPISP_PARAMS; ++c)
        v[c] = centredParam(params, view_slot, num_views, c, gauge);
    IspParams p;
    p.exposure = v[0];
    p.chroma_a = float4(v[1], v[2], v[3], v[4]);
    p.chroma_b = float4(v[5], v[6], v[7], v[8]);
    p.response = float3(v[9], v[10], v[11]);
    return p;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void ppispForward(
    uint3 dtid: SV_DispatchThreadID,
    RWTexture2D<float4> output_image,
    RWTexture2D<float4> ppisp_image,
    StructuredBuffer<float> params,
    uniform uint2 frame_dim,
    uniform uint view_slot,
    uniform uint num_views,
    uniform uint gauge,
    uniform uint colour_model,
    StructuredBuffer<float> grid_cells,
    uniform uint use_grid)
{
    uint2 pixel = dtid.xy;
    if (any(pixel >= frame_dim)) return;
    // The rasterizer has already applied the fitted lens gain.
    float4 rgba = output_image[pixel];
    bool grid = use_grid != 0u;
    LocalParams local = grid ? sliceGrid(grid_cells, view_slot, gridSlice(pixel, frame_dim, rgba.rgb)) : noLocal();
    ppisp_image[pixel] = float4(applyCorrection(rgba.rgb, centredParams(params, view_slot, num_views, gauge),
                                                colour_model, local, grid), rgba.a);
}

// The ISP of given parameters on an image in place: the viewer's "as photo" (12 parameters, already centred).
[shader("compute")]
[numthreads(8, 8, 1)]
void ppispApply(
    uint3 dtid: SV_DispatchThreadID,
    RWTexture2D<float4> image,
    StructuredBuffer<float> params,
    uniform uint2 frame_dim,
    uniform uint colour_model)
{
    uint2 pixel = dtid.xy;
    if (any(pixel >= frame_dim)) return;
    IspParams p;
    p.exposure = params[0];
    p.chroma_a = float4(params[1], params[2], params[3], params[4]);
    p.chroma_b = float4(params[5], params[6], params[7], params[8]);
    p.response = float3(params[9], params[10], params[11]);
    float4 rgba = image[pixel];
    image[pixel] = float4(saturate(applyISP(rgba.rgb, p, colour_model)), rgba.a);
}

void accumulateGradient(RWStructuredBuffer<fixed_t> gradients, uint index, float value)
{
    if (!isfinite(value)) return;
#ifdef FIXED_POINT_INT32
    // Keep fp32 range and precision when int64 buffer atomics are unavailable.
    int current;
    InterlockedOr(gradients[index], 0, current);
    [allow_uav_condition]
    while (true)
    {
        int previous;
        InterlockedCompareExchange(gradients[index], current, asint(asfloat(current) + value), previous);
        if (previous == current) return;
        current = previous;
    }
#else
    InterlockedAdd(gradients[index], toFixed(value));
#endif
}

// One pixel's backward: the render's gradient in place, and the parameters' (and the grid's) gradients.
void backwardPixel(uint2 pixel, float4 seed, RWTexture2D<float4> output_image, RWTexture2D<float4> image_gradient,
                   StructuredBuffer<float> params, uint view_slot, uint num_views, uint gauge, uint colour_model,
                   LocalParams grid_local, bool grid, out IspParams dp, out LocalParams dlocal)
{
    var rgb = diffPair(output_image[pixel].rgb);
    var p = diffPair(centredParams(params, view_slot, num_views, gauge));
    var local = diffPair(grid_local);
    bwd_diff(applyCorrection)(rgb, p, colour_model, local, grid, seed.rgb);
    image_gradient[pixel] = float4(rgb.d, seed.a);
    dp = p.d;
    dlocal = local.d;
}

// The wave's sums of the parameters' gradients, one shard per group.
void addParamSums(RWStructuredBuffer<fixed_t> gradients, IspParams d, uint shard)
{
    float sums[PPISP_PARAMS];
    sums[0] = WaveActiveSum(d.exposure);
    float4 a = WaveActiveSum(d.chroma_a);
    float4 b = WaveActiveSum(d.chroma_b);
    float3 r = WaveActiveSum(d.response);
    sums[1] = a.x; sums[2] = a.y; sums[3] = a.z; sums[4] = a.w;
    sums[5] = b.x; sums[6] = b.y; sums[7] = b.z; sums[8] = b.w;
    sums[9] = r.x; sums[10] = r.y; sums[11] = r.z;
    if (WaveIsFirstLane())
    {
        uint base = shard * PPISP_PARAMS;
        [unroll]
        for (uint c = 0u; c < PPISP_PARAMS; ++c)
            if (sums[c] != 0.0) accumulateGradient(gradients, base + c, sums[c]);
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
void ppispBackward(
    uint3 dtid: SV_DispatchThreadID,
    uint3 gid: SV_GroupID,
    RWTexture2D<float4> output_image,
    RWTexture2D<float4> image_gradient,
    StructuredBuffer<float> params,
    RWStructuredBuffer<fixed_t> gradients,
    uniform uint2 frame_dim,
    uniform uint view_slot,
    uniform uint num_views,
    uniform uint gauge,
    uniform uint colour_model)
{
    uint2 pixel = dtid.xy;
    if (any(pixel >= frame_dim)) return;
    float4 seed = image_gradient[pixel];
    // The loss already zeros and reweights the STBN samples.
    if (all(seed.rgb == 0.0)) return;
    IspParams dp;
    LocalParams dlocal;
    backwardPixel(pixel, seed, output_image, image_gradient, params, view_slot, num_views, gauge, colour_model,
                  noLocal(), false, dp, dlocal);
    addParamSums(gradients, dp, (gid.x + gid.y * ((frame_dim.x + 7u) / 8u)) % PPISP_GRADIENT_SHARDS);
}

// The grid's sums of one group of 8 x 8 pixels (#76). Each pixel puts its 10 values and its place in
// group-shared memory; then each thread sums one (value, brightness level) pair over the 64 pixels, in pixel
// order (the same result every run), and adds each cell's sum once. A cell is wider than 8 pixels from frames
// of 121 pixels on, so a group touches at most 3 x 3 cell columns and rows.
static const uint GRID_GROUP = 64u;
groupshared float grid_shared_values[GRID_SUMS][GRID_GROUP + 1u];   // + 1: the 10 rows fall in different banks
groupshared float4 grid_shared_place[GRID_GROUP];                     // fx, fy, fz, then dx, dy, z packed

[shader("compute")]
[numthreads(8, 8, 1)]
void ppispBackwardGrid(
    uint3 dtid: SV_DispatchThreadID,
    uint3 gid: SV_GroupID,
    uint index: SV_GroupIndex,
    RWTexture2D<float4> output_image,
    RWTexture2D<float4> image_gradient,
    StructuredBuffer<float> params,
    RWStructuredBuffer<fixed_t> gradients,
    uniform uint2 frame_dim,
    uniform uint view_slot,
    uniform uint num_views,
    uniform uint gauge,
    uniform uint colour_model,
    StructuredBuffer<float> grid_cells,
    RWStructuredBuffer<fixed_t> grid_gradients)
{
    uint2 pixel = dtid.xy;
    float4 seed = float4(0.0);
    bool inside = all(pixel < frame_dim);
    if (inside)
        seed = image_gradient[pixel];
    // The loss already zeros and reweights the STBN samples.
    bool active = inside && any(seed.rgb != 0.0);

    // The cell columns and rows of the group's first and last pixels (the group's first pixel is in the frame).
    uint3 first, last;
    float3 unused;
    gridPosition(gid.xy * 8u, frame_dim, float3(0.0), first, unused);
    gridPosition(min(gid.xy * 8u + 7u, frame_dim - 1u), frame_dim, float3(0.0), last, unused);
    uint2 span = last.xy - first.xy;                               // at most 14 (4 bits) for any frame

    IspParams dp;
    dp.exposure = 0.0;
    dp.chroma_a = float4(0.0);
    dp.chroma_b = float4(0.0);
    dp.response = float3(0.0);
    LocalParams dlocal = noLocal();
    float v[GRID_SUMS];
    [unroll]
    for (uint c = 0u; c < GRID_SUMS; ++c)
        v[c] = 0.0;
    uint3 base = first;                                            // unsupervised pixels: zero values
    float3 f = float3(0.0);
    uint tiles_x = (frame_dim.x + 7u) / 8u;
    uint shard_base = ((gid.x + gid.y * tiles_x) % GRID_GRADIENT_SHARDS) * GRID_CELLS * GRID_SUMS;
    if (active)
    {
        float3 rendered = output_image[pixel].rgb;
        gridPosition(pixel, frame_dim, rendered, base, f);
        GridSlice slice = gridSlice(pixel, frame_dim, rendered);
        backwardPixel(pixel, seed, output_image, image_gradient, params, view_slot, num_views, gauge, colour_model,
                      sliceGrid(grid_cells, view_slot, slice), true, dp, dlocal);
        v[0] = dlocal.exposure;
        v[1] = dlocal.chroma_a.x; v[2] = dlocal.chroma_a.y; v[3] = dlocal.chroma_a.z; v[4] = dlocal.chroma_a.w;
        v[5] = dlocal.chroma_b.x; v[6] = dlocal.chroma_b.y; v[7] = dlocal.chroma_b.z; v[8] = dlocal.chroma_b.w;
        v[9] = 1.0;
    }
    addParamSums(gradients, dp, (gid.x + gid.y * tiles_x) % PPISP_GRADIENT_SHARDS);

    [unroll]
    for (uint c = 0u; c < GRID_SUMS; ++c)
        grid_shared_values[c][index] = v[c];
    uint2 d = base.xy - first.xy;
    grid_shared_place[index] = float4(f, asfloat(d.x | (d.y << 4u) | (base.z << 8u)));
    GroupMemoryBarrierWithGroupSync();

    // The levels the group's supervised pixels touch: the others stay zero, so their sums are skipped.
    uint z_low = GRID_LEVELS, z_high = 0u;
    for (uint j = 0u; j < GRID_GROUP; ++j)
    {
        if (grid_shared_values[GRID_CHANNELS][j] == 0.0) continue;  // not supervised
        uint z = asuint(grid_shared_place[j].w) >> 8u;
        z_low = min(z_low, z);
        z_high = max(z_high, z + 1u);
    }
    // Each thread owns one (value, level) pair of those levels and sums the pixels on that level into the cell
    // columns and rows the group touches, 2 x 2 at a time: one block for most groups, more where it spans a
    // cell's edge. The pairs fill the first threads, so a group on few levels leaves its other waves idle.
    uint2 positions = span + 2u;
    uint pairs = z_low <= z_high ? GRID_SUMS * (min(z_high, GRID_LEVELS - 1u) - z_low + 1u) : 0u;
    for (uint q = index; q < pairs; q += GRID_GROUP)
    {
        uint c = q % GRID_SUMS, l = z_low + q / GRID_SUMS;
        for (uint block_y = 0u; block_y < positions.y; block_y += 2u)
            for (uint block_x = 0u; block_x < positions.x; block_x += 2u)
            {
                float sums[4];
                [unroll]
                for (uint i = 0u; i < 4u; ++i)
                    sums[i] = 0.0;
                for (uint j = 0u; j < GRID_GROUP; ++j)
                {
                    float4 place = grid_shared_place[j];
                    uint packed = asuint(place.w);
                    uint z = packed >> 8u;
                    float wz = l == z ? 1.0 - place.z : (l == z + 1u ? place.z : 0.0);
                    if (wz == 0.0) continue;
                    float value = wz * grid_shared_values[c][j];
                    int2 d = int2(packed & 15u, (packed >> 4u) & 15u) - int2(block_x, block_y);
                    [unroll]
                    for (int y = 0; y < 2; ++y)
                    {
                        float wy = d.y == y ? 1.0 - place.y : (d.y + 1 == y ? place.y : 0.0);
                        [unroll]
                        for (int x = 0; x < 2; ++x)
                            sums[y * 2 + x] += value * wy * (d.x == x ? 1.0 - place.x : (d.x + 1 == x ? place.x : 0.0));
                    }
                }
                [unroll]
                for (uint i = 0u; i < 4u; ++i)
                {
                    uint2 cell_xy = first.xy + uint2(block_x + i % 2u, block_y + i / 2u);
                    if (sums[i] != 0.0 && all(cell_xy < GRID.xy))
                        accumulateGradient(grid_gradients,
                                           shard_base + ((l * GRID.y + cell_xy.y) * GRID.x + cell_xy.x) * GRID_SUMS + c,
                                           sums[i]);
                }
            }
    }
}

// The views' mean of one parameter, as centredParam reads it: of the gain 2^e for exposure in the gain gauge.
float meanTerm(float value, uint c, uint gauge)
{
    return c == 0u && gauge == GAUGE_GAIN ? exp2(value) : value;
}

[shader("compute")]
[numthreads(PPISP_PARAMS, 1, 1)]
void ppispAdamStep(
    uint3 dtid: SV_DispatchThreadID,
    RWStructuredBuffer<float> params,
    RWStructuredBuffer<float> moments,
    RWStructuredBuffer<fixed_t> gradients,
    uniform uint view_slot,
    uniform uint num_views,
    uniform float inv_pixels,
    uniform float lr_scale,
    uniform uint visit,
    uniform uint gauge,
    uniform float lr_chroma,
    uniform float lr_response,
    uniform uint adagrad,
    uniform uint colour_model)
{
    uint c = dtid.x;
    float grad = 0.0;
    for (uint shard = 0u; shard < PPISP_GRADIENT_SHARDS; ++shard)
    {
        uint index = shard * PPISP_PARAMS + c;
#ifdef FIXED_POINT_INT32
        grad += asfloat(gradients[index]);
#else
        grad += fromFixed(gradients[index]);
#endif
        gradients[index] = fixed_t(0);
    }
    // Exposure, colour (chroma latents, or in the white-balance model the first two only), response.
    float lr = c == 0u ? 0.04 : (c < 9u ? lr_chroma : lr_response);
    if (colour_model == COLOUR_WHITE_BALANCE && c >= 3u && c < 9u) lr = 0.0;
    if (lr == 0.0 || lr_scale == 0.0 || !isfinite(grad)) return;

    uint index = view_slot * PPISP_PARAMS + c;
    uint mean = num_views * PPISP_PARAMS + c;
    // Adam works on the value the ISP uses, so the prior pulls the photo towards the canonical look.
    float p = centredValue(params[index], params[mean], params[(num_views + 1u) * PPISP_PARAMS + c], c, gauge);
    float m = moments[2u * index], v = moments[2u * index + 1u];
    // Keep the response near sRGB when exposure and colour explain the same error.
    float prior = c < 9u ? 0.002 : 0.05;
    float g = grad * inv_pixels + prior * p;
    float next;
    if (adagrad != 0u)
    {
        // AdaGrad's step decays with the visits on its own; 2.5 times Adam's rates puts exposure at 0.1.
        v += g * g;
        next = p - 2.5 * lr * lr_scale * g / (sqrt(v) + ADAM_EPSILON);
    }
    else
    {
        float bc1 = 1.0 - pow(ADAM_BETA1, float(visit));
        float bc2 = 1.0 - pow(ADAM_BETA2, float(visit));
        next = adam_scalar(p, g, m, v, lr * lr_scale, bc1, bc2);
    }
    moments[2u * index] = m;
    moments[2u * index + 1u] = v;

    // Keeping the running mean current projects all views back to the gauge after a sparse update.
    float previous = params[index];
    float updated = previous + (next - p);
    params[index] = updated;
    params[mean] += (meanTerm(updated, c, gauge) - meanTerm(previous, c, gauge)) / float(num_views);
}

// The running means again from all views, so float rounding of the incremental updates cannot build up.
[shader("compute")]
[numthreads(PPISP_PARAMS, 1, 1)]
void ppispRecentre(
    uint3 dtid: SV_DispatchThreadID,
    RWStructuredBuffer<float> params,
    uniform uint num_views,
    uniform uint gauge)
{
    uint c = dtid.x;
    float sum = 0.0;
    for (uint view = 0u; view < num_views; ++view)
        sum += meanTerm(params[view * PPISP_PARAMS + c], c, gauge);
    params[num_views * PPISP_PARAMS + c] = sum / float(num_views);
}

// The grid's step for the active view (#76), in three dispatches: the gradient (data and smoothness, from the
// old cells), AdaGrad, then the gauge.

// One thread per (cell, sum): the data gradient summed over the shards plus the total-variation gradient over
// the 6 neighbours, each axis averaged over its edges; the weight of the cell as it is.
[shader("compute")]
[numthreads(256, 1, 1)]
void gridGradient(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<float> grid_cells,
    RWStructuredBuffer<fixed_t> grid_gradients,
    RWStructuredBuffer<float> grid_step,
    uniform uint view_slot,
    uniform float inv_pixels,
    uniform float tv_weight)
{
    uint i = dtid.x;
    if (i >= GRID_CELLS * GRID_SUMS) return;
    float sum = 0.0;
    for (uint shard = 0u; shard < GRID_GRADIENT_SHARDS; ++shard)
    {
        uint index = shard * GRID_CELLS * GRID_SUMS + i;
#ifdef FIXED_POINT_INT32
        sum += asfloat(grid_gradients[index]);
#else
        sum += fromFixed(grid_gradients[index]);
#endif
        grid_gradients[index] = fixed_t(0);
    }
    uint c = i % GRID_SUMS, cell = i / GRID_SUMS;
    if (c == GRID_CHANNELS)
    {
        grid_step[i] = sum;
        return;
    }
    uint x = cell % GRID.x, y = (cell / GRID.x) % GRID.y, l = cell / (GRID.x * GRID.y);
    uint at = view_slot * GRID_VALUES + cell * GRID_CHANNELS + c;
    float value = grid_cells[at];
    float3 per_edge = tv_weight / (6.0 * float3((GRID.x - 1u) * GRID.y * GRID.z, GRID.x * (GRID.y - 1u) * GRID.z,
                                                GRID.x * GRID.y * (GRID.z - 1u)));
    uint3 stride = uint3(GRID_CHANNELS, GRID.x * GRID_CHANNELS, GRID.x * GRID.y * GRID_CHANNELS);
    float g = sum * inv_pixels;
    if (x > 0u) g += (value - grid_cells[at - stride.x]) * per_edge.x;
    if (x + 1u < GRID.x) g += (value - grid_cells[at + stride.x]) * per_edge.x;
    if (y > 0u) g += (value - grid_cells[at - stride.y]) * per_edge.y;
    if (y + 1u < GRID.y) g += (value - grid_cells[at + stride.y]) * per_edge.y;
    if (l > 0u) g += (value - grid_cells[at - stride.z]) * per_edge.z;
    if (l + 1u < GRID.z) g += (value - grid_cells[at + stride.z]) * per_edge.z;
    grid_step[i] = isfinite(g) ? g : 0.0;
}

// One thread per cell value: AdaGrad, its accumulator from zero (a few hundred updates a run settle it).
[shader("compute")]
[numthreads(256, 1, 1)]
void gridAdagradStep(
    uint3 dtid: SV_DispatchThreadID,
    RWStructuredBuffer<float> grid_cells,
    RWStructuredBuffer<float> grid_accumulator,
    StructuredBuffer<float> grid_step,
    uniform uint view_slot,
    uniform float lr)
{
    uint i = dtid.x;
    if (i >= GRID_VALUES) return;
    float g = grid_step[(i / GRID_CHANNELS) * GRID_SUMS + i % GRID_CHANNELS];
    uint at = view_slot * GRID_VALUES + i;
    float a = grid_accumulator[at] + g * g;
    grid_accumulator[at] = a;
    grid_cells[at] -= lr * g / (sqrt(a) + 1e-15);
}

groupshared float gauge_sums[256][GRID_SUMS];

// One group: the weighted mean of each channel over the cells, by how much of this photo's supervised pixels
// each cell drives, moves from the grid to the view's global ISP. Exposures compose exactly (2^a 2^b, and the
// guide reads the uncorrected render), so the photo's rendering is unchanged; chroma to first order. The grid
// then holds only the variation across the photo, never its mean. In the white-balance colour model the
// global ISP has no chroma latents, and only exposure moves.
[shader("compute")]
[numthreads(256, 1, 1)]
void gridGauge(
    uint3 tid: SV_GroupThreadID,
    RWStructuredBuffer<float> grid_cells,
    StructuredBuffer<float> grid_step,
    RWStructuredBuffer<float> params,
    uniform uint view_slot,
    uniform uint num_views,
    uniform uint gauge,
    uniform uint colour_model)
{
    uint t = tid.x;
    uint base = view_slot * GRID_VALUES;
    float acc[GRID_SUMS];
    [unroll]
    for (uint c = 0u; c < GRID_SUMS; ++c)
        acc[c] = 0.0;
    for (uint cell = t; cell < GRID_CELLS; cell += 256u)
    {
        float w = grid_step[cell * GRID_SUMS + GRID_CHANNELS];
        acc[GRID_CHANNELS] += w;
        [unroll]
        for (uint c = 0u; c < GRID_CHANNELS; ++c)
            acc[c] += w * grid_cells[base + cell * GRID_CHANNELS + c];
    }
    [unroll]
    for (uint c = 0u; c < GRID_SUMS; ++c)
        gauge_sums[t][c] = acc[c];
    GroupMemoryBarrierWithGroupSync();
    for (uint half = 128u; half > 0u; half >>= 1u)
    {
        if (t < half)
        {
            [unroll]
            for (uint c = 0u; c < GRID_SUMS; ++c)
                gauge_sums[t][c] += gauge_sums[t + half][c];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    float total = gauge_sums[0][GRID_CHANNELS];
    if (!(total > 0.0)) return;
    float mean[GRID_CHANNELS];
    [unroll]
    for (uint c = 0u; c < GRID_CHANNELS; ++c)
        mean[c] = c == 0u || colour_model == COLOUR_CHROMA ? gauge_sums[0][c] / total : 0.0;
    for (uint cell = t; cell < GRID_CELLS; cell += 256u)
    {
        [unroll]
        for (uint c = 0u; c < GRID_CHANNELS; ++c)
            grid_cells[base + cell * GRID_CHANNELS + c] -= mean[c];
    }
    if (t < GRID_CHANNELS && isfinite(mean[t]))
    {
        // The global ISP's parameter of the same meaning has the same index; its running mean follows.
        uint index = view_slot * PPISP_PARAMS + t;
        float previous = params[index];
        float updated = previous + mean[t];
        params[index] = updated;
        params[num_views * PPISP_PARAMS + t] += (meanTerm(updated, t, gauge) - meanTerm(previous, t, gauge))
                                                 / float(num_views);
    }
}
