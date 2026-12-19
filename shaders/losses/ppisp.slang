// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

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

[Differentiable]
float3 applyISP(float3 rgb, IspParams p, uint colour_model)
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
    float3 result;
    [unroll]
    for (uint c = 0u; c < 3u; ++c)
        result[c] = encodeSRGB(cameraResponse(linear[c], p.response[c]));
    return result;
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
    uniform uint colour_model)
{
    uint2 pixel = dtid.xy;
    if (any(pixel >= frame_dim)) return;
    // The rasterizer has already applied the fitted lens gain.
    float4 rgba = output_image[pixel];
    ppisp_image[pixel] = float4(applyISP(rgba.rgb, centredParams(params, view_slot, num_views, gauge), colour_model),
                                rgba.a);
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

    var rgb = diffPair(output_image[pixel].rgb);
    var p = diffPair(centredParams(params, view_slot, num_views, gauge));
    bwd_diff(applyISP)(rgb, p, colour_model, seed.rgb);
    image_gradient[pixel] = float4(rgb.d, seed.a);

    float sums[PPISP_PARAMS];
    sums[0] = WaveActiveSum(p.d.exposure);
    float4 a = WaveActiveSum(p.d.chroma_a);
    float4 b = WaveActiveSum(p.d.chroma_b);
    float3 r = WaveActiveSum(p.d.response);
    sums[1] = a.x; sums[2] = a.y; sums[3] = a.z; sums[4] = a.w;
    sums[5] = b.x; sums[6] = b.y; sums[7] = b.z; sums[8] = b.w;
    sums[9] = r.x; sums[10] = r.y; sums[11] = r.z;
    if (WaveIsFirstLane())
    {
        uint tiles_x = (frame_dim.x + 7u) / 8u;
        uint shard = (gid.x + gid.y * tiles_x) % PPISP_GRADIENT_SHARDS;
        uint base = shard * PPISP_PARAMS;
        [unroll]
        for (uint c = 0u; c < PPISP_PARAMS; ++c)
            if (sums[c] != 0.0) accumulateGradient(gradients, base + c, sums[c]);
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
