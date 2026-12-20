// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// The normal consistency (#52): at each pixel the rendered normal N = sum w_i n_i (forward_depth.slang) is held to
// the normal of the rendered surface, from the cross product of the view points at the four neighbours' depths
// (z = E / W + depth_origin, the expected depth of a pixel the model covers at least half, W its alpha). The loss
// of the pair, both normalised, is l = s + sqrt(s) with s = (1 - cos) / 2, as 2DGS's normal term with a square
// root that keeps pulling near the end. Sum over the pixels where the colour loss looks, weighted.
//
// Per pixel this writes dL/dN and a = dL/dz / W (normal_grad), and ebar = E / W, z and dot(dL/dN, N) (normal_aux),
// what the backward needs (median_depth_grad.slang). A pixel's depth reaches the four losses around it: each
// thread gathers them, recomputing its neighbours' gradients, so nothing is scattered. With STBN, a depth gradient
// that falls on a pixel the step does not sample is lost: the backward visits only the sampled ones.

#include "../common/stbn.slang"
#include "../common/camera.slang"
#include "target_alpha.slang"

static const float MIN_COVER = 0.5;   // the alpha below which a pixel has no surface, as the median's

// The view point at pixel position q and view depth z: projectMeanToPixel's inverse.
[Differentiable]
float3 viewPoint(no_diff float2 q, float z, no_diff float4x4 P, no_diff float2 size)
{
    float2 ndc = q / size * 2.0 - 1.0;
    float w = P[3][2] * z + P[3][3];
    float x = (ndc.x * w - P[0][2] * z - P[0][3]) / P[0][0];
    float y = (ndc.y * w - P[1][2] * z - P[1][3]) / P[1][1];
    return float3(x, y, z);
}

// The surface's normal at q, unnormalised, facing the camera.
[Differentiable]
float3 depthNormal(float zl, float zr, float zu, float zd, no_diff float zc, no_diff float2 q,
                   no_diff float4x4 P, no_diff float2 size)
{
    float3 dx = viewPoint(q + float2(1.0, 0.0), zr, P, size) - viewPoint(q - float2(1.0, 0.0), zl, P, size);
    float3 dy = viewPoint(q + float2(0.0, 1.0), zd, P, size) - viewPoint(q - float2(0.0, 1.0), zu, P, size);
    float3 n = cross(dx, dy);
    return dot(detach(n), viewPoint(q, zc, P, size)) > 0.0 ? -n : n;
}

[Differentiable]
float normalPairLoss(float3 N, float zl, float zr, float zu, float zd, no_diff float zc, no_diff float2 q,
                     no_diff float4x4 P, no_diff float2 size)
{
    float3 nd = depthNormal(zl, zr, zu, zd, zc, q, P, size);
    float s = 0.5 - 0.5 * dot(normalize(N), normalize(nd));
    return s + sqrt(max(s, 1e-12));
}

struct NormalInputs
{
    RWTexture2D<float4> target_image;
    Texture2D<float4> output_image;
    Texture2D<float2> depth_image;
    Texture2D<float4> normal_image;
    StructuredBuffer<uint> stbn_table;
    uint2 stbn_dims;
    uint stbn_slice;
    uint stbn_tile_pixels;
    int2 frame_dim;
    float depth_origin;

    bool inFrame(int2 p) { return all(p >= 0) && all(p < frame_dim); }

    // The pixel's surface depth z and alpha W; false where it has none.
    bool surface(int2 p, out float z, out float W)
    {
        z = 0.0;
        W = 0.0;
        if (!inFrame(p)) return false;
        W = output_image[p].a;
        if (W < MIN_COVER) return false;
        z = depth_image[p].x / W + depth_origin;
        return true;
    }

    // The loss's gradient at pixel p (unweighted): on its N, and on the depths of its left, right, upper and
    // lower neighbours. False where there is no loss.
    bool grads(int2 p, CameraData cam, out float3 dN, out float4 dz)
    {
        dN = float3(0.0);
        dz = float4(0.0);
        if (!inFrame(p) || !stbnSelected(stbn_table, uint2(p), stbn_dims, stbn_slice, stbn_tile_pixels)
            || !isLearned(target_image[p].a))
            return false;
        float zc, zl, zr, zu, zd, W;
        if (!surface(p, zc, W) || !surface(p - int2(1, 0), zl, W) || !surface(p + int2(1, 0), zr, W)
            || !surface(p - int2(0, 1), zu, W) || !surface(p + int2(0, 1), zd, W))
            return false;
        float3 N = normal_image[p].xyz;
        float2 q = float2(p) + 0.5;
        float3 nd = depthNormal(zl, zr, zu, zd, zc, q, cam.proj_matrix, cam.image_size);
        if (dot(N, N) < 1e-12 || dot(nd, nd) < 1e-24)
            return false;
        var dpN = diffPair(N);
        var dpl = diffPair(zl);
        var dpr = diffPair(zr);
        var dpu = diffPair(zu);
        var dpd = diffPair(zd);
        bwd_diff(normalPairLoss)(dpN, dpl, dpr, dpu, dpd, zc, q, cam.proj_matrix, cam.image_size, 1.0);
        dN = dpN.d;
        dz = float4(dpl.d, dpr.d, dpu.d, dpd.d);
        return true;
    }
};

[shader("compute")]
[numthreads(16, 16, 1)]
void normalConsistencyGrad(
    uint3 dtid: SV_DispatchThreadID,
    RWTexture2D<float4> target_image,
    Texture2D<float4> output_image,
    Texture2D<float2> depth_image,
    Texture2D<float4> normal_image,
    StructuredBuffer<CameraData> camera,
    RWTexture2D<float4> normal_grad,
    RWTexture2D<float4> normal_aux,
    StructuredBuffer<uint> stbn_table,
    uniform uint2 stbn_dims,
    uniform uint stbn_slice,
    uniform uint stbn_tile_pixels,
    uniform uint2 frame_dim,
    uniform float depth_origin,
    uniform float weight)
{
    int2 p = int2(dtid.xy);
    if (dtid.x >= frame_dim.x || dtid.y >= frame_dim.y) return;
    NormalInputs in;
    in.target_image = target_image;
    in.output_image = output_image;
    in.depth_image = depth_image;
    in.normal_image = normal_image;
    in.stbn_table = stbn_table;
    in.stbn_dims = stbn_dims;
    in.stbn_slice = stbn_slice;
    in.stbn_tile_pixels = stbn_tile_pixels;
    in.frame_dim = int2(frame_dim);
    in.depth_origin = depth_origin;
    CameraData cam = camera[0];
    float scale = weight * stbnWeight(stbn_tile_pixels);

    float3 dN;
    float4 dz;
    float3 g = in.grads(p, cam, dN, dz) ? dN * scale : float3(0.0);
    // This pixel is the right neighbour's left, the left's right, the lower's upper and the upper's lower.
    float gz = 0.0;
    if (in.grads(p + int2(1, 0), cam, dN, dz)) gz += dz.x;
    if (in.grads(p - int2(1, 0), cam, dN, dz)) gz += dz.y;
    if (in.grads(p + int2(0, 1), cam, dN, dz)) gz += dz.z;
    if (in.grads(p - int2(0, 1), cam, dN, dz)) gz += dz.w;

    float z, W;
    bool has = in.surface(p, z, W);
    float ebar = has ? depth_image[p].x / W : 0.0;
    normal_grad[p] = float4(g, has ? gz * scale / W : 0.0);
    normal_aux[p] = float4(ebar, z, dot(g, normal_image[p].xyz), 0.0);
}
