// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// The depth distortion loss (#52): per pixel, how spread along the ray the weight is, as the weighted variance of
// ln(depth) (median_depth_grad.slang has the formula and its gradient). Its dL/dD is the weight where the colour
// loss looks (sampled, and a pixel it learns), zero elsewhere; the backward takes it from there. Sum over pixels,
// no 1/N, as the image loss sums over pixels.

#include "../common/stbn.slang"
#include "target_alpha.slang"

[shader("compute")]
[numthreads(16, 16, 1)]
void depthDistortionGrad(
    uint3 dtid: SV_DispatchThreadID,
    RWTexture2D<float4> target_image,
    RWTexture2D<float> dL_dDist,
    StructuredBuffer<uint> stbn_table,
    uniform uint2 stbn_dims,
    uniform uint stbn_slice,
    uniform uint stbn_tile_pixels,
    uniform uint2 frame_dim,
    uniform float weight)
{
    uint2 p = dtid.xy;
    if (p.x >= frame_dim.x || p.y >= frame_dim.y) return;
    bool looked = stbnSelected(stbn_table, p, stbn_dims, stbn_slice, stbn_tile_pixels)
                  && isLearned(target_image[p].a);
    dL_dDist[p] = looked ? weight * stbnWeight(stbn_tile_pixels) : 0.0;
}
