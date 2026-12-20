// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// The alignment-points depth loss (#52): where the alignment saw a 3D point in this photo, the rendered surface
// (the median depth, forward_depth.slang) should be at the point's depth. Per point the loss is
// w * |M - z| / z, the relative error, so the weight means the same at any scale of the scene; its gradient
// on the median depth goes to dL_dM, which the backward gives to the median's splat (backward_persplat.slang).
// Sum over points, no 1/N, as the image loss sums over pixels.

#include "../common/types.slang"
#include "../common/stbn.slang"

// forward_depth.slang's mark for a pixel without a median depth.
static const float NO_SURFACE_BELOW = -1.0e38;

// dL_dM is written only at the points: the rest of the image must be zero for every step.
[shader("compute")]
[numthreads(16, 16, 1)]
void clearDepthGradient(
    uint3 dtid: SV_DispatchThreadID,
    RWTexture2D<float> dL_dM,
    uniform uint2 frame_dim)
{
    if (dtid.x >= frame_dim.x || dtid.y >= frame_dim.y) return;
    dL_dM[dtid.xy] = 0.0;
}

// One thread per point of this photo: points[first + i] = (world x, y, z, asfloat(pixel x | pixel y << 16)).
// The host keeps one point per pixel, so the stores never collide.
[shader("compute")]
[numthreads(256, 1, 1)]
void depthPointsGrad(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<float4> points,
    StructuredBuffer<CameraData> camera,
    RWTexture2D<float2> depth_image,
    RWTexture2D<float> dL_dM,
    StructuredBuffer<uint> stbn_table,
    uniform uint2 stbn_dims,
    uniform uint stbn_slice,
    uniform uint stbn_tile_pixels,
    uniform uint first,
    uniform uint count,
    uniform float depth_origin,
    uniform float weight)
{
    if (dtid.x >= count) return;
    float4 point = points[first + dtid.x];
    uint packed = asuint(point.w);
    uint2 p = uint2(packed & 0xFFFFu, packed >> 16);
    // The image loss leaves the pixels the noise mask skips this step; so does this one, with the same scale.
    if (!stbnSelected(stbn_table, p, stbn_dims, stbn_slice, stbn_tile_pixels)) return;
    float median = depth_image[p].y;
    if (median < NO_SURFACE_BELOW) return;   // nothing hides half of this pixel yet
    // The same view depth as the projection's depth_vs (project.slang), minus the forward's origin.
    float z = mul(camera[0].view_matrix, float4(point.xyz, 1.0)).z;
    if (z <= 0.0) return;
    float target = z - depth_origin;
    float residual = median - target;
    if (residual == 0.0) return;
    dL_dM[p] = weight * sign(residual) / z * stbnWeight(stbn_tile_pixels);
}
