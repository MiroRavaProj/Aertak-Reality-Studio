// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Binning phase 1: project each live gaussian, count the tiles its ellipse touches (AccuTile) and
// key it by depth for the front-to-back splat sort that orders bin_emit's pairs.

#include "../../common/types.slang"
#include "../../common/math.slang"
#include "../../primitives/gaussian/project.slang"
#include "splat_tiles.slang"
#if defined(RAY_SPLATS)
#include "../../primitives/gaussian/ray.slang"
#endif

// TODO: try merging this and bin_emit.slang into a single kernel.

#include "common/execution.slang"

// Splats that touch no tile sort after every real depth and emit nothing.
static const uint UNBINNED_DEPTH_KEY = 0xFFFFFFFFu;

// Order-preserving uint key; valid because the bin cull guarantees depth > z_near > 0.
uint depthToSortable(float depth)
{
    return asuint(depth) ^ 0x80000000u;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void binCount(
    uint3 dtid: SV_DispatchThreadID,
    RWStructuredBuffer<Gaussian3D> gaussians,
    StructuredBuffer<uint> num_gaussians_counter,
    StructuredBuffer<CameraData> camera,
    RWStructuredBuffer<Projected2DGaussian> projected_2d,
    RWStructuredBuffer<BlendData> blend_data,          // [max_splats], compact blend gather record
#if defined(RAY_SPLATS)
    // [max_splats], the ray record (#55); blend_data's mean and conic then hold the tile bound.
    RWStructuredBuffer<RaySplat> ray_splats,
#endif
    RWStructuredBuffer<uint> tile_count_per_gaussian,  // [max_splats]
    RWStructuredBuffer<uint> depth_keys,               // [max_splats], sorted with depth_ids
    RWStructuredBuffer<uint> depth_ids,                // [max_splats]
    RWStructuredBuffer<uint> depth_count,              // [1] splats the depth sort orders
    RWStructuredBuffer<uint> visible_stats,            // [2] splats this view sees (reset here), most any view saw
    StructuredBuffer<uint> cluster_visible,            // [ceil(max_splats/128)]
    StructuredBuffer<float> filter_3D,                 // [max_splats], mip 3D size (0=off)
    uniform uint mip_enabled,
    uniform float kernel_size,                         // 2D dilation (0.3 vanilla / 0.1 mip)
    uniform float z_near,
    uniform uint max_splats,
    uniform uint clip_enabled,
    uniform float3 clip_center,
    uniform float3 clip_ax,
    uniform float3 clip_ay,
    uniform float3 clip_az,
    uniform float3 clip_half,
    uniform float max_log_scale)                       // larger splats are hidden (viewer only)
{
    uint gid = dtid.x;
    if (gid >= max_splats) return;

    // Written before any early return so the scan never sees a stale count.
    tile_count_per_gaussian[gid] = 0;

    uint live = min(num_gaussians_counter[0], max_splats);
    if (gid == 0u)
    {
        depth_count[0] = live;
        visible_stats[0] = 0u;  // gatherTileCountsByDepth counts this view's after this pass
    }
    if (gid >= live) return;
    depth_keys[gid] = UNBINNED_DEPTH_KEY;
    depth_ids[gid] = gid;

    // Culled slots keep stale projected_2d/blend_data, which no downstream kernel reads.
    if (cluster_visible[gid / CLUSTER_SIZE] == 0u) return;

    Gaussian3D g = gaussians[gid];

    float2 mean_2d;
    float3 cov2d;
    float depth_vs;
    float cov2d_det;

    // Mip-Splatting 3D filter and opacity compensation (1.0 when off); f3d = 0, kernel_size = 0.3 is vanilla.
    float f3d = (mip_enabled != 0u) ? filter_3D[gid] : 0.0;
    float comp;

    GaussianModel model;
    model.mean = g.mean;
    model.log_scale = g.log_scale;
    model.rot_quat = g.rot_quat;
    model.projectInto(camera[0], f3d, kernel_size, mip_enabled,
                      mean_2d, cov2d, depth_vs, cov2d_det, comp);

    Projected2DGaussian proj;
    proj.mean = mean_2d;
    proj.cov2d = cov2d;
    proj.depth_vs = depth_vs;
    proj.opacity_compensation = comp;
    projected_2d[gid] = proj;

    // Compact record the blend passes gather instead of gaussians + projected_2d.
    BlendData bd;
    bd.mean = mean_2d;
    bd.conic = conicFromCov(cov2d);
    bd.amplitude = splatAmplitude(g.opacity, comp);
    bd.color = shDC(g.sh0);
    bd.opacity = g.opacity;
    blend_data[gid] = bd;

    if (depth_vs < z_near) return;
    // Past the trust radius a lens's polynomial folds points back into the picture (#54).
    if (!lensTrusts<CameraLens>(mul(camera[0].view_matrix, float4(g.mean, 1.0)).xyz, lensOf(camera[0]))) return;
    if (clip_enabled != 0u) {
        float3 d = g.mean - clip_center;
        float3 local = float3(dot(d, clip_ax), dot(d, clip_ay), dot(d, clip_az));
        if (any(abs(local) > clip_half)) return;
    }
    if (max(g.log_scale.x, max(g.log_scale.y, g.log_scale.z)) > max_log_scale) return;

#if defined(RAY_SPLATS)
    // The record the blend evaluates along each pixel's ray, and the tile bound from its silhouette disc,
    // in blend_data's 2D slots for SplatTiles (r^2 = SplatTiles' cut-off: x^T conic x <= r^2).
    {
        CameraData cam = camera[0];
        float focal = rayRecordFocal(cam);
        ray_splats[gid] = raySplatOf(g.mean, g.log_scale, g.rot_quat, cam.view_matrix, focal, f3d, kernel_size);
        RayFrame frame = rayFrameOf(g.mean, g.log_scale, g.rot_quat, cam.view_matrix, focal, f3d, kernel_size);
        float r2 = splatCutoffQ(bd.amplitude, bd.opacity);
        if (!(r2 > 0.0)) return;
        FootprintBound bound = footprintBound(footprintDisc(frame.mean, frame.axes, frame.scale, r2), cam,
                                              cam.image_size);
        bd.mean = bound.centre;
        bd.conic = r2 * conicFromCov(bound.shape);
        blend_data[gid] = bd;
    }
#endif

    // bin_emit replays this exact walk, so its pairs match the scanned offsets.
    SplatTiles tiles;
    if (!SplatTiles.make(bd, camera[0].image_size, tiles))
        return;
    uint2 unused_tile;
    uint count = tiles.walk(0xFFFFFFFFu, unused_tile);
    tile_count_per_gaussian[gid] = count;
    if (count > 0u)
        depth_keys[gid] = depthToSortable(depth_vs);
}
