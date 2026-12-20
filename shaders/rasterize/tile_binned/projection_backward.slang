// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Per-gaussian projection backward on the blend backward's tile-summed record gradients; exact because
// the backward is linear in its seed: sum_k J^T g_k == J^T sum_k g_k.

#include "projection_grad.slang"

#include "common/execution.slang"

[shader("compute")]
[numthreads(256, 1, 1)]
void projectionBackward(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<Gaussian3D> gaussians,
    StructuredBuffer<uint> num_gaussians_counter,
    StructuredBuffer<CameraData> camera,
    // Tile-summed BlendData seeds; this kernel is their only reader, so it also resets them.
    RWStructuredBuffer<fixed_t> grad_mean2d_x,
    RWStructuredBuffer<fixed_t> grad_mean2d_y,
    RWStructuredBuffer<fixed_t> grad_conic_a,
    RWStructuredBuffer<fixed_t> grad_conic_b,
    RWStructuredBuffer<fixed_t> grad_conic_c,
    RWStructuredBuffer<fixed_t> grad_amplitude,
#if RASTER_DEPTH
    // The depth losses' gradient on the splat's view depth (#50), summed by the blend backward.
    RWStructuredBuffer<fixed_t> grad_depth,
#endif
#if RASTER_DEPTH && DEPTH_NORMALS
    // The normal consistency's gradient on the splat's view normal (#52).
    RWStructuredBuffer<fixed_t> grad_normal_x,
    RWStructuredBuffer<fixed_t> grad_normal_y,
    RWStructuredBuffer<fixed_t> grad_normal_z,
#endif
    // The blend backward already added any direct (opaque_core falloff) term; this adds the amplitude's.
    RWStructuredBuffer<fixed_t> grad_opacity,
    // 3D parameter gradients (this kernel is the sole writer per gaussian).
    RWStructuredBuffer<fixed_t> grad_mean_x,
    RWStructuredBuffer<fixed_t> grad_mean_y,
    RWStructuredBuffer<fixed_t> grad_mean_z,
    RWStructuredBuffer<fixed_t> grad_log_scale_x,
    RWStructuredBuffer<fixed_t> grad_log_scale_y,
    RWStructuredBuffer<fixed_t> grad_log_scale_z,
    RWStructuredBuffer<fixed_t> grad_rot_w,
    RWStructuredBuffer<fixed_t> grad_rot_x,
    RWStructuredBuffer<fixed_t> grad_rot_y,
    RWStructuredBuffer<fixed_t> grad_rot_z,
    // Mip-Splatting inputs to rebuild bin_count's exact cov2d; filter_3D is garbage unless mip_enabled.
    StructuredBuffer<float> filter_3D,
    uniform uint mip_enabled,
    uniform float kernel_size,
    uniform float position_unit,
    // Cluster-cull mask: seeded all-ones when disabled.
    StructuredBuffer<uint> cluster_visible,
    // View-relative size limit (#71): the nearest camera distance of the step, as float bits; Adam resets it.
    // tile_count_per_gaussian (bin_count's, this view) tells which splats the view rendered.
    RWStructuredBuffer<uint> view_distance,
    StructuredBuffer<uint> tile_count_per_gaussian,
    uniform uint track_view_distance,
    uniform uint max_splats)
{
    uint gid = dtid.x;
    if (gid >= max_splats) return;
    // Dead slots leave the cleared 3D grads at zero (matches adam.slang).
    if (gid >= num_gaussians_counter[0]) return;
    // Culled clusters have zero 2D seeds; their 3D grads stay zero (Adam's freeze-state contract).
    if (cluster_visible[gid / CLUSTER_SIZE] == 0u) return;

    // Every splat this view rendered, with a gradient or not. d >= 0, so its bits order like the float; an
    // atomic for steps that render several views.
    if (track_view_distance != 0u && tile_count_per_gaussian[gid] != 0u)
    {
        float3 mean_vs = mul(camera[0].view_matrix, float4(gaussians[gid].mean, 1.0)).xyz;
        InterlockedMin(view_distance[gid], asuint(length(mean_vs)));
    }

    fixed_t seed_mean_x = grad_mean2d_x[gid], seed_mean_y = grad_mean2d_y[gid];
    fixed_t seed_conic_a = grad_conic_a[gid], seed_conic_b = grad_conic_b[gid];
    fixed_t seed_conic_c = grad_conic_c[gid], seed_amplitude = grad_amplitude[gid];
#if RASTER_DEPTH
    fixed_t seed_depth = grad_depth[gid];
#else
    fixed_t seed_depth = fixed_t(0);
#endif
#if RASTER_DEPTH && DEPTH_NORMALS
    float3 seed_normal = float3(fromFixed(grad_normal_x[gid]), fromFixed(grad_normal_y[gid]),
                                fromFixed(grad_normal_z[gid]));
#else
    float3 seed_normal = float3(0.0);
#endif
    // Reset for the next step; untouched slots are already zero, so no capacity-wide clear is needed.
#ifdef FIXED_POINT_FP32
    bool any_seed = seed_mean_x != fixed_t(0) || seed_mean_y != fixed_t(0)
        || seed_conic_a != fixed_t(0) || seed_conic_b != fixed_t(0)
        || seed_conic_c != fixed_t(0) || seed_amplitude != fixed_t(0) || seed_depth != fixed_t(0);
#else
    bool any_seed = (seed_mean_x | seed_mean_y | seed_conic_a | seed_conic_b | seed_conic_c | seed_amplitude
                     | seed_depth) != fixed_t(0);
#endif
    any_seed = any_seed || any(seed_normal != float3(0.0));
    if (any_seed)
    {
        grad_mean2d_x[gid] = fixed_t(0); grad_mean2d_y[gid] = fixed_t(0);
        grad_conic_a[gid] = fixed_t(0); grad_conic_b[gid] = fixed_t(0);
        grad_conic_c[gid] = fixed_t(0); grad_amplitude[gid] = fixed_t(0);
#if RASTER_DEPTH
        grad_depth[gid] = fixed_t(0);
#endif
#if RASTER_DEPTH && DEPTH_NORMALS
        grad_normal_x[gid] = fixed_t(0); grad_normal_y[gid] = fixed_t(0); grad_normal_z[gid] = fixed_t(0);
#endif
    }
    else
    {
        grad_mean_x[gid] = 0; grad_mean_y[gid] = 0; grad_mean_z[gid] = 0;
        grad_log_scale_x[gid] = 0; grad_log_scale_y[gid] = 0; grad_log_scale_z[gid] = 0;
        grad_rot_w[gid] = 0; grad_rot_x[gid] = 0; grad_rot_y[gid] = 0; grad_rot_z[gid] = 0;
        return;
    }
    float2 grad_mean2d = float2(fromFixed(seed_mean_x), fromFixed(seed_mean_y));
    float3 grad_conic = float3(fromFixed(seed_conic_a), fromFixed(seed_conic_b), fromFixed(seed_conic_c));

    Gaussian3D g = gaussians[gid];
    float f3d = (mip_enabled != 0u) ? filter_3D[gid] : 0.0;
    ProjectionGrad pg = projectionGradient(g, camera[0], f3d, kernel_size, mip_enabled, grad_mean2d, grad_conic,
                                           fromFixed(seed_amplitude), seed_amplitude != fixed_t(0),
                                           fromFixed(seed_depth), seed_normal);
    if (seed_amplitude != fixed_t(0))
        grad_opacity[gid] += toFixed(pg.opacity);

    // Sole writer, so a plain store; later regularization/Adam dispatches InterlockedAdd on top.
    // The mean's gradient is stored per position_unit (scene_extent), not per world unit: its fixed-point
    // resolution and Adam's epsilon then mean the same at any scale of the scene (#105).
    grad_mean_x[gid] = toFixed(pg.mean.x * position_unit);
    grad_mean_y[gid] = toFixed(pg.mean.y * position_unit);
    grad_mean_z[gid] = toFixed(pg.mean.z * position_unit);
    grad_log_scale_x[gid] = toFixed(pg.log_scale.x);
    grad_log_scale_y[gid] = toFixed(pg.log_scale.y);
    grad_log_scale_z[gid] = toFixed(pg.log_scale.z);
    grad_rot_w[gid] = toFixed(pg.rot.x);
    grad_rot_x[gid] = toFixed(pg.rot.y);
    grad_rot_y[gid] = toFixed(pg.rot.z);
    grad_rot_z[gid] = toFixed(pg.rot.w);
}
