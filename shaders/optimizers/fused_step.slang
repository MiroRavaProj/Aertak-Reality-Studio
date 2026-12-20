// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// The fused step (#94): one thread per splat takes the blend backward's summed seeds, opacity and colour
// gradients and applies the projection backward, the SH backward, the regularizers and Adam (with the SH
// rest step) in registers. The same functions as projectionBackward, shBackward, addRegularization,
// adamStepRest and adamStep, without the ten per-splat 3D gradient buffers they hand each other, and
// without the float -> fixed point -> float round trip of those gradients. No atomics but the
// view-distance minimum, no wave operations, no group-shared memory.

#include "adam.slang"
#include "../rasterize/tile_binned/projection_grad.slang"
#include "../losses/regularization_terms.slang"

struct FusedConfig
{
    float position_unit;      // the mean's gradient unit (#105), as projectionBackward
    float kernel_size;
    uint mip_enabled;
    uint sh_enabled;          // the run has SH rest storage: clamp mask, mean term and rest step
    uint active_sh_degree;
    uint rest_floats;
    uint active_rest_floats;
    float lr_rest;
    float sh_decay;
    float w_scale;            // regularizers, as addRegularization; both 0 = off
    float w_anisotropy;
    float log_max_anisotropy;
    float w_flatness;
    float pixels_per_step;
    uint max_splats;
};

[shader("compute")]
[numthreads(256, 1, 1)]
void fusedBackwardAdam(
    uint3 dtid: SV_DispatchThreadID,
    RWStructuredBuffer<Gaussian3D> gaussians,
    RWStructuredBuffer<AdamState> adam_state,
    StructuredBuffer<uint> num_gaussians_counter,
    StructuredBuffer<CameraData> camera,
    // The blend backward's sums; read and reset here.
    RWStructuredBuffer<fixed_t> grad_mean2d_x,
    RWStructuredBuffer<fixed_t> grad_mean2d_y,
    RWStructuredBuffer<fixed_t> grad_conic_a,
    RWStructuredBuffer<fixed_t> grad_conic_b,
    RWStructuredBuffer<fixed_t> grad_conic_c,
    RWStructuredBuffer<fixed_t> grad_amplitude,
#if RASTER_DEPTH
    RWStructuredBuffer<fixed_t> grad_depth,
#endif
#if RASTER_DEPTH && DEPTH_NORMALS
    RWStructuredBuffer<fixed_t> grad_normal_x,
    RWStructuredBuffer<fixed_t> grad_normal_y,
    RWStructuredBuffer<fixed_t> grad_normal_z,
#endif
    RWStructuredBuffer<fixed_t> grad_opacity,
    RWStructuredBuffer<fixed_t> grad_color_r,
    RWStructuredBuffer<fixed_t> grad_color_g,
    RWStructuredBuffer<fixed_t> grad_color_b,
    StructuredBuffer<float> filter_3D,
    StructuredBuffer<uint> cluster_visible,
    RWStructuredBuffer<uint> view_distance,
    RWStructuredBuffer<uint> view_distance_window,
    StructuredBuffer<uint> tile_count_per_gaussian,
    StructuredBuffer<uint> last_rendered,
    StructuredBuffer<uint> peak_weight,
    RWStructuredBuffer<uint> features_rest,
    RWStructuredBuffer<uint> adam_rest,
    uniform AdamConfig cfg,
    uniform FusedConfig fc)
{
    uint idx = dtid.x;
    uint n = num_gaussians_counter[0];
    if (idx >= n || idx >= fc.max_splats) return;
    if (cluster_visible[idx / CLUSTER_SIZE] == 0u) return;

    Gaussian3D g = gaussians[idx];
    CameraData cam = camera[0];

    // Every splat this view rendered, with a gradient or not (projectionBackward's InterlockedMin).
    uint this_view = VIEW_DISTANCE_UNSEEN;
    if (cfg.view_size_track != 0u && tile_count_per_gaussian[idx] != 0u)
        this_view = asuint(length(mul(cam.view_matrix, float4(g.mean, 1.0)).xyz));

    // 1. The seeds, reset for the next step.
    fixed_t seed_mean_x = grad_mean2d_x[idx], seed_mean_y = grad_mean2d_y[idx];
    fixed_t seed_conic_a = grad_conic_a[idx], seed_conic_b = grad_conic_b[idx];
    fixed_t seed_conic_c = grad_conic_c[idx], seed_amplitude = grad_amplitude[idx];
#if RASTER_DEPTH
    fixed_t seed_depth = grad_depth[idx];   // the depth losses' (#50)
#else
    fixed_t seed_depth = fixed_t(0);
#endif
#if RASTER_DEPTH && DEPTH_NORMALS
    float3 seed_normal = float3(fromFixed(grad_normal_x[idx]), fromFixed(grad_normal_y[idx]),
                                fromFixed(grad_normal_z[idx]));
#else
    float3 seed_normal = float3(0.0);
#endif
#ifdef FIXED_POINT_FP32
    bool any_seed = seed_mean_x != fixed_t(0) || seed_mean_y != fixed_t(0)
        || seed_conic_a != fixed_t(0) || seed_conic_b != fixed_t(0)
        || seed_conic_c != fixed_t(0) || seed_amplitude != fixed_t(0) || seed_depth != fixed_t(0);
#else
    bool any_seed = (seed_mean_x | seed_mean_y | seed_conic_a | seed_conic_b | seed_conic_c | seed_amplitude
                     | seed_depth) != fixed_t(0);
#endif
    any_seed = any_seed || any(seed_normal != float3(0.0));

    // Pixel-sum units until the scale by 1 / pixels_per_step, as the split chain.
    float g_op = fromFixed(grad_opacity[idx]);
    float3 g_color = float3(fromFixed(grad_color_r[idx]), fromFixed(grad_color_g[idx]),
                            fromFixed(grad_color_b[idx]));
    float3 g_mean = float3(0.0);
    float3 g_log_scale = float3(0.0);
    float4 g_rot = float4(0.0);

    // 2. Projection backward.
    if (any_seed)
    {
        grad_mean2d_x[idx] = fixed_t(0); grad_mean2d_y[idx] = fixed_t(0);
        grad_conic_a[idx] = fixed_t(0); grad_conic_b[idx] = fixed_t(0);
        grad_conic_c[idx] = fixed_t(0); grad_amplitude[idx] = fixed_t(0);
#if RASTER_DEPTH
        grad_depth[idx] = fixed_t(0);
#endif
#if RASTER_DEPTH && DEPTH_NORMALS
        grad_normal_x[idx] = fixed_t(0); grad_normal_y[idx] = fixed_t(0); grad_normal_z[idx] = fixed_t(0);
#endif
        float f3d = (fc.mip_enabled != 0u) ? filter_3D[idx] : 0.0;
        ProjectionGrad pg = projectionGradient(
            g, cam, f3d, fc.kernel_size, fc.mip_enabled,
            float2(fromFixed(seed_mean_x), fromFixed(seed_mean_y)),
            float3(fromFixed(seed_conic_a), fromFixed(seed_conic_b), fromFixed(seed_conic_c)),
            fromFixed(seed_amplitude), seed_amplitude != fixed_t(0), fromFixed(seed_depth), seed_normal);
        g_mean = pg.mean * fc.position_unit;
        g_log_scale = pg.log_scale;
        g_rot = pg.rot;
        g_op += pg.opacity;
    }

    float inv_pixels = 1.0 / max(fc.pixels_per_step, 1.0);

    // 3. SH: the clamp mask, the view-direction term of the mean, then the rest step from the pre-update mean.
    if (fc.sh_enabled != 0u)
    {
        float3 cam_centre = cameraCenterWorld(cam.view_matrix);
        int deg = int(fc.active_sh_degree);
        if (any(g_color != float3(0.0)))
        {
            uint active_coeffs = uint((deg + 1) * (deg + 1) - 1);
            float3 rest[SH_REST_COEFFS] = loadSHRestActive(features_rest, idx, fc.rest_floats, active_coeffs);
            float3 mask, d_mean;
            shMaskAndMeanGrad(g.sh0, g.mean, cam_centre, deg, rest, g_color, mask, d_mean);
            g_color *= mask;
            g_mean += d_mean * fc.position_unit;
        }
        adamRestSplat(idx, features_rest, adam_rest, g.mean, cam_centre, g_color * (inv_pixels / SH_C0),
                      fc.active_sh_degree, fc.lr_rest, cfg.bias_correction1, cfg.bias_correction2,
                      fc.rest_floats, fc.active_rest_floats, fc.max_splats, cfg.step, fc.sh_decay);
    }

    // 4. Regularizers.
    if (fc.w_scale > 0.0 || fc.w_anisotropy > 0.0 || fc.w_flatness > 0.0)
        g_log_scale += regularizationLogScale(g.log_scale, 1.0 / float(max(n, 1u)), fc.w_scale, fc.w_anisotropy,
                                              fc.log_max_anisotropy, fc.w_flatness);

    // 5. Adam, with adamStep's NaN policy: a non-finite gradient skips the splat.
    float nearest = takeViewDistance(idx, view_distance, view_distance_window, this_view, cfg);
    g_mean *= inv_pixels;
    g_log_scale *= inv_pixels;
    g_rot *= inv_pixels;
    g_op *= inv_pixels;
    g_color *= inv_pixels;
    bool any_bad = any(isnan(g_mean)) || any(isinf(g_mean))
                || any(isnan(g_log_scale)) || any(isinf(g_log_scale))
                || any(isnan(g_rot)) || any(isinf(g_rot))
                || isnan(g_op) || isinf(g_op)
                || any(isnan(g_color)) || any(isinf(g_color));
    if (!any_bad)
        adamApply(idx, gaussians, adam_state, last_rendered, peak_weight, n,
                  g_mean, g_log_scale, g_rot, g_op, g_color, nearest, cfg);

    grad_opacity[idx] = fixed_t(0);
    grad_color_r[idx] = fixed_t(0); grad_color_g[idx] = fixed_t(0); grad_color_b[idx] = fixed_t(0);
}
