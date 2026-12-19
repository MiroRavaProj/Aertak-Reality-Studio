// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Optional view-dependent SH backward (sh_degree > 0), one thread per gaussian: turns the blend's
// grad_color (SH_C0 * dL/d(clamped rgb)) into the view-direction mean gradient and masks the clamped
// channels. The higher-band gradient is not stored: adamStepRest takes it as basis(dir) * grad_color (#88).

#include "../../common/types.slang"
#include "../../primitives/gaussian/sh.slang"

#include "common/execution.slang"

[shader("compute")]
[numthreads(256, 1, 1)]
void shBackward(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<Gaussian3D> gaussians,
    StructuredBuffer<uint> num_gaussians_counter,
    StructuredBuffer<CameraData> camera,
    StructuredBuffer<uint> features_rest,
    // Accumulated color gradient (read; clamped channels zeroed for the DC term).
    RWStructuredBuffer<fixed_t> grad_color_r,
    RWStructuredBuffer<fixed_t> grad_color_g,
    RWStructuredBuffer<fixed_t> grad_color_b,
    // Adds the direction->mean term after projection_backward's write (single writer per gid).
    RWStructuredBuffer<fixed_t> grad_mean_x,
    RWStructuredBuffer<fixed_t> grad_mean_y,
    RWStructuredBuffer<fixed_t> grad_mean_z,
    StructuredBuffer<uint> cluster_visible,
    uniform uint active_sh_degree,
    uniform float position_unit,       // the mean's gradient unit, as in projection_backward
    uniform uint rest_floats,
    uniform uint max_splats)
{
    uint gid = dtid.x;
    if (gid >= max_splats) return;
    if (gid >= num_gaussians_counter[0]) return;
    // Culled clusters get no grad_color and the rest-Adam skips them too, so stale grads stay unread.
    if (cluster_visible[gid / CLUSTER_SIZE] == 0u) return;

    Gaussian3D g = gaussians[gid];
    float3 cam = cameraCenterWorld(camera[0].view_matrix);
    int deg = int(active_sh_degree);

    float3 gaussianColor = float3(fromFixed(grad_color_r[gid]),
                       fromFixed(grad_color_g[gid]),
                       fromFixed(grad_color_b[gid]));

    // No color gradient (e.g. no tile pairs this view): nothing to add.
    if (all(gaussianColor == float3(0.0)))
        return;

    // Only the active bands (excluding DC): coeffs beyond deg are ignored and get zero gradient.
    uint active_coeffs = uint((deg + 1) * (deg + 1) - 1);
    float3 rest[SH_REST_COEFFS] = loadSHRestActive(features_rest, gid, rest_floats,
                                                   active_coeffs);

    // Primal (pre-clamp) color to reconstruct the forward's >=0 clamp mask.
    float3 rgb_raw = shColorFromMean(g.sh0, rest, g.mean, cam, deg);
    float3 mask = float3(rgb_raw.x > 0.0 ? 1.0 : 0.0,
                         rgb_raw.y > 0.0 ? 1.0 : 0.0,
                         rgb_raw.z > 0.0 ? 1.0 : 0.0);

    // grad_color == SH_C0 * dL/d(rgb_clamped); route through the clamp.
    float3 seed = (gaussianColor / SH_C0) * mask;

    var dp_mean = diffPair(g.mean);
    bwd_diff(shColorFromMeanDir)(g.sh0, rest, dp_mean, cam, deg, seed);

    // DC gradient is grad_color for unclamped channels; zero the clamped ones.
    if (mask.x == 0.0) grad_color_r[gid] = fixed_t(0);
    if (mask.y == 0.0) grad_color_g[gid] = fixed_t(0);
    if (mask.z == 0.0) grad_color_b[gid] = fixed_t(0);

    grad_mean_x[gid] = grad_mean_x[gid] + toFixed(dp_mean.d.x * position_unit);
    grad_mean_y[gid] = grad_mean_y[gid] + toFixed(dp_mean.d.y * position_unit);
    grad_mean_z[gid] = grad_mean_z[gid] + toFixed(dp_mean.d.z * position_unit);
}
