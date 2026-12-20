// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Scale and elongation regularization gradients (fixed point). The opacity regularizer is in the Adam
// step (optimizers/adam.slang, #70), in float and only on the splats rendered that step.

#include "../common/types.slang"
#include "../common/math.slang"
#include "regularization_terms.slang"

#include "common/execution.slang"

[shader("compute")]
[numthreads(256, 1, 1)]
void addRegularization(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<Gaussian3D> gaussians,
    StructuredBuffer<uint> num_gaussians_counter,
    RWStructuredBuffer<fixed_t> grad_log_scale_x,
    RWStructuredBuffer<fixed_t> grad_log_scale_y,
    RWStructuredBuffer<fixed_t> grad_log_scale_z,
    StructuredBuffer<uint> cluster_visible,
    uniform float w_scale,
    uniform float w_anisotropy,
    uniform float log_max_anisotropy,
    uniform float w_flatness)
{
    uint i = dtid.x;
    uint n = num_gaussians_counter[0];
    if (i >= n) return;
    if (cluster_visible[i / CLUSTER_SIZE] == 0u) return;

    float inv_n = 1.0 / float(max(n, 1u));

    float3 d = regularizationLogScale(gaussians[i].log_scale, inv_n, w_scale, w_anisotropy, log_max_anisotropy,
                                      w_flatness);
    if (d.x != 0.0) InterlockedAdd(grad_log_scale_x[i], toFixed(d.x));
    if (d.y != 0.0) InterlockedAdd(grad_log_scale_y[i], toFixed(d.y));
    if (d.z != 0.0) InterlockedAdd(grad_log_scale_z[i], toFixed(d.z));
}
