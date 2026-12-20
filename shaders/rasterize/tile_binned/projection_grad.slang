// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// One splat's 3D gradient from the blend backward's summed record seeds: the chain projectionBackward
// stores and the fused step (optimizers/fused_step.slang, #94) keeps in registers. Exact on the sums
// because the backward is linear in its seed: sum_k J^T g_k == J^T sum_k g_k.

#ifndef TRAINER_PROJECTION_GRAD_SLANG
#define TRAINER_PROJECTION_GRAD_SLANG

#include "../../common/types.slang"
#include "../../common/math.slang"
#include "../../primitives/gaussian/project.slang"
#include "../../primitives/gaussian/eval.slang"
#include "splat_normal.slang"

struct ProjectionGrad
{
    float3 mean;        // per world unit: the caller scales it by position_unit (#105)
    float3 log_scale;
    float4 rot;         // w, x, y, z as the grad_rot_* buffers
    float opacity;      // the amplitude's term, 0 without an amplitude seed
};

// Rebuilds bin_count's cov2d and Mip compensation, then chains the seeds back to the 3D parameters.
// seed_depth: the depth losses' gradient on the splat's view depth (#50), 0 without them; seed_normal: the normal
// consistency's on its view normal (#52, splat_normal.slang).
ProjectionGrad projectionGradient(Gaussian3D g, CameraData cam, float f3d, float kernel_size, uint mip_enabled,
                                  float2 grad_mean2d, float3 grad_conic, float seed_amplitude, bool has_amplitude,
                                  float seed_depth, float3 seed_normal)
{
    GaussianModel model;
    model.mean = g.mean;
    model.log_scale = g.log_scale;
    model.rot_quat = g.rot_quat;
    var dp_model = diffPair(model);

    float2 mean_2d; float3 cov2d; float depth_vs, cov2d_det, comp;
    model.projectInto(cam, f3d, kernel_size, mip_enabled,
                      mean_2d, cov2d, depth_vs, cov2d_det, comp);
    var dp_cov2d = diffPair(cov2d);
    bwd_diff(conicFromCov)(dp_cov2d, grad_conic);
    var dp_logit = diffPair(g.opacity);
    var dp_comp = diffPair(comp);
    ProjectionGrad out;
    out.opacity = 0.0;
    if (has_amplitude)
    {
        bwd_diff(splatAmplitude)(dp_logit, dp_comp, seed_amplitude);
        out.opacity = dp_logit.d;
    }

    // The det seed is 0; the projectModel wrapper exists because interface methods aren't bwd_diff-able.
    bwd_diff(projectModel<GaussianModel>)(
        dp_model, cam, f3d, kernel_size, mip_enabled,
        grad_mean2d, dp_cov2d.d, seed_depth, 0.0, dp_comp.d);

    out.mean = dp_model.d.mean;
    out.log_scale = dp_model.d.log_scale;
    out.rot = float4(dp_model.d.rot_quat.x, dp_model.d.rot_quat.y, dp_model.d.rot_quat.z, dp_model.d.rot_quat.w);
    if (any(seed_normal != float3(0.0)))
        out.rot += splatNormalRotationGrad(g.mean, g.log_scale, g.rot_quat, cam.view_matrix, seed_normal);
    return out;
}

#endif // TRAINER_PROJECTION_GRAD_SLANG
