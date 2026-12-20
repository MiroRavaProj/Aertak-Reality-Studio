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
#if defined(RAY_SPLATS)
#include "../../primitives/gaussian/ray.slang"
#endif

struct ProjectionGrad
{
    float3 mean;        // per world unit: the caller scales it by position_unit (#105)
    float3 log_scale;
    float4 rot;         // w, x, y, z as the grad_rot_* buffers
    float opacity;      // the amplitude's term, 0 without an amplitude seed
};

// Rebuilds bin_count's cov2d and Mip compensation, then chains the seeds back to the 3D parameters.
// seed_depth: the depth losses' gradient on the splat's view depth (#50), 0 without them.
ProjectionGrad projectionGradient(Gaussian3D g, CameraData cam, float f3d, float kernel_size, uint mip_enabled,
                                  float2 grad_mean2d, float3 grad_conic, float seed_amplitude, bool has_amplitude,
                                  float seed_depth)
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
    return out;
}

#if defined(RAY_SPLATS)
// The ray record's summed seeds of one splat (#55), read and reset.
struct RaySeeds
{
    RaySplat.Differential d;
    bool any;
}

RaySeeds takeRaySeeds(RWStructuredBuffer<fixed_t> grad_ray, uint idx)
{
    uint base = idx * RAY_SPLAT_FLOATS;
    float v[RAY_SPLAT_FLOATS];
    RaySeeds s;
    s.any = false;
    [ForceUnroll]
    for (uint i = 0u; i < RAY_SPLAT_FLOATS; ++i)
    {
        fixed_t f = grad_ray[base + i];
        s.any = s.any || f != fixed_t(0);
        v[i] = fromFixed(f);
    }
    if (s.any)
    {
        [ForceUnroll]
        for (uint i = 0u; i < RAY_SPLAT_FLOATS; ++i)
            grad_ray[base + i] = fixed_t(0);
    }
    s.d.mean = float3(v[0], v[1], v[2]);
    s.d.cov_diag = float3(v[3], v[4], v[5]);
    s.d.cov_off = float3(v[6], v[7], v[8]);
    return s;
}

// projectionGradient for a ray-evaluated splat: the geometry through its ray record (raySplatOf), the
// amplitude (Mip compensation) and depth seeds through the 2D projection as before.
ProjectionGrad projectionGradientRay(Gaussian3D g, CameraData cam, float f3d, float kernel_size, uint mip_enabled,
                                     RaySeeds ray, float seed_amplitude, bool has_amplitude, float seed_depth)
{
    ProjectionGrad out = projectionGradient(g, cam, f3d, kernel_size, mip_enabled, float2(0.0), float3(0.0),
                                            seed_amplitude, has_amplitude, seed_depth);
    if (ray.any)
    {
        float focal = rayRecordFocal(cam);
        // The covariance seeds came scaled by the record's mean variance (addRaySeeds).
        float k = 1.0 / raySeedScale(raySplatOf(g.mean, g.log_scale, g.rot_quat, cam.view_matrix, focal, f3d,
                                                kernel_size));
        RaySplat.Differential seed = ray.d;
        seed.cov_diag *= k;
        seed.cov_off *= k;
        var dp_mean = diffPair(g.mean);
        var dp_log_scale = diffPair(g.log_scale);
        var dp_rot = diffPair(g.rot_quat);
        bwd_diff(raySplatOf)(dp_mean, dp_log_scale, dp_rot, cam.view_matrix, focal, f3d, kernel_size, seed);
        out.mean += dp_mean.d;
        out.log_scale += dp_log_scale.d;
        out.rot += float4(dp_rot.d.x, dp_rot.d.y, dp_rot.d.z, dp_rot.d.w);
    }
    return out;
}
#endif

#endif // TRAINER_PROJECTION_GRAD_SLANG
