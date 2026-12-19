// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// View-dependent spherical-harmonics color: the bands above the DC term (Gaussian3D.sh0), stored in
// a separate features_rest buffer so the default SH0 path never touches this file.

#ifndef TRAINER_GAUSSIAN_SH_SLANG
#define TRAINER_GAUSSIAN_SH_SLANG

#include "../../common/math.slang"      // SH_C0, shDC
#include "../../common/half_pack.slang"  // fp16x2 packing for features_rest
#include "sh_layout.slang"

// Upper bound on packed uints per gaussian (2 coeffs/uint); the runtime halfFeatUints(rest_floats) <= this.
static const int SH_FEAT_UINTS_MAX = (SH_REST_FLOATS + 1) / 2;

// Real spherical-harmonics band constants (Kerbl et al. / INRIA 3DGS).
static const float SH_C1 = 0.4886025119029199;
static const float SH_C2_0 = 1.0925484305920792;
static const float SH_C2_1 = -1.0925484305920792;
static const float SH_C2_2 = 0.31539156525252005;
static const float SH_C2_3 = -1.0925484305920792;
static const float SH_C2_4 = 0.5462742152960396;
static const float SH_C3_0 = -0.5900435899266435;
static const float SH_C3_1 = 2.890611442640554;
static const float SH_C3_2 = -0.4570457994644658;
static const float SH_C3_3 = 0.3731763325901154;
static const float SH_C3_4 = -0.4570457994644658;
static const float SH_C3_5 = 1.445305721320277;
static const float SH_C3_6 = -0.5900435899266435;

// Pre-clamp SH color 0.5 + C0*sh0 + bands up to active_deg; `dir` = normalize(gaussian - camera) and
// rest[k] is coefficient k+1 as RGB. sh0 is no_diff: its gradient comes from the blend-color gradient.
[Differentiable]
float3 evalSHColor(no_diff float3 sh0, float3 rest[SH_REST_COEFFS],
                   float3 dir, no_diff int active_deg)
{
    float3 c = SH_C0 * sh0;
    if (active_deg >= 1)
    {
        float x = dir.x, y = dir.y, z = dir.z;
        c += -SH_C1 * y * rest[0] + SH_C1 * z * rest[1] - SH_C1 * x * rest[2];
        if (active_deg >= 2)
        {
            float xx = x * x, yy = y * y, zz = z * z;
            float xy = x * y, yz = y * z, xz = x * z;
            c += SH_C2_0 * xy * rest[3]
               + SH_C2_1 * yz * rest[4]
               + SH_C2_2 * (2.0 * zz - xx - yy) * rest[5]
               + SH_C2_3 * xz * rest[6]
               + SH_C2_4 * (xx - yy) * rest[7];
            if (active_deg >= 3)
            {
                c += SH_C3_0 * y * (3.0 * xx - yy) * rest[8]
                   + SH_C3_1 * xy * z * rest[9]
                   + SH_C3_2 * y * (4.0 * zz - xx - yy) * rest[10]
                   + SH_C3_3 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy) * rest[11]
                   + SH_C3_4 * x * (4.0 * zz - xx - yy) * rest[12]
                   + SH_C3_5 * z * (xx - yy) * rest[13]
                   + SH_C3_6 * x * (xx - 3.0 * yy) * rest[14];
            }
        }
    }
    return 0.5 + c;
}

// The values evalSHColor multiplies coefficient k+1 by (bands 1 up to active_deg, 0 above): the colour
// is linear in the rest coefficients, so dL/d rest[k] = basis[k] * dL/dc and the rest gradient is rank
// one (#88). The same products as evalSHColor; tests/test_sh_rest_gradient.py checks they agree.
void shRestBasis(float3 dir, int active_deg, out float basis[SH_REST_COEFFS])
{
    [ForceUnroll]
    for (uint k = 0u; k < uint(SH_REST_COEFFS); ++k)
        basis[k] = 0.0;
    if (active_deg < 1)
        return;
    float x = dir.x, y = dir.y, z = dir.z;
    basis[0] = -SH_C1 * y;
    basis[1] = SH_C1 * z;
    basis[2] = -SH_C1 * x;
    if (active_deg < 2)
        return;
    float xx = x * x, yy = y * y, zz = z * z;
    float xy = x * y, yz = y * z, xz = x * z;
    basis[3] = SH_C2_0 * xy;
    basis[4] = SH_C2_1 * yz;
    basis[5] = SH_C2_2 * (2.0 * zz - xx - yy);
    basis[6] = SH_C2_3 * xz;
    basis[7] = SH_C2_4 * (xx - yy);
    if (active_deg < 3)
        return;
    basis[8] = SH_C3_0 * y * (3.0 * xx - yy);
    basis[9] = SH_C3_1 * xy * z;
    basis[10] = SH_C3_2 * y * (4.0 * zz - xx - yy);
    basis[11] = SH_C3_3 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy);
    basis[12] = SH_C3_4 * x * (4.0 * zz - xx - yy);
    basis[13] = SH_C3_5 * z * (xx - yy);
    basis[14] = SH_C3_6 * x * (xx - 3.0 * yy);
}

// World-space camera center -R^T t, for p_view = R*p_world + t (mul(view, [p,1]) as in project.slang).
float3 cameraCenterWorld(float4x4 view_matrix)
{
    float3x3 R = float3x3(view_matrix);
    float3 t = float3(view_matrix[0][3], view_matrix[1][3], view_matrix[2][3]);
    return -mul(transpose(R), t);
}

// Pre-clamp SH color as a function of the mean, so the backward also reaches the mean via dir (as INRIA does).
[Differentiable]
float3 shColorFromMean(no_diff float3 sh0, float3 rest[SH_REST_COEFFS],
                       float3 mean, no_diff float3 cam_center, no_diff int active_deg)
{
    float3 dir = normalize(mean - cam_center);
    return evalSHColor(sh0, rest, dir, active_deg);
}

// As shColorFromMean, differentiable in the mean only: the rest gradient is basis * dL/dc (#88).
[Differentiable]
float3 shColorFromMeanDir(no_diff float3 sh0, no_diff float3 rest[SH_REST_COEFFS],
                          float3 mean, no_diff float3 cam_center, no_diff int active_deg)
{
    float3 dir = normalize(mean - cam_center);
    return evalSHColor(sh0, rest, dir, active_deg);
}

// The forward's >= 0 clamp of the colour and the view-direction gradient of the mean, from the colour
// gradient (SH_C0 * dL/d clamped rgb), for shBackward and the fused step (#94). mask is 1 where a channel
// passed the clamp; d_mean is per world unit.
void shMaskAndMeanGrad(float3 sh0, float3 mean, float3 cam, int deg, float3 rest[SH_REST_COEFFS],
                       float3 colour_grad, out float3 mask, out float3 d_mean)
{
    float3 rgb_raw = shColorFromMean(sh0, rest, mean, cam, deg);
    mask = float3(rgb_raw.x > 0.0 ? 1.0 : 0.0,
                  rgb_raw.y > 0.0 ? 1.0 : 0.0,
                  rgb_raw.z > 0.0 ? 1.0 : 0.0);
    float3 seed = (colour_grad / SH_C0) * mask;
    var dp_mean = diffPair(mean);
    bwd_diff(shColorFromMeanDir)(sh0, rest, dp_mean, cam, deg, seed);
    d_mean = dp_mean.d;
}

// Loads RGB-interleaved fp16 rest coefficients from features_rest; `rest_floats` is the configured
// storage width (3 * per-channel rest coeffs) and coefficients beyond it are zero-filled.
float3[SH_REST_COEFFS] loadSHRest(StructuredBuffer<uint> features_rest, uint gid,
                                 uint rest_floats)
{
    return loadSHRestActive(features_rest, gid, rest_floats, SH_REST_COEFFS);
}

// As loadSHRest, but reads only the first `active_coeffs` (clamped to storage) and zero-fills the rest;
// with active_coeffs = (active_deg+1)^2 - 1 it is bit-identical for the bands evalSHColor uses.
float3[SH_REST_COEFFS] loadSHRestActive(StructuredBuffer<uint> features_rest,
                                        uint gid, uint rest_floats,
                                        uint active_coeffs)
{
    float3 rest[SH_REST_COEFFS];
    uint base = gid * halfFeatUints(rest_floats);
    uint n_coeffs = min(rest_floats / 3u, active_coeffs);
    [ForceUnroll]
    for (uint k = 0u; k < uint(SH_REST_COEFFS); ++k)
    {
        if (k < n_coeffs)
        {
            uint s = k * 3u;
            rest[k] = float3(readHalfScalar(features_rest, base, s),
                             readHalfScalar(features_rest, base, s + 1u),
                             readHalfScalar(features_rest, base, s + 2u));
        }
        else
        {
            rest[k] = float3(0.0);
        }
    }
    return rest;
}

// The same read from a buffer the kernel also writes (the fused step, #94).
float3[SH_REST_COEFFS] loadSHRestActive(RWStructuredBuffer<uint> features_rest,
                                        uint gid, uint rest_floats,
                                        uint active_coeffs)
{
    float3 rest[SH_REST_COEFFS];
    uint base = gid * halfFeatUints(rest_floats);
    uint n_coeffs = min(rest_floats / 3u, active_coeffs);
    [ForceUnroll]
    for (uint k = 0u; k < uint(SH_REST_COEFFS); ++k)
    {
        if (k < n_coeffs)
        {
            uint s = k * 3u;
            rest[k] = float3(readHalfScalar(features_rest, base, s),
                             readHalfScalar(features_rest, base, s + 1u),
                             readHalfScalar(features_rest, base, s + 2u));
        }
        else
        {
            rest[k] = float3(0.0);
        }
    }
    return rest;
}

#endif // TRAINER_GAUSSIAN_SH_SLANG
