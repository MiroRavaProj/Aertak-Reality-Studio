// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Entry points for tests/test_ray_splats.py: the ray-evaluated splats' maths (#55 phase 3).

// The fisheye kernels' lens: ray.slang takes its pixel rays from CameraLens.
#define TRAIN_LENS_FISHEYE 1
#include "common/camera.slang"
#include "primitives/gaussian/eval.slang"
#include "primitives/gaussian/ray.slang"

// A fisheye camera at the origin looking down +z: k = k1..k4; ndc = (fx, fy, cx, cy) as proj_matrix holds them.
CameraData fisheyeCamera(float4 k, float theta_max, float4 ndc, float2 size)
{
    CameraData c;
    c.view_matrix = float4x4(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1);
    c.proj_matrix = float4x4(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0);
    c.proj_matrix[0][0] = ndc.x;
    c.proj_matrix[1][1] = ndc.y;
    c.proj_matrix[0][2] = ndc.z;
    c.proj_matrix[1][2] = ndc.w;
    c.image_size = size;
    c.lens_exponent = 0.0;
    c.lens_model = 2u;
    c.k_radial = float4(k.xyz, theta_max);
    c.k_rational = float4(k.w, 0.0, 0.0, 0.0);
    c.k_tangential = float4(0.0);
    return c;
}

float3 pixelRay(float2 pixel, float4 k, float theta_max, float4 ndc, float2 size)
{
    return lensPixelRay(pixel, fisheyeCamera(k, theta_max, ndc, size));
}

float2 pixelOfRay(float3 d, float4 k, float theta_max, float4 ndc, float2 size)
{
    CameraData cam = fisheyeCamera(k, theta_max, ndc, size);
    return lensPixel(d, cam, lensOf(cam));
}

float rayDistance(float3 mean, float3 cov_diag, float3 cov_off, float3 d)
{
    RaySplat r;
    r.mean = mean;
    r.cov_diag = cov_diag;
    r.cov_off = cov_off;
    return rayMahalanobis(r, d);
}

// Alpha of a splat (camera = world) along d, as the blend computes it: amplitude 0.8, kernel_size 0.3.
static const float TEST_FOCAL = 50.0;

[Differentiable]
float rayAlpha(float3 mean, float3 log_scale, float4 rot, no_diff float3 d)
{
    float4x4 identity = float4x4(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1);
    RaySplat r = raySplatOf(mean, log_scale, rot, identity, TEST_FOCAL, 0.0, 0.3);
    return splatAlpha(0.5 * rayMahalanobis(r, d), 0.8, 0.0);
}

float rayAlphaValue(float3 mean, float3 log_scale, float4 rot, float3 d)
{
    return rayAlpha(mean, log_scale, rot, d);
}

// d alpha / d (mean, log_scale, rot) by bwd_diff: 10 values.
void rayAlphaGrad(float3 mean, float3 log_scale, float4 rot, float3 d, out float3 g_mean, out float3 g_log_scale,
                  out float4 g_rot)
{
    var dp_mean = diffPair(mean);
    var dp_log_scale = diffPair(log_scale);
    var dp_rot = diffPair(rot);
    bwd_diff(rayAlpha)(dp_mean, dp_log_scale, dp_rot, d, 1.0);
    g_mean = dp_mean.d;
    g_log_scale = dp_log_scale.d;
    g_rot = dp_rot.d;
}

float3 rayAlphaGradMean(float3 mean, float3 log_scale, float4 rot, float3 d)
{
    float3 a, b; float4 c;
    rayAlphaGrad(mean, log_scale, rot, d, a, b, c);
    return a;
}

float3 rayAlphaGradLogScale(float3 mean, float3 log_scale, float4 rot, float3 d)
{
    float3 a, b; float4 c;
    rayAlphaGrad(mean, log_scale, rot, d, a, b, c);
    return b;
}

float4 rayAlphaGradRot(float3 mean, float3 log_scale, float4 rot, float3 d)
{
    float3 a, b; float4 c;
    rayAlphaGrad(mean, log_scale, rot, d, a, b, c);
    return c;
}
