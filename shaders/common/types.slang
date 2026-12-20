// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Shared type definitions.

#ifndef TRAINER_TYPES_SLANG
#define TRAINER_TYPES_SLANG

#include "camera.slang"
#include "fixed_point.slang"
#include "primitives/gaussian/types.slang"

struct Projected2DGaussian
{
    float2 mean;            // screen-space center (in pixels)
    float3 cov2d;           // 2x2 covariance packed as (cov_00, cov_01, cov_11)
    float depth_vs;         // view-space depth (positive-z is forward in our convention)
    float opacity_compensation; // Mip-Splatting alpha factor coef3d*coef2d (1.0 when off)
};

// Per-view splat record the blend passes gather, precomputed once by bin_count (and sh_forward for
// color) so the per-pixel loops evaluate only a quadratic form and one exp.
struct BlendData
{
    float2 mean;            // == Projected2DGaussian.mean
    float3 conic;           // conicFromCov(Projected2DGaussian.cov2d)
    float  amplitude;       // splatAmplitude(opacity logit, Mip compensation)
    float3 color;           // this view's color: shDC(sh0), or the SH evaluation
    float  opacity;         // == Gaussian3D.opacity (pre-sigmoid logit); shapes opaque_core only
};

// Per-view record of a ray-evaluated splat (#55 phase 3, primitives/gaussian/ray.slang): the splat in camera
// space, mean and covariance scaled together so that the mean is about f pixels long. Only kernels built with
// RAY_SPLATS read it; it sits beside BlendData, whose mean and conic then hold the tile bound.
struct RaySplat : IDifferentiable
{
    float3 mean;
    float3 cov_diag;        // Sigma 00 11 22
    float3 cov_off;         // Sigma 01 02 12
};
static const uint RAY_SPLAT_FLOATS = 9u;   // seeds per splat in grad_ray, in RaySplat field order

// The extra kernel parameters of the ray-evaluated splats: bin_count's records, and the blend backward's
// summed seeds on them (RAY_SPLAT_FLOATS per splat). Empty in every other build.
#if defined(RAY_SPLATS)
#define RAY_SPLAT_RECORDS StructuredBuffer<RaySplat> ray_splats,
#define RAY_SPLAT_SEEDS RWStructuredBuffer<fixed_t> grad_ray,
#else
#define RAY_SPLAT_RECORDS
#define RAY_SPLAT_SEEDS
#endif

#endif // TRAINER_TYPES_SLANG
