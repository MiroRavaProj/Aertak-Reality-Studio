// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Gaussian conformance to the core IBlendablePrimitive contract: coverage() is splatCoverage on the
// per-view record bin_count precomputes, so the generic blend loop keeps the Gaussian math and gradients.
// With RAY_SPLATS (#55 phase 3) the geometry is the ray record (ray.slang) and coverage() takes the pixel's
// ray; SplatSeeds sums either geometry's gradient for projection_backward.

#ifndef TRAINER_GAUSSIAN_BLEND_SLANG
#define TRAINER_GAUSSIAN_BLEND_SLANG

#include "../../common/types.slang"
#include "../../common/math.slang"
#include "eval.slang"
#include "../../core/interfaces.slang"
#if defined(RAY_SPLATS)
#include "ray.slang"
#endif

#if defined(RAY_SPLATS)
// The pixel's ray (the blend kernels compute it once per pixel).
SplatSample splatSample(CameraData cam, float2 pixel_center) { return lensPixelRay(pixel_center, cam); }

struct GaussianPrimitive : IBlendablePrimitive
{
    RaySplat ray;                   // camera-space mean and covariance, scaled (ray.slang)
    float  amplitude;               // splatAmplitude(opacity logit, Mip compensation)
    float  opacity;                 // pre-sigmoid logit
    float3 rgb;                     // this view's color

    [Differentiable]
    float coverage(no_diff SplatSample ray_dir)
    {
        return splatAlpha(0.5 * rayMahalanobis(ray, ray_dir), amplitude, opacity);
    }

    [Differentiable]
    float3 color()
    {
        return rgb;
    }

    static GaussianPrimitive make(BlendData bd, RaySplat r)
    {
        GaussianPrimitive g;
        g.ray = r;
        g.amplitude = bd.amplitude;
        g.opacity = bd.opacity;
        g.rgb = bd.color;
        return g;
    }

    // Zero coverage everywhere: masked backward lanes stay finite scan identities.
    static GaussianPrimitive none()
    {
        GaussianPrimitive g;
        g.ray.mean = float3(0.0, 0.0, 1.0);
        g.ray.cov_diag = float3(1.0);
        g.ray.cov_off = float3(0.0);
        g.amplitude = 0.0;
        g.opacity = 0.0;
        g.rgb = float3(0.0);
        return g;
    }
}

// One splat's summed geometry gradient.
struct SplatSeeds
{
    RaySplat sum;

    static SplatSeeds zero()
    {
        SplatSeeds s;
        s.sum.mean = float3(0.0);
        s.sum.cov_diag = float3(0.0);
        s.sum.cov_off = float3(0.0);
        return s;
    }

    [mutating]
    void add(GaussianPrimitive.Differential d)
    {
        sum.mean += d.ray.mean;
        sum.cov_diag += d.ray.cov_diag;
        sum.cov_off += d.ray.cov_off;
    }

    [mutating]
    void scale(float s)
    {
        sum.mean *= s;
        sum.cov_diag *= s;
        sum.cov_off *= s;
    }
}

// The pixel-space gradient of the splat's centre for the densification statistic: the mean's gradient
// across its direction, split along the image's radial and azimuthal directions (one record unit is about
// one pixel near the axis).
float2 screenGradient(GaussianPrimitive.Differential d, GaussianPrimitive prim)
{
    float3 u = normalize(prim.ray.mean);
    float3 g = d.ray.mean;
    float rho = length(u.xy);
    if (!(rho > 1e-6)) return g.xy;
    float2 radial = u.xy / rho;
    float g_theta = dot(g, float3(radial * u.z, -rho));
    float g_phi = dot(g.xy, float2(-radial.y, radial.x));
    return g_theta * radial + g_phi * float2(-radial.y, radial.x);
}

void addRaySeeds(RWStructuredBuffer<fixed_t> grad_ray, uint idx, SplatSeeds seeds, RaySplat record)
{
    uint base = idx * RAY_SPLAT_FLOATS;
    float k = raySeedScale(record);
    seeds.sum.cov_diag *= k;
    seeds.sum.cov_off *= k;
    InterlockedAdd(grad_ray[base + 0u], toFixed(seeds.sum.mean.x));
    InterlockedAdd(grad_ray[base + 1u], toFixed(seeds.sum.mean.y));
    InterlockedAdd(grad_ray[base + 2u], toFixed(seeds.sum.mean.z));
    InterlockedAdd(grad_ray[base + 3u], toFixed(seeds.sum.cov_diag.x));
    InterlockedAdd(grad_ray[base + 4u], toFixed(seeds.sum.cov_diag.y));
    InterlockedAdd(grad_ray[base + 5u], toFixed(seeds.sum.cov_diag.z));
    InterlockedAdd(grad_ray[base + 6u], toFixed(seeds.sum.cov_off.x));
    InterlockedAdd(grad_ray[base + 7u], toFixed(seeds.sum.cov_off.y));
    InterlockedAdd(grad_ray[base + 8u], toFixed(seeds.sum.cov_off.z));
}

// Gathers the 2D record (amplitude, color, logit) and the ray record.
struct GaussianSource : IPrimitiveSource
{
    StructuredBuffer<BlendData> blend_data;
    StructuredBuffer<RaySplat> ray_splats;

    typealias Primitive = GaussianPrimitive;

    GaussianPrimitive primitiveAt(uint idx)
    {
        return GaussianPrimitive.make(blend_data[idx], ray_splats[idx]);
    }
}

#else // RAY_SPLATS

SplatSample splatSample(CameraData cam, float2 pixel_center) { return pixel_center; }

struct GaussianPrimitive : IBlendablePrimitive
{
    float2 mean;                    // screen-space center (pixels)
    float3 conic;                   // packed inverse covariance (00, 01, 11)
    float  amplitude;               // splatAmplitude(opacity logit, Mip compensation)
    float  opacity;                 // pre-sigmoid logit
    float3 rgb;                     // this view's color

    [Differentiable]
    float coverage(no_diff float2 pixel)
    {
        return splatCoverage(pixel, mean, conic, amplitude, opacity);
    }

    [Differentiable]
    float3 color()
    {
        return rgb;
    }

    // Non-differentiable constructor; gradients flow through coverage()/color() on the record.
    static GaussianPrimitive make(BlendData bd)
    {
        GaussianPrimitive g;
        g.mean = bd.mean;
        g.conic = bd.conic;
        g.amplitude = bd.amplitude;
        g.opacity = bd.opacity;
        g.rgb = bd.color;
        return g;
    }

    // Zero coverage everywhere: masked backward lanes stay finite scan identities.
    static GaussianPrimitive none()
    {
        GaussianPrimitive g;
        g.mean = float2(0.0);
        g.conic = float3(0.0);
        g.amplitude = 0.0;
        g.opacity = 0.0;
        g.rgb = float3(0.0);
        return g;
    }
}

// Gathers the compact 40 B BlendData record (one gather, better L2 hit rate in sorted order);
// matches backward_persplat's blend_data gather so forward and backward read identical primitives.
struct GaussianSource : IPrimitiveSource
{
    StructuredBuffer<BlendData> blend_data;

    typealias Primitive = GaussianPrimitive;

    GaussianPrimitive primitiveAt(uint idx)
    {
        return GaussianPrimitive.make(blend_data[idx]);
    }
}

#endif // RAY_SPLATS

#endif // TRAINER_GAUSSIAN_BLEND_SLANG
