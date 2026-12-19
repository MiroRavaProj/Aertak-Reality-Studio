// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// The camera's lens between the perspective division and the focal length (#54): a splat with view-space
// mean m projects to pixel = F d(m.xy / m.z) + c, and EWA linearises the whole map at the mean,
// J = F D(x) P(m) with D = dd/dx. The pinhole is the identity and leaves every pinhole kernel as it was.
//
// Kernels see the lens as `CameraLens`: PinholeLens, or OpenCVLens when the session defines TRAIN_LENS_OPENCV.
// The Python side compiles the kernels that project splats a second time with that define and picks them
// for cameras that keep their lens (engine.backend.compute.kernels.KernelLibrary.lens).

#ifndef TRAINER_LENS_SLANG
#define TRAINER_LENS_SLANG

#include "../../common/camera.slang"

struct LensCoefficients
{
    float3 k_num;          // k1 k2 k3
    float3 k_den;          // k4 k5 k6
    float2 p;              // p1 p2
    float r2_max;          // trust radius squared: past it the polynomial folds back
    float2 half_extent;    // undistorted half width and height of the picture
};

// A pinhole camera drawn by a lens kernel (the Mip filter's loop over every camera) is the identity lens,
// trusted everywhere, with the pinhole's own field.
LensCoefficients lensOf(CameraData cam)
{
    LensCoefficients c;
    if (cam.lens_model == LENS_PINHOLE)
    {
        c.k_num = float3(0.0, 0.0, 0.0);
        c.k_den = float3(0.0, 0.0, 0.0);
        c.p = float2(0.0, 0.0);
        c.r2_max = 3.0e38;
        c.half_extent = 1.0 / abs(float2(cam.proj_matrix[0][0], cam.proj_matrix[1][1]));
        return c;
    }
    c.k_num = cam.k_radial.xyz;
    c.k_den = cam.k_rational.xyz;
    c.p = cam.k_tangential.xy;
    c.r2_max = cam.k_radial.w;
    c.half_extent = cam.k_tangential.zw;
    return c;
}

interface ILens
{
    static const bool kIsIdentity;
    // Distorted normalised coordinates of undistorted x.
    [Differentiable]
    static float2 distort(float2 x, no_diff LensCoefficients c);
}

struct PinholeLens : ILens
{
    static const bool kIsIdentity = true;
    [Differentiable]
    static float2 distort(float2 x, no_diff LensCoefficients c) { return x; }
}

// COLMAP's OPENCV and FULL_OPENCV (rational radial, tangential); the radial-only models zero-extended into it.
struct OpenCVLens : ILens
{
    static const bool kIsIdentity = false;
    [Differentiable]
    static float2 distort(float2 x, no_diff LensCoefficients c)
    {
        float r2 = dot(x, x);
        float num = 1.0 + r2 * (c.k_num.x + r2 * (c.k_num.y + r2 * c.k_num.z));
        float den = 1.0 + r2 * (c.k_den.x + r2 * (c.k_den.y + r2 * c.k_den.z));
        float2 t = float2(2.0 * c.p.x * x.x * x.y + c.p.y * (r2 + 2.0 * x.x * x.x),
                          c.p.x * (r2 + 2.0 * x.y * x.y) + 2.0 * c.p.y * x.x * x.y);
        return x * (num / den) + t;
    }
}

// D = dd/dx (rows: output, columns: input) from two forward-mode passes.
[Differentiable]
float2x2 lensJacobian<L : ILens>(float2 x, no_diff LensCoefficients c)
{
    float2 dx = fwd_diff(L.distort)(diffPair(x, float2(1.0, 0.0)), c).d;
    float2 dy = fwd_diff(L.distort)(diffPair(x, float2(0.0, 1.0)), c).d;
    return float2x2(dx.x, dy.x,
                    dx.y, dy.y);
}

// Whether the splat whose view-space mean is mean_vs is inside the radius where the lens is a lens.
bool lensTrusts<L : ILens>(float3 mean_vs, LensCoefficients c)
{
    if (L.kIsIdentity) return true;
    float2 x = mean_vs.xy / mean_vs.z;
    return dot(x, x) <= c.r2_max;
}

// The lens's largest local magnification at x: a pixel there covers 1 / (f sigma_max(D)) of the
// normalised plane (the Mip 3D filter's sampling rate).
float lensMagnification<L : ILens>(float2 x, LensCoefficients c)
{
    if (L.kIsIdentity) return 1.0;
    float2x2 D = lensJacobian<L>(x, c);
    float a = D[0][0] * D[0][0] + D[1][0] * D[1][0];
    float b = D[0][0] * D[0][1] + D[1][0] * D[1][1];
    float d = D[0][1] * D[0][1] + D[1][1] * D[1][1];
    float mid = 0.5 * (a + d);
    return sqrt(mid + sqrt(max(0.25 * (a - d) * (a - d) + b * b, 0.0)));
}

// The pinhole projection that encloses everything the lens sees: the cluster cull's frustum.
float4x4 lensCullProjection<L : ILens>(CameraData cam)
{
    float4x4 proj = cam.proj_matrix;
    if (L.kIsIdentity || cam.lens_model == LENS_PINHOLE) return proj;
    float2 half_extent = max(cam.k_tangential.zw, float2(1e-6, 1e-6));
    proj[0][0] = 1.0 / half_extent.x;
    proj[1][1] = 1.0 / half_extent.y;
    proj[0][2] = 0.0;
    proj[1][2] = 0.0;
    return proj;
}

#if defined(TRAIN_LENS_OPENCV)
typealias CameraLens = OpenCVLens;
#else
typealias CameraLens = PinholeLens;
#endif

#endif // TRAINER_LENS_SLANG
