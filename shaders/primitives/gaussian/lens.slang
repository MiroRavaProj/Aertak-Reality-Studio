// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// The camera's lens between the perspective division and the focal length (#54): a splat with view-space
// mean m projects to pixel = F d(m.xy / m.z) + c, and EWA linearises the whole map at the mean,
// J = F D(x) P(m) with D = dd/dx. The pinhole is the identity and leaves every pinhole kernel as it was.
//
// A fisheye (#55) projects by the angle from its axis instead, m = theta_d(theta) / rho * p.xy, so that
// points beside and behind the lens's plane project; its depth is the range |p|.
//
// Kernels see the lens as `CameraLens`: PinholeLens, OpenCVLens when the session defines TRAIN_LENS_OPENCV,
// FisheyeLens when it defines TRAIN_LENS_FISHEYE. The Python side compiles the kernels that project splats
// again with that define and picks them per camera (engine.backend.compute.kernels.KernelLibrary.lens).

#ifndef TRAINER_LENS_SLANG
#define TRAINER_LENS_SLANG

#include "../../common/camera.slang"

struct LensCoefficients
{
    float3 k_num;          // k1 k2 k3
    float3 k_den;          // k4 k5 k6
    float2 p;              // p1 p2
    float r2_max;          // trust radius squared: past it the polynomial folds back (fisheye: theta_max)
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
    // Perspective lenses divide by z first and distort x = p.xy / p.z; the fisheye projects by angle.
    static const bool kPerspective;
    // Distorted normalised coordinates of undistorted x (perspective lenses).
    [Differentiable]
    static float2 distort(float2 x, no_diff LensCoefficients c);
    // Distorted normalised coordinates of the view-space point p.
    [Differentiable]
    static float2 projectDirection(float3 p, no_diff LensCoefficients c);
    // D = dd/dx of distort, in closed form: the backward pass differentiates it once more, and Slang's
    // forward-mode autodiff inside a backward pass crashes the Mac's compiler (#151).
    [Differentiable]
    static float2x2 distortJacobian(float2 x, no_diff LensCoefficients c);
}

struct PinholeLens : ILens
{
    static const bool kIsIdentity = true;
    static const bool kPerspective = true;
    [Differentiable]
    static float2 distort(float2 x, no_diff LensCoefficients c) { return x; }
    [Differentiable]
    static float2 projectDirection(float3 p, no_diff LensCoefficients c) { return p.xy / p.z; }
    [Differentiable]
    static float2x2 distortJacobian(float2 x, no_diff LensCoefficients c) { return float2x2(1.0, 0.0, 0.0, 1.0); }
}

// The fisheye's projection as a free function.
[Differentiable]
float2 fisheyeDirection(float3 p, no_diff LensCoefficients c)
{
    float rho2 = dot(p.xy, p.xy);
    float rho = sqrt(max(rho2, 1e-30));
    float theta = atan2(rho, p.z);
    float t2 = theta * theta;
    float theta_d = theta * (1.0 + t2 * (c.k_num.x + t2 * (c.k_num.y + t2 * (c.k_num.z + t2 * c.k_den.x))));
    // On the axis theta_d / rho tends to 1 / z: the pinhole.
    float scale = rho2 > 1e-12 * p.z * p.z ? theta_d / rho : 1.0 / p.z;
    return scale * p.xy;
}

// COLMAP's OPENCV and FULL_OPENCV (rational radial, tangential); the radial-only models zero-extended into it.
struct OpenCVLens : ILens
{
    static const bool kIsIdentity = false;
    static const bool kPerspective = true;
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
    // d = s x + t with s = num / den, both of r2 = |x|^2: D = s I + x (ds/dr2 2x)^T + dt/dx.
    [Differentiable]
    static float2x2 distortJacobian(float2 x, no_diff LensCoefficients c)
    {
        float r2 = dot(x, x);
        float num = 1.0 + r2 * (c.k_num.x + r2 * (c.k_num.y + r2 * c.k_num.z));
        float den = 1.0 + r2 * (c.k_den.x + r2 * (c.k_den.y + r2 * c.k_den.z));
        float dnum = c.k_num.x + r2 * (2.0 * c.k_num.y + r2 * 3.0 * c.k_num.z);
        float dden = c.k_den.x + r2 * (2.0 * c.k_den.y + r2 * 3.0 * c.k_den.z);
        float s = num / den;
        float2 ds = 2.0 * (dnum * den - num * dden) / (den * den) * x;
        return float2x2(s + x.x * ds.x + 2.0 * c.p.x * x.y + 6.0 * c.p.y * x.x,
                        x.x * ds.y + 2.0 * c.p.x * x.x + 2.0 * c.p.y * x.y,
                        x.y * ds.x + 2.0 * c.p.x * x.x + 2.0 * c.p.y * x.y,
                        s + x.y * ds.y + 6.0 * c.p.x * x.y + 2.0 * c.p.y * x.x);
    }
    // Not used: perspective lenses project through distort(p.xy / p.z) (projectMeanThroughLens).
    [Differentiable]
    static float2 projectDirection(float3 p, no_diff LensCoefficients c) { return p.xy / p.z; }
}

// COLMAP's OPENCV_FISHEYE (Kannala-Brandt): theta_d = theta (1 + k1 theta^2 + k2 theta^4 + k3 theta^6 +
// k4 theta^8), k1..k3 in k_num, k4 in k_den.x, theta_max in r2_max (#55).
struct FisheyeLens : ILens
{
    static const bool kIsIdentity = false;
    static const bool kPerspective = false;
    [Differentiable]
    static float2 distort(float2 x, no_diff LensCoefficients c) { return fisheyeDirection(float3(x, 1.0), c); }
    [Differentiable]
    static float2 projectDirection(float3 p, no_diff LensCoefficients c) { return fisheyeDirection(p, c); }
    [Differentiable]
    static float2x2 distortJacobian(float2 x, no_diff LensCoefficients c)
    {
        float2x3 J = fisheyeJacobian(float3(x, 1.0), c);
        return float2x2(J[0][0], J[0][1], J[1][0], J[1][1]);
    }
}

// D = dd/dx (rows: output, columns: input).
[Differentiable]
float2x2 lensJacobian<L : ILens>(float2 x, no_diff LensCoefficients c)
{
    return L.distortJacobian(x, c);
}

// dm/dp of the fisheye (rows: output, columns: input), in closed form so that the backward pass can
// differentiate it: m = s p.xy with s = theta_d / rho, so dm/dp = s [I | 0] + p.xy (ds/dp)^T, with
// ds/dp = theta_d'(theta) / rho dtheta/dp - theta_d / rho^2 drho/dp.
[Differentiable]
float2x3 fisheyeJacobian(float3 p, no_diff LensCoefficients c)
{
    float rho2 = dot(p.xy, p.xy);
    if (!(rho2 > 1e-12 * p.z * p.z))
    {
        // On the axis: the pinhole's.
        float inv_z = 1.0 / p.z;
        return float2x3(inv_z, 0.0, -p.x * inv_z * inv_z,
                        0.0, inv_z, -p.y * inv_z * inv_z);
    }
    float rho = sqrt(rho2);
    float r2 = rho2 + p.z * p.z;
    float theta = atan2(rho, p.z);
    float t2 = theta * theta;
    float theta_d = theta * (1.0 + t2 * (c.k_num.x + t2 * (c.k_num.y + t2 * (c.k_num.z + t2 * c.k_den.x))));
    float slope = 1.0 + t2 * (3.0 * c.k_num.x + t2 * (5.0 * c.k_num.y + t2 * (7.0 * c.k_num.z + t2 * 9.0 * c.k_den.x)));
    float s = theta_d / rho;
    float3 drho = float3(p.x / rho, p.y / rho, 0.0);
    float3 dtheta = float3(p.z / r2 * drho.x, p.z / r2 * drho.y, -rho / r2);
    float3 ds = slope / rho * dtheta - theta_d / rho2 * drho;
    return float2x3(s + p.x * ds.x, p.x * ds.y, p.x * ds.z,
                    p.y * ds.x, s + p.y * ds.y, p.y * ds.z);
}

// Depth for sorting and the near cull: z for perspective lenses, the range for a fisheye.
[Differentiable]
float lensDepth<L : ILens>(float3 p)
{
    if (L.kPerspective) return p.z;
    return length(p);
}

// Whether the splat whose view-space mean is mean_vs is inside the radius where the lens is a lens
// (a fisheye: within theta_max of its axis).
bool lensTrusts<L : ILens>(float3 mean_vs, LensCoefficients c)
{
    if (L.kIsIdentity) return true;
    if (!L.kPerspective) return atan2(length(mean_vs.xy), mean_vs.z) <= c.r2_max;
    float2 x = mean_vs.xy / mean_vs.z;
    return dot(x, x) <= c.r2_max;
}

// The largest singular value of a map with Gram matrix [a b; b d].
float largestSingular(float a, float b, float d)
{
    float mid = 0.5 * (a + d);
    return sqrt(mid + sqrt(max(0.25 * (a - d) * (a - d) + b * b, 0.0)));
}

// The lens's largest local magnification at x: a pixel there covers 1 / (f sigma_max(D)) of the
// normalised plane (the Mip 3D filter's sampling rate).
float lensMagnification<L : ILens>(float2 x, LensCoefficients c)
{
    if (L.kIsIdentity) return 1.0;
    float2x2 D = lensJacobian<L>(x, c);
    return largestSingular(D[0][0] * D[0][0] + D[1][0] * D[1][0], D[0][0] * D[0][1] + D[1][0] * D[1][1],
                           D[0][1] * D[0][1] + D[1][1] * D[1][1]);
}

// The distance at which the lens samples the splat at view-space p as finely as a pinhole at that depth:
// z for the pinhole, z over the local magnification for a lens (the Mip 3D filter's sampling rate).
float lensSampleDepth<L : ILens>(float3 p, LensCoefficients c)
{
    if (L.kIsIdentity) return p.z;
    if (L.kPerspective) return p.z / lensMagnification<L>(p.xy / p.z, c);
    float2x3 J = fisheyeJacobian(p, c);
    return 1.0 / max(largestSingular(dot(J[0], J[0]), dot(J[0], J[1]), dot(J[1], J[1])), 1e-15);
}

// Whether a box can be seen by a fisheye: its bounding sphere's angle from the axis, less its angular
// radius, is within theta_max (the cluster cull's cone, #55).
bool coneSeesBox(float4x4 view, float3 bmin, float3 bmax, float theta_max)
{
    float3 centre = mul(view, float4(0.5 * (bmin + bmax), 1.0)).xyz;
    float radius = 0.5 * length(bmax - bmin);
    float dist = length(centre);
    if (dist <= radius) return true;
    return atan2(length(centre.xy), centre.z) - asin(radius / dist) <= theta_max;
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
#elif defined(TRAIN_LENS_FISHEYE)
typealias CameraLens = FisheyeLens;
#else
typealias CameraLens = PinholeLens;
#endif

#endif // TRAINER_LENS_SLANG
