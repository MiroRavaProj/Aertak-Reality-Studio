// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Ray-evaluated splats for wide lenses (#55 phase 3). A pixel's alpha comes from the splat's squared
// Mahalanobis distance to the pixel's ray d from the camera centre, which is exact under any lens: the lens
// only decides which ray a pixel has. With w = mean x d (camera space),
//
//     D^2 = (w^T Sigma w) / (d^T adj(Sigma) d)       (= |a x b|^2 / |b|^2, a = M (o - mean), b = M d)
//
// adj(Sigma) = det(Sigma) Sigma^-1 the adjugate, so no inverse is taken. When the ray's closest approach
// lies behind the camera, the camera itself is the nearest point of the ray and D^2 = mean^T Sigma^-1 mean.
//
// The per-view record (RaySplat) holds the splat in camera space scaled by f / max(range, largest sigma):
// D^2 does not change when mean and Sigma are scaled together, and the scale keeps the mean about f pixels
// long and Sigma within (f px)^2, so the seeds the backward sums are in pixel units like the 2D record's.
// Kernels compiled with RAY_SPLATS (the TRAIN_LENS_FISHEYE_RAY session) use it in place of the 2D record.

#ifndef TRAINER_GAUSSIAN_RAY_SLANG
#define TRAINER_GAUSSIAN_RAY_SLANG

#include "../../common/types.slang"
#include "../../common/math.slang"
#include "lens.slang"

// The camera's focal length in pixels (the scale of the ray record).
float rayRecordFocal(CameraData cam)
{
    float2 f = 0.5 * abs(float2(cam.proj_matrix[0][0], cam.proj_matrix[1][1])) * cam.image_size;
    return 0.5 * (f.x + f.y);
}

// theta_d(theta) of the fisheye and its slope.
float fisheyeThetaD(float theta, LensCoefficients c)
{
    float t2 = theta * theta;
    return theta * (1.0 + t2 * (c.k_num.x + t2 * (c.k_num.y + t2 * (c.k_num.z + t2 * c.k_den.x))));
}

float fisheyeThetaDSlope(float theta, LensCoefficients c)
{
    float t2 = theta * theta;
    return 1.0 + t2 * (3.0 * c.k_num.x + t2 * (5.0 * c.k_num.y + t2 * (7.0 * c.k_num.z + t2 * 9.0 * c.k_den.x)));
}

// ---- What a lens gives the ray evaluation (one pair of functions per lens kind) ----
// lensImageRay(m, c): the unit camera-space ray of the image-plane point m (CameraLens.projectDirection's
//     inverse); points past theta_max get a ray at theta_max.
// lensRadiusOfAngle(theta, c): the largest |m| of any direction theta off the axis (coneBound's sector),
//     rising with theta.
// The pixel of a direction is CameraLens.projectDirection, as in the EWA kernels.

// The fisheye's: theta from theta_d by Newton (closed form for the equidistant lens, where theta = theta_d).
float3 fisheyeImageRay(float2 m, LensCoefficients c)
{
    float r = length(m);
    if (!(r > 1e-12)) return float3(0.0, 0.0, 1.0);
    float theta_max = c.r2_max;
    float theta_d = min(r, fisheyeThetaD(theta_max, c));
    float theta = theta_d;
    [ForceUnroll]
    for (int i = 0; i < 6; ++i)
        theta = clamp(theta - (fisheyeThetaD(theta, c) - theta_d) / fisheyeThetaDSlope(theta, c), 0.0, theta_max);
    return float3(m * (sin(theta) / r), cos(theta));
}

#if defined(TRAIN_LENS_FISHEYE)
float3 lensImageRay(float2 m, LensCoefficients c) { return fisheyeImageRay(m, c); }
float lensRadiusOfAngle(float theta, LensCoefficients c) { return fisheyeThetaD(theta, c); }
#endif

// The unit ray of a pixel centre through the camera's lens: the inverse of projectMeanThroughLens.
float3 lensPixelRay(float2 pixel, CameraData cam)
{
    float2 ndc = pixel / cam.image_size * 2.0 - 1.0;
    float2 m = (ndc - float2(cam.proj_matrix[0][2], cam.proj_matrix[1][2]))
             / float2(cam.proj_matrix[0][0], cam.proj_matrix[1][1]);
    return lensImageRay(m, lensOf(cam));
}

// The splat's per-view ray record and the frame its silhouette disc needs (not differentiated).
struct RayFrame
{
    float3 mean;        // camera space, scaled
    float3x3 axes;      // rows: the splat's axes in camera space
    float3 scale;       // along them, scaled, with the dilation
};

// lambda: the record's scale, so that the dilation is kernel_size in record units (as EWA's is kernel_size in
// pixels). Differentiated with the rest: the drawn alpha depends on it through the dilation.
[Differentiable]
float rayRecordScale(float3 mean_vs, float3 scale, no_diff float focal)
{
    return focal / max(length(mean_vs), max(scale.x, max(scale.y, scale.z)));
}

// The record: mean and Sigma in camera space, scaled by lambda, with the Mip 3D filter in the scale and
// kernel_size added to Sigma (the ray's 2D dilation: an isotropic addition widens the footprint across every
// ray by exactly that much).
[Differentiable]
RaySplat raySplatOf(float3 mean, float3 log_scale, float4 rot_quat, no_diff float4x4 world_to_view,
                    no_diff float focal, no_diff float filter_3D, no_diff float kernel_size)
{
    float3 mean_vs = mul(world_to_view, float4(mean, 1.0)).xyz;
    float3 scale0 = exp(log_scale);
    float3 scale = sqrt(scale0 * scale0 + filter_3D * filter_3D);
    float lambda = rayRecordScale(mean_vs, scale, focal);
    float3x3 W = float3x3(world_to_view);
    float3x3 sigma = mul(W, mul(buildCovariance3D(scale * lambda, rot_quat), transpose(W)));
    RaySplat r;
    r.mean = mean_vs * lambda;
    r.cov_diag = float3(sigma[0][0], sigma[1][1], sigma[2][2]) + kernel_size;
    r.cov_off = float3(sigma[0][1], sigma[0][2], sigma[1][2]);
    return r;
}

RayFrame rayFrameOf(float3 mean, float3 log_scale, float4 rot_quat, float4x4 world_to_view, float focal,
                    float filter_3D, float kernel_size)
{
    float3 mean_vs = mul(world_to_view, float4(mean, 1.0)).xyz;
    float3 scale0 = exp(log_scale);
    float3 scale = sqrt(scale0 * scale0 + filter_3D * filter_3D);
    float lambda = rayRecordScale(mean_vs, scale, focal);
    RayFrame f;
    f.mean = mean_vs * lambda;
    f.axes = transpose(mul(float3x3(world_to_view), matrixFromQuaternion(rot_quat)));
    f.scale = sqrt(scale * scale * (lambda * lambda) + kernel_size);
    return f;
}

// The covariance seeds travel through fixed point multiplied by this, the record's mean variance: dL/dSigma
// falls as 1/sigma^2 where EWA's conic seed rises as sigma^2, and would round away for large splats.
float raySeedScale(RaySplat r)
{
    return max((r.cov_diag.x + r.cov_diag.y + r.cov_diag.z) * (1.0 / 3.0), 1e-6);
}

// Squared Mahalanobis distance of the ray d (unit, camera space) from the splat; see the top of the file.
[Differentiable]
float rayMahalanobis(RaySplat g, no_diff float3 d)
{
    float sxx = g.cov_diag.x, syy = g.cov_diag.y, szz = g.cov_diag.z;
    float sxy = g.cov_off.x, sxz = g.cov_off.y, syz = g.cov_off.z;
    // adj(Sigma), symmetric.
    float axx = syy * szz - syz * syz;
    float ayy = sxx * szz - sxz * sxz;
    float azz = sxx * syy - sxy * sxy;
    float axy = sxz * syz - sxy * szz;
    float axz = sxy * syz - sxz * syy;
    float ayz = sxy * sxz - sxx * syz;
    float3 m = g.mean;
    float3 ad = float3(axx * d.x + axy * d.y + axz * d.z,
                       axy * d.x + ayy * d.y + ayz * d.z,
                       axz * d.x + ayz * d.y + azz * d.z);
    // det(Sigma) mean^T Sigma^-1 d: the closest approach is in front of the camera when positive.
    if (dot(m, ad) <= 0.0)
    {
        float3 am = float3(axx * m.x + axy * m.y + axz * m.z,
                           axy * m.x + ayy * m.y + ayz * m.z,
                           axz * m.x + ayz * m.y + azz * m.z);
        float det = sxx * axx + sxy * axy + sxz * axz;
        return dot(m, am) / det;
    }
    float3 w = cross(m, d);
    float3 sw = float3(sxx * w.x + sxy * w.y + sxz * w.z,
                       sxy * w.x + syy * w.y + syz * w.z,
                       sxz * w.x + syz * w.y + szz * w.z);
    return dot(w, sw) / dot(d, ad);
}

// ---- Tile bounds: the silhouette disc ----
//
// The rays that pass the splat at Mahalanobis distance exactly r (r^2 = splatCutoffQ, the same cut-off the
// 2D record's tiles use) form a cone from the camera centre tangent to the ellipsoid; its tangent points lie
// on one ellipse in 3D, the disc c0 + a cos(phi) + b sin(phi). Every drawn pixel's ray passes through it.

struct FootprintDisc
{
    float3 c0, a, b;
    bool inside;   // the camera is inside the r-ellipsoid: every ray hits
};

FootprintDisc footprintDisc(float3 mean_c, float3x3 axes, float3 scale, float r2)
{
    FootprintDisc d;
    d.inside = false;
    d.c0 = mean_c;
    d.a = float3(0.0);
    d.b = float3(0.0);
    scale = max(scale, 1e-3 * max(scale.x, max(scale.y, scale.z)));   // bounds only: never thinner than 1e-3
    float3 h = mul(axes, mean_c) / scale;
    float hh = dot(h, h);
    if (!(hh > 1.001 * r2))
    {
        d.inside = true;
        return d;
    }
    float k = r2 / hh;
    float rho = sqrt(r2 * (1.0 - k));
    h *= rsqrt(hh);
    // An orthonormal basis around h (Duff et al. 2017, "Building an Orthonormal Basis, Revisited").
    float sg = h.z >= 0.0 ? 1.0 : -1.0;
    float p = -1.0 / (sg + h.z);
    float o = h.x * h.y * p;
    float3 u1 = rho * scale * float3(1.0 + sg * h.x * h.x * p, sg * o, -sg * h.x);
    float3 u2 = rho * scale * float3(o, sg + h.y * h.y * p, -h.y);
    d.c0 = mean_c * (1.0 - k);
    d.a = mul(u1, axes);
    d.b = mul(u2, axes);
    return d;
}

static const float RIM_COS[8] = { 1.0, 0.70710678, 0.0, -0.70710678, -1.0, -0.70710678, 0.0, 0.70710678 };
// Rim point k of 8, pushed out by 1/cos(pi/8) so that the octagon through them contains the rim.
static const float RIM_INFLATE = 1.0823922;

float3 footprintRim(FootprintDisc d, int k, float inflate)
{
    return d.c0 + inflate * (RIM_COS[k] * d.a + RIM_COS[(k + 6) & 7] * d.b);
}

// The pixel of the camera-space direction p.
float2 lensPixel(float3 p, CameraData cam, LensCoefficients c)
{
    float2 m = CameraLens::projectDirection(p, c);
    float2 ndc = float2(cam.proj_matrix[0][0], cam.proj_matrix[1][1]) * m
               + float2(cam.proj_matrix[0][2], cam.proj_matrix[1][2]);
    return (ndc * 0.5 + 0.5) * cam.image_size;
}

float angleBetween(float3 u, float3 v)
{
    return atan2(length(cross(u, v)), dot(u, v));
}

// The bound as an ellipse {centre + x : x^T shape^-1 x <= 1} in pixels.
struct FootprintBound
{
    float2 centre;
    float3 shape;   // (00, 01, 11)
};

// The whole picture.
FootprintBound frameBound(float2 frame_dim)
{
    FootprintBound fb;
    fb.centre = 0.5 * frame_dim;
    float2 h = 0.5 * frame_dim + 1.0;
    fb.shape = float3(2.0 * h.x * h.x, 0.0, 2.0 * h.y * h.y);   // the ellipse through the box's corners
    return fb;
}

// A box of half extents h about centre, as the ellipse through its corners.
FootprintBound boxBound(float2 lo, float2 hi)
{
    FootprintBound fb;
    fb.centre = 0.5 * (lo + hi);
    float2 h = 0.5 * (hi - lo);
    fb.shape = float3(2.0 * h.x * h.x, 0.0, 2.0 * h.y * h.y);
    return fb;
}

// The pixel box of every direction within alpha of the unit axis u, cut at theta_max: an annular sector
// of the fisheye image, theta in [theta_u - alpha, theta_u + alpha], azimuth within asin(sin alpha /
// sin theta_u) of u's. Its box is that of its four corners and of the outer arc where it crosses the
// image axes' directions.
FootprintBound coneBound(float3 u, float alpha, CameraData cam, LensCoefficients c)
{
    float theta_max = c.r2_max;
    float theta_u = atan2(length(u.xy), u.z);
    float theta_lo = max(theta_u - alpha, 0.0);
    float theta_hi = min(theta_u + alpha, theta_max);
    float r_lo = lensRadiusOfAngle(theta_lo, c);
    float r_hi = lensRadiusOfAngle(theta_hi, c);
    float2 f = float2(cam.proj_matrix[0][0], cam.proj_matrix[1][1]) * 0.5 * cam.image_size;
    float2 centre = (float2(cam.proj_matrix[0][2], cam.proj_matrix[1][2]) * 0.5 + 0.5) * cam.image_size;
    float2 ext = abs(f);
    float2 lo, hi;
    if (theta_u <= alpha || theta_u + alpha >= 3.14159265)
    {
        // Every azimuth.
        lo = centre - r_hi * ext;
        hi = centre + r_hi * ext;
    }
    else
    {
        float phi_u = atan2(u.y, u.x);
        float half_width = asin(min(sin(alpha) / sin(theta_u), 1.0));
        float2 m0 = float2(cos(phi_u - half_width), sin(phi_u - half_width));
        float2 m1 = float2(cos(phi_u + half_width), sin(phi_u + half_width));
        float2 q[4] = { r_lo * m0, r_lo * m1, r_hi * m0, r_hi * m1 };
        float2 mlo = q[0], mhi = q[0];
        [ForceUnroll]
        for (int k = 1; k < 4; ++k) { mlo = min(mlo, q[k]); mhi = max(mhi, q[k]); }
        // The outer arc at azimuths 0, pi/2, pi, 3pi/2 when they are inside the sector.
        [ForceUnroll]
        for (int k = 0; k < 4; ++k)
        {
            float phi = 1.5707963 * float(k);
            float dphi = phi - phi_u;
            dphi = dphi - 6.2831853 * round(dphi / 6.2831853);
            if (abs(dphi) <= half_width)
            {
                float2 e = r_hi * float2(cos(phi), sin(phi));
                mlo = min(mlo, e);
                mhi = max(mhi, e);
            }
        }
        // m to pixels: f may be negative (a flipped axis), so take both ends.
        float2 p0 = centre + f * mlo, p1 = centre + f * mhi;
        lo = min(p0, p1);
        hi = max(p0, p1);
    }
    return boxBound(lo - 1.0, hi + 1.0);
}

// Whether the bound can be fitted from eight rim samples: a footprint under half a radian across, with
// every sample within theta_max. Otherwise the cone through the inflated octagon bounds it.
static const float FOOTPRINT_FIT_SPAN = 0.25;   // half-angle, radians

FootprintBound footprintBound(FootprintDisc d, CameraData cam, float2 frame_dim)
{
    if (d.inside) return frameBound(frame_dim);
    LensCoefficients c = lensOf(cam);
    float3 u = normalize(d.c0);
    // The cone around u through the inflated octagon contains every ray through the disc.
    float alpha = 0.0;
    float3 rim[8];
    bool trusted = true;
    [ForceUnroll]
    for (int k = 0; k < 8; ++k)
    {
        rim[k] = footprintRim(d, k, RIM_INFLATE);
        alpha = max(alpha, angleBetween(u, rim[k]));
        trusted = trusted && atan2(length(rim[k].xy), rim[k].z) <= c.r2_max;
    }
    if (alpha >= 1.4) return frameBound(frame_dim);
    if (!trusted || alpha > FOOTPRINT_FIT_SPAN) return coneBound(u, alpha, cam, c);

    // First harmonic of the eight projected rim points: exact for an affine map; what the lens adds is the
    // residual, allowed for twice.
    float2 uv[8];
    float2 mid = 0.0, ha = 0.0, hb = 0.0;
    [ForceUnroll]
    for (int k = 0; k < 8; ++k)
    {
        uv[k] = lensPixel(footprintRim(d, k, 1.0), cam, c);
        mid += 0.125 * uv[k];
        ha += 0.25 * RIM_COS[k] * uv[k];
        hb += 0.25 * RIM_COS[(k + 6) & 7] * uv[k];
    }
    float2 pad = 0.0;
    [ForceUnroll]
    for (int k = 0; k < 8; ++k)
        pad = max(pad, abs(uv[k] - mid - RIM_COS[k] * ha - RIM_COS[(k + 6) & 7] * hb));
    pad = 2.0 * pad + 0.05;
    // The fitted ellipse H H^T, H = [ha hb], plus the pad box (inside the ellipse diag(2 pad^2)):
    // the Minkowski sum lies in (1 + 1/t) S + (1 + t) P, t = sqrt(tr S / tr P).
    float3 s = float3(ha.x * ha.x + hb.x * hb.x, ha.x * ha.y + hb.x * hb.y, ha.y * ha.y + hb.y * hb.y);
    float3 pp = float3(2.0 * pad.x * pad.x, 0.0, 2.0 * pad.y * pad.y);
    float t = sqrt(max(s.x + s.z, 1e-12) / (pp.x + pp.z));
    FootprintBound fb;
    fb.centre = mid;
    fb.shape = (1.0 + 1.0 / t) * s + (1.0 + t) * pp;
    return fb;
}

#endif // TRAINER_GAUSSIAN_RAY_SLANG
