// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// View-relative size of a splat (#71): how large its 1/255 sphere looks from the nearest camera that renders it.
//
//   R   = s_max * sqrt(2 ln(max(255 alpha, 1)))      the radius where the Gaussian falls to 1/255
//   rho = tan(theta / 2) = R / (d + sqrt(d^2 - R^2)) with sin(theta) = R / d; rho = 1 when d <= R
//
// rho ~ R / (2 d) for small splats and has no image size or field of view in it. For a fixed R it falls with
// d, so the largest rho over the cameras of a step (or of a densify window) is the rho at the nearest one:
// the training keeps that distance per splat, not rho itself. Distances are stored as float bits in a uint,
// which orders like the float for d >= 0, so a 32-bit InterlockedMin finds the nearest (no 64-bit atomics,
// no fixed point). Mirrored by engine.backend.densify.view_size.

#ifndef TRAINER_VIEW_SIZE_SLANG
#define TRAINER_VIEW_SIZE_SLANG

#include "math.slang"   // sigmoid

// "No camera rendered this splat": above the bits of every finite distance.
static const uint VIEW_DISTANCE_UNSEEN = 0xFFFFFFFFu;

// Radius where the splat's Gaussian falls to 1/255 (the blend loop's ALPHA_MIN); 0 for a splat fainter than that.
float viewExtentRadius(float3 log_scale, float logit_opacity)
{
    float s_max = exp(max(log_scale.x, max(log_scale.y, log_scale.z)));
    return s_max * sqrt(2.0 * log(max(255.0 * sigmoid(logit_opacity), 1.0)));
}

// tan of half the angle the sphere of radius R spans from distance d; 1 when the camera is inside it.
float viewSizeAt(float R, float d)
{
    return d > R ? R / (d + sqrt((d - R) * (d + R))) : 1.0;
}

// The splat's view size from its nearest camera distance d.
float viewSize(float3 log_scale, float logit_opacity, float d)
{
    return viewSizeAt(viewExtentRadius(log_scale, logit_opacity), d);
}

// The soft hinge's push on each log-scale axis, in learning-rate steps:
//   penalty * log2(rho / limit) * exp(2 (l_a - l_max))   for rho > limit, else 0.
// The largest axis gets the full push and flatter axes less, so a flat splat stays flat while it shrinks.
float3 viewSizeHinge(float3 log_scale, float logit_opacity, float d, float limit, float penalty)
{
    float rho = viewSize(log_scale, logit_opacity, d);
    if (!(rho > limit) || !(penalty > 0.0)) return float3(0.0);
    float l_max = max(log_scale.x, max(log_scale.y, log_scale.z));
    return penalty * log2(rho / limit) * exp(2.0 * (log_scale - l_max));
}

#endif // TRAINER_VIEW_SIZE_SLANG
