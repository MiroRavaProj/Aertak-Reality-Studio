// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// The two ways a densify tick splits a splat, shared by splitAndClone and the dead-splat recycling (#69).
// 3DGS (split_rule 0): both children drawn from N(mean, Sigma), scales / 1.6, both keep the parent's opacity.
// Long axis (split_rule 1): the halves sit at mean +/- (sigma / 2) R e_j on the longest axis j; that axis halves
// and the two others shrink to 0.85; each half has opacity k * alpha, k scheduled by the host (0.5 -> 0.55), so
// the pair's opacity is close to the parent's instead of twice it. No jitter: the same input gives the same
// halves on every API. Mirrored by engine.backend.densify.recycle.long_axis_split.

#ifndef DENSIFY_SPLIT_RULE_SLANG
#define DENSIFY_SPLIT_RULE_SLANG

#include "../common/types.slang"
#include "../common/math.slang"

static const uint SPLIT_RULE_3DGS = 0u;
static const uint SPLIT_RULE_LONG_AXIS = 1u;

static const float SPLIT_SCALE_DIVISOR = 1.6;
static const float LONG_AXIS_HALF = 0.5;    // the long axis shrinks to half
static const float LONG_AXIS_SIDE = 0.85;   // the two other axes

// Cheap deterministic-per-seed uniform[0,1).
uint _wang_hash(uint x)
{
    x = (x ^ 61u) ^ (x >> 16u);
    x *= 9u;
    x = x ^ (x >> 4u);
    x *= 0x27d4eb2du;
    x = x ^ (x >> 15u);
    return x;
}

float _rand01(uint seed)
{
    return float(_wang_hash(seed)) / 4294967295.0;
}

// Box-Muller: two uniforms -> two standard-normal samples.
float2 _randn2(uint seed)
{
    float u1 = max(_rand01(seed + 1u), 1e-7);
    float u2 = _rand01(seed + 7919u);
    float r = sqrt(-2.0 * log(u1));
    float a = 6.28318530718 * u2;
    return float2(r * cos(a), r * sin(a));
}

// Offset drawn from N(0, Σ), Σ = R S^2 R^T being the parent's world-space covariance.
float3 _sample_parent_cov_offset(float3 log_scale, float4 rot_quat, uint seed)
{
    float2 a = _randn2(seed);
    float2 b = _randn2(seed + 73856093u);
    // Three independent N(0,1) samples (fourth discarded).
    float3 z = float3(a.x, a.y, b.x);

    float3 scale = exp(log_scale);
    // R*S*z ~ N(0, R S S R^T) = N(0, Σ) for z ~ N(0, I).
    float3x3 R = matrixFromQuaternion(rot_quat);
    float3 scaled = float3(scale.x * z.x, scale.y * z.y, scale.z * z.z);
    return mul(R, scaled);
}

Gaussian3D _child_for_split(Gaussian3D parent, uint seed)
{
    Gaussian3D child = parent;
    float3 offset = _sample_parent_cov_offset(parent.log_scale, parent.rot_quat, seed);
    child.mean = parent.mean + offset;
    child.log_scale = parent.log_scale - log(SPLIT_SCALE_DIVISOR);
    return child;
}

// logit(k * sigmoid(x)) without forming sigmoid(x): no cancellation for nearly opaque parents.
float _scaled_opacity_logit(float logit, float k)
{
    return log(k / (1.0 + exp(-logit) - k));
}

// One half of the long-axis split; side = +1 or -1. Ties between axes fall to z, then y: only a strictly
// longest x wins, so both APIs take the same branch on equal scales.
Gaussian3D _child_for_split_long_axis(Gaussian3D parent, float k, float side)
{
    float3 ls = parent.log_scale;
    float3 axis;
    float longest;
    if (ls.x > ls.y && ls.x > ls.z)      { axis = float3(1.0, 0.0, 0.0); longest = ls.x; }
    else if (ls.y > ls.z)                { axis = float3(0.0, 1.0, 0.0); longest = ls.y; }
    else                                 { axis = float3(0.0, 0.0, 1.0); longest = ls.z; }
    float3 offset_local = axis * (0.5 * exp(longest));
    Gaussian3D child = parent;
    child.mean = parent.mean + side * mul(matrixFromQuaternion(parent.rot_quat), offset_local);
    child.log_scale = ls + lerp(float3(log(LONG_AXIS_SIDE)), float3(log(LONG_AXIS_HALF)), axis);
    child.opacity = _scaled_opacity_logit(parent.opacity, k);
    return child;
}

// Zero-init cast, so new AdamState fields need no edit here.
AdamState _zero_adam()
{
    return (AdamState)0;
}

#endif // DENSIFY_SPLIT_RULE_SLANG
