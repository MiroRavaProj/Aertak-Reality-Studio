// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// A splat's normal for the normal consistency (#52): the axis of its smallest scale, in view space, turned to face
// the camera. Flat splats (--flatness-reg) make it the normal of the disc they become. Its gradient goes to the
// rotation only: which axis is shortest, and the side it faces, do not change under a small step.

#ifndef SPLAT_NORMAL_SLANG
#define SPLAT_NORMAL_SLANG

#include "../../common/math.slang"
#include "../../common/camera.slang"

uint shortestAxis(float3 log_scale)
{
    return log_scale.x < log_scale.y ? (log_scale.x < log_scale.z ? 0u : 2u) : (log_scale.y < log_scale.z ? 1u : 2u);
}

[Differentiable]
float3 splatViewNormal(no_diff float3 mean, no_diff float3 log_scale, float4 rot_quat, no_diff float4x4 view)
{
    float3x3 R = matrixFromQuaternion(rot_quat);
    uint k = shortestAxis(log_scale);
    float3 axis = float3(R[0][k], R[1][k], R[2][k]);
    float3 n = mul(float3x3(view), axis);
    float3 centre = mul(view, float4(mean, 1.0)).xyz;
    return dot(detach(n), centre) > 0.0 ? -n : n;
}

// d/d rot_quat (w, x, y, z) of dot(seed, splatViewNormal).
float4 splatNormalRotationGrad(float3 mean, float3 log_scale, float4 rot_quat, float4x4 view, float3 seed)
{
    var dp_rot = diffPair(rot_quat);
    bwd_diff(splatViewNormal)(mean, log_scale, dp_rot, view, seed);
    return dp_rot.d;
}

#endif // SPLAT_NORMAL_SLANG
