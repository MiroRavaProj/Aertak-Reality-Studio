// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Every splat's view normal for this step's camera (splat_normal.slang), read by the depth forward and the
// backwards when the normal consistency (#52) is on.

#include "../../common/types.slang"
#include "../../primitives/gaussian/types.slang"
#include "splat_normal.slang"

[shader("compute")]
[numthreads(256, 1, 1)]
void splatNormals(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<Gaussian3D> gaussians,
    StructuredBuffer<uint> num_gaussians_counter,
    StructuredBuffer<CameraData> camera,
    RWStructuredBuffer<float4> splat_normals)
{
    uint i = dtid.x;
    if (i >= num_gaussians_counter[0]) return;
    Gaussian3D g = gaussians[i];
    splat_normals[i] = float4(splatViewNormal(g.mean, g.log_scale, g.rot_quat, camera[0].view_matrix), 0.0);
}
