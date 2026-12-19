// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// The lens of #54 for tests: the camera layout read back, and OpenCVLens through SlangPy's functional API.

#include "common/camera.slang"
#include "primitives/gaussian/lens.slang"
#include "primitives/gaussian/project.slang"

// Every field of CameraData, in the order Python packs it.
[shader("compute")]
[numthreads(1, 1, 1)]
void readCamera(uint3 dtid: SV_DispatchThreadID, StructuredBuffer<CameraData> camera, RWStructuredBuffer<float> fields)
{
    CameraData c = camera[0];
    for (uint i = 0; i < 4; ++i)
        for (uint j = 0; j < 4; ++j)
        {
            fields[i * 4 + j] = c.view_matrix[i][j];
            fields[16 + i * 4 + j] = c.proj_matrix[i][j];
        }
    fields[32] = c.image_size.x;
    fields[33] = c.image_size.y;
    fields[34] = c.lens_exponent;
    fields[35] = asfloat(c.lens_model);
    for (uint k = 0; k < 4; ++k)
    {
        fields[36 + k] = c.k_radial[k];
        fields[40 + k] = c.k_rational[k];
        fields[44 + k] = c.k_tangential[k];
    }
}

LensCoefficients _coefficients(float3 k_num, float3 k_den, float2 p)
{
    LensCoefficients c;
    c.k_num = k_num;
    c.k_den = k_den;
    c.p = p;
    c.r2_max = 1e30;
    c.half_extent = float2(10.0, 10.0);
    return c;
}

float2 opencvDistort(float2 x, float3 k_num, float3 k_den, float2 p)
{
    return OpenCVLens.distort(x, _coefficients(k_num, k_den, p));
}

// D = dd/dx row by row: (d0/dx, d0/dy, d1/dx, d1/dy).
float4 opencvJacobian(float2 x, float3 k_num, float3 k_den, float2 p)
{
    float2x2 D = lensJacobian<OpenCVLens>(x, _coefficients(k_num, k_den, p));
    return float4(D[0][0], D[0][1], D[1][0], D[1][1]);
}
