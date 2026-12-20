// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

#ifndef TRAINER_CAMERA_SLANG
#define TRAINER_CAMERA_SLANG

static const uint LENS_PINHOLE = 0u;
static const uint LENS_OPENCV  = 1u;   // k1 k2 p1 p2 k3 k4 k5 k6, rational (FULL_OPENCV; OPENCV = zero tail)

// 192 bytes; packed in Python by engine.backend.render.camera_data.pack_camera (#54).
struct CameraData
{
    float4x4 view_matrix;   // world -> view
    float4x4 proj_matrix;   // view  -> clip (the pinhole part: fx, fy, cx, cy)
    float2 image_size;      // width, height in pixels
    float lens_exponent;
    uint lens_model;        // LENS_PINHOLE: every lens field below is unread
    float4 k_radial;        // k1 k2 k3 (numerator), trust radius squared in .w
    float4 k_rational;      // k4 k5 k6 (denominator), 0 in .w
    float4 k_tangential;    // p1 p2, then the undistorted half width and height of the picture

    // Ideal cos^4 falloff in gamma-2.2 RGB. For learned per-camera vignetting see Deutsch et al., PPISP (2026), sec. 4.2, https://arxiv.org/abs/2601.18336.
    float lensGain(uint2 pixel)
    {
        if (lens_exponent == 0.0) return 1.0;
        float2 center = (1.0 + float2(proj_matrix[0][2], proj_matrix[1][2])) * (0.5 * image_size);
        float2 inv_focal = 2.0 / (float2(proj_matrix[0][0], proj_matrix[1][1]) * image_size);
        float2 ray = (float2(pixel) + 0.5 - center) * inv_focal;
        return max(1e-30, pow(1.0 + dot(ray, ray), lens_exponent));  // Keep backward RGB division finite.
    }
};

#endif // TRAINER_CAMERA_SLANG
