// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// The depth losses' gradients (#50, #52), one path for every training backward (backward_persplat.slang,
// backward_bucket_portable.slang). Compiled in only with RASTER_DEPTH, the run's depth loss: without it the
// backwards are unchanged.
//
// Median depth: the gradient goes, along its view depth, to the splat the forward took the median from
// (forward_depth.slang's median_slot: its place in the tile's list + 1), and the projection backward carries it
// to the mean.
//
// Depth distortion (DEPTH_DISTORTION): per pixel the weighted variance of c = ln(view depth) along the ray,
// D = W*S - C*C with W = sum w_i, C = sum w_i c_i, S = sum w_i c_i^2 (Mip-NeRF 360's sum_ij w_i w_j (c_i - c_j)^2 / 2,
// in closed form). For splat k, with the totals held fixed, dD/dw_k = S + W c_k^2 - 2 C c_k and
// dD/dc_k = 2 w_k (W c_k - C). The first depends on the splat only through c_k, so it rides on the colour's
// dL/dw_k = dot(dL/dC, colour_k): the same scan gives the weight in front of each splat, the checkpoint gives
// the front sums at the bucket's start (W in front = 1 - T, C and S in distortion_checkpoints), and what lies
// behind is the total minus the front.

#ifndef MEDIAN_DEPTH_GRAD_SLANG
#define MEDIAN_DEPTH_GRAD_SLANG

#ifndef DEPTH_DISTORTION
#define DEPTH_DISTORTION 0
#endif

#if RASTER_DEPTH
#if DEPTH_DISTORTION
#define DEPTH_DISTORTION_PARAMS \
    Texture2D<float> dL_dDist_texture, \
    Texture2D<float2> distortion_image, \
    StructuredBuffer<float2> distortion_checkpoints, \
    StructuredBuffer<Projected2DGaussian> distortion_splats,
#else
#define DEPTH_DISTORTION_PARAMS
#endif

// The backward's extra parameters, before its STBN ones.
#define MEDIAN_DEPTH_PARAMS \
    Texture2D<float> dL_dM_texture, \
    RWStructuredBuffer<fixed_t> grad_depth, \
    Texture2D<uint> median_slot, \
    DEPTH_DISTORTION_PARAMS

// This splat's share of dL/d(median depth) at a pixel: all of it where it is the median, else none.
float medianDepthGrad(Texture2D<uint> median_slot, Texture2D<float> dL_dM, uint2 pixel, uint local_splat)
{
    return median_slot[pixel] == local_splat + 1u ? dL_dM[pixel] : 0.0;
}
#else
#define MEDIAN_DEPTH_PARAMS
#endif

// The value the distortion uses for a splat at view depth d.
float distortionValue(float d)
{
    return log(max(d, 1e-6));
}

#if RASTER_DEPTH && DEPTH_DISTORTION
// One pixel's distortion: dL/dD (0 where the loss does not look) and the totals W, C, S.
struct DistortionPixel
{
    float v;
    float W;
    float C;
    float S;

    // dL/dw for a splat of value c, the colour's dot(dL/dC, colour) beside it.
    float weightGrad(float c)
    {
        return v * (S + W * c * c - 2.0 * C * c);
    }

    // sum over the splats in front of the bucket's start of w_j * weightGrad(c_j), from the checkpoint.
    float front(float T_checkpoint, float2 checkpoint)
    {
        return v * (S * (1.0 - T_checkpoint) + W * checkpoint.y - 2.0 * C * checkpoint.x);
    }

    // sum over every splat of the pixel of w_j * weightGrad(c_j).
    float total()
    {
        return v * 2.0 * (W * S - C * C);
    }

    // dL/d(view depth) of a splat of weight w and value c at depth d.
    float depthGrad(float w, float c, float d)
    {
        return v * 2.0 * w * (W * c - C) / max(d, 1e-6);
    }
};

DistortionPixel distortionPixel(Texture2D<float> dL_dDist, Texture2D<float2> image, uint2 pixel, float alpha)
{
    DistortionPixel px;
    px.v = dL_dDist[pixel];
    px.W = alpha;
    float2 cs = image[pixel];
    px.C = cs.x;
    px.S = cs.y;
    return px;
}
#endif

#endif // MEDIAN_DEPTH_GRAD_SLANG
