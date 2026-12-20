// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// The depth losses' gradient on the median depth (#50, #52), one path for every training backward
// (backward_persplat.slang, backward_bucket_portable.slang). Compiled in only with RASTER_DEPTH, the run's
// depth loss: without it the backwards are unchanged. The gradient goes, along its view depth, to the splat the
// forward took the median from (forward_depth.slang's median_slot: its place in the tile's list + 1), and the
// projection backward carries it to the mean.

#ifndef MEDIAN_DEPTH_GRAD_SLANG
#define MEDIAN_DEPTH_GRAD_SLANG

#if RASTER_DEPTH
// The backward's extra parameters, before its STBN ones.
#define MEDIAN_DEPTH_PARAMS \
    Texture2D<float> dL_dM_texture, \
    RWStructuredBuffer<fixed_t> grad_depth, \
    Texture2D<uint> median_slot,

// This splat's share of dL/d(median depth) at a pixel: all of it where it is the median, else none.
float medianDepthGrad(Texture2D<uint> median_slot, Texture2D<float> dL_dM, uint2 pixel, uint local_splat)
{
    return median_slot[pixel] == local_splat + 1u ? dL_dM[pixel] : 0.0;
}
#else
#define MEDIAN_DEPTH_PARAMS
#endif

#endif // MEDIAN_DEPTH_GRAD_SLANG
