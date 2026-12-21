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
//
// Normal consistency (DEPTH_NORMALS): the loss (losses/depth_normal.slang) compares the rendered normal
// N = sum w_i n_i (n_i the splat's shortest axis, splat_normal.slang) with the normal of the surface at depth
// z = E / W + depth_origin, E = sum w_i (d_i - depth_origin), and gives per pixel g = dL/dN and dL/dz. Both are
// linear in the weights again: dL/dw_k = dot(g, n_k) + a (d_k - z) with a = dL/dz / W, whose front sums need N
// and E at the bucket's start (normal_checkpoints) and whose total is dot(g, N) (the depth part sums to 0).
// The splat's normal takes w_k g, its depth a w_k.

#ifndef MEDIAN_DEPTH_GRAD_SLANG
#define MEDIAN_DEPTH_GRAD_SLANG

#ifndef DEPTH_DISTORTION
#define DEPTH_DISTORTION 0
#endif
#ifndef DEPTH_NORMALS
#define DEPTH_NORMALS 0
#endif

// The terms that add to each splat's dL/dw beside the colour's (#52).
#define DEPTH_TERMS (RASTER_DEPTH && (DEPTH_DISTORTION || DEPTH_NORMALS))

#if DEPTH_DISTORTION
#define DEPTH_DISTORTION_PARAMS \
    Texture2D<float> dL_dDist_texture, \
    Texture2D<float2> distortion_image, \
    StructuredBuffer<float2> distortion_checkpoints,
#else
#define DEPTH_DISTORTION_PARAMS
#endif
#if DEPTH_NORMALS
// grad_normal: x y z of splat g at 3g .. 3g + 2, one buffer, as Metal binds at most 31 per kernel (#151).
#define DEPTH_NORMAL_PARAMS \
    Texture2D<float4> normal_grad_texture, \
    Texture2D<float4> normal_aux_texture, \
    StructuredBuffer<float4> normal_checkpoints, \
    StructuredBuffer<float4> splat_normals, \
    RWStructuredBuffer<fixed_t> grad_normal,
#else
#define DEPTH_NORMAL_PARAMS
#endif
#if DEPTH_TERMS
#define DEPTH_TERM_PARAMS StructuredBuffer<Projected2DGaussian> depth_splats, DEPTH_DISTORTION_PARAMS DEPTH_NORMAL_PARAMS
#else
#define DEPTH_TERM_PARAMS
#endif

#if RASTER_DEPTH
// The backward's extra parameters, before its STBN ones.
#define MEDIAN_DEPTH_PARAMS \
    Texture2D<float> dL_dM_texture, \
    RWStructuredBuffer<fixed_t> grad_depth, \
    Texture2D<uint> median_slot, \
    DEPTH_TERM_PARAMS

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

#if DEPTH_TERMS
// What the depth terms need of a splat: its view depth d, the distortion's c = ln d, its view normal n.
struct DepthSplat
{
    float d;
    float c;
    float3 n;
};

#if DEPTH_NORMALS
#define SPLAT_NORMAL(g_idx) splat_normals[g_idx].xyz
#else
#define SPLAT_NORMAL(g_idx) float3(0.0)
#endif
// The kernel's splat g_idx; a masked lane (valid false) gets a finite one, its weight is 0.
#define DEPTH_SPLAT(valid, g_idx) depthSplat(valid, (valid) ? depth_splats[g_idx].depth_vs : 1.0, \
                                             (valid) ? SPLAT_NORMAL(g_idx) : float3(0.0))
DepthSplat depthSplat(bool valid, float d, float3 n)
{
    DepthSplat s;
    s.d = d;
    s.c = distortionValue(d);
    s.n = n;
    return s;
}

// One pixel's depth terms: for the distortion, v = dL/dD (0 where the loss does not look) and the totals W, C, S;
// for the normals, g = dL/dN, a = dL/dz / W, the surface depth z (view) and ebar = E / W, and dot(g, N).
struct DepthTerms
{
    float v;
    float W;
    float C;
    float S;
    float3 g;
    float a;
    float z;
    float ebar;
    float gN;

    // dL/dw for this splat, beside the colour's dot(dL/dC, colour).
    float weightGrad(DepthSplat s)
    {
        return v * (S + W * s.c * s.c - 2.0 * C * s.c) + dot(g, s.n) + a * (s.d - z);
    }

    // The sum over the splats in front of the bucket's start of w_j * weightGrad(j), from the checkpoints.
    float front(float T_checkpoint, float2 distortion_cp, float4 normal_cp)
    {
        float W_front = 1.0 - T_checkpoint;
        return v * (S * W_front + W * distortion_cp.y - 2.0 * C * distortion_cp.x)
               + dot(g, normal_cp.xyz) + a * (normal_cp.w - ebar * W_front);
    }

    // The sum over every splat of the pixel of w_j * weightGrad(j).
    float total()
    {
        return v * 2.0 * (W * S - C * C) + gN;
    }

    // dL/d(view depth) of a splat of weight w.
    float depthGrad(float w, DepthSplat s)
    {
        return v * 2.0 * w * (W * s.c - C) / max(s.d, 1e-6) + a * w;
    }

    // dL/d(view normal) of a splat of weight w.
    float3 normalGrad(float w)
    {
        return g * w;
    }
};

#if DEPTH_DISTORTION
#define DISTORTION_CP(index) distortion_checkpoints[index]
#define DISTORTION_ARGS , dL_dDist_texture, distortion_image
#else
#define DISTORTION_CP(index) float2(0.0)
#define DISTORTION_ARGS
#endif
#if DEPTH_NORMALS
#define NORMAL_CP(index) normal_checkpoints[index]
#define NORMAL_ARGS , normal_grad_texture, normal_aux_texture
#else
#define NORMAL_CP(index) float4(0.0)
#define NORMAL_ARGS
#endif
// The pixel's terms, W its alpha; and their front sum at checkpoint `index` (checkpointIndex).
#define DEPTH_TERMS_AT(pixel, alpha) depthTermsAt(pixel, alpha DISTORTION_ARGS NORMAL_ARGS)
#define DEPTH_TERMS_FRONT(terms, T_checkpoint, index) \
    (terms).front(T_checkpoint, DISTORTION_CP(index), NORMAL_CP(index))

DepthTerms depthTermsAt(uint2 pixel, float alpha
#if DEPTH_DISTORTION
                        , Texture2D<float> dL_dDist, Texture2D<float2> image
#endif
#if DEPTH_NORMALS
                        , Texture2D<float4> normal_grad, Texture2D<float4> normal_aux
#endif
                        )
{
    DepthTerms t;
    t.W = alpha;
    t.v = 0.0; t.C = 0.0; t.S = 0.0;
    t.g = float3(0.0); t.a = 0.0; t.z = 0.0; t.ebar = 0.0; t.gN = 0.0;
#if DEPTH_DISTORTION
    t.v = dL_dDist[pixel];
    float2 cs = image[pixel];
    t.C = cs.x;
    t.S = cs.y;
#endif
#if DEPTH_NORMALS
    float4 ga = normal_grad[pixel];
    float4 aux = normal_aux[pixel];
    t.g = ga.xyz;
    t.a = ga.w;
    t.ebar = aux.x;
    t.z = aux.y;
    t.gN = aux.z;
#endif
    return t;
}
#endif

#endif // MEDIAN_DEPTH_GRAD_SLANG
