// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// The tile-binned forward with depth (#50): the same front-to-back blend as forward.slang, which it
// replaces only when a depth image is asked for, plus per pixel the expected depth sum(w_i d_i) and
// the median depth, the depth of the splat that takes the transmittance below one half. Depth is the
// splat centre's view depth minus depth_origin, so that a camera kilometres above a site keeps
// millimetres in fp32. forward.slang itself is unchanged: a colour-only render runs the same code.

#include "../../common/types.slang"
#include "../../common/math.slang"
#include "../../primitives/gaussian/eval.slang"
#include "../../primitives/gaussian/blend.slang"
#include "blend_forward.slang"
#include "median_depth_grad.slang"
#include "common/execution.slang"

static const uint DEPTH_PIXELS_PER_THREAD = 2u;
static const uint DEPTH_TILE_ROWS_PER_PASS = TILE_HEIGHT / DEPTH_PIXELS_PER_THREAD;
static const uint DEPTH_TILES_PER_GROUP = 2u;

// A pixel the model hides less than half of has no median depth.
static const float NO_SURFACE = -3.0e38;

// blendForward (blend_forward.slang) with depth: also the expected depth sum(w_i d_i) and the median
// depth (the splat that takes T below 0.5; median_depth stays no_surface where none does), with d_i
// the splat centre's view depth minus depth_origin. A separate function, so blendForward's code, and
// the colour-only kernels built from it, are not touched.
void blendForwardDepth<S : IPrimitiveSource, let N : int>(
    S src,
    StructuredBuffer<Projected2DGaussian> projected_2d,
    float depth_origin,
    float depth_level,
    uint t_start,
    uint primitive_count,
    no_diff float2 pixel_center[N],
    bool valid_pixel[N],
    uint pixel_in_tile[N],
    uint tile_bucket_base,
    StructuredBuffer<uint> sorted_primitive_ids,
    RWStructuredBuffer<uint2> raster_checkpoints,
#if DEPTH_DISTORTION
    RWStructuredBuffer<float2> distortion_checkpoints,
    out float2 distortion[N],
#endif
#if DEPTH_NORMALS
    StructuredBuffer<float4> splat_normals,
    RWStructuredBuffer<float4> normal_checkpoints,
    out float3 normal[N],
#endif
    float extinction_hardness,
    out float3 color[N],
    out float transmittance[N],
    out float expected_depth[N],
    out float median_depth[N],
    out uint median_slot[N],
    out uint processed[N])
{
    Compositor compositor;
    compositor.hardness = extinction_hardness;

    bool active[N];
    [unroll]
    for (int j = 0; j < N; ++j)
    {
        color[j] = float3(0.0);
        transmittance[j] = 1.0;
        expected_depth[j] = 0.0;
        median_depth[j] = NO_SURFACE;
        median_slot[j] = 0u;
#if DEPTH_DISTORTION
        distortion[j] = float2(0.0);
#endif
#if DEPTH_NORMALS
        normal[j] = float3(0.0);
#endif
        processed[j] = 0u;
        active[j] = valid_pixel[j];
    }

    for (uint local_index = 0u; local_index < primitive_count; ++local_index)
    {
        bool bucket_start = (local_index % RASTER_BUCKET_SIZE) == 0u;
        uint bucket = tile_bucket_base + local_index / RASTER_BUCKET_SIZE;
        uint id = sorted_primitive_ids[t_start + local_index];
        let primitive = src.primitiveAt(id);
        float depth = projected_2d[id].depth_vs - depth_origin;
#if DEPTH_DISTORTION
        float c = distortionValue(projected_2d[id].depth_vs);
#endif
#if DEPTH_NORMALS
        float3 n = splat_normals[id].xyz;
#endif

        bool any_active = false;
        [unroll]
        for (int j = 0; j < N; ++j)
        {
            if (!active[j])
                continue;
            if (bucket_start)
            {
                raster_checkpoints[checkpointIndex(bucket, pixel_in_tile[j])] =
                    packCheckpoint(transmittance[j], color[j]);
#if DEPTH_DISTORTION
                distortion_checkpoints[checkpointIndex(bucket, pixel_in_tile[j])] = distortion[j];
#endif
#if DEPTH_NORMALS
                normal_checkpoints[checkpointIndex(bucket, pixel_in_tile[j])] =
                    float4(normal[j], expected_depth[j]);
#endif
            }

            float alpha = min(primitive.coverage(pixel_center[j]), BLEND_ALPHA_MAX);
            if (alpha >= BLEND_ALPHA_MIN)
            {
                float w = compositor.weight(alpha) * transmittance[j];
                color[j] += primitive.color() * w;
                expected_depth[j] += depth * w;
#if DEPTH_DISTORTION
                distortion[j] += float2(c, c * c) * w;
#endif
#if DEPTH_NORMALS
                normal[j] += n * w;
#endif
                float before = transmittance[j];
                transmittance[j] *= compositor.transmittance(alpha);
                if (before >= depth_level && transmittance[j] < depth_level)
                {
                    median_depth[j] = depth;
                    median_slot[j] = local_index + 1u;
                }
                processed[j] = local_index + 1u;
                active[j] = transmittance[j] >= BLEND_T_EARLY_BREAK;
            }
            any_active = any_active || active[j];
        }
        if (!any_active)
            break;
    }
}


[shader("compute")]
[numthreads(TILE_WIDTH, DEPTH_TILE_ROWS_PER_PASS * DEPTH_TILES_PER_GROUP, 1)]
void forwardRasterizeDepth(
    uint3 gid: SV_GroupID,
    uint3 gtid: SV_GroupThreadID,
    StructuredBuffer<BlendData> blend_data,
    StructuredBuffer<Projected2DGaussian> projected_2d,
    StructuredBuffer<uint> tile_start,
    StructuredBuffer<uint> tile_end,
    StructuredBuffer<uint> sorted_gaussian_ids,
    StructuredBuffer<CameraData> camera,
    StructuredBuffer<uint> bucket_offsets,
    RWStructuredBuffer<uint2> raster_checkpoints,
    RWTexture2D<float4> output_image,
    RWTexture2D<uint> gaussian_count_per_pixel,
    RWTexture2D<float2> depth_image,       // (sum w_i d_i, median depth or NO_SURFACE)
    // The median's splat, as its place in the tile's list + 1 (0: none): the backward gives the depth
    // losses' gradient to exactly this splat, not to one its rebuilt transmittance picks.
    RWTexture2D<uint> median_slot,
#if DEPTH_DISTORTION
    // (sum w_i c_i, sum w_i c_i^2) with c = ln(view depth), and the same at each bucket's start (#52).
    RWTexture2D<float2> distortion_image,
    RWStructuredBuffer<float2> distortion_checkpoints,
#endif
#if DEPTH_NORMALS
    // sum w_i n_i with n_i the splat's view normal (splat_normal.slang), and (that, sum w_i d_i) at each
    // bucket's start (#52).
    StructuredBuffer<float4> splat_normals,
    RWTexture2D<float4> normal_image,
    RWStructuredBuffer<float4> normal_checkpoints,
#endif
    uniform float extinction_hardness,
    uniform float depth_origin,
    uniform float depth_level)          // the transmittance at which the surface is taken: 0.5, the median
{
    uint2 frame_dim_px = uint2(camera[0].image_size);
    uint2 tile_dim = uint2(TILE_WIDTH, TILE_HEIGHT);
    uint2 num_tiles = (frame_dim_px + tile_dim - 1u) / tile_dim;
    uint2 tile = uint2(gid.x, gid.y * DEPTH_TILES_PER_GROUP + gtid.y / DEPTH_TILE_ROWS_PER_PASS);
    if (tile.y >= num_tiles.y) return;

    uint tile_idx = tile.y * num_tiles.x + tile.x;
    uint t_start = tile_start[tile_idx];
    uint t_end   = tile_end[tile_idx];
    uint tile_count = (t_end > t_start) ? (t_end - t_start) : 0;
    uint tile_bucket_base = bucket_offsets[tile_idx];

    uint2 pixel[DEPTH_PIXELS_PER_THREAD];
    float2 pixel_center[DEPTH_PIXELS_PER_THREAD];
    bool valid_pixel[DEPTH_PIXELS_PER_THREAD];
    uint pixel_in_tile[DEPTH_PIXELS_PER_THREAD];
    [unroll]
    for (uint j = 0u; j < DEPTH_PIXELS_PER_THREAD; ++j)
    {
        uint2 in_tile = uint2(gtid.x, gtid.y % DEPTH_TILE_ROWS_PER_PASS + j * DEPTH_TILE_ROWS_PER_PASS);
        pixel[j] = tile * tile_dim + in_tile;
        pixel_center[j] = float2(pixel[j]) + 0.5;
        valid_pixel[j] = pixel[j].x < frame_dim_px.x && pixel[j].y < frame_dim_px.y;
        pixel_in_tile[j] = in_tile.y * TILE_WIDTH + in_tile.x;
    }

    GaussianSource src;
    src.blend_data = blend_data;

    float3 C[DEPTH_PIXELS_PER_THREAD];
    float T[DEPTH_PIXELS_PER_THREAD];
    float D[DEPTH_PIXELS_PER_THREAD];
    float M[DEPTH_PIXELS_PER_THREAD];
    uint S[DEPTH_PIXELS_PER_THREAD];
    uint processed[DEPTH_PIXELS_PER_THREAD];
#if DEPTH_DISTORTION
    float2 distortion[DEPTH_PIXELS_PER_THREAD];
#endif
#if DEPTH_NORMALS
    float3 normal[DEPTH_PIXELS_PER_THREAD];
#endif
    blendForwardDepth<GaussianSource, DEPTH_PIXELS_PER_THREAD>(
        src, projected_2d, depth_origin, depth_level, t_start, tile_count, pixel_center, valid_pixel,
        pixel_in_tile, tile_bucket_base, sorted_gaussian_ids,
        raster_checkpoints,
#if DEPTH_DISTORTION
        distortion_checkpoints, distortion,
#endif
#if DEPTH_NORMALS
        splat_normals, normal_checkpoints, normal,
#endif
        extinction_hardness, C, T, D, M, S, processed);

    [unroll]
    for (uint j = 0u; j < DEPTH_PIXELS_PER_THREAD; ++j)
    {
        if (!valid_pixel[j])
            continue;
        output_image[pixel[j]] = float4(C[j] * camera[0].lensGain(pixel[j]), 1.0 - T[j]);
        gaussian_count_per_pixel[pixel[j]] = processed[j];
        depth_image[pixel[j]] = float2(D[j], M[j]);
        median_slot[pixel[j]] = S[j];
#if DEPTH_DISTORTION
        distortion_image[pixel[j]] = distortion[j];
#endif
#if DEPTH_NORMALS
        normal_image[pixel[j]] = float4(normal[j], 0.0);
#endif
    }
}
