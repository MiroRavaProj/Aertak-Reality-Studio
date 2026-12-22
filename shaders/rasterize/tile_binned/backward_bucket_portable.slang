// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// The flat per-bucket backward for GPUs whose waves are not 32 or 64 lanes wide (Intel picks 8, 16 or 32
// per shader). Same inputs, gradients and dispatch as backwardRasterizePerBucket in backward_persplat.slang,
// but the bucket scans run through groupshared memory, so no wave width is assumed. Keep the two in step.

#include "../../common/types.slang"
#include "../../common/math.slang"
#include "../../primitives/gaussian/project.slang"
#include "../../primitives/gaussian/eval.slang"
#include "../../primitives/gaussian/blend.slang"
#include "../../core/compositor.slang"
#include "../../common/stbn.slang"
#include "checkpoint.slang"
#include "median_depth_grad.slang"

#include "common/execution.slang"

static const uint NUM_BUCKETS = TILE_AREA / RASTER_BUCKET_SIZE;  // independent buckets per group
static const float ALPHA_MAX = RASTER_ALPHA_MAX;
static const float ALPHA_MIN_TRACK = 1.0 / 255.0;

#ifndef BACKWARD_PIXEL_STRIDE
#define BACKWARD_PIXEL_STRIDE 1u
#endif

#if STBN_ENABLED && (BACKWARD_PIXEL_STRIDE > 1u)
#error "STBN_ENABLED and BACKWARD_PIXEL_STRIDE > 1 both subsample the backward's pixels; enable only one."
#endif

#if STBN_ENABLED
static const uint SLOT_CAPACITY = STBN_MAX_TILE_PIXELS;
#else
static const uint SLOT_CAPACITY = TILE_AREA / BACKWARD_PIXEL_STRIDE;
#endif

// Pixels scanned between barriers, one thread each (at most RASTER_BUCKET_SIZE).
static const uint SCAN_PIXELS = 16u;

// [bucket][pixel][splat]: (T_step, dLdC_weight), replaced by their exclusive scans (T, S).
groupshared float2 gs_scan[NUM_BUCKETS][SCAN_PIXELS][RASTER_BUCKET_SIZE];
groupshared uint gs_max_slots;

[shader("compute")]
[numthreads(TILE_AREA, 1, 1)]
void backwardRasterizePerBucket(
    uint3 gid: SV_GroupID,
    uint3 gtid: SV_GroupThreadID,
    StructuredBuffer<BlendData> blend_data,
    StructuredBuffer<uint> tile_start,
    StructuredBuffer<uint> tile_end,
    StructuredBuffer<uint> sorted_gaussian_ids,
    StructuredBuffer<uint> bucket_offsets,
    StructuredBuffer<uint2> live_buckets,        // (tile, local_bucket) per slot
    StructuredBuffer<uint> live_bucket_total,    // [1]: number of live buckets
    StructuredBuffer<uint2> raster_checkpoints,
    StructuredBuffer<CameraData> camera,
    RWTexture2D<float4> output_image,
    RWTexture2D<uint> gaussian_count_per_pixel,
    RWTexture2D<float4> dL_dC_texture,
    RWStructuredBuffer<fixed_t> grad_mean2d_x,
    RWStructuredBuffer<fixed_t> grad_mean2d_y,
    RWStructuredBuffer<fixed_t> grad_conic_a,
    RWStructuredBuffer<fixed_t> grad_conic_b,
    RWStructuredBuffer<fixed_t> grad_conic_c,
    RWStructuredBuffer<fixed_t> grad_amplitude,
    RWStructuredBuffer<fixed_t> grad_opacity,
    RWStructuredBuffer<fixed_t> grad_color_r,
    RWStructuredBuffer<fixed_t> grad_color_g,
    RWStructuredBuffer<fixed_t> grad_color_b,
    RWStructuredBuffer<fixed_t> grad_2d_x_iter,
    RWStructuredBuffer<fixed_t> grad_2d_y_iter,
    RWStructuredBuffer<fixed_t> blend_weight_accum,
    uniform uint track_blend_weight,
    // Dead-splat tracking (#68): the decayed peak of alpha * T as float bits (32-bit atomic max), and
    // the last step each splat was rendered. Written only when track_peak / track_rendered != 0.
    RWStructuredBuffer<uint> peak_weight,
    RWStructuredBuffer<uint> last_rendered,
    uniform uint track_peak,
    uniform uint track_rendered,
    uniform float peak_step_scale,   // 2^((t - b) / h), from the host
    uniform uint render_step,
    uniform uint track_screen_grad,
    uniform uint pixel_phase,
    MEDIAN_DEPTH_PARAMS   // the depth losses' (median_depth_grad.slang)
#if STBN_ENABLED
    StructuredBuffer<uint> stbn_table,
    uniform uint2 stbn_dims,
    uniform uint stbn_slice,
    uniform uint stbn_tile_pixels,
#endif
    uniform float extinction_hardness)
{
    uint lane = gtid.x % RASTER_BUCKET_SIZE;
    uint bucket = gtid.x / RASTER_BUCKET_SIZE;

    uint live_total = live_bucket_total[0];
    uint group = gid.x + gid.y * LINEAR_DISPATCH_WIDTH;
    if (live_total == 0u || group > (live_total - 1u) / NUM_BUCKETS) return;
    uint live_slot = group * NUM_BUCKETS + bucket;
    bool bucket_valid = (live_slot < live_total);  // an idle bucket still reaches every barrier

    uint2 frame_dim_px = uint2(camera[0].image_size);
    uint2 grid_tiles = (frame_dim_px + uint2(TILE_WIDTH, TILE_HEIGHT) - 1u)
                       / uint2(TILE_WIDTH, TILE_HEIGHT);

    uint2 origin = uint2(0u);
    uint cp_base = 0u, bucket_first_splat = 0u, g_idx = 0u, slot_count = 0u;
    bool splat_valid = false;
    uint local_splat = 0u;
    BlendData blend_only_data;
#if STBN_ENABLED
    uint stbn_base = 0u;
#endif
    if (bucket_valid)
    {
        uint2 live = live_buckets[live_slot];
        uint tile_idx = live.x;
        origin = uint2(tile_idx % grid_tiles.x, tile_idx / grid_tiles.x) * uint2(TILE_WIDTH, TILE_HEIGHT);
        uint t_start = tile_start[tile_idx];
        uint t_end = tile_end[tile_idx];
        uint tile_count = (t_end > t_start) ? (t_end - t_start) : 0u;
        cp_base = checkpointIndex(bucket_offsets[tile_idx] + live.y, 0u);
        bucket_first_splat = live.y * RASTER_BUCKET_SIZE;
        local_splat = bucket_first_splat + lane;
        splat_valid = (local_splat < tile_count);
        if (splat_valid)
        {
            g_idx = sorted_gaussian_ids[t_start + local_splat];
            blend_only_data = blend_data[g_idx];
        }
#if STBN_ENABLED
        stbn_base = stbnBlockBase(origin, stbn_dims, stbn_slice);
        // Table count when the mask is on, the full tile when off.
        slot_count = stbnActive(stbn_tile_pixels)
            ? min(stbnTileCount(stbn_table, stbn_base), SLOT_CAPACITY)
            : TILE_AREA;
#else
        slot_count = SLOT_CAPACITY;
#endif
    }

    // The barriers below need one trip count for the whole group: that of its larger bucket.
    if (gtid.x == 0u) gs_max_slots = 0u;
    GroupMemoryBarrierWithGroupSync();
    InterlockedMax(gs_max_slots, slot_count);
    GroupMemoryBarrierWithGroupSync();
    uint max_slots = gs_max_slots;
    GroupMemoryBarrierWithGroupSync();

    GaussianPrimitive prim = splat_valid ? GaussianPrimitive.make(blend_only_data)
                                         : GaussianPrimitive.none();
    float3 c_i = prim.color();
#if DEPTH_TERMS
    DepthSplat dsplat = DEPTH_SPLAT(splat_valid, g_idx);
    float3 acc_normal = float3(0.0);   // DEPTH_NORMALS: dL/d(view normal)
#endif
    Compositor comp;
    comp.hardness = extinction_hardness;

    float2 acc_mean2d = float2(0.0);
    float3 acc_conic  = float3(0.0);
    float  acc_amplitude = 0.0;
    float  acc_opacity = 0.0;
    float3 acc_color  = float3(0.0);
    float  acc_absx = 0.0;
    float  acc_absy = 0.0;
    float  acc_weight = 0.0;
    float  acc_peak = 0.0;     // largest alpha * T: a max, never scaled by stride or coverage
    float  acc_depth = 0.0;   // RASTER_DEPTH: dL/d(view depth)

    [loop]
    for (uint first = 0u; first < max_slots; first += SCAN_PIXELS)
    {
        uint2 pixel[SCAN_PIXELS];
        uint tile_pixel[SCAN_PIXELS];
        bool contributes[SCAN_PIXELS];
        float alpha[SCAN_PIXELS];
        bool alpha_unclamped[SCAN_PIXELS];
        float4 dLdC4[SCAN_PIXELS];

        // 1. This splat's step at each pixel. A splat past the ray's end is a scan identity.
        [loop]
        for (uint j = 0u; j < SCAN_PIXELS; ++j)
        {
            uint slot = first + j;
            contributes[j] = false;
            alpha[j] = 0.0;
            alpha_unclamped[j] = false;
            float2 step = float2(1.0, 0.0);
            if (slot < slot_count)
            {
#if STBN_ENABLED
                uint p = stbnPixelAtSlot(stbn_table, stbn_base, slot);
#else
                uint p = pixel_phase % BACKWARD_PIXEL_STRIDE + slot * BACKWARD_PIXEL_STRIDE;
#endif
                tile_pixel[j] = p;
                pixel[j] = origin + uint2(p % TILE_WIDTH, p / TILE_WIDTH);
                bool inside = all(pixel[j] < frame_dim_px);
                contributes[j] = inside && splat_valid && local_splat < gaussian_count_per_pixel[pixel[j]];
                if (contributes[j])
                {
                    float alpha_raw = prim.coverage(float2(pixel[j]) + 0.5);
                    alpha[j] = min(alpha_raw, ALPHA_MAX);
                    alpha_unclamped[j] = (alpha_raw <= ALPHA_MAX);
                    // Must match the forward's alpha-min skip, or the T reconstruction diverges from it.
                    if (alpha[j] < ALPHA_MIN_TRACK)
                    {
                        alpha[j] = 0.0;
                        alpha_unclamped[j] = false;
                    }
                    dLdC4[j] = dL_dC_texture[pixel[j]];
                    dLdC4[j].rgb *= camera[0].lensGain(pixel[j]);
                    float dLdw = dot(dLdC4[j].rgb, c_i);
#if DEPTH_TERMS
                    dLdw += DEPTH_TERMS_AT(pixel[j], output_image[pixel[j]].a).weightGrad(dsplat);
#endif
                    step = float2(comp.transmittance(alpha[j]), dLdw * comp.weight(alpha[j]));
                }
            }
            gs_scan[bucket][j][lane] = step;
        }
        GroupMemoryBarrierWithGroupSync();

        // 2. One thread per pixel: exclusive scan of T -> T * T_step, S -> S + weight * T over the bucket.
        if (lane < SCAN_PIXELS && first + lane < slot_count)
        {
            float T = 1.0;
            float S = 0.0;
            [loop]
            for (uint i = 0u; i < RASTER_BUCKET_SIZE; ++i)
            {
                float2 step = gs_scan[bucket][lane][i];
                gs_scan[bucket][lane][i] = float2(T, S);
                S += step.y * T;
                T *= step.x;
            }
        }
        GroupMemoryBarrierWithGroupSync();

        // 3. This splat's gradient at each pixel.
        [loop]
        for (uint j = 0u; j < SCAN_PIXELS; ++j)
        {
            if (!contributes[j]) continue;
            float2 prefix = gs_scan[bucket][j][lane];
            float T_checkpoint; float3 C_checkpoint;
            unpackCheckpoint(raster_checkpoints[cp_base + tile_pixel[j]], T_checkpoint, C_checkpoint);
            float4 C_total = output_image[pixel[j]];
            C_total.rgb /= camera[0].lensGain(pixel[j]);  // Checkpoints and splat colors are in scene space.

            float dLdC_c = dot(dLdC4[j].rgb, c_i);
            float dLdC_C_in_front = dot(dLdC4[j].rgb, C_checkpoint);
            float dLdC_total = dot(dLdC4[j].rgb, C_total.rgb);
#if DEPTH_TERMS
            DepthTerms dterms = DEPTH_TERMS_AT(pixel[j], C_total.a);
            dLdC_c += dterms.weightGrad(dsplat);
            dLdC_C_in_front += DEPTH_TERMS_FRONT(dterms, T_checkpoint, cp_base + tile_pixel[j]);
            dLdC_total += dterms.total();
#endif
            float T_i = T_checkpoint * prefix.x;
            float alpha_T = comp.weight(alpha[j]) * T_i;
            dLdC_C_in_front += T_checkpoint * prefix.y;
            float dLdC_Cbehind = dLdC_total - dLdC_C_in_front - dLdC_c * alpha_T;
            float dL_dalpha = comp.coverageGrad(alpha[j], dLdC_c, T_i, dLdC_Cbehind, dLdC4[j].a,
                                                1.0 - C_total.a);
            acc_color += dLdC4[j].rgb * alpha_T;
            acc_weight += alpha_T;
            acc_peak = max(acc_peak, alpha_T);
#if RASTER_DEPTH
            acc_depth += medianDepthGrad(median_slot, dL_dM_texture, pixel[j], local_splat);
#endif
#if DEPTH_TERMS
            acc_depth += dterms.depthGrad(alpha_T, dsplat);
            acc_normal += dterms.normalGrad(alpha_T);
#endif

            var dp_prim = diffPair(prim);
            bwd_diff(primitiveCoverage<GaussianPrimitive>)(
                dp_prim, float2(pixel[j]) + 0.5, alpha_unclamped[j] ? dL_dalpha : 0.0);
            acc_mean2d += dp_prim.d.mean;
            acc_conic  += dp_prim.d.conic;
            acc_amplitude += dp_prim.d.amplitude;
            acc_opacity += dp_prim.d.opacity;
            if (alpha[j] >= ALPHA_MIN_TRACK)
            {
                acc_absx += abs(dp_prim.d.mean.x);
                acc_absy += abs(dp_prim.d.mean.y);
            }
        }
        GroupMemoryBarrierWithGroupSync();  // before the next pixels overwrite gs_scan
    }

    if (!splat_valid) return;

    // shDC = 0.5 + SH_C0 * sh0. The stride's sums are scaled to all pixels; STBN's scale is in dL_dC.
    float s = float(BACKWARD_PIXEL_STRIDE);
    acc_color *= SH_C0 * s;
    acc_mean2d *= s;
    acc_conic *= s;
    if (track_blend_weight != 0u)
    {
        float coverage = float(TILE_AREA) / float(max(slot_count, 1u));
#if !STBN_ENABLED
        coverage = s;
#endif
        InterlockedAdd(blend_weight_accum[g_idx], toFixed(acc_weight * coverage));
    }
    // A max, so the order of the atomics does not matter: the same W on every API and fixed-point path.
    if (track_peak != 0u && acc_peak > 0.0)
        InterlockedMax(peak_weight[g_idx], asuint(acc_peak * peak_step_scale));
    if (track_rendered != 0u)
        last_rendered[g_idx] = render_step;   // every writer stores the same value
    InterlockedAdd(grad_mean2d_x[g_idx], toFixed(acc_mean2d.x));
    InterlockedAdd(grad_mean2d_y[g_idx], toFixed(acc_mean2d.y));
    InterlockedAdd(grad_conic_a[g_idx], toFixed(acc_conic.x));
    InterlockedAdd(grad_conic_b[g_idx], toFixed(acc_conic.y));
    InterlockedAdd(grad_conic_c[g_idx], toFixed(acc_conic.z));
    InterlockedAdd(grad_amplitude[g_idx], toFixed(acc_amplitude * s));
#if RASTER_DEPTH
    if (acc_depth != 0.0)
        InterlockedAdd(grad_depth[g_idx], toFixed(acc_depth * s));
#endif
#if DEPTH_TERMS && DEPTH_NORMALS
    if (any(acc_normal != float3(0.0)))
    {
        InterlockedAdd(grad_normal_x[g_idx], toFixed(acc_normal.x * s));
        InterlockedAdd(grad_normal_y[g_idx], toFixed(acc_normal.y * s));
        InterlockedAdd(grad_normal_z[g_idx], toFixed(acc_normal.z * s));
    }
#endif
#if SPLAT_KERNEL == 3
    InterlockedAdd(grad_opacity[g_idx], toFixed(acc_opacity * s));
#endif
    InterlockedAdd(grad_color_r[g_idx], toFixed(acc_color.x));
    InterlockedAdd(grad_color_g[g_idx], toFixed(acc_color.y));
    InterlockedAdd(grad_color_b[g_idx], toFixed(acc_color.z));
    if (track_screen_grad != 0u)
    {
        InterlockedAdd(grad_2d_x_iter[g_idx], toFixed(acc_absx * s));
        InterlockedAdd(grad_2d_y_iter[g_idx], toFixed(acc_absy * s));
    }
}
