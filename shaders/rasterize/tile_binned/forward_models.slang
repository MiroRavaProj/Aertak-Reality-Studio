// The tile-binned forward with placed 3D models (#160): the blend of forward.slang, which it replaces only when
// a placed model is shown, with the models' surfaces (shaders/viewer/models.slang) put into each pixel's front to
// back order by their view depth. A splat in front of a wall covers it by its own alpha, so leaves and fences stay
// soft; behind an opaque surface the blend ends. The splats in the models' shadow are darkened by as much as the
// sun is of the light on level ground, each at its own depth in the pixel: haze before the ground stays lit.
// forward.slang itself is unchanged.

#include "../../common/types.slang"
#include "../../common/math.slang"
#include "../../primitives/gaussian/eval.slang"
#include "../../primitives/gaussian/blend.slang"
#include "../../viewer/shadow.slang"
#include "blend_forward.slang"
#include "common/execution.slang"

static const uint MODEL_TILES_PER_GROUP = 2u;

[shader("compute")]
[numthreads(TILE_WIDTH, TILE_HEIGHT * MODEL_TILES_PER_GROUP, 1)]
void forwardRasterizeModels(
    uint3 gid: SV_GroupID,
    uint3 gtid: SV_GroupThreadID,
    StructuredBuffer<BlendData> blend_data,
    StructuredBuffer<Projected2DGaussian> projected_2d,
    StructuredBuffer<uint> tile_start,
    StructuredBuffer<uint> tile_end,
    StructuredBuffer<uint> sorted_gaussian_ids,
    StructuredBuffer<CameraData> camera,
    // Premultiplied colour and coverage of the panes and of the opaque surfaces, and the depth of each (x, y).
    Texture2D<float4> model_glass,
    Texture2D<float4> model_solid,
    Texture2D<float2> model_depth,
    uniform uint4 model_rect,           // left, top, right, bottom: the pixels where the three hold this frame
    Texture2D<float> shadow_map,
    uniform uint4 shadow_rect,          // the pixels that a shadow can reach
    // A pixel's place at view depth 1 is corner + x right + y down, from the eye; in the map's texels and height,
    // and in w the height above the lowest place that a shadow reaches.
    uniform float4 shadow_eye,
    uniform float4 shadow_corner,
    uniform float4 shadow_right,
    uniform float4 shadow_down,
    uniform float3 shadow_shade,        // what is left of a splat's colour in full shadow
    uniform float shadow_bias,
    RWTexture2D<float4> output_image,
    RWTexture2D<uint> gaussian_count_per_pixel,
    uniform float extinction_hardness)
{
    uint2 frame_dim_px = uint2(camera[0].image_size);
    uint2 tile_dim = uint2(TILE_WIDTH, TILE_HEIGHT);
    uint2 num_tiles = (frame_dim_px + tile_dim - 1u) / tile_dim;
    uint2 tile = uint2(gid.x, gid.y * MODEL_TILES_PER_GROUP + gtid.y / TILE_HEIGHT);
    if (tile.y >= num_tiles.y) return;
    uint2 pixel = tile * tile_dim + uint2(gtid.x, gtid.y % TILE_HEIGHT);
    if (any(pixel >= frame_dim_px)) return;

    uint tile_idx = tile.y * num_tiles.x + tile.x;
    uint t_start = tile_start[tile_idx];
    uint t_end = tile_end[tile_idx];
    uint tile_count = (t_end > t_start) ? (t_end - t_start) : 0;

    bool covered = all(pixel >= model_rect.xy) && all(pixel < model_rect.zw);
    float2 depth = covered ? model_depth[pixel] : float2(3.0e38);
    float4 layer[2];
    // The glass picture is one pixel large when no model has any.
    layer[0] = depth[0] < 1.0e38 ? model_glass[pixel] : float4(0.0);
    layer[1] = covered ? model_solid[pixel] : float4(0.0);
    // The glass comes first: only at an edge, where a pixel holds both, can its depth be the larger one.
    depth[0] = min(depth[0], depth[1]);
    uint next = 0u;     // the layer to blend next

    GaussianSource src;
    src.blend_data = blend_data;
    Compositor compositor;
    compositor.hardness = extinction_hardness;
    float2 center = float2(pixel) + 0.5;
    float3 color = float3(0.0);
    bool reached = all(pixel >= shadow_rect.xy) && all(pixel < shadow_rect.zw);
    float4 ahead = shadow_corner + center.x * shadow_right + center.y * shadow_down;
    float transmittance = 1.0;
    uint processed = 0u;
    for (uint i = 0u; i < tile_count && transmittance >= BLEND_T_EARLY_BREAK; ++i)
    {
        uint id = sorted_gaussian_ids[t_start + i];
        let primitive = src.primitiveAt(id);
        float alpha = min(primitive.coverage(center), BLEND_ALPHA_MAX);
        if (alpha < BLEND_ALPHA_MIN)
            continue;
        while (next < 2u && depth[next] < projected_2d[id].depth_vs)
        {
            color += layer[next].rgb * transmittance;
            transmittance *= 1.0 - layer[next].a;
            ++next;
        }
        if (transmittance < BLEND_T_EARLY_BREAK)
            break;
        float3 seen = primitive.color();
        if (reached)
        {
            float4 place = shadow_eye + projected_2d[id].depth_vs * ahead;
            if (place.w > 0.0)
                seen *= lerp(shadow_shade, float3(1.0), sunReachesFast(shadow_map, place.xyz, shadow_bias));
        }
        color += seen * compositor.weight(alpha) * transmittance;
        transmittance *= compositor.transmittance(alpha);
        processed = i + 1u;
    }
    for (; next < 2u; ++next)
    {
        color += layer[next].rgb * transmittance;
        transmittance *= 1.0 - layer[next].a;
    }
    output_image[pixel] = float4(color * camera[0].lensGain(pixel), 1.0 - transmittance);
    gaussian_count_per_pixel[pixel] = processed;
}
