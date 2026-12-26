// Placed 3D models (#160), drawn with the graphics pipeline into colour and depth, all samples of a block of the
// frame side by side in one pass, and gathered into the two layers that rasterize/tile_binned/forward_models.slang
// blends with the splats: the nearest pane of glass, and the opaque surface behind it. Lit by the sky and its sun
// (engine/frontend/viewer/light.py), with the shadows that the models throw on themselves and on each other.

#include "shadow.slang"

static const uint SAMPLES = 8u;     // As in engine/backend/render/models.py, with ACROSS.
static const uint ACROSS = 4u;

struct ModelVertex
{
    float4 position_u;   // model metres (east, north, up); w: u
    float4 normal_v;     // w: v
    float4 color;        // linear, with alpha
};

StructuredBuffer<ModelVertex> vertices;
Texture2D<float4> base_texture;
SamplerState base_sampler;
uniform float4x4 clip_from_model;
uniform float4x4 scene_from_model;
uniform float4 base_color;
Texture2D<float> shadow_map;

// What is the same for a whole pass. Written in one piece by ModelLayers._draw in models.py, so only float4, which
// lies the same way in memory everywhere.
struct Pass
{
    float4 sample_shift[SAMPLES];   // xy: a sample's place in the picture, in clip space
    float4 ambient[9];              // the sky's light by the normal, see light.py
    float4 sky_from_scene[3];       // rows
    float4 shadow_from_scene[3];    // rows, to the shadow map's texels and height
    float4 eye;
    float4 sun_strength;            // towards the sun; w: how dark its shadows are, at 0 the map is not read
    float4 color_bias;              // the sun's colour; w: the shadow's bias
    float4 scale_size;              // the frame's size in the picture's, and the picture's in pixels
    float4 block_offset;            // the size of a block; z: how far along the normal a shadow is looked up
};
uniform Pass frame;
uniform float cutoff;        // opaque pass: alphas under it are not drawn; glass pass: those from it on
uniform uint glass;

struct Surface
{
    float4 position : SV_Position;
    float3 place : PLACE;
    float3 normal : NORMAL;
    float2 uv : TEXCOORD;
    float4 color : COLOR;
    nointerpolation uint which : SAMPLE;
};

struct CutSurface
{
    Surface surface;
    float cut[4] : SV_ClipDistance;
};

// Each sample is an instance: the whole frame, moved to the sample's block of the picture.
Surface surfaceOf(uint index, uint which)
{
    ModelVertex v = vertices[index];
    float4 p = float4(v.position_u.xyz, 1.0);
    Surface s;
    s.position = mul(clip_from_model, p);
    s.position.xy = s.position.xy * frame.scale_size.xy + s.position.w * frame.sample_shift[which].xy;
    s.which = which;
    s.place = mul(scene_from_model, p).xyz;
    s.normal = mul((float3x3)scene_from_model, v.normal_v.xyz);
    s.uv = float2(v.position_u.w, v.normal_v.w);
    s.color = v.color;
    return s;
}

uint2 blockOf(uint which)
{
    return uint2(which % ACROSS, which / ACROSS);
}

// Cut at the edges of the block.
[shader("vertex")]
CutSurface modelVertex(uint index: SV_VertexID, uint which: SV_InstanceID)
{
    CutSurface o;
    o.surface = surfaceOf(index, which);
    float4 p = o.surface.position;
    float2 block = frame.block_offset.xy * 2.0 / frame.scale_size.zw;
    float2 low = float2(blockOf(which)) * block, high = low + block;
    o.cut[0] = p.w + p.x - low.x * p.w;
    o.cut[1] = high.x * p.w - (p.w + p.x);
    o.cut[2] = p.w - p.y - low.y * p.w;
    o.cut[3] = high.y * p.w - (p.w - p.y);
    return o;
}

// The same without clip distances, a little slower where the models fill the view: modelFragment cuts. Slang cannot
// write them for Metal yet, and takes only an array of them, which has more registers than Direct3D 12 allows.
[shader("vertex")]
Surface modelVertexUncut(uint index: SV_VertexID, uint which: SV_InstanceID)
{
    return surfaceOf(index, which);
}

float3 toSrgb(float3 c)
{
    c = saturate(c);
    return select(c <= 0.0031308, c * 12.92, 1.055 * pow(max(c, 1e-6), 1.0 / 2.4) - 0.055);
}

[shader("fragment")]
float4 modelFragment(Surface s) : SV_Target
{
    float4 c = base_color * s.color * base_texture.Sample(base_sampler, s.uv);
    if (any(uint2(s.position.xy / frame.block_offset.xy) != blockOf(s.which)))
        discard;
    if (glass != 0 ? (c.a >= cutoff || c.a < 1.0 / 255.0) : c.a < cutoff)
        discard;
    // The side one sees is lit: CAD files often have faces that point inwards.
    float3 n = normalize(s.normal);
    if (dot(n, frame.eye.xyz - s.place) < 0.0)
        n = -n;
    float3 k = float3(dot(frame.sky_from_scene[0].xyz, n), dot(frame.sky_from_scene[1].xyz, n),
                      dot(frame.sky_from_scene[2].xyz, n));
    float4 ambient[9] = frame.ambient;
    float3 light = ambient[0].rgb + ambient[1].rgb * k.x + ambient[2].rgb * k.y + ambient[3].rgb * k.z
                 + ambient[4].rgb * (k.x * k.y) + ambient[5].rgb * (k.y * k.z)
                 + ambient[6].rgb * (3.0 * k.z * k.z - 1.0) + ambient[7].rgb * (k.x * k.z)
                 + ambient[8].rgb * (k.x * k.x - k.y * k.y);
    light = max(light, 0.0);
    float facing = saturate(dot(n, frame.sun_strength.xyz));
    if (facing > 0.0 && frame.sun_strength.w > 0.0)
    {
        float4 p = float4(s.place + n * frame.block_offset.z, 1.0);
        float3 place = float3(dot(frame.shadow_from_scene[0], p), dot(frame.shadow_from_scene[1], p),
                              dot(frame.shadow_from_scene[2], p));
        facing *= 1.0 - frame.sun_strength.w * (1.0 - sunReaches(shadow_map, place, frame.color_bias.w));
    }
    light += frame.color_bias.rgb * facing;
    return float4(toSrgb(c.rgb * light), glass != 0 ? c.a : 1.0);
}

struct Shade
{
    float4 position : SV_Position;
    float2 uv : TEXCOORD;
    float alpha : ALPHA;
};

// The shadow map: the models seen from the sun, only their depth.
[shader("vertex")]
Shade shadowVertex(uint index: SV_VertexID)
{
    ModelVertex v = vertices[index];
    Shade s;
    s.position = mul(clip_from_model, float4(v.position_u.xyz, 1.0));
    s.uv = float2(v.position_u.w, v.normal_v.w);
    s.alpha = v.color.a;
    return s;
}

[shader("fragment")]
void shadowFragment(Shade s)
{
    if (cutoff > 0.0 && base_color.a * s.alpha * base_texture.Sample(base_sampler, s.uv).a < cutoff)
        discard;
}

[shader("compute")]
[numthreads(16, 16, 1)]
void gatherSamples(
    uint3 dtid: SV_DispatchThreadID,
    Texture2D<float4> drawn_color,
    Texture2D<float> drawn_depth,       // near / view depth; 0: nothing
    RWTexture2D<float4> layer,
    RWTexture2D<float2> layer_depth,    // x: glass, y: solid
    uniform uint2 corner,               // of the block in the frame
    uniform uint2 size,                 // what the frame needs of it
    uniform uint2 drawn_block,
    uniform float near,
    uniform uint is_glass)
{
    if (any(dtid.xy >= size)) return;
    float4 sum = float4(0.0);
    float depth = 3.0e38;
    for (uint k = 0u; k < SAMPLES; ++k)
    {
        uint2 p = dtid.xy + drawn_block * uint2(k % ACROSS, k / ACROSS);
        float4 c = drawn_color[p];
        if (c.a <= 0.0)
            continue;
        sum += float4(c.rgb * c.a, c.a) / float(SAMPLES);
        depth = min(depth, near / max(drawn_depth[p], 1e-30));
    }
    uint2 pixel = corner + dtid.xy;
    layer[pixel] = sum;
    // The solid layer comes first, and says that there is no glass until that is drawn.
    layer_depth[pixel] = is_glass != 0 ? float2(depth, layer_depth[pixel].y) : float2(3.0e38, depth);
}
