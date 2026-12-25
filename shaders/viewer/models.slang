// Placed 3D models (#160), drawn with the graphics pipeline into colour and depth, all samples of a block of the
// frame side by side in one pass, and gathered into the two layers that rasterize/tile_binned/forward_models.slang
// blends with the splats: the nearest pane of glass, and the opaque surface behind it.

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
uniform float3 eye;
uniform float3 sun;          // towards it
uniform float3 up;
uniform float cutoff;        // opaque pass: alphas under it are not drawn; glass pass: those from it on
uniform uint glass;

struct Surface
{
    float4 position : SV_Position;
    float3 place : PLACE;
    float3 normal : NORMAL;
    float2 uv : TEXCOORD;
    float4 color : COLOR;
};

[shader("vertex")]
Surface modelVertex(uint index: SV_VertexID)
{
    ModelVertex v = vertices[index];
    float4 p = float4(v.position_u.xyz, 1.0);
    Surface s;
    s.position = mul(clip_from_model, p);
    s.place = mul(scene_from_model, p).xyz;
    s.normal = mul((float3x3)scene_from_model, v.normal_v.xyz);
    s.uv = float2(v.position_u.w, v.normal_v.w);
    s.color = v.color;
    return s;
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
    if (glass != 0 ? (c.a >= cutoff || c.a < 1.0 / 255.0) : c.a < cutoff)
        discard;
    // The side one sees is lit: CAD files often have faces that point inwards.
    float3 n = normalize(s.normal);
    if (dot(n, eye - s.place) < 0.0)
        n = -n;
    float3 sky = lerp(float3(0.30, 0.28, 0.25), float3(0.46, 0.50, 0.56), 0.5 + 0.5 * dot(n, up));
    float3 light = sky + float3(0.62, 0.59, 0.53) * saturate(dot(n, sun));
    return float4(toSrgb(c.rgb * light), glass != 0 ? c.a : 1.0);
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
