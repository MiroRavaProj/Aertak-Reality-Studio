// Placed 3D models (#160), drawn with the graphics pipeline into colour and depth, a few times at shifted
// sample places, and gathered into the two layers that rasterize/tile_binned/forward_models.slang blends with the
// splats: the nearest pane of glass, and the opaque surface behind it.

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
void gatherSample(
    uint3 dtid: SV_DispatchThreadID,
    Texture2D<float4> sample_color,
    Texture2D<float> sample_depth,      // near / view depth; 0: nothing
    RWTexture2D<float4> layer,
    RWTexture2D<float2> layer_depth,
    uniform uint2 frame_dim,
    uniform float near,
    uniform uint channel,               // of layer_depth: 0 glass, 1 solid
    uniform uint first,
    uniform float weight)
{
    uint2 p = dtid.xy;
    if (any(p >= frame_dim)) return;
    float4 c = sample_color[p];
    float4 sum = first != 0 ? float4(0.0) : layer[p];
    float2 depth = layer_depth[p];
    if (first != 0)
        depth[channel] = 3.0e38;
    if (c.a > 0.0)
    {
        sum += float4(c.rgb * c.a, c.a) * weight;
        depth[channel] = min(depth[channel], near / max(sample_depth[p], 1e-30));
    }
    layer[p] = sum;
    layer_depth[p] = depth;
}

[shader("compute")]
[numthreads(16, 16, 1)]
void clearLayer(uint3 dtid: SV_DispatchThreadID, RWTexture2D<float4> layer, RWTexture2D<float2> layer_depth,
                uniform uint2 frame_dim, uniform uint channel)
{
    if (any(dtid.xy >= frame_dim)) return;
    layer[dtid.xy] = float4(0.0);
    float2 depth = layer_depth[dtid.xy];
    depth[channel] = 3.0e38;
    layer_depth[dtid.xy] = depth;
}
