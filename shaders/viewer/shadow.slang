// The shadows of placed 3D models (#160): what the map drawn from the sun (viewer/models.slang, shadowFragment)
// says about a place. A place in the map is its texel (x, y), and z from 0 to 1, larger nearer to the sun.
// Where the sun sees no model the map is 0, and places farther from it than all models are below 0.

#ifndef VIEWER_SHADOW_SLANG
#define VIEWER_SHADOW_SLANG

// How much of the sun reaches a place, 0 to 1. Three texels wide, without steps as the place moves.
float sunReaches(Texture2D<float> shadow_map, float3 place, float bias)
{
    uint2 size;
    shadow_map.GetDimensions(size.x, size.y);
    if (any(place.xy < 2.0) || any(place.xy > float2(size) - 2.0))
        return 1.0;
    float2 at = place.xy - 0.5;
    int2 corner = int2(floor(at));
    float2 f = at - float2(corner);
    float4 across = float4(1.0 - f.x, 1.0, 1.0, f.x), down = float4(1.0 - f.y, 1.0, 1.0, f.y);
    float z = max(place.z, 0.0) + bias, covered = 0.0;
    [unroll]
    for (int y = 0; y < 4; ++y)
        [unroll]
        for (int x = 0; x < 4; ++x)
            if (shadow_map.Load(int3(corner + int2(x - 1, y - 1), 0)) > z)
                covered += across[x] * down[y];
    return 1.0 - covered / 9.0;
}

// The same one texel wide, for the many splats of a pixel.
float sunReachesFast(Texture2D<float> shadow_map, float3 place, float bias)
{
    uint2 size;
    shadow_map.GetDimensions(size.x, size.y);
    if (any(place.xy < 1.0) || any(place.xy > float2(size) - 1.0))
        return 1.0;
    float2 at = place.xy - 0.5;
    int2 corner = int2(floor(at));
    float2 f = at - float2(corner);
    float z = max(place.z, 0.0) + bias;
    float4 near = float4(shadow_map.Load(int3(corner, 0)), shadow_map.Load(int3(corner + int2(1, 0), 0)),
                         shadow_map.Load(int3(corner + int2(0, 1), 0)), shadow_map.Load(int3(corner + int2(1, 1), 0)));
    float4 lit = select(near <= z, 1.0, 0.0);
    return lerp(lerp(lit.x, lit.y, f.x), lerp(lit.z, lit.w, f.x), f.y);
}

#endif
