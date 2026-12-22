// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Adam moment storage: float32, or bf16 under ADAM_MOMENTS_BF16 (one uint: m low half, v high half).
// bf16 keeps float32's exponent range, so the ~1e-12 SH-rest v stays representable (fp16 underflows).
// ADAM_MOMENTS_SH8 (with ADAM_MOMENTS_BF16 for the other moments) stores the SH-rest moments in 8 bits
// each, two coefficients per word (#98): see the codec below.

#ifndef TRAINER_ADAM_PRECISION_SLANG
#define TRAINER_ADAM_PRECISION_SLANG

#if defined(ADAM_MOMENTS_BF16)
static const uint SH_MOMENT_WORDS = 1u;
#else
static const uint SH_MOMENT_WORDS = 2u;
#endif

// One SH-rest coefficient's moments; the host sizes adam_rest from this struct's reflected stride
// (under ADAM_MOMENTS_SH8 it sizes it from restMomentPlanes, two coefficients per word).
struct ShRestMoments
{
    uint words[SH_MOMENT_WORDS];
};

#if defined(ADAM_MOMENTS_SH8)
// Two coefficients' 8-bit moments; the host finds this type and sizes adam_rest by restMomentPlanes.
struct ShRestMomentPair
{
    uint word;
};
#endif

// The word planes of adam_rest: SoA, max_splats words each.
uint restMomentPlanes(uint rest_floats)
{
#if defined(ADAM_MOMENTS_SH8)
    return (rest_floats + 1u) / 2u;
#else
    return rest_floats * SH_MOMENT_WORDS;
#endif
}

uint adamRoundingSeed(uint idx, uint step)
{
    return (idx * 0x9E3779B9u) ^ (step * 0x85EBCA6Bu);
}

// PCG hash: 32 fresh random bits per call.
uint nextRoundingNoise(inout uint state)
{
    state = state * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float  bf16Lo(uint  p) { return asfloat(p << 16u); }
float3 bf16Lo(uint3 p) { return asfloat(p << 16u); }
float4 bf16Lo(uint4 p) { return asfloat(p << 16u); }
float  bf16Hi(uint  p) { return asfloat(p & 0xFFFF0000u); }
float3 bf16Hi(uint3 p) { return asfloat(p & 0xFFFF0000u); }
float4 bf16Hi(uint4 p) { return asfloat(p & 0xFFFF0000u); }

// Stochastic rounding: add 16 random bits below the kept mantissa, then truncate (exact bf16 is kept).
// Round-to-nearest would freeze v: its per-step EMA change (0.1%) is below half a bf16 ulp (0.4%).
uint packBf16(float lo, float hi, inout uint rng)
{
    uint noise = nextRoundingNoise(rng);
    return ((asuint(lo) + (noise & 0xFFFFu)) >> 16u)
         | ((asuint(hi) + (noise >> 16u)) & 0xFFFF0000u);
}

uint3 packBf16(float3 lo, float3 hi, inout uint rng)
{
    uint3 p;
    p.x = packBf16(lo.x, hi.x, rng);
    p.y = packBf16(lo.y, hi.y, rng);
    p.z = packBf16(lo.z, hi.z, rng);
    return p;
}

uint4 packBf16(float4 lo, float4 hi, inout uint rng)
{
    uint4 p;
    p.x = packBf16(lo.x, hi.x, rng);
    p.y = packBf16(lo.y, hi.y, rng);
    p.z = packBf16(lo.z, hi.z, rng);
    p.w = packBf16(lo.w, hi.w, rng);
    return p;
}

// SH-rest moments are SoA planes of max_splats words; coefficient s owns
// planes [s * SH_MOMENT_WORDS, (s + 1) * SH_MOMENT_WORDS).
float2 loadRestMoments(RWStructuredBuffer<uint> adam_rest, uint s, uint idx, uint max_splats)
{
#if defined(ADAM_MOMENTS_BF16)
    uint p = adam_rest[s * max_splats + idx];
    return float2(bf16Lo(p), bf16Hi(p));
#else
    return float2(asfloat(adam_rest[(s * 2u) * max_splats + idx]),
                  asfloat(adam_rest[(s * 2u + 1u) * max_splats + idx]));
#endif
}

void storeRestMoments(RWStructuredBuffer<uint> adam_rest, uint s, uint idx, uint max_splats,
                      float2 mv, inout uint rng)
{
#if defined(ADAM_MOMENTS_BF16)
    adam_rest[s * max_splats + idx] = packBf16(mv.x, mv.y, rng);
#else
    adam_rest[(s * 2u) * max_splats + idx] = asuint(mv.x);
    adam_rest[(s * 2u + 1u) * max_splats + idx] = asuint(mv.y);
#endif
}

// The 8-bit SH-rest moments (#98). Per coefficient, with r = sqrt(v):
//   l = log2(r + R0) in 255 steps from log2(R0) (code 0: r = 0) up to r = 1, the largest a per-pixel
//       colour gradient reaches; 0.128 octaves (9 % of r) a step;
//   u = m / (r + eps), Adam's step direction, |u| <= (1 - beta1) / sqrt(1 - beta2) = 3.16, in signed
//       steps of SH8_U_MAX / 127.
// Each code is the cell's own: no block bounds, so densification moves and zeroes words as for bf16, and an
// all-zero word is a fresh moment (m = v = 0). Both codes round stochastically from the seeded stream, as
// bf16 does: v's 0.1 % per-step change is far below a step. u is taken against the coded r, so the decoded
// m carries only u's error.
static const float SH8_R0 = 1e-8 / 64.0;
static const float SH8_L_LO = -32.5754247;              // log2(SH8_R0)
static const float SH8_L_STEP = -SH8_L_LO / 255.0;      // up to log2(1 + R0) ~ 0
static const float SH8_U_MAX = 4.0;
static const float SH8_EPS = 1e-8;                      // Adam's default epsilon; part of the code, so --adam-eps keeps it

float rngUnit(inout uint rng)
{
    return float(nextRoundingNoise(rng) >> 8u) * (1.0 / 16777216.0);
}

float sh8DecodeR(uint lc)
{
    return lc == 0u ? 0.0 : max(exp2(SH8_L_LO + float(lc) * SH8_L_STEP) - SH8_R0, 0.0);
}

// One cell's (u, l) byte pair from the low 16 bits of `bits`, to (m, v).
float2 sh8Decode(uint bits)
{
    int uc = int(bits << 24u) >> 24;   // signed byte
    float r = sh8DecodeR((bits >> 8u) & 0xFFu);
    return float2(float(uc) * (SH8_U_MAX / 127.0) * (r + SH8_EPS), r * r);
}

// (m, v) to the byte pair (u low, l high). Non-finite input stores a fresh moment.
uint sh8Encode(float2 mv, inout uint rng)
{
    // Before any min/max: GPU max(NaN, 0) returns 0, which would turn a NaN v into a valid r of 0.
    if (isnan(mv.x) || isinf(mv.x) || isnan(mv.y) || isinf(mv.y))
        return 0u;
    float r = sqrt(max(mv.y, 0.0));
    float l = log2(r + SH8_R0);
    float lx = clamp((l - SH8_L_LO) / SH8_L_STEP + rngUnit(rng), 0.0, 255.0);
    uint lc = min(uint(lx), 255u);
    float ux = clamp(mv.x / (sh8DecodeR(lc) + SH8_EPS) * (127.0 / SH8_U_MAX) + rngUnit(rng), -127.0, 128.0);
    int uc = clamp(int(floor(ux)), -127, 127);
    return (uint(uc) & 0xFFu) | (lc << 8u);
}

#endif // TRAINER_ADAM_PRECISION_SLANG
