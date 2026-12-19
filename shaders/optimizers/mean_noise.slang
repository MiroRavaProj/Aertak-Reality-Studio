// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Exploration noise on the means of faint splats (#72), applied by adamStep after the mean's Adam update:
//
//   mean += scale * gate(opacity) * R * diag(exp(log_scale)) * eps,   eps ~ N(0, I)
//
// `scale` is dimensionless (lambda_n times the position learning rate relative to its start), so the step is a
// share of the splat's own size along each of its axes: the same at any model size. The gate is 3DGS-MCMC's
// sigmoid(-k (opacity - t)): open for nearly transparent splats, shut above a few percent of opacity.
//
// eps is a pure function of (seed, step, splat index): an integer hash, then Box-Muller. No state, no order:
// every run with the same seed draws the same numbers. Mirrored by engine.backend.optimize.mean_noise.

#ifndef TRAINER_MEAN_NOISE_SLANG
#define TRAINER_MEAN_NOISE_SLANG

#include "../common/math.slang"   // sigmoid, matrixFromQuaternion

static const float MEAN_NOISE_SHARPNESS = 100.0;   // k of the gate
static const float MEAN_NOISE_MIN_GATE = 1e-4;     // below it the splat is left exactly as Adam left it
static const float MEAN_NOISE_TWO_PI = 6.283185307179586;
static const uint MEAN_NOISE_SEED_SALT = 0x6A09E667u;
static const uint MEAN_NOISE_WORD_STRIDE = 0x9E3779B9u;

// 32-bit avalanche hash (lowbias32): every input bit flips about half the output bits.
uint meanNoiseMix(uint x)
{
    x ^= x >> 16u;
    x *= 0x7FEB352Du;
    x ^= x >> 15u;
    x *= 0x846CA68Bu;
    x ^= x >> 16u;
    return x;
}

// Four independent words for (seed, step, splat).
uint4 meanNoiseKey(uint seed, uint step, uint idx)
{
    uint base = meanNoiseMix(meanNoiseMix(meanNoiseMix(seed ^ MEAN_NOISE_SEED_SALT) ^ step) ^ idx);
    return uint4(meanNoiseMix(base),
                 meanNoiseMix(base + MEAN_NOISE_WORD_STRIDE),
                 meanNoiseMix(base + 2u * MEAN_NOISE_WORD_STRIDE),
                 meanNoiseMix(base + 3u * MEAN_NOISE_WORD_STRIDE));
}

// The top 24 bits as a float, exactly: in (0, 1] for the radius (log never sees 0), [0, 1) for the angle.
float meanNoiseRadiusUniform(uint word) { return float((word >> 8u) + 1u) * (1.0 / 16777216.0); }
float meanNoiseAngleUniform(uint word) { return float(word >> 8u) * (1.0 / 16777216.0); }

// Three standard normal numbers by Box-Muller from two pairs of words.
float3 meanNoiseNormal(uint4 key)
{
    float r0 = sqrt(-2.0 * log(meanNoiseRadiusUniform(key.x)));
    float r1 = sqrt(-2.0 * log(meanNoiseRadiusUniform(key.z)));
    float a0 = MEAN_NOISE_TWO_PI * meanNoiseAngleUniform(key.y);
    float a1 = MEAN_NOISE_TWO_PI * meanNoiseAngleUniform(key.w);
    return float3(r0 * cos(a0), r0 * sin(a0), r1 * cos(a1));
}

// 1 for a transparent splat, 1/2 at `half_open`, ~0 a few percent above it.
float meanNoiseGate(float opacity, float half_open)
{
    return sigmoid(-MEAN_NOISE_SHARPNESS * (opacity - half_open));
}

// The displacement of one splat: along its own axes, proportional to its own size.
float3 meanNoiseStep(float scale, float gate, float3 log_scale, float4 rot_quat, float3 eps)
{
    return (scale * gate) * mul(matrixFromQuaternion(rot_quat), exp(log_scale) * eps);
}

#endif // TRAINER_MEAN_NOISE_SLANG
