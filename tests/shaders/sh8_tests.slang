// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// The 8-bit SH-rest moment codec (#98) through SlangPy's functional API. Load with ADAM_MOMENTS_SH8.

#include "common/adam_precision.slang"

// The 16 bits sh8Encode gives (m, v), with seed's noise.
uint sh8EncodeTest(float m, float v, uint seed)
{
    uint rng = adamRoundingSeed(seed, 7u);
    return sh8Encode(float2(m, v), rng);
}

float2 sh8DecodeTest(uint bits)
{
    return sh8Decode(bits);
}

// Adam on p toward 0 with the gradient g = p * scale + noise (a quadratic with noise), the moments stored
// fp32 (stored = 0) or through the codec (stored = 1) after each step. scale steps up by 100 at the half,
// so v has to follow it. Returns (p, sqrt(v) at the end).
float2 sh8AdamRun(float p0, float scale, float noise, uint seed, uint steps, uint stored)
{
    float p = p0, m = 0.0, v = 0.0;
    uint rng = adamRoundingSeed(seed, 1u);
    const float lr = 1e-2, b1 = 0.9, b2 = 0.999, eps = 1e-8;
    float bc1 = 1.0, bc2 = 1.0;
    for (uint t = 0u; t < steps; ++t)
    {
        float s = t < steps / 2u ? scale : scale * 100.0;
        float g = (p + noise * (rngUnit(rng) - 0.5)) * s;
        m = b1 * m + (1.0 - b1) * g;
        v = b2 * v + (1.0 - b2) * g * g;
        bc1 *= b1;
        bc2 *= b2;
        p -= lr * (m / (1.0 - bc1)) / (sqrt(v / (1.0 - bc2)) + eps);
        if (stored != 0u)
        {
            float2 mv = sh8Decode(sh8Encode(float2(m, v), rng));
            m = mv.x;
            v = mv.y;
        }
    }
    return float2(p, sqrt(v));
}
