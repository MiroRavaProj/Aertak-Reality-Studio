// SIFT features (Lowe; VLFeat's and SiftGPU's choices, with COLMAP's settings): a Gaussian
// pyramid from the image doubled in size, extrema of its differences refined to sub-pixel and
// sub-level, up to two orientations each, and 128-entry descriptors, L1-root normalised and
// stored as bytes as COLMAP stores them.
//
// The pyramid holds LEVELS Gaussian images per octave, one buffer for all octaves (octave_offset
// gives each octave's first level). Level k of an octave has blur SIGMA0 * 2^((k - 1) / S) in
// that octave's pixels; differences D_k = g_{k+1} - g_k, k = 0..S+1, have extrema in D_1..D_S.

static const uint S = 3;
static const uint LEVELS = S + 3;
static const float SIGMA0 = 1.6;
static const float PI = 3.14159265358979;
static const uint BINS = 36;
static const uint MAX_ORIENTATIONS = 2;
static const uint NBP = 4;
static const uint NBO = 8;
static const float MAGNIF = 3.0;
static const uint TILE = 16;

// counters: [0] extrema, [1] oriented keypoints, [2] chosen. histogram: oriented keypoints per
// level key octave * 16 + k (a larger key is a coarser level); fine: per FINE_BINS bins of log2 of
// their scale in the image's pixels, FINE_PER_OCTAVE an octave (a larger bin is a larger scale).
static const uint HISTOGRAM = 256;
static const uint FINE_BINS = 1024;
static const float FINE_PER_OCTAVE = 64.0;
static const float FINE_LOWEST = -2.0;  // log2 of the smallest scale binned apart

// A keypoint's scale (sigma) in the image's pixels: the image was doubled, and octave o halves it o times.
float imageSigma(float sigma, uint level) { return sigma * exp2(float(level >> 4)) * 0.5; }

uint fineBin(float sigma)
{
    return uint(clamp(floor((log2(sigma) - FINE_LOWEST) * FINE_PER_OCTAVE), 0.0, float(FINE_BINS - 1)));
}

// Whether the image's point (x, y) is in the sky: sky (columns x rows cells, row by row, nonzero in
// the sky) covers the image; no cells, no sky.
bool inSky(StructuredBuffer<uint> sky, uint2 cells, float x, float y, uint w, uint h)
{
    if (cells.x == 0u || cells.y == 0u) return false;
    int col = clamp(int(x / float(w) * float(cells.x)), 0, int(cells.x) - 1);
    int row = clamp(int(y / float(h) * float(cells.y)), 0, int(cells.y) - 1);
    return sky[uint(row) * cells.x + uint(col)] != 0u;
}

uint at(uint x, uint y, uint w) { return y * w + x; }

float pixel(StructuredBuffer<float> g, uint base, int x, int y, uint w, uint h)
{
    x = clamp(x, 0, int(w) - 1);
    y = clamp(y, 0, int(h) - 1);
    return g[base + uint(y) * w + uint(x)];
}

// --- pyramid ------------------------------------------------------------------------------------

// The image doubled: pixel u of the result lies at (u + 0.5) / 2 of the image, bilinear.
[shader("compute")]
[numthreads(TILE, TILE, 1)]
void upsample(uint3 tid: SV_DispatchThreadID, StructuredBuffer<float> image, RWStructuredBuffer<float> out,
              uniform uint w, uniform uint h)
{
    uint w2 = 2 * w, h2 = 2 * h;
    if (tid.x >= w2 || tid.y >= h2) return;
    float fx = (float(tid.x) + 0.5) * 0.5 - 0.5, fy = (float(tid.y) + 0.5) * 0.5 - 0.5;
    int x0 = int(floor(fx)), y0 = int(floor(fy));
    float ax = fx - float(x0), ay = fy - float(y0);
    float a = pixel(image, 0, x0, y0, w, h), b = pixel(image, 0, x0 + 1, y0, w, h);
    float c = pixel(image, 0, x0, y0 + 1, w, h), d = pixel(image, 0, x0 + 1, y0 + 1, w, h);
    out[at(tid.x, tid.y, w2)] = lerp(lerp(a, b, ax), lerp(c, d, ax), ay);
}

// Separable Gaussian of standard deviation sigma, radius ceil(4 sigma), borders clamped.
[shader("compute")]
[numthreads(TILE, TILE, 1)]
void blur(uint3 tid: SV_DispatchThreadID, StructuredBuffer<float> src, RWStructuredBuffer<float> dst,
          uniform uint src_base, uniform uint dst_base, uniform uint w, uniform uint h, uniform float sigma,
          uniform uint vertical)
{
    if (tid.x >= w || tid.y >= h) return;
    int radius = int(ceil(4.0 * sigma));
    float total = 0.0, weights = 0.0;
    for (int i = -radius; i <= radius; i++)
    {
        float wt = exp(-0.5 * float(i * i) / (sigma * sigma));
        float v = vertical != 0u ? pixel(src, src_base, int(tid.x), int(tid.y) + i, w, h)
                                 : pixel(src, src_base, int(tid.x) + i, int(tid.y), w, h);
        total += wt * v;
        weights += wt;
    }
    dst[dst_base + at(tid.x, tid.y, w)] = total / weights;
}

// Every second pixel of level S of the octave before: the next octave's first level.
[shader("compute")]
[numthreads(TILE, TILE, 1)]
void downsample(uint3 tid: SV_DispatchThreadID, RWStructuredBuffer<float> pyramid, uniform uint src_base,
                uniform uint dst_base, uniform uint w, uniform uint w2, uniform uint h2)
{
    if (tid.x >= w2 || tid.y >= h2) return;
    pyramid[dst_base + at(tid.x, tid.y, w2)] = pyramid[src_base + at(2 * tid.x, 2 * tid.y, w)];
}

// --- extrema ------------------------------------------------------------------------------------

struct Dog
{
    StructuredBuffer<float> g;
    uint base, w, h;

    float d(int x, int y, int k)
    {
        uint plane = w * h;
        uint i = uint(y) * w + uint(x);
        return g[base + uint(k + 1) * plane + i] - g[base + uint(k) * plane + i];
    }
};

// Extrema of D_1..D_S over their 26 neighbours with |D| >= 0.8 threshold, refined by up to five
// quadratic fits (moving a pixel while the offset exceeds 0.6), kept when the refined |D| reaches
// the threshold and the principal curvature ratio stays below edge (VLFeat's tests).
// keypoints: (x, y, sigma, response) in octave pixels; levels: octave * 16 + k.
[shader("compute")]
[numthreads(TILE, TILE, 1)]
void detect(uint3 tid: SV_DispatchThreadID, StructuredBuffer<float> pyramid, RWStructuredBuffer<float4> keypoints,
            RWStructuredBuffer<uint> levels, RWStructuredBuffer<uint> counters, uniform uint base,
            uniform uint w, uniform uint h, uniform uint octave, uniform float threshold, uniform float edge,
            uniform uint capacity)
{
    int x = int(tid.x), y = int(tid.y);
    if (x < 1 || y < 1 || x >= int(w) - 1 || y >= int(h) - 1) return;
    Dog dog = { pyramid, base, w, h };
    for (int k = 1; k <= int(S); k++)
    {
        float v = dog.d(x, y, k);
        if (abs(v) < 0.8 * threshold) continue;
        bool is_max = true, is_min = true;
        for (int dk = -1; dk <= 1 && (is_max || is_min); dk++)
            for (int dy = -1; dy <= 1; dy++)
                for (int dx = -1; dx <= 1; dx++)
                {
                    if (dk == 0 && dy == 0 && dx == 0) continue;
                    float n = dog.d(x + dx, y + dy, k + dk);
                    is_max = is_max && v > n;
                    is_min = is_min && v < n;
                }
        if (!is_max && !is_min) continue;

        int px = x, py = y;
        float3 offset = float3(0.0);
        float dxx = 0.0, dyy = 0.0, dxy = 0.0, value = v;
        bool ok = false;
        for (int iteration = 0; iteration < 5; iteration++)
        {
            float c = dog.d(px, py, k);
            float gx = 0.5 * (dog.d(px + 1, py, k) - dog.d(px - 1, py, k));
            float gy = 0.5 * (dog.d(px, py + 1, k) - dog.d(px, py - 1, k));
            float gs = 0.5 * (dog.d(px, py, k + 1) - dog.d(px, py, k - 1));
            dxx = dog.d(px + 1, py, k) + dog.d(px - 1, py, k) - 2.0 * c;
            dyy = dog.d(px, py + 1, k) + dog.d(px, py - 1, k) - 2.0 * c;
            float dss = dog.d(px, py, k + 1) + dog.d(px, py, k - 1) - 2.0 * c;
            dxy = 0.25 * (dog.d(px + 1, py + 1, k) + dog.d(px - 1, py - 1, k) - dog.d(px - 1, py + 1, k)
                          - dog.d(px + 1, py - 1, k));
            float dxs = 0.25 * (dog.d(px + 1, py, k + 1) + dog.d(px - 1, py, k - 1) - dog.d(px - 1, py, k + 1)
                                - dog.d(px + 1, py, k - 1));
            float dys = 0.25 * (dog.d(px, py + 1, k + 1) + dog.d(px, py - 1, k - 1) - dog.d(px, py - 1, k + 1)
                                - dog.d(px, py + 1, k - 1));
            float3x3 hessian = float3x3(dxx, dxy, dxs, dxy, dyy, dys, dxs, dys, dss);
            float det = determinant(hessian);
            if (abs(det) < 1e-12) break;
            offset = -mul(inverse3(hessian, det), float3(gx, gy, gs));
            value = c + 0.5 * dot(float3(gx, gy, gs), offset);
            int mx = offset.x > 0.6 && px < int(w) - 2 ? 1 : (offset.x < -0.6 && px > 1 ? -1 : 0);
            int my = offset.y > 0.6 && py < int(h) - 2 ? 1 : (offset.y < -0.6 && py > 1 ? -1 : 0);
            if (mx == 0 && my == 0)
            {
                ok = true;
                break;
            }
            px += mx;
            py += my;
        }
        if (!ok || abs(value) < threshold || any(abs(offset) >= 1.5)) continue;
        float trace = dxx + dyy, det2 = dxx * dyy - dxy * dxy;
        if (det2 <= 0.0 || trace * trace / det2 >= (edge + 1.0) * (edge + 1.0) / edge) continue;
        float level = float(k) + offset.z;
        if (level < 0.5 || level > float(S) + 0.5) continue;
        uint slot;
        InterlockedAdd(counters[0], 1u, slot);
        if (slot >= capacity) return;
        keypoints[slot] = float4(float(px) + offset.x, float(py) + offset.y,
                                 SIGMA0 * exp2((level - 1.0) / float(S)), abs(value));
        levels[slot] = octave * 16u + uint(k);
    }
}

float3x3 inverse3(float3x3 m, float det)
{
    float3x3 c;
    c[0][0] = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    c[0][1] = m[0][2] * m[2][1] - m[0][1] * m[2][2];
    c[0][2] = m[0][1] * m[1][2] - m[0][2] * m[1][1];
    c[1][0] = m[1][2] * m[2][0] - m[1][0] * m[2][2];
    c[1][1] = m[0][0] * m[2][2] - m[0][2] * m[2][0];
    c[1][2] = m[0][2] * m[1][0] - m[0][0] * m[1][2];
    c[2][0] = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    c[2][1] = m[0][1] * m[2][0] - m[0][0] * m[2][1];
    c[2][2] = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    return c * (1.0 / det);
}

// --- orientations -------------------------------------------------------------------------------

struct Level
{
    StructuredBuffer<float> g;
    uint base, w, h;

    // Gradient (magnitude, angle) by central differences, inside the image only.
    float2 gradient(int x, int y)
    {
        if (x < 1 || y < 1 || x >= int(w) - 1 || y >= int(h) - 1) return float2(0.0);
        float gx = 0.5 * (g[base + uint(y) * w + uint(x + 1)] - g[base + uint(y) * w + uint(x - 1)]);
        float gy = 0.5 * (g[base + uint(y + 1) * w + uint(x)] - g[base + uint(y - 1) * w + uint(x)]);
        return float2(sqrt(gx * gx + gy * gy), atan2(gy, gx));
    }
};

// octave: (first level's offset, width, height, unused).
Level levelOf(StructuredBuffer<float> pyramid, uint4 octave, float sigma)
{
    float k = float(S) * log2(sigma / SIGMA0) + 1.0;
    uint nearest = uint(clamp(int(round(k)), 1, int(S)));
    Level level = { pyramid, octave.x + nearest * octave.y * octave.z, octave.y, octave.z };
    return level;
}

// Every keypoint, on the Gaussian level nearest its blur: a 36-bin histogram of
// gradients within 3 x 1.5 sigma, Gaussian weighted, smoothed six times; its peaks above 0.8 of
// the highest, parabola-refined, the strongest MAX_ORIENTATIONS each.
// oriented: (keypoint index, angle).
// With sky cells, keypoints in the sky get none (the exact budget counts only those outside it).
[shader("compute")]
[numthreads(128, 1, 1)]
void orient(uint3 tid: SV_DispatchThreadID, StructuredBuffer<float> pyramid, StructuredBuffer<float4> keypoints,
            StructuredBuffer<uint> levels, StructuredBuffer<uint4> octaves, RWStructuredBuffer<float2> oriented,
            RWStructuredBuffer<uint> counters, RWStructuredBuffer<uint> histogram, RWStructuredBuffer<uint> fine,
            StructuredBuffer<uint> sky, uniform uint2 cells, uniform uint w, uniform uint h, uniform uint capacity,
            uniform uint oriented_capacity)
{
    uint i = tid.y * 65535u * 128u + tid.x;
    if (i >= min(counters[0], capacity)) return;
    float4 kp = keypoints[i];
    if (cells.x != 0u)
    {
        float scale = exp2(float(levels[i] >> 4));
        if (inSky(sky, cells, (kp.x * scale + 0.5) * 0.5, (kp.y * scale + 0.5) * 0.5, w, h)) return;
    }
    Level level = levelOf(pyramid, octaves[levels[i] >> 4], kp.z);
    float sigma_w = 1.5 * kp.z;
    int radius = int(round(3.0 * sigma_w));
    int xi = int(round(kp.x)), yi = int(round(kp.y));
    float hist[BINS];
    for (uint b = 0; b < BINS; b++) hist[b] = 0.0;
    for (int dy = -radius; dy <= radius; dy++)
        for (int dx = -radius; dx <= radius; dx++)
        {
            float rx = float(xi + dx) - kp.x, ry = float(yi + dy) - kp.y;
            float r2 = rx * rx + ry * ry;
            if (r2 > float(radius * radius) + 0.6) continue;
            float2 g = level.gradient(xi + dx, yi + dy);
            if (g.x == 0.0) continue;
            float wt = exp(-r2 / (2.0 * sigma_w * sigma_w));
            float fb = float(BINS) * (g.y + 2.0 * PI) / (2.0 * PI) - 0.5;
            int b0 = int(floor(fb));
            float rb = fb - float(b0);
            hist[uint((b0 + 2 * int(BINS)) % int(BINS))] += (1.0 - rb) * wt * g.x;
            hist[uint((b0 + 1 + 2 * int(BINS)) % int(BINS))] += rb * wt * g.x;
        }
    for (uint iteration = 0; iteration < 6; iteration++)
    {
        float prev = hist[BINS - 1], first_value = hist[0];
        for (uint b = 0; b < BINS; b++)
        {
            float next = b + 1 < BINS ? hist[b + 1] : first_value;
            float here = hist[b];
            hist[b] = (prev + here + next) / 3.0;
            prev = here;
        }
    }
    float peak = 0.0;
    for (uint b = 0; b < BINS; b++) peak = max(peak, hist[b]);
    float best_value[MAX_ORIENTATIONS], best_angle[MAX_ORIENTATIONS];
    for (uint n = 0; n < MAX_ORIENTATIONS; n++) { best_value[n] = -1.0; best_angle[n] = 0.0; }
    for (uint b = 0; b < BINS; b++)
    {
        float here = hist[b], left = hist[(b + BINS - 1) % BINS], right = hist[(b + 1) % BINS];
        if (here < 0.8 * peak || here <= left || here <= right) continue;
        float offset = 0.5 * (left - right) / (left - 2.0 * here + right);
        float angle = 2.0 * PI * (float(b) + 0.5 + offset) / float(BINS);
        if (angle >= 2.0 * PI) angle -= 2.0 * PI;
        for (uint n = 0; n < MAX_ORIENTATIONS; n++)
            if (here > best_value[n])
            {
                for (uint m = MAX_ORIENTATIONS - 1; m > n; m--)
                {
                    best_value[m] = best_value[m - 1];
                    best_angle[m] = best_angle[m - 1];
                }
                best_value[n] = here;
                best_angle[n] = angle;
                break;
            }
    }
    for (uint n = 0; n < MAX_ORIENTATIONS; n++)
    {
        if (best_value[n] < 0.0) break;
        uint slot;
        InterlockedAdd(counters[1], 1u, slot);
        if (slot >= oriented_capacity) return;
        oriented[slot] = float2(asfloat(i), best_angle[n]);
        InterlockedAdd(histogram[levels[i]], 1u);
        InterlockedAdd(fine[fineBin(imageSigma(kp.z, levels[i]))], 1u);
    }
}

// The arguments of an indirect dispatch of `groups` groups, at args[at..at+2].
void groupsOf(RWStructuredBuffer<uint> args, uint at, uint groups)
{
    args[at] = groups;
    args[at + 1] = 1u;
    args[at + 2] = 1u;
}

// After the extrema: orient's dispatch, one thread a keypoint found (args 0..2).
[shader("compute")]
[numthreads(1, 1, 1)]
void launchOrient(StructuredBuffer<uint> counters, RWStructuredBuffer<uint> args, uniform uint capacity)
{
    groupsOf(args, 0u, (min(counters[0], capacity) + 127u) / 128u);
}

// After the orientations, which keypoints to keep: max_features of them, the largest. exact: the
// fine bin from which up they reach max_features (the host takes exactly that many among them, by
// scale and then place); else, as SiftGPU under COLMAP, the finest whole level from which up they
// reach it. cut: (that bin or level, how many from it up). Also choose's dispatch, one thread an
// oriented keypoint (args 3..5).
[shader("compute")]
[numthreads(1, 1, 1)]
void cut(StructuredBuffer<uint> counters, StructuredBuffer<uint> histogram, StructuredBuffer<uint> fine,
         RWStructuredBuffer<uint> cuts, RWStructuredBuffer<uint> args, uniform uint max_features,
         uniform uint exact, uniform uint oriented_capacity)
{
    uint bins = exact != 0u ? FINE_BINS : HISTOGRAM;
    uint total = 0u, at = bins;
    for (uint b = bins; b > 0u; b--)
    {
        uint here = exact != 0u ? fine[b - 1u] : histogram[b - 1u];
        if (here == 0u) continue;
        total += here;
        at = b - 1u;
        if (total >= max_features) break;
    }
    cuts[0] = at;
    cuts[1] = total;
    groupsOf(args, 3u, (min(counters[1], oriented_capacity) + 127u) / 128u);
}

// After choose: describeCooperative's dispatch, a group per SHARED_KEYPOINTS chosen keypoints up to
// capacity, rows of 65535 groups (args 6..8).
[shader("compute")]
[numthreads(1, 1, 1)]
void launchDescribe(StructuredBuffer<uint> counters, RWStructuredBuffer<uint> args, uniform uint capacity)
{
    uint groups = (min(counters[2], capacity) + 3u) / 4u;
    args[6] = min(groups, 65535u);
    args[7] = max((groups + 65534u) / 65535u, 1u);
    args[8] = 1u;
}

// The oriented keypoints from cuts[0] up (fine bins when exact, else levels), in any order, with
// their place in the image: (x, y, sigma, angle) in the image's pixels (its corner at 0, pixel centres
// at 0.5) and level.
[shader("compute")]
[numthreads(128, 1, 1)]
void choose(uint3 tid: SV_DispatchThreadID, StructuredBuffer<float4> keypoints, StructuredBuffer<uint> levels,
            StructuredBuffer<float2> oriented, RWStructuredBuffer<uint> counters, RWStructuredBuffer<uint> chosen,
            RWStructuredBuffer<float4> placed, RWStructuredBuffer<uint> placed_level, StructuredBuffer<uint> cuts,
            uniform uint exact, uniform uint oriented_capacity)
{
    uint j = tid.y * 65535u * 128u + tid.x;
    if (j >= min(counters[1], oriented_capacity)) return;
    uint i = asuint(oriented[j].x);
    uint level = levels[i];
    float4 kp = keypoints[i];
    if ((exact != 0u ? fineBin(imageSigma(kp.z, level)) : level) < cuts[0]) return;
    uint slot;
    InterlockedAdd(counters[2], 1u, slot);
    float scale = exp2(float(level >> 4));
    chosen[slot] = j;
    placed[slot] = float4((kp.x * scale + 0.5) * 0.5, (kp.y * scale + 0.5) * 0.5, kp.z * scale * 0.5, oriented[j].y);
    placed_level[slot] = level;
}

// The descriptors in the host's order: out[r] = descriptors[order[r]].
[shader("compute")]
[numthreads(128, 1, 1)]
void reorder(uint3 tid: SV_DispatchThreadID, StructuredBuffer<uint> descriptors, StructuredBuffer<uint> order,
             RWStructuredBuffer<uint> out, uniform uint count)
{
    uint r = tid.x / 32, word = tid.x % 32;
    if (r >= count) return;
    out[tid.x] = descriptors[order[r] * 32 + word];
}

// --- descriptors --------------------------------------------------------------------------------

// The descriptor of each chosen oriented keypoint, one thread each: the reference that
// describeCooperative, which the extraction runs, is tested against. Gradients within
// sqrt(2) * 3 sigma * (4 + 1) / 2, Gaussian weighted (half the window), spread trilinearly into
// 4 x 4 cells of 8 directions; normalised, clamped at 0.2 and normalised again (VLFeat), then
// COLMAP's L1-root and bytes (min(255, round(512 v))), four to a uint.
[shader("compute")]
[numthreads(64, 1, 1)]
void describe(uint3 tid: SV_DispatchThreadID, StructuredBuffer<float> pyramid, StructuredBuffer<float4> keypoints,
              StructuredBuffer<uint> levels, StructuredBuffer<uint4> octaves, StructuredBuffer<float2> oriented,
              StructuredBuffer<uint> chosen, RWStructuredBuffer<uint> descriptors, StructuredBuffer<uint> counters,
              uniform uint capacity)
{
    uint slot = tid.y * 65535u * 64u + tid.x;
    if (slot >= min(counters[2], capacity)) return;
    float2 o = oriented[chosen[slot]];
    uint i = asuint(o.x);
    float4 kp = keypoints[i];
    float angle = o.y;
    Level level = levelOf(pyramid, octaves[levels[i] >> 4], kp.z);
    float sbp = MAGNIF * kp.z;
    int radius = int(floor(sqrt(2.0) * sbp * float(NBP + 1) * 0.5 + 0.5));
    int xi = int(round(kp.x)), yi = int(round(kp.y));
    float ct = cos(angle), st = sin(angle);
    float wsigma = float(NBP) * 0.5;
    float hist[NBP * NBP * NBO];
    for (uint b = 0; b < NBP * NBP * NBO; b++) hist[b] = 0.0;
    for (int dy = -radius; dy <= radius; dy++)
        for (int dx = -radius; dx <= radius; dx++)
        {
            float rx = float(xi + dx) - kp.x, ry = float(yi + dy) - kp.y;
            float nx = (ct * rx + st * ry) / sbp, ny = (-st * rx + ct * ry) / sbp;
            if (abs(nx) >= float(NBP) * 0.5 + 0.5 || abs(ny) >= float(NBP) * 0.5 + 0.5) continue;
            float2 g = level.gradient(xi + dx, yi + dy);
            if (g.x == 0.0) continue;
            float theta = angle - g.y;  // Angles counter-clockwise with y up, as SiftGPU's.
            theta = theta - 2.0 * PI * floor(theta / (2.0 * PI));
            float nt = float(NBO) * theta / (2.0 * PI);
            float wt = exp(-(nx * nx + ny * ny) / (2.0 * wsigma * wsigma)) * g.x;
            float bx = nx + float(NBP) * 0.5 - 0.5, by = ny + float(NBP) * 0.5 - 0.5;
            int x0 = int(floor(bx)), y0 = int(floor(by)), t0 = int(floor(nt));
            float fx = bx - float(x0), fy = by - float(y0), ft = nt - float(t0);
            for (int ix = 0; ix < 2; ix++)
            {
                int cx = x0 + ix;
                if (cx < 0 || cx >= int(NBP)) continue;
                float wx = ix == 0 ? 1.0 - fx : fx;
                for (int iy = 0; iy < 2; iy++)
                {
                    int cy = y0 + iy;
                    if (cy < 0 || cy >= int(NBP)) continue;
                    float wy = iy == 0 ? 1.0 - fy : fy;
                    for (int it = 0; it < 2; it++)
                    {
                        int ctb = (t0 + it) % int(NBO);
                        float wtt = it == 0 ? 1.0 - ft : ft;
                        hist[uint((cy * int(NBP) + cx) * int(NBO) + ctb)] += wt * wx * wy * wtt;
                    }
                }
            }
        }
    float norm = 0.0;
    for (uint b = 0; b < NBP * NBP * NBO; b++) norm += hist[b] * hist[b];
    norm = sqrt(max(norm, 1e-20));
    float norm2 = 0.0;
    for (uint b = 0; b < NBP * NBP * NBO; b++)
    {
        hist[b] = min(hist[b] / norm, 0.2);
        norm2 += hist[b] * hist[b];
    }
    norm2 = sqrt(max(norm2, 1e-20));
    float l1 = 0.0;
    for (uint b = 0; b < NBP * NBP * NBO; b++)
    {
        hist[b] /= norm2;
        l1 += hist[b];
    }
    l1 = max(l1, 1e-20);
    for (uint word = 0; word < 32; word++)
    {
        uint packed = 0;
        for (uint j = 0; j < 4; j++)
        {
            float v = sqrt(hist[word * 4 + j] / l1);
            packed |= uint(min(255.0, round(512.0 * v))) << (8 * j);
        }
        descriptors[slot * 32 + word] = packed;
    }
}

// describe's descriptors, 16 threads a keypoint: thread c owns cell (c % 4, c / 4) of the 4 x 4 grid
// and its 8 directions. It walks, in describe's order, only the samples whose trilinear spread can
// reach its cell (the pixels around the cell's 2 x 2 bins, turned with the keypoint), and adds their
// share of it as describe does; the others add nothing to its cell. Every bin is the same sum in the
// same order. One thread then normalises the 128 bins with describe's code, in place: recomputed by
// each thread instead, the GPU's compiler rounds some differently, and a byte in a million moves by
// one. The bytes are describe's (tests/test_sift_parity.py).
static const uint SHARED_KEYPOINTS = 4;  // A group of 64 threads.
groupshared float _hist[SHARED_KEYPOINTS][NBP * NBP * NBO];
groupshared float _l1[SHARED_KEYPOINTS];

[shader("compute")]
[numthreads(64, 1, 1)]
void describeCooperative(uint3 gid: SV_GroupID, uint3 lid: SV_GroupThreadID, StructuredBuffer<float> pyramid,
                         StructuredBuffer<float4> keypoints, StructuredBuffer<uint> levels,
                         StructuredBuffer<uint4> octaves, StructuredBuffer<float2> oriented,
                         StructuredBuffer<uint> chosen, RWStructuredBuffer<uint> descriptors,
                         StructuredBuffer<uint> counters, uniform uint capacity)
{
    uint local = lid.x / 16, c = lid.x % 16;
    uint slot = (gid.y * 65535u + gid.x) * SHARED_KEYPOINTS + local;
    bool active = slot < min(counters[2], capacity);
    float h[NBO];
    for (uint t = 0; t < NBO; t++) h[t] = 0.0;
    if (active)
    {
        float2 o = oriented[chosen[slot]];
        uint i = asuint(o.x);
        float4 kp = keypoints[i];
        float angle = o.y;
        Level level = levelOf(pyramid, octaves[levels[i] >> 4], kp.z);
        float sbp = MAGNIF * kp.z;
        int radius = int(floor(sqrt(2.0) * sbp * float(NBP + 1) * 0.5 + 0.5));
        int xi = int(round(kp.x)), yi = int(round(kp.y));
        float ct = cos(angle), st = sin(angle);
        float wsigma = float(NBP) * 0.5;
        int ownX = int(c % NBP), ownY = int(c / NBP);
        // The cell's reach in the turned frame: bx in [ownX - 1, ownX + 1], bx = nx + NBP / 2 - 0.5.
        float nx0 = float(ownX) - 1.0 - float(NBP) * 0.5 + 0.5, nx1 = nx0 + 2.0;
        float ny0 = float(ownY) - 1.0 - float(NBP) * 0.5 + 0.5, ny1 = ny0 + 2.0;
        float lo_x = 1e30, hi_x = -1e30, lo_y = 1e30, hi_y = -1e30;
        for (uint corner = 0; corner < 4; corner++)
        {
            float nx = (corner & 1u) != 0u ? nx1 : nx0, ny = (corner & 2u) != 0u ? ny1 : ny0;
            float rx = sbp * (ct * nx - st * ny), ry = sbp * (st * nx + ct * ny);
            lo_x = min(lo_x, rx); hi_x = max(hi_x, rx);
            lo_y = min(lo_y, ry); hi_y = max(hi_y, ry);
        }
        int dx0 = max(-radius, int(floor(lo_x + kp.x)) - xi - 1), dx1 = min(radius, int(ceil(hi_x + kp.x)) - xi + 1);
        int dy0 = max(-radius, int(floor(lo_y + kp.y)) - yi - 1), dy1 = min(radius, int(ceil(hi_y + kp.y)) - yi + 1);
        for (int dy = dy0; dy <= dy1; dy++)
            for (int dx = dx0; dx <= dx1; dx++)
            {
                float rx = float(xi + dx) - kp.x, ry = float(yi + dy) - kp.y;
                float nx = (ct * rx + st * ry) / sbp, ny = (-st * rx + ct * ry) / sbp;
                if (abs(nx) >= float(NBP) * 0.5 + 0.5 || abs(ny) >= float(NBP) * 0.5 + 0.5) continue;
                float bx = nx + float(NBP) * 0.5 - 0.5, by = ny + float(NBP) * 0.5 - 0.5;
                int x0 = int(floor(bx)), y0 = int(floor(by));
                if (ownX < x0 || ownX > x0 + 1 || ownY < y0 || ownY > y0 + 1) continue;
                float2 g = level.gradient(xi + dx, yi + dy);
                if (g.x == 0.0) continue;
                float theta = angle - g.y;  // Angles counter-clockwise with y up, as SiftGPU's.
                theta = theta - 2.0 * PI * floor(theta / (2.0 * PI));
                float nt = float(NBO) * theta / (2.0 * PI);
                float wt = exp(-(nx * nx + ny * ny) / (2.0 * wsigma * wsigma)) * g.x;
                int t0 = int(floor(nt));
                float fx = bx - float(x0), fy = by - float(y0), ft = nt - float(t0);
                float wx = ownX == x0 ? 1.0 - fx : fx;
                float wy = ownY == y0 ? 1.0 - fy : fy;
                for (int it = 0; it < 2; it++)
                {
                    int ctb = (t0 + it) % int(NBO);
                    float wtt = it == 0 ? 1.0 - ft : ft;
                    h[uint(ctb)] += wt * wx * wy * wtt;
                }
            }
    }
    for (uint t = 0; t < NBO; t++) _hist[local][c * NBO + t] = h[t];
    GroupMemoryBarrierWithGroupSync();
    if (active && c == 0)  // describe's normalisation, step by step, in place.
    {
        float norm = 0.0;
        for (uint b = 0; b < NBP * NBP * NBO; b++) norm += _hist[local][b] * _hist[local][b];
        norm = sqrt(max(norm, 1e-20));
        float norm2 = 0.0;
        for (uint b = 0; b < NBP * NBP * NBO; b++)
        {
            _hist[local][b] = min(_hist[local][b] / norm, 0.2);
            norm2 += _hist[local][b] * _hist[local][b];
        }
        norm2 = sqrt(max(norm2, 1e-20));
        float l1 = 0.0;
        for (uint b = 0; b < NBP * NBP * NBO; b++)
        {
            _hist[local][b] /= norm2;
            l1 += _hist[local][b];
        }
        _l1[local] = max(l1, 1e-20);
    }
    GroupMemoryBarrierWithGroupSync();
    if (!active) return;
    float l1 = _l1[local];
    for (uint word = 2 * c; word < 2 * c + 2; word++)
    {
        uint packed = 0;
        for (uint j = 0; j < 4; j++)
        {
            float v = sqrt(_hist[local][word * 4 + j] / l1);
            packed |= uint(min(255.0, round(512.0 * v))) << (8 * j);
        }
        descriptors[slot * 32 + word] = packed;
    }
}
