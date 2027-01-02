// Winograd F(2 x 2, 3 x 3), adjacent spatial cells in NCHW order.
// A block loads a whole board. Each warp then owns one transformed
// coordinate and multiplies a 16 x 32 patch matrix by a 32 x 32 filter.
// The output transform and activation reuse the patch buffer.
struct TileLine { float v[4]; };

__device__ __forceinline__ TileLine tile_image(float a, float b, float c, float d) {
    return {{a - c, b + c, c - b, b - d}};
}

__device__ __forceinline__ TileLine tile_kernel(float a, float b, float c) {
    return {{a, 0.5f * ((a + c) + b), 0.5f * ((a + c) - b), c}};
}

__device__ __forceinline__ float2 tile_pixels(float a, float b, float c, float d) {
    return make_float2((a + b) + c, (b - c) - d);
}

// Each input/output channel pair has a distinct slot. The adjoint
// swaps the channels and reverses the two spatial coordinates.
extern "C" __global__ void tile_filters(const float *w, float *out, unsigned reverse) {
    const int slot = blockIdx.x * blockDim.x + threadIdx.x;
    const int base = 9 * (reverse ? slot : (slot % 32) * 32 + slot / 32);
    TileLine col[3];
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int k = base + (reverse ? 8 - j : j);
        const int step = reverse ? -3 : 3;
        col[j] = tile_kernel(w[k], w[k + step], w[k + 2 * step]);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        TileLine row = tile_kernel(col[0].v[i], col[1].v[i], col[2].v[i]);
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            out[(4 * i + j) * 1024 + slot] = row.v[j];
    }
}

__device__ __forceinline__ TileLine tile_row(const float *x, int row, int left) {
    if (unsigned(row) >= 8) return {};
    x += row * 8;
    return tile_image(left == 0 ? 0.f : x[left - 1], x[left], x[left + 1],
                      left == 6 ? 0.f : x[left + 2]);
}

template<bool Reverse>
__device__ __forceinline__ void tile_grid(const float *x, const float *w, const float *extra,
                                           float *y, float scale) {
    __shared__ float data[16][512];
    const int i = threadIdx.x;
    const int channel = i / 16;
    const int top = i % 16 / 4 * 2;
    const int left = i % 4 * 2;
    const int base = (blockIdx.x * 32 + channel) * 64;
    TileLine rows[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        rows[j] = tile_row(x + base, top + j - 1, left);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        TileLine col = tile_image(rows[0].v[j], rows[1].v[j], rows[2].v[j], rows[3].v[j]);
        #pragma unroll
        for (int k = 0; k < 4; ++k)
            data[4 * k + j][i] = col.v[k];
    }
    __syncthreads();

    // A lane holds sixteen partial sums. Broadcast each weight to all
    // the lanes that own different groups of tiles of the same channel.
    constexpr int Tiles = Reverse ? 4 : 8;
    constexpr int Channels = 16 / Tiles;
    const int start = i % (16 / Tiles) * Tiles;
    const int first = i % 32 / (16 / Tiles) * Channels;
    float *v = data[i / 32];
    w += i / 32 * 1024;
    float sum[Channels][Tiles] = {};
    #pragma unroll 4
    for (int k = 0; k < 32; ++k) {
        float a[Tiles], f[Channels];
        #pragma unroll
        for (int j = 0; j < Tiles; ++j) a[j] = v[16 * k + start + j];
        #pragma unroll
        for (int h = 0; h < Channels; ++h) f[h] = w[32 * k + first + h];
        #pragma unroll
        for (int h = 0; h < Channels; ++h) {
            #pragma unroll
            for (int j = 0; j < Tiles; ++j)
                sum[h][j] = fmaf(a[j], f[h], sum[h][j]);
        }
    }
    // No other warp reads this coordinate until the block barrier.
    __syncwarp();
    #pragma unroll
    for (int h = 0; h < Channels; ++h) {
        #pragma unroll
        for (int j = 0; j < Tiles; ++j)
            v[16 * (first + h) + start + j] = sum[h][j];
    }
    __syncthreads();

    float2 t[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int c = 4 * j;
        t[j] = tile_pixels(data[c][i], data[c+1][i], data[c+2][i], data[c+3][i]);
    }
    const float2 a = tile_pixels(t[0].x, t[1].x, t[2].x, t[3].x);
    const float2 b = tile_pixels(t[0].y, t[1].y, t[2].y, t[3].y);
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int p = base + (top + j) * 8 + left;
        float2 z = j == 0 ? make_float2(a.x, b.x) : make_float2(a.y, b.y);
        if (Reverse) {
            z.x *= scale;
            z.y *= scale;
        } else {
            const unsigned skip = scale == RESIDUAL_SCALE;
            float2 e = {};
            if (skip) e = *reinterpret_cast<const float2 *>(extra + p);
            z.x = unit<false>(z.x, 0.f, e.x, skip);
            z.y = unit<false>(z.y, 0.f, e.y, skip);
        }
        *reinterpret_cast<float2 *>(y + p) = z;
    }
}

extern "C" __global__ __launch_bounds__(512)
void tile_hidden(const float *x, const float *w, const float *skip, float *y, float scale) {
    tile_grid<false>(x, w, skip, y, scale);
}

extern "C" __global__ __launch_bounds__(512)
void tile_reverse(const float *x, const float *w, const float *unused, float *y, float scale) {
    tile_grid<true>(x, w, unused, y, scale);
}
