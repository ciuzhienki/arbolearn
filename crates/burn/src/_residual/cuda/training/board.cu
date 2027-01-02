// NHWC 8 x 8 hidden stage. A warp owns four adjacent rows. Each lane
// accumulates four channels of one column, using all input channels in
// filter order. Reverse correlation reuses the same weights.
template<bool Reverse>
__device__ __forceinline__ void board16(const float4 *x, const float4 *weights,
                                        const float4 *residual, float4 *y, float scale) {
    constexpr int Boards = 2, H = 4;
    constexpr int Threads = 128;
    // A 10 by 10 tile with a shared zero column needs 91 entries.
    // The stride and the extra filter word stagger the bank indices.
    constexpr int Span = 98;
    __shared__ float4 features[Boards][4][Span];
    // Padding separates output channel groups in the shared banks.
    __shared__ float4 filter[4][145];
    const int lane = threadIdx.x;
    const int first = blockIdx.x * Boards;

    // The last zero of a padded row is also the first of the next.
    #pragma unroll
    for (int i = lane; i < Boards * 92 * 4; i += Threads) {
        int b = i / (92 * 4);
        int k = (i / 4) % 92;
        int u = k / 9 - 1, v = k % 9 - 1;
        float4 a = {};
        if (unsigned(u) < 8 && unsigned(v) < 8)
            a = x[(((first + b) * 8 + u) * 8 + v) * 4 + i % 4];
        features[b][i % 4][k] = a;
    }
    #pragma unroll
    for (int i = lane; i < 16 * 9 * 4; i += Threads)
        filter[i / 144][i % 144] = weights[i];
    __syncthreads();
    const int board = lane / (Threads / Boards);
    const int row = lane / 32 * H % 8;
    const int col = (lane / 4) % 8;
    const int g = lane % 4;
    float4 accum[H] = {};
    constexpr int Unroll = BOARD_UNROLL;
    #pragma unroll Unroll
    for (int i = 0; i < 36; ++i) {
        const int tap = i / 4;
        const int ch = i % 4;
        float4 f[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            f[j] = Reverse ? filter[ch][36*j + 4*(8-tap) + g] : filter[g][36*j + i];
        #pragma unroll
        for (int z = 0; z < H; ++z) {
            const int pos = (row + z + tap / 3)*9 + col + tap % 3;
            const float4 a = features[board][ch][pos];
            float4 t = accum[z];
            if (Reverse) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float v = j == 0 ? a.x : j == 1 ? a.y : j == 2 ? a.z : a.w;
                    t.x = fmaf(v, f[j].x, t.x);
                    t.y = fmaf(v, f[j].y, t.y);
                    t.z = fmaf(v, f[j].z, t.z);
                    t.w = fmaf(v, f[j].w, t.w);
                }
            } else {
                t.x = fmaf(a.w, f[0].w, fmaf(a.z, f[0].z, fmaf(a.y, f[0].y, fmaf(a.x, f[0].x, t.x))));
                t.y = fmaf(a.w, f[1].w, fmaf(a.z, f[1].z, fmaf(a.y, f[1].y, fmaf(a.x, f[1].x, t.y))));
                t.z = fmaf(a.w, f[2].w, fmaf(a.z, f[2].z, fmaf(a.y, f[2].y, fmaf(a.x, f[2].x, t.z))));
                t.w = fmaf(a.w, f[3].w, fmaf(a.z, f[3].z, fmaf(a.y, f[3].y, fmaf(a.x, f[3].x, t.w))));
            }
            accum[z] = t;
        }
    }
    #pragma unroll
    for (int z = 0; z < H; ++z) {
        const int idx = (((first + board) * 8 + row + z) * 8 + col) * 4 + g;
        float4 t = accum[z];
        if (Reverse) {
            t.x *= scale;
            t.y *= scale;
            t.z *= scale;
            t.w *= scale;
        } else {
            // The second convolution in a block adds half its output.
            const unsigned skip = scale == RESIDUAL_SCALE;
            float4 a = {};
            if (skip) a = residual[idx];
            t.x = unit<false>(t.x, 0.f, a.x, skip);
            t.y = unit<false>(t.y, 0.f, a.y, skip);
            t.z = unit<false>(t.z, 0.f, a.z, skip);
            t.w = unit<false>(t.w, 0.f, a.w, skip);
        }
        y[idx] = t;
    }
}

extern "C" __global__ void board_hidden(const float4 *x, const float4 *w, const float4 *skip,
                                         float4 *y, float scale) {
    board16<false>(x, w, skip, y, scale);
}

extern "C" __global__ void board_reverse(const float4 *dy, const float4 *w, const float4 *unused,
                                          float4 *dx, float scale) {
    board16<true>(dy, w, unused, dx, scale);
}
