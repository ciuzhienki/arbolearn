// NCHW 8 by 8 stem. A block owns one output plane, one input
// plane and one filter row. Each pair of threads reads a full image
// row. Only the two inner horizontal neighbors cross the pair.
extern "C" __global__ void row_grad(const float4 *x, const float4 *dy, float *dw) {
    constexpr int Threads = ROW_THREADS;
    constexpr int Boards = ROW_BOARDS;
    const int out = blockIdx.x;
    const int in = blockIdx.y;
    const int tap = blockIdx.z;
    const int i = threadIdx.x;
    const int group = i & 15;
    const int adj = group + (tap - 1) * 2;
    float a = 0.f, b = 0.f, c = 0.f;
    #pragma unroll
    for (int n = i / 16; n < Boards; n += Threads / 16) {
        float4 f = {};
        if (unsigned(adj) < 16)
            f = x[(n * int(gridDim.y) + in) * 16 + adj];
        const float4 g = dy[(n * int(gridDim.x) + out) * 16 + group];
        const float left = __shfl_xor_sync(0xffffffff, f.w, 1);
        const float right = __shfl_xor_sync(0xffffffff, f.x, 1);
        a = fmaf(g.x, i & 1 ? left : 0.f, a);
        b = fmaf(g.x, f.x, b);
        c = fmaf(g.x, f.y, c);
        a = fmaf(g.y, f.x, a);
        b = fmaf(g.y, f.y, b);
        c = fmaf(g.y, f.z, c);
        a = fmaf(g.z, f.y, a);
        b = fmaf(g.z, f.z, b);
        c = fmaf(g.z, f.w, c);
        a = fmaf(g.w, f.z, a);
        b = fmaf(g.w, f.w, b);
        c = fmaf(g.w, i & 1 ? 0.f : right, c);
    }
    // The reduction order is fixed, including on repeated graph launches.
    // The first warp reduces all three groups of warp sums.
    constexpr int warps = Threads / 32;
    static_assert(3 * warps <= 32 && Threads % 32 == 0, "invalid block");
    __shared__ float s[3][warps];
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        a += __shfl_down_sync(0xffffffff, a, d);
        b += __shfl_down_sync(0xffffffff, b, d);
        c += __shfl_down_sync(0xffffffff, c, d);
    }
    if (!(i & 31)) {
        s[0][i / 32] = a;
        s[1][i / 32] = b;
        s[2][i / 32] = c;
    }
    __syncthreads();
    if (i < 32) {
        float total = i < 3 * warps ? s[i / warps][i % warps] : 0.f;
        #pragma unroll
        for (int d = warps / 2; d > 0; d >>= 1)
            total += __shfl_down_sync(0xffffffff, total, d);
        if (i < 3 * warps && i % warps == 0)
            dw[(out * int(gridDim.y) + in) * 9 + tap * 3 + i / warps] = total;
    }
}
