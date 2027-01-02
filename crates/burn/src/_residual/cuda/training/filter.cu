// All device allocations start aligned. A channel row and its tiles are
// integral multiples of the respective pack width, including the stem.
template<int N> struct alignas(4 * N) Pack { float x[N]; };

// Each block owns a filter tap and an output channel range. For a wide
// hidden layer accumulate the same boards as one lane of merge would,
// b, b + 8, ... . The spatial dot still starts from zero on every board.
template<int C, int V, int W, int S>
__device__ void tile(const Pack<V> *x, const Pack<W> *dy, Pack<V> *part) {
    const int dx = int(blockIdx.x) % 3 - 1;
    const int dy0 = int(blockIdx.x) / 3 - 1;
    const int i = threadIdx.x;
    const int o = blockIdx.z * blockDim.y + threadIdx.y;
    Pack<V> sum[W] = {};
    #pragma unroll 1
    for (int board = blockIdx.y; board < BOARDS; board += S) {
        const int p = board * ROWS * COLS;
        Pack<V> dot[W] = {};
        for (int r = dy0 < 0; r < ROWS - (dy0 > 0); ++r) {
            #pragma unroll
            for (int s = 0; s < COLS; ++s) {
                if (unsigned(s + dx) < COLS) {
                    auto a = x[(p + (r + dy0) * COLS + s + dx) * (C / V) + i];
                    auto b = dy[(p + r * COLS + s) * (WIDTH / W) + o];
                    #pragma unroll
                    for (int j = 0; j < W; ++j) {
                        #pragma unroll
                        for (int k = 0; k < V; ++k)
                            dot[j].x[k] = fmaf(a.x[k], b.x[j], dot[j].x[k]);
                    }
                }
            }
        }
        #pragma unroll
        for (int j = 0; j < W; ++j) {
            #pragma unroll
            for (int k = 0; k < V; ++k)
                sum[j].x[k] += dot[j].x[k];
        }
    }
    #pragma unroll
    for (int j = 0; j < W; ++j) {
        unsigned base = ((blockIdx.y * WIDTH + o * W + j) * 9 + blockIdx.x) * (C / V);
        part[base + i] = sum[j];
    }
}

extern "C" __global__ void stem(const Pack<SV> *x, const Pack<1> *dy, Pack<SV> *part) {
    tile<CHANNELS, SV, 1, BOARDS>(x, dy, part);
}

extern "C" __global__ void hidden(const Pack<HV> *x, const Pack<HW> *dy, Pack<HV> *part) {
    tile<WIDTH, HV, HW, STRIPES>(x, dy, part);
}

// Each stripe already contains one lane sum, so the second stage needs
// no shared memory or communication between threads.
extern "C" __global__ void finish(const float *part, float *dw, unsigned len, float scale) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < len) {
        float sum = 0.f;
        #pragma unroll
        for (int b = 0; b < 8; ++b)
            sum += part[b * len + i];
        dw[i] = scale * sum;
    }
}

// Keep the reduction order independent of how the blocks were scheduled.
extern "C" __global__ void merge(const float *part, float *dw, unsigned len, float scale) {
    __shared__ float shared[8][32];
    unsigned i = blockIdx.x * 32 + threadIdx.x;
    float sum = 0.f;
    if (i < len) {
        #pragma unroll
        for (int b = threadIdx.y; b < BOARDS; b += 8)
            sum += part[b * len + i];
    }
    shared[threadIdx.y][threadIdx.x] = sum;
    __syncthreads();
    if (!threadIdx.y && i < len) {
        #pragma unroll
        for (int b = 1; b < 8; ++b)
            sum += shared[b][threadIdx.x];
        dw[i] = scale * sum;
    }
}
