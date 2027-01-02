// Every step starts from the same storage layout. Only live edges have
// successor features. Legal slots are packed in the observation's order.
// Header is mirrored by #[repr(C)] in cuda.rs.
struct Header {
    unsigned input, width, output, n, m, legal, data, meta, dual, sync;
};

__device__ unsigned thread() {
    return blockIdx.x * blockDim.x + threadIdx.x;
}

// [current, live target, optional live online] in a single projection.
extern "C" __global__ void project(
    const Header *steps, const unsigned *step, const float *data,
    const float *online, const float *target, float *hidden
) {
    const Header s = steps[*step];
    unsigned i = thread();
    if (i >= (s.n + (1 + s.dual) * s.m) * s.width) return;
    unsigned row = i / s.width;
    unsigned col = i % s.width;
    const float *weights = row >= s.n && row < s.n + s.m ? target : online;
    if (row >= s.n + s.m) row -= s.m;
    const float *x = data + s.data + 3 + 2 * s.n + row * s.input;
    float sum = 0.f;
    for (unsigned j = 0; j < s.input; ++j)
        sum = fmaf(x[j], weights[j * s.width + col], sum);
    sum += weights[s.input * s.width + col];
    hidden[i] = relu_value(sum);
}

// One eight-lane group per requested coordinate. The grouping and tail
// follow the CPU dot product, including its separate multiply and add.
extern "C" __global__ void readout(
    const Header *steps, const unsigned *step, const unsigned *meta,
    const float *online, const float *target, const float *hidden, float *scores
) {
    const Header s = steps[*step];
    unsigned q = thread() / 8;
    unsigned lane = threadIdx.x & 7;
    unsigned mask = __ballot_sync(0xffffffff, q < s.n + (1 + s.dual) * s.legal);
    if (q >= s.n + (1 + s.dual) * s.legal) return;
    const unsigned *slots = meta + s.meta;
    unsigned row = q, action;
    const float *weights = online;
    if (q < s.n) {
        action = slots[q];
    } else {
        bool select = q >= s.n + s.legal;
        if (!select) weights = target;
        unsigned id = q - s.n - (select ? s.legal : 0);
        const unsigned *legal = slots + 2 * s.n + 1;
        action = legal[id];
        row = s.n + (select ? s.m : 0) + legal[s.legal + id];
    }
    const float *v = hidden + row * s.width;
    const float *w = weights + (s.input + 1 + action) * s.width;
    const unsigned end = s.width & ~7u;
    float total = 0.f;
    for (unsigned j = lane; j < end; j += 8)
        total = __fadd_rn(total, __fmul_rn(v[j], w[j]));
    // Match the CPU reduction tree, including cancellation near a tie.
    total += __shfl_down_sync(mask, total, 4, 8);
    total += __shfl_down_sync(mask, total, 1, 8);
    total += __shfl_down_sync(mask, total, 2, 8);
    if (lane == 0) {
        for (unsigned j = end; j < s.width; ++j)
            total = __fadd_rn(total, __fmul_rn(v[j], w[j]));
        scores[q] = total + weights[(s.input + 1 + s.output) * s.width + action];
    }
}

// One block produces all clipped derivatives and the mean Huber loss.
// The two value columns share order. A strict comparison preserves the
// first maximum, including signed zero. Empty supports are closed edges.
extern "C" __global__ void objective(
    const Header *steps, const unsigned *step, const float *data, const unsigned *meta,
    const float *scores, float *slopes, float *losses
) {
    const Header s = steps[*step];
    const float *base = data + s.data + 3;
    const unsigned *offsets = meta + s.meta + s.n;
    const float *critic = scores + s.n;
    const float *selector = critic + s.dual * s.legal;
    float total = 0.f;
    float scale = 1.f / float(s.n);
    for (unsigned i = threadIdx.x; i < s.n; i += blockDim.x) {
        unsigned first = offsets[i], end = offsets[i + 1];
        float y = base[i];
        if (first < end) {
            unsigned best = first;
            for (unsigned j = first; j < end; ++j) {
                if (!isfinite(selector[j]) || !isfinite(critic[j]))
                    total = __int_as_float(0x7fc00000);
                if (selector[j] > selector[best]) best = j;
            }
            y = __fadd_rn(y, __fmul_rn(base[s.n + i], critic[best]));
        }
        float diff = scores[i] - y;
        float slope = fminf(1.f, fmaxf(-1.f, diff));
        slopes[i] = slope * scale;
        total += slope * (diff - .5f * slope);
    }
    __shared__ float partial[32];
    float warp = sum_warp(total);
    if (!(threadIdx.x & 31)) partial[threadIdx.x / 32] = warp;
    __syncthreads();
    if (threadIdx.x < 32) {
        float loss = sum_warp(threadIdx.x < blockDim.x / 32 ? partial[threadIdx.x] : 0.f);
        if (threadIdx.x == 0) losses[*step] = loss * scale;
    }
}

extern "C" __global__ void backward(
    const Header *steps, const unsigned *step, const unsigned *meta, const float *online,
    const float *hidden, const float *slopes, float *back
) {
    const Header s = steps[*step];
    unsigned i = thread();
    if (i >= s.n * s.width) return;
    unsigned row = i / s.width;
    unsigned a = meta[s.meta + row];
    float w = online[(s.input + 1 + a) * s.width + i % s.width];
    back[i] = relu_gate(hidden[i], slopes[row] * w);
}

// All derivatives now depend only on frozen activations. One thread
// reduces a coordinate in replay order and commits its Adam moments.
// No atomic gradient accumulation or intermediate parameter copy.
extern "C" __global__ void descend(
    const Header *steps, const unsigned *step, const float *data, const unsigned *meta,
    const float *hidden, const float *slopes, const float *back, float *online,
    float *target, float *first, float *second, float *losses
) {
    const Header s = steps[*step];
    unsigned i = thread();
    const unsigned head = (s.input + 1) * s.width;
    const unsigned bias = head + s.output * s.width;
    if (i >= bias + s.output) return;
    float g = 0.f;
    if (i < head) {
        const float *x = data + s.data + 3 + 2 * s.n;
        unsigned j = i / s.width, k = i % s.width;
        for (unsigned row = 0; row < s.n; ++row) {
            float value = j == s.input ? 1.f : x[row * s.input + j];
            g = fmaf(value, back[row * s.width + k], g);
        }
    } else {
        unsigned a = i < bias ? (i - head) / s.width : i - bias;
        unsigned k = (i - head) % s.width;
        for (unsigned row = 0; row < s.n; ++row) {
            if (meta[s.meta + row] == a) {
                float value = i < bias ? hidden[row * s.width + k] : 1.f;
                g = __fadd_rn(g, __fmul_rn(value, slopes[row]));
            }
        }
    }
    float value = adam_update(online[i], g, first, second, i, data, s.data);
    if (!isfinite(value)) atomicExch(losses + *step, __int_as_float(0x7fc00000));
    online[i] = value;
    if (s.sync) target[i] = value;
}

extern "C" __global__ void advance(unsigned *step) {
    ++*step;
}
