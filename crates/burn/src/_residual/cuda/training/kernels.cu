// Scalar operations between cuDNN convolutions and cuBLAS products. All training rows are validated before upload. The last three floats of each batch hold the Adam correction, scaled epsilon and learning rate.
extern "C" __global__ void load_batch(const float *data, const unsigned *step, float *x, unsigned len, unsigned stride, unsigned steps) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < len && step[0] < steps) x[i] = data[step[0] * stride + i];
}

// In reverse, the activation can be overwritten after testing its sign.
// Preserve the scalar ReLU on signed zeros and non-finite inputs.
template<bool Backward>
__device__ __forceinline__ float unit(float y, float dx, float extra, unsigned skip) {
    if (Backward) {
        float d = skip ? dx + extra : dx;
        return relu_gate(y, d);
    }
    float z = skip ? extra + RESIDUAL_SCALE * y : y;
    return relu_value(z);
}

// Each array starts at the base of a device allocation. Vector loads
// cover complete groups only. The last thread owns any scalar tail.
template<bool Backward>
__device__ __forceinline__ void pointwise(float *__restrict__ y, const float *dx,
                                         const float *extra, unsigned len, unsigned skip) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < len / 4) {
        float4 *out = reinterpret_cast<float4 *>(y);
        float4 a = out[i], b = {}, c = {};
        if (Backward) b = reinterpret_cast<const float4 *>(dx)[i];
        if (skip) c = reinterpret_cast<const float4 *>(extra)[i];
        out[i] = {unit<Backward>(a.x, b.x, c.x, skip), unit<Backward>(a.y, b.y, c.y, skip),
                  unit<Backward>(a.z, b.z, c.z, skip), unit<Backward>(a.w, b.w, c.w, skip)};
    } else if (i == len / 4) {
        for (unsigned j = i * 4; j < len; ++j)
            y[j] = unit<Backward>(y[j], Backward ? dx[j] : 0.f, skip ? extra[j] : 0.f, skip);
    }
}

extern "C" __global__ void residual(float *x, const float *extra, unsigned len, unsigned skip) {
    pointwise<false>(x, nullptr, extra, len, skip);
}

extern "C" __global__ void gate(float *y, const float *dx, const float *extra, unsigned len, unsigned skip) {
    pointwise<true>(y, dx, extra, len, skip);
}

// One warp per policy row. The matching value prediction can use the same input or a separate row. The output matrix becomes its own gradient.
extern "C" __global__ void objective(
    const float *data, const unsigned *step, float *out, float *losses,
    unsigned stride, unsigned inputs, unsigned steps, unsigned n,
    unsigned actions, unsigned players, unsigned paired
) {
    unsigned i = blockIdx.x;
    unsigned lane = threadIdx.x;
    if (step[0] >= steps) return;
    unsigned width = actions + players;
    const float *target = data + step[0] * stride + inputs + i * width;
    float *z = out + i * width;
    float *v = z + paired * n * width;
    float peak = -3.402823466e38f;
    for (unsigned j = lane; j < actions; j += 32) {
        // A masked logit can still make the exported policy unusable. Reject the whole active policy row as on CPU.
        if (!isfinite(z[j])) peak = __int_as_float(0x7f800000);
        else if (target[j] >= 0.f) peak = fmaxf(peak, z[j]);
    }
    for (int k = 16; k; k /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, k));
    float total = 0.f, mass = 0.f, dot = 0.f;
    for (unsigned j = lane; j < actions; j += 32) {
        float score = z[j] - peak;
        float p = target[j];
        float weight = p >= 0.f ? expf(score) : 0.f;
        total += weight;
        if (p > 0.f) {
            mass += p;
            dot += p * score;
        }
        z[j] = weight;
        if (paired) v[j] = 0.f;
    }
    total = sum_warp(total);
    mass = sum_warp(mass);
    dot = sum_warp(dot);
    float norm = 1.f / float(n);
    for (unsigned j = lane; j < actions; j += 32) {
        float p = target[j];
        z[j] = p < 0.f ? 0.f : norm * (z[j] * (mass / total) - p);
    }
    float mse = 0.f;
    // Optional roots follow all ordinary targets. The mixture weight
    // precedes the three optimizer scalars, so it can change per step.
    const float *roots = data + step[0] * stride + inputs + n * width;
    bool mixed = stride - inputs - n * width > 3;
    float w = mixed ? roots[n * players] : 0.f;
    for (unsigned j = actions + lane; j < width; j += 32) {
        float y = isfinite(v[j]) ? tanhf(v[j]) : __int_as_float(0x7fc00000);
        float d = y - target[j];
        float scale = 2.f * norm / float(players);
        if (w > 0.f) {
            float root = isfinite(z[j]) ? tanhf(z[j]) : __int_as_float(0x7fc00000);
            float delta = root - roots[i * players + (j - actions)];
            mse += w * (delta * delta) + (1.f - w) * (d * d);
            z[j] = (scale * w) * delta * (1.f - root * root);
            v[j] = (scale * (1.f - w)) * d * (1.f - y * y);
        } else {
            mse += d * d;
            v[j] = scale * d * (1.f - y * y);
            if (paired) z[j] = 0.f;
        }
    }
    mse = sum_warp(mse);
    if (!lane) losses[step[0] * n + i] = norm * (mass * logf(total) - dot + mse / float(players));
}

// Head weights have a contiguous output axis in both activation layouts.
// For a tied group the first representative identifies the whole orbit.
// Convolutions and the default schedule always receive a zero coefficient.
__device__ __forceinline__ float decay_policy(
    float next, float old, unsigned index, unsigned actions, unsigned outputs,
    float rate, float decay
) {
    if (decay > 0.f && index % outputs < actions)
        next -= (rate * decay) * old;
    return next;
}

extern "C" __global__ void update(
    const float *data, const unsigned *step, float *weights, const float *grad,
    float *first, float *second, unsigned len, unsigned stride, unsigned steps,
    unsigned actions, unsigned outputs, float decay
) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len || step[0] >= steps) return;
    unsigned base = (step[0] + 1) * stride - 3;
    float old = weights[i];
    float value = adam_update(old, grad[i], first, second, i, data, base);
    weights[i] = decay_policy(value, old, i, actions, outputs, data[base + 2], decay);
}

// One thread owns every occurrence of one independent coefficient. The
// eight columns partition the parameter buffer, including the identity.
extern "C" __global__ void replicate(
    float *weights, const unsigned *offsets, unsigned count
) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float value = weights[offsets[i]];
    #pragma unroll
    for (unsigned view = 1; view < 8; ++view)
        weights[offsets[view * count + i]] = value;
}

extern "C" __global__ void update_square(
    const float *data, const unsigned *step, float *weights, const float *grad,
    float *first, float *second, unsigned count, unsigned stride, unsigned steps,
    unsigned actions, unsigned outputs, float decay, const unsigned *offsets
) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count || step[0] >= steps) return;
    unsigned base = (step[0] + 1) * stride - 3;
    float g = 0.f;
    unsigned index[8];
    #pragma unroll
    for (unsigned view = 0; view < 8; ++view) {
        index[view] = offsets[view * count + i];
        g += grad[index[view]];
    }
    float old = weights[index[0]];
    float value = adam_update(old, g, first, second, i, data, base);
    value = decay_policy(value, old, index[0], actions, outputs, data[base + 2], decay);
    #pragma unroll
    for (unsigned view = 0; view < 8; ++view)
        weights[index[view]] = value;
}

extern "C" __global__ void advance(unsigned *step) {
    step[0] += 1;
}

// Only invoked after a selected optimizer update. The accumulator
// has the same packed order as each parameter array. Do not modify
// the training weights until the final export after the last step.
extern "C" __global__ void sample_weights(
    float *weights, double *sum, unsigned long long offset,
    unsigned len, unsigned first, unsigned divisor
) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) return;
    double value = (double)weights[i];
    if (!first) value += sum[offset + i];
    if (divisor) weights[i] = (float)(value / (double)divisor);
    else sum[offset + i] = value;
}

// One flag covers all weight buffers. A model can stay on the device
// for inference even when the final update never enters another loss.
extern "C" __global__ void validate_fit(const float *x, unsigned *invalid, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && !isfinite(x[i])) atomicExch(invalid, 1u);
}
