// Shared float32 reductions and Adam for the CUDA learners.
// The three coefficients are correction, epsilon, and learning rate.
__device__ float sum_warp(float x) {
    for (int i = 16; i; i /= 2) x += __shfl_xor_sync(0xffffffff, x, i);
    return x;
}

__device__ __forceinline__ float adam_update(
    float weight, float g, float *first, float *second, unsigned i,
    const float *data, unsigned base
) {
    float m = first[i] * ADAM_BETA1 + (1.f - ADAM_BETA1) * g;
    float v = second[i] * ADAM_BETA2 + (1.f - ADAM_BETA2) * (g * g);
    first[i] = m;
    second[i] = v;
    float correction = data[base];
    float eps = data[base + 1];
    float rate = data[base + 2];
    return isfinite(v) ? weight - rate * ((m * correction) / (sqrtf(v) + eps)) : __int_as_float(0x7fc00000);
}
