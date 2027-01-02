// Float32 ReLU and its derivative, shared by both NVRTC training plans.
__device__ __forceinline__ float relu_gate(float y, float upstream) {
    return y <= 0.f ? 0.f : upstream;
}

__device__ __forceinline__ float relu_value(float x) {
    return relu_gate(x, x);
}
