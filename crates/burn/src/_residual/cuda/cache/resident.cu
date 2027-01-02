// CubeCL and cuDNN share the CUDA primary context. Both arrays at
// the boundary have stable addresses for the lifetime of the batch.
extern "C" __global__ void import_observations(
    const float *src, float *features, unsigned length,
    unsigned pixels, unsigned channels, unsigned nchw) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= length) return;
    unsigned j = i;
    if (nchw) {
        unsigned width = pixels * channels;
        unsigned base = (i / width) * width;
        j = base + ((i - base) % pixels) * channels + (i - base) / pixels;
    }
    features[i] = src[j];
}

// One warp owns each row. Poison the entire output on a non-finite
// feature or raw score, including logits hidden by the legal mask.
extern "C" __global__ void export_predictions(
    const float *features, const float *scores, float *dst,
    unsigned rows, unsigned inputs, unsigned width, unsigned actions) {
    unsigned row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= rows) return;
    unsigned lane = threadIdx.x % 32;
    bool valid = true;
    for (unsigned i = lane; i < inputs; i += 32)
        valid &= isfinite(features[row * inputs + i]);
    unsigned start = row * width;
    for (unsigned i = lane; i < width; i += 32)
        valid &= isfinite(scores[start + i]);
    valid = __all_sync(0xffffffff, valid);
    for (unsigned i = lane; i < width; i += 32) {
        float x = scores[start + i];
        dst[start + i] = valid ? (i < actions ? x : tanhf(x)) : __int_as_float(0x7fc00000);
    }
}
