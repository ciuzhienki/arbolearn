// Header-free NVRTC input. The CPU check includes this file with emulated lane indices.
// One lane owns a chain. Inputs are immutable and disjoint from the destination.
// Validate 0 < H, 0 < B and 10*H*B <= INT_MAX before dispatch.
namespace backward_chain {

struct Row {
    double immediate, change, prior;
};

struct Layer {
    double reward, next, reward_delta, next_delta;
    Row zero, one;
};

struct Result {
    double gap, shift, numerator, denominator, root;
};

// p points to the lane's first coefficient. Successive fields have stride b.
__device__ __forceinline__ Layer load(const double* p, int b) {
    return {p[0], p[b], p[2*b], p[3*b],
            {p[4*b], p[5*b], p[6*b]}, {p[7*b], p[8*b], p[9*b]}};
}

__device__ __forceinline__ Result evaluate(Row row, double x, double price) {
    const double g = fma(row.change, x, row.immediate);
    if (g == 0.) return {g, 0., row.prior, 1., price};
    const double twice = price + price;
    const double v = twice * row.prior;
    const double center = g + (v - price);
    const double d = sqrt(fma(center, center, v * (twice - v)));
    const double a = g - price;
    double shift = 0.5 * (d + a);
    // Rationalize the small difference before feeding it into the next pair.
    // A positive a cannot cause this cancellation.
    if (a < 0. && fabs(shift) < (fabs(g) + price) * 0x1p-36)
        shift = g * (v / (d - a));
    return {g, shift, a > 0. ? shift : v, a > 0. ? g : d - a, d};
}

template<bool emit>
__device__ __forceinline__ void step(Layer layer, double price,
                                      double& c, double& x,
                                      double* dst, int b) {
    const Result left = evaluate(layer.zero, x, price);
    const Result right = evaluate(layer.one, x, price);
    const double delta = fma(layer.next_delta, x, layer.reward_delta)
                         + (right.shift - left.shift);
    c = (c + layer.reward) + fma(layer.next, x, left.shift);
    x = delta;
    if (emit) {
        dst[0] = c;
        dst[b] = c + delta;
        dst[2*b] = left.gap;
        dst[3*b] = right.gap;
        dst[4*b] = left.numerator / left.denominator;
        dst[5*b] = right.numerator / right.denominator;
    }
}

template<bool full>
__device__ __forceinline__ void run(const double* __restrict__ rows,
                                    const double* __restrict__ tail,
                                    double* __restrict__ out, int H, int B) {
    const int i = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= B) return;
    double c = tail[i];
    double x = tail[B + i];
    const double price = tail[2*B + i];
    const int stride = 10*B;
    const double* ptr = rows + (H-1)*stride + i;
    Layer row = load(ptr, B);
    // Ask for the next layer before computing the current two independent roots.
    #pragma unroll 1
    for (int t = H-1; t > 0; --t) {
        ptr -= stride;
        const Layer earlier = load(ptr, B);
        step<full>(row, price, c, x, out + (full ? 6*t*B : 0) + i, B);
        row = earlier;
    }
    step<true>(row, price, c, x, out + i, B);
}

} // namespace backward_chain

extern "C" __global__ void serial_full(const double *rows, const double *tail,
                                        double *out, int H, int B) {
    backward_chain::run<true>(rows, tail, out, H, B);
}

extern "C" __global__ void serial_root(const double *rows, const double *tail,
                                        double *out, int H, int B) {
    backward_chain::run<false>(rows, tail, out, H, B);
}
