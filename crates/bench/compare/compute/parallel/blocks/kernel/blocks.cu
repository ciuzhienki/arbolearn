// Concatenate after serial.cu. One CTA per model, one lane per time block.
// Dynamic shared memory is 2*H doubles. All lanes take part in each scan.
namespace chain_blocks {
using backward_chain::Layer;
using backward_chain::Row;
using backward_chain::Result;
using backward_chain::evaluate;
using backward_chain::load;

enum Method { Newton, Posterior, Jacobi, Midpoint };
struct Line { double a, b; };
struct Scratch {
    double head[8], slope[8], carry[8], previous[8];
};

// Mix the action differences first to avoid constructing two large means.
__device__ __forceinline__ double mix(double base, double left, double right,
                                      double p, double q) {
    return fma(right, q, fma(-left, p, base));
}

// Compose the prior mean maps in the order of the backward recurrence.
template<int L>
__device__ __forceinline__ Line prior(const double* rows, int m) {
    Line block = {0.,1.};
    #pragma unroll 1
    for (int u = L-1; u >= 0; --u) {
        const Layer layer = load(rows + 10*u*m, m);
        const Row left = layer.zero, right = layer.one;
        const double a = mix(layer.reward_delta, left.immediate, right.immediate,
                             left.prior, right.prior);
        const double b = mix(layer.next_delta, left.change, right.change,
                             left.prior, right.prior);
        block.a = u == L-1 ? a : fma(b, block.a, a);
        block.b = u == L-1 ? b : b * block.b;
    }
    return block;
}

// Midpoint changes only the slope. Every rule uses the posterior payoff.
template<Method mode>
__device__ __forceinline__ double weight(Row row, Result item, double price) {
    if (mode == Midpoint) return 0.5;
    if (mode == Posterior) return item.numerator / item.denominator;
    if (item.gap == 0.) return row.prior;
    const double v = (price + price) * row.prior;
    const double z = item.gap + (v - price);
    const double d = item.root;
    const double top = z < 0. ? v * (price + price - v) : d + z;
    const double bottom = z < 0. ? (d + d) * (d - z) : d + d;
    return top / bottom;
}

template<Method mode, int L>
__device__ __forceinline__ Line update(const double* rows, int m, double price, double end) {
    double x = end, slope = 1.;
    #pragma unroll 1
    for (int u = L-1; u >= 0; --u) {
        const Layer layer = load(rows + 10*u*m, m);
        const Result left = evaluate(layer.zero, x, price);
        const Result right = evaluate(layer.one, x, price);
        if (mode != Jacobi) {
            const double p = weight<mode>(layer.zero, left, price);
            const double q = weight<mode>(layer.one, right, price);
            const double local = mix(layer.next_delta, layer.zero.change,
                                     layer.one.change, p, q);
            slope = u == L-1 ? local : slope * local;
        }
        x = fma(layer.next_delta, x, layer.reward_delta)
            + (right.shift - left.shift);
    }
    return {x, mode == Jacobi ? 0. : slope};
}

__device__ __forceinline__ double nearby(double x, int step) {
    return __shfl_down_sync(0xffffffffu, x, step);
}

// Combine an earlier interval with the later one on its right.
// Arithmetic for the offset scan specializes to scalar addition.
template<bool affine, int width>
__device__ __forceinline__ Line inclusive(Line own, int lane, int count) {
    #pragma unroll
    for (int d = 1; d < width; d *= 2) {
        if (d < count) {
            const double a = nearby(own.a, d);
            const double b = affine ? nearby(own.b, d) : 1.;
            if (lane + d < count) {
                own.a = affine ? fma(own.b, a, own.a) : own.a + a;
                if (affine) own.b *= b;
            }
        }
    }
    return own;
}

// Shift the inclusive result by one to give the input to each block.
template<bool affine>
__device__ __forceinline__ double ends(Line line, int lane, int count, double terminal) {
    const double result = affine ? fma(line.b, terminal, line.a) : line.a + terminal;
    const double right = nearby(result, 1);
    return lane + 1 < count ? right : terminal;
}

template<bool affine>
__device__ __forceinline__ double suffix(Line line, int j, int m,
                                         double terminal, Scratch& shared) {
    const int lane = j & 31;
    const int w = j >> 5;
    const int count = m < 32 ? m : 32;
    const Line local = inclusive<affine,32>(line, lane, count);
    double end = terminal;
    if (m > 32) {
        if (lane == 0) {
            shared.head[w] = local.a;
            if (affine) shared.slope[w] = local.b;
        }
        __syncthreads();
        if (w == 0) {
            const int warps = m >> 5;
            Line summary = {0.,1.};
            if (lane < warps) {
                summary.a = shared.head[lane];
                if (affine) summary.b = shared.slope[lane];
            }
            summary = inclusive<affine,8>(summary, lane, warps);
            const double right = ends<affine>(summary, lane, warps, terminal);
            if (lane < warps) shared.carry[lane] = right;
        }
        __syncthreads();
        // Carries and heads have disjoint storage across successive scans.
        end = shared.carry[w];
    }
    return ends<affine>(local, lane, count, end);
}

__device__ __forceinline__ double adjacent(double x, int j, int m,
                                           double terminal, Scratch& shared) {
    double right = nearby(x, 1);
    if (m > 32) {
        const int w = j >> 5;
        if ((j & 31) == 0) shared.head[w] = x;
        __syncthreads();
        if ((j & 31) == 31 && j+1 < m) right = shared.head[w+1];
        __syncthreads();
    }
    return j+1 < m ? right : terminal;
}

template<Method mode, int L>
__device__ __forceinline__ void run(const double* __restrict__ rows,
                                    const double* __restrict__ tail,
                                    double* __restrict__ out, double* __restrict__ links,
                                    int H, int B, int rounds, int start) {
    const int i = int(blockIdx.x);
    const int j = int(threadIdx.x);
    const int m = H / L;
    if (H <= 0 || H > 2048 || H % L != 0 || m < 1 || m > 256 || (m & (m-1))
        || B <= 0 || i >= B || 10LL*H*B > 2147483647LL || rounds < 0
        || start < 0 || start > 2 || int(blockDim.x) != (m < 32 ? 32 : m)) return;
    __shared__ Scratch shared;
#ifdef BLOCKS_HOST
    extern double staged[];
#else
    extern __shared__ double staged[];
#endif
    const bool active = j < m;
    const double price = tail[2*B+i];
    const double terminal = tail[B+i];
    double end = (start == 1 || j+1 == m) ? terminal : 0.;
    rows += 10*i*H;
    out += 6*i*H;
    if (start == 2) {
        Line line = {0.,1.};
        if (active) line = prior<L>(rows + j, m);
        end = suffix<true>(line, j, m, terminal, shared);
    }
    #pragma unroll 1
    for (int k = 0; k < rounds; ++k) {
        if (mode != Jacobi && m > 32 && (j & 31) == 31)
            shared.previous[j >> 5] = end;
        Line line = {0.,1.};
        if (active) line = update<mode,L>(rows + j, m, price, end);
        if (mode == Jacobi) {
            end = adjacent(line.a, j, m, terminal, shared);
        } else {
            double left_end = __shfl_up_sync(0xffffffffu, end, 1);
            if (m > 32) {
                __syncthreads();
                if (j > 0 && (j & 31) == 0) left_end = shared.previous[(j >> 5)-1];
            }
            // Scan changes with zero terminal change. This preserves a zero residual exactly, even when a direct tangent loses its intercept.
            line.a = (active && j > 0) ? line.a - left_end : 0.;
            const double correction = suffix<true>(line, j, m, 0., shared);
            if (j+1 < m) end += correction;
        }
    }
    // Read the policies only after completing every update. Stage just the two local payoffs until the later blocks supply their common offset.
    double x = end, c = 0.;
    if (active) {
        #pragma unroll 1
        for (int u = L-1; u >= 0; --u) {
            const Layer layer = load(rows + 10*u*m + j, m);
            const Result left = evaluate(layer.zero, x, price);
            const Result right = evaluate(layer.one, x, price);
            const double delta = fma(layer.next_delta, x, layer.reward_delta)
                                 + (right.shift - left.shift);
            c = (c + layer.reward) + fma(layer.next, x, left.shift);
            x = delta;
            staged[2*u*m+j] = c;
            staged[(2*u+1)*m+j] = c + x;
            double* dst = out + 6*u*m+j;
            dst[2*m] = left.gap;
            dst[3*m] = right.gap;
            dst[4*m] = left.numerator / left.denominator;
            dst[5*m] = right.numerator / right.denominator;
        }
    }
    const double next = adjacent(x, j, m, terminal, shared);
    const double offset = suffix<false>({c,1.},j,m,tail[i],shared);
    if (active) {
        links[(3*i+0)*m+j] = end;
        links[(3*i+1)*m+j] = x;
        links[(3*i+2)*m+j] = end - next;
        #pragma unroll 1
        for (int u=0; u<L; ++u) {
            out[6*u*m+j] = staged[2*u*m+j] + offset;
            out[(6*u+1)*m+j] = staged[(2*u+1)*m+j] + offset;
        }
    }
}
} // namespace chain_blocks

#define CHAIN_ENTRY(name, mode, size)                                                 \
extern "C" __global__ void blocks_##name##_##size(                                    \
    const double* rows, const double* tail, double* out, double* links,                \
    int H, int B, int rounds, int start) {                                             \
    chain_blocks::run<chain_blocks::mode,size>(rows,tail,out,links,H,B,rounds,start);  \
}

#define CHAIN_GROUP(size)             \
    CHAIN_ENTRY(newton,Newton,size)   \
    CHAIN_ENTRY(posterior,Posterior,size) \
    CHAIN_ENTRY(jacobi,Jacobi,size)   \
    CHAIN_ENTRY(midpoint,Midpoint,size)
CHAIN_GROUP(1)
CHAIN_GROUP(4)
CHAIN_GROUP(8)
CHAIN_GROUP(16)
CHAIN_GROUP(64)
#undef CHAIN_GROUP
#undef CHAIN_ENTRY
