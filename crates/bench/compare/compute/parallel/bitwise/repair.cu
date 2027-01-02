// Compile after serial.cu and blocks.cu. Launch one CTA of 256 threads per model.
namespace chain_repair {
using backward_chain::Layer;
using backward_chain::Result;
using backward_chain::load;
using backward_chain::evaluate;
using chain_blocks::Line;
using chain_blocks::Scratch;
constexpr int L = 8;
constexpr int M = 256;
constexpr int H = L*M;

struct Cache {
    double x[M], y[M];
    unsigned bits[M/32];
};

__device__ __forceinline__ bool valid(int h,int b,int rounds,int start) {
    return h == H && (b == 1 || b == 32) && rounds == 4 && start == 2;
}

__device__ __forceinline__ bool changed(double a,double b) {
    return __double_as_longlong(a) != __double_as_longlong(b);
}

// Preserve the order and signs of the four Newton corrections.
__device__ __forceinline__ double predict(const double* rows,double price,
                                          double terminal,int j,Scratch& scratch) {
    const int lane = j & 31;
    const Line first = chain_blocks::prior<L>(rows+j,M);
    double x = chain_blocks::suffix<true>(first,j,M,terminal,scratch);
    #pragma unroll 1
    for (int k=0; k<4; ++k) {
        if (lane == 31) scratch.previous[j>>5] = x;
        Line line = chain_blocks::update<chain_blocks::Newton,L>(rows+j,M,price,x);
        double previous = __shfl_up_sync(0xffffffffu,x,1);
        __syncthreads();
        if (lane == 0 && j > 0) previous = scratch.previous[(j>>5)-1];
        line.a = j ? line.a-previous : 0.;
        const double delta = chain_blocks::suffix<true>(line,j,M,0.,scratch);
        if (j+1<M) x += delta;
    }
    return x;
}

// The two shared terms reproduce c = (c + reward) + increment at readout.
__device__ __forceinline__ double step(Layer row,double x,double price,
                                       double* out,double* stage) {
    const Result left = evaluate(row.zero,x,price);
    const Result right = evaluate(row.one,x,price);
    const double delta = fma(row.next_delta,x,row.reward_delta) +
                         (right.shift-left.shift);
    stage[0] = row.reward;
    stage[M] = fma(row.next,x,left.shift);
    out[M] = delta;
    out[2*M] = left.gap;
    out[3*M] = right.gap;
    out[4*M] = left.numerator / left.denominator;
    out[5*M] = right.numerator / right.denominator;
    return delta;
}

__device__ __forceinline__ double solve(const double* rows,double* out,double* stage,
                                        int j,double x,double price) {
    Layer row = load(rows+10*(L-1)*M+j,M);
    #pragma unroll 1
    for (int u=L-1; u>0; --u) {
        const Layer earlier = load(rows+10*(u-1)*M+j,M);
        x = step(row,x,price,out+6*u*M+j,stage+2*u*M+j);
        row = earlier;
    }
    return step(row,x,price,out+j,stage+j);
}

// Find the highest recorded mismatch strictly below limit.
__device__ __forceinline__ int previous(const Cache& cache,int limit) {
    if (limit <= 0) return -1;
    int w = (limit-1)>>5;
    unsigned mask = cache.bits[w] & (0xffffffffu >> (31-((limit-1)&31)));
    while (!mask && w>0) mask = cache.bits[--w];
    return mask ? 32*w+31-__clz(mask) : -1;
}

// A changed output may invalidate a previously clean neighbor.
template<bool report>
__device__ __forceinline__ void finish(const double* rows,double* out,double* stage,
                                        double price,Cache& cache,double* stats) {
    int j = previous(cache,M);
    if (report) stats[8] = j+1;
    int visits=0, reads=0;
    while (j>=0) {
        if (report) ++visits;
        const double x = cache.y[j+1];
        if (changed(cache.x[j],x)) {
            if (report) ++reads;
            const double old = cache.y[j];
            cache.x[j] = x;
            const double y = solve(rows,out,stage,j,x,price);
            cache.y[j] = y;
            if (changed(old,y)) {
                --j;
                continue;
            }
        }
        j = previous(cache,j);
    }
    if (report) {
        stats[9] = visits;
        stats[10] = reads;
    }
}

// Only the common value has a serial addition order once differences agree.
__device__ __forceinline__ void offsets(double* stage,double c) {
    #pragma unroll 1
    for (int j=M-1; j>=0; --j) {
        #pragma unroll
        for (int u=L-1; u>=0; --u) {
            const int at = 2*u*M+j;
            c = (c+stage[at])+stage[at+M];
            stage[at] = c;
        }
    }
}

template<bool sparse,bool report>
__device__ __forceinline__ void run(const double* __restrict__ rows,
                                    const double* __restrict__ tail,
                                    double* out,double* __restrict__ links,
                                    double* __restrict__ stats,int h,int b,int rounds,int start) {
    const int i = int(blockIdx.x);
    const int j = int(threadIdx.x);
    if (!valid(h,b,rounds,start) || i>=b || int(blockDim.x)!=M) return;
    __shared__ Scratch scratch;
    __shared__ Cache cache;
#ifdef BLOCKS_HOST
    double* stage = chain_blocks::staged;
#else
    extern __shared__ double stage[];
#endif
    rows += i*10*H;
    out += i*6*H;
    links += i*3*M;
    if (report) stats += i*12;
    const double terminal = tail[b+i];
    const double price = tail[2*b+i];
    double x = predict(rows,price,terminal,j,scratch);
    cache.x[j] = x;
    cache.y[j] = solve(rows,out,stage,j,x,price);
    if (report && j==0) {
        for (int q=0; q<4; ++q) stats[q] = -1.;
        stats[5] = 0.;
        stats[6] = 0.;
    }

    // Publish new outputs before any lane reads its neighbor. Complete the snapshot before writes.
    #pragma unroll 1
    for (int pass=0; ; ++pass) {
        __syncthreads();
        const double next = j+1<M ? cache.y[j+1] : terminal;
        const bool dirty = j+1<M && changed(x,next);
        const unsigned mask = __ballot_sync(0xffffffffu,dirty);
        if ((j&31)==0) cache.bits[j>>5] = mask;
        int count = 0;
        if (sparse || report) count = __syncthreads_count(dirty);
        else __syncthreads();
        const bool stop = !sparse || pass==3 || count<=1;
        if (report && j==0) {
            stats[pass] = count;
            stats[4] = pass;
            if (pass==0) stats[7] = previous(cache,M)+1;
            if (!stop) {
                for (int w=0; w<8; ++w) stats[5] += cache.bits[w] != 0;
                stats[6] += count;
            }
        }
        if (stop) break;
        if (dirty) {
            x = next;
            cache.x[j] = x;
            cache.y[j] = solve(rows,out,stage,j,x,price);
        }
    }

    // Lane zero can rewrite another lane's delta. Reload it after the barrier.
    if (j==0) {
        finish<report>(rows,out,stage,price,cache,stats);
        offsets(stage,tail[i]);
    }
    __syncthreads();
    const double right = j+1<M ? cache.y[j+1] : terminal;
    links[j] = cache.x[j];
    links[M+j] = cache.y[j];
    links[2*M+j] = cache.x[j]-right;
    if (report) {
        const int remaining = __syncthreads_count(changed(cache.x[j],right));
        if (j==0) stats[11] = remaining;
    }
    #pragma unroll
    for (int u=0; u<L; ++u) {
        const double c = stage[2*u*M+j];
        double* dst = out+6*u*M+j;
        const double delta = dst[M];
        dst[0] = c;
        dst[M] = c+delta;
    }
}
} // namespace chain_repair

#define REPAIR_ENTRY(name, sparse)                                                     \
extern "C" __global__ void blocks_##name##_8(                                         \
    const double* rows,const double* tail,double* out,double* links,                    \
    int H,int B,int rounds,int start) {                                                \
    chain_repair::run<sparse,false>(rows,tail,out,links,nullptr,H,B,rounds,start);     \
}                                                                                      \
extern "C" __global__ void blocks_##name##_stats_8(                                   \
    const double* rows,const double* tail,double* out,double* links,double* stats,      \
    int H,int B,int rounds,int start) {                                                \
    chain_repair::run<sparse,true>(rows,tail,out,links,stats,H,B,rounds,start);        \
}
REPAIR_ENTRY(direct,false)
REPAIR_ENTRY(sparse,true)
#undef REPAIR_ENTRY

// Serial reference outside timing. Rows and output use chronological storage.
extern "C" __global__ void serial_links_8(const double* rows,const double* tail,
                                          double* out,double* links,
                                          int H,int B,int rounds,int start) {
    const int i = int(blockIdx.x*blockDim.x+threadIdx.x);
    if (!chain_repair::valid(H,B,rounds,start) || i>=B) return;
    constexpr int M = chain_repair::M;
    constexpr int L = chain_repair::L;
    links += i*3*M;
    double c=tail[i], x=tail[B+i];
    for (int j=M-1; j>=0; --j) {
        links[j] = x;
        #pragma unroll 1
        for (int u=L-1; u>=0; --u) {
            const int t=j*L+u;
            const auto layer = backward_chain::load(rows+10*t*B+i,B);
            backward_chain::step<true>(layer,tail[2*B+i],c,x,out+6*t*B+i,B);
        }
        links[M+j] = x;
        links[2*M+j] = 0.;
    }
}
