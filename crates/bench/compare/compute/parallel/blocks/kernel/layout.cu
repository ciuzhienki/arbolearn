// Copy between chronological and time-blocked layouts. Keep the two buffers disjoint.
namespace chain_layout {
struct Pair { unsigned plain, blocked; };

// View the axes as [M,R,B] and [B,R,M], where M = H/L and R = L*fields.
__device__ __forceinline__ Pair locate(unsigned id, unsigned h, unsigned b, unsigned l,
                                       unsigned fields) {
    const unsigned shift = __ffs(h) - __ffs(l);
    const unsigned mask = (1u << shift) - 1u;
    const unsigned r = l * fields;
    unsigned i, j, u;
    if (b == 1 && (r & 7u) == 0) {
        // Eight adjacent fields and four adjacent blocks share a warp.
        i = 0;
        j = (id >> 3) & mask;
        u = ((id >> shift) & ~7u) | (id & 7u);
    } else {
        unsigned q;
        if (b >= 8 && (b & (b-1)) == 0 && ((h * fields) & 3u) == 0) {
            // The low three bits choose the model and the next two choose the blocked word.
            i = ((id >> 2) & (b-8)) | (id & 7u);
            q = ((id >> (__ffs(b)-1)) & ~3u) | ((id >> 3) & 3u);
        } else {
            i = id % b;
            q = id / b;
        }
        j = q & mask;
        u = q >> shift;
    }
    return {(j*r + u)*b + i, ((i*r + u) << shift) + j};
}

template<unsigned fields, bool pack>
__device__ __forceinline__ void copy(const double* __restrict__ src, double* __restrict__ dst,
                                     int H, int B, int L) {
    if (H <= 0 || H > 2048 || (H & (H-1)) || B <= 0 || 10LL*H*B > 2147483647LL
        || (L != 1 && L != 4 && L != 8 && L != 16 && L != 64) || L > H || H > 256*L)
        return;
    const unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= fields * H * B) return;
    const Pair at = locate(id,H,B,L,fields);
    if (pack) dst[at.blocked] = src[at.plain];
    else dst[at.plain] = src[at.blocked];
}
} // namespace chain_layout

extern "C" __global__ void blocks_pack(const double* src, double* dst, int H, int B, int L) {
    chain_layout::copy<10,true>(src,dst,H,B,L);
}

extern "C" __global__ void blocks_unpack(const double* src, double* dst, int H, int B, int L) {
    chain_layout::copy<6,false>(src,dst,H,B,L);
}
