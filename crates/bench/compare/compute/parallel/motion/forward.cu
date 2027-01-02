// Header-free NVRTC. One policy/model, H=2048, B=1,8,32 ticket tapes.
// The bound arguments are disjoint planes. See protocol.md for lengths.
namespace trace {
using U = unsigned;
using Start = unsigned long long;
constexpr U H = 2048, FULL = ~0u, M = 1u << 31;
static_assert(sizeof(U) == 4 && sizeof(Start) == 8 && sizeof(double) == 8);

#define INLINE __device__ __forceinline__

// A Boolean map encodes bit zero XOR (bit one AND state).
INLINE U apply(U f, U s) { return (f ^ ((f >> 1) & s)) & 1u; }
INLINE U after(U f, U g) { return apply(f, g) | (f & g & 2u); }

// A holds the zero-input images. A set bit in R marks a constant map.
// Keep the most recent constant and all later flips in the selected prefix.
INLINE U prefix(U A, U R, U mask) {
  U r = R & mask;
  U k = 31u - __clz(r | 1u);
  return (__popc((A & mask) >> k) & 1u) | (r ? 0u : 2u);
}

INLINE U guess(const U *cuts, const U *ticket, U t, U j, U count) {
  U u = ticket[j], z = ticket[j + count];
  U a0 = u < cuts[t], a1 = u < cuts[t + H];
  U n0 = z < cuts[t + H * (2 + a0)], n1 = z < cuts[t + H * (4 + a1)];
  return a0 | (a1 << 1) | (n0 << 2) | (n1 << 3);
}

INLINE void write(const double *reward, U *out, double *earned, U t, U j,
                  U count, U p, U s, U a, U n) {
  out[j] = s | (a << 1) | (n << 2);
  out[j + count] = a ? p : M - p;
  earned[j] = reward[t + (2 * s + a) * H];
}

INLINE U emit(const U *cuts, const double *reward, U *out, double *earned, U t,
              U j, U count, U code, U s) {
  U a = (code >> s) & 1u, n = (code >> (2 + s)) & 1u;
  write(reward, out, earned, t, j, count, cuts[t + s * H], s, a, n);
  return n;
}

template <bool time_major>
INLINE void serial(const U *cuts, const double *reward, const U *ticket,
                   const Start *start, U *out, double *earned, U B) {
  U b = threadIdx.x, count = B * H;
  if (b >= B)
    return;
  U s = U(start[b]);
#pragma unroll 4
  for (U t = 0; t < H; t++) {
    U j = time_major ? t * B + b : b * H + t;
    U p = cuts[t + H * s], a = ticket[j] < p;
    U n = ticket[j + count] < cuts[t + H * (2 + 2 * s + a)];
    write(reward, out, earned, t, j, count, p, s, a, n);
    s = n;
  }
}

// One complete warp per independent path. The final lane carries the next
// start.
INLINE void warp(const U *cuts, const double *reward, const U *ticket,
                 const Start *start, U *out, double *earned, U B) {
  U b = blockIdx.x, lane = threadIdx.x, count = B * H;
  U head = U(start[b]);
#pragma unroll 4
  for (U t = lane; t < H; t += 32) {
    U j = b * H + t, code = guess(cuts, ticket, t, j, count);
    U A = __ballot_sync(FULL, code & 4u);
    U R = __ballot_sync(FULL, ((code ^ (code >> 1)) & 4u) == 0);
    U s = apply(prefix(A, R, (1u << lane) - 1), head);
    U n = emit(cuts, reward, out, earned, t, j, count, code, s);
    head = __shfl_sync(FULL, n, 31);
  }
}

// Eight warps own contiguous 256-step intervals. Slots retain six bits per
// round and lane. Only eight two-bit summaries cross warps, behind one barrier.
template <bool prepared>
INLINE void block(const U *cuts, const double *reward, const U *input,
                  const Start *start, U *out, double *earned, U B, U *shared) {
  U b = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31u,
    count = B * H;
  U carry = 2u, lo = 0, hi = 0;
#pragma unroll
  for (U k = 0; k < 8; k++) {
    U t = (8 * w + k) * 32 + lane, j = b * H + t, code, A, R;
    if constexpr (prepared) {
      U i = j >> 5, stride = count >> 5;
      U a0 = input[i], a1 = input[i + stride];
      A = input[i + 2 * stride];
      U n1 = input[i + 3 * stride];
      R = ~(A ^ n1);
      code = ((a0 >> lane) & 1u) | (((a1 >> lane) & 1u) << 1) |
             (((A >> lane) & 1u) << 2) | (((n1 >> lane) & 1u) << 3);
    } else {
      code = guess(cuts, input, t, j, count);
      A = __ballot_sync(FULL, code & 4u);
      R = __ballot_sync(FULL, ((code ^ (code >> 1)) & 4u) == 0);
    }
    U f = after(prefix(A, R, (1u << lane) - 1), carry);
    U slot = (code | (f << 4)) << (8 * (k & 3));
    if (k < 4)
      lo |= slot;
    else
      hi |= slot;
    carry = after(prefix(A, R, FULL), carry);
  }
  if (!lane)
    shared[w] = carry;
  __syncthreads();
  U summary = lane < 8 ? shared[lane] : 2u;
  U A = __ballot_sync(FULL, summary & 1u);
  U R = __ballot_sync(FULL, !(summary & 2u));
  U head = apply(prefix(A, R, (1u << w) - 1), U(start[b]));
#pragma unroll
  for (U k = 0; k < 8; k++) {
    U t = (8 * w + k) * 32 + lane;
    U slot = (k < 4 ? lo : hi) >> (8 * (k & 3));
    U s = apply(slot >> 4, head);
    emit(cuts, reward, out, earned, t, b * H + t, count, slot, s);
  }
}
} // namespace trace

// Exactly 128 threads. Each warp packs four planes of 32 decisions.
extern "C" __global__ void trace_pack(const unsigned *cuts,
                                      const unsigned *ticket, unsigned *cache,
                                      int B) {
  using namespace trace;
  U j = blockIdx.x * 128 + threadIdx.x, count = H * B;
  U code = guess(cuts, ticket, j % H, j, count);
#pragma unroll
  for (U k = 0; k < 4; k++) {
    U word = __ballot_sync(FULL, (code >> k) & 1u);
    if (!(j & 31u))
      cache[(j >> 5) + k * (count >> 5)] = word;
  }
}

#define TRACE_PARAMETERS                                                       \
  const unsigned *cuts, const double *reward, const unsigned *input,           \
      const trace::Start *start, unsigned *out, double *earned, int B
#define TRACE_ARGUMENTS cuts, reward, input, start, out, earned, B
extern "C" __global__ void trace_direct(TRACE_PARAMETERS) {
  trace::serial<false>(TRACE_ARGUMENTS);
}
extern "C" __global__ void trace_time(TRACE_PARAMETERS) {
  trace::serial<true>(TRACE_ARGUMENTS);
}
extern "C" __global__ void trace_warp(TRACE_PARAMETERS) {
  trace::warp(TRACE_ARGUMENTS);
}
extern "C" __global__ void trace_block(TRACE_PARAMETERS) {
  __shared__ unsigned leaders[8];
  trace::block<false>(TRACE_ARGUMENTS, leaders);
}
extern "C" __global__ void trace_ready(TRACE_PARAMETERS) {
  __shared__ unsigned leaders[8];
  trace::block<true>(TRACE_ARGUMENTS, leaders);
}
#undef TRACE_PARAMETERS
#undef TRACE_ARGUMENTS
#undef INLINE
