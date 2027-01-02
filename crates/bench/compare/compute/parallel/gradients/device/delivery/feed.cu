// Append this file to the pooled target kernel for the runtime compiler.
namespace delivery {
using namespace ticket;
static_assert(ticket::pooled);
constexpr int slots = K * L;

struct Index {
  int slot[N], mask[slots], first[slots], count[slots];
};

__device__ inline void record(Index &s, int j, int arm, int t) {
#ifdef BLOCKS_HOST
  s.mask[j] |= 1 << arm;
  s.first[j] = std::min(s.first[j], t);
  ++s.count[j];
#else
  atomicOr(&s.mask[j], 1 << arm);
  atomicMin(&s.first[j], t);
  atomicAdd(&s.count[j], 1);
#endif
}

// Offsets locate the ordered lists and the corresponding replies.
template <int width>
__device__ void fill(double *rows, const double *state, const int *plans,
                     const int *answers, int b, int path, int lane, Index &s) {
  double *r = rows + stride * b;
  const int *meta = plans + plans[2 * b], *ids = meta + K + 1;
  const int n = meta[0], *labels = ids + n;
  const int *reply = answers + 2 * plans[2 * b + 1];
  if (path < 2) {
    const double *dense = state + (2 + 2 * N) * b;
    const int size = int(path == 0 ? dense[0] : r[0]);
    if (!lane) {
      if (path == 0) {
        r[0] = size;
        r[2] = dense[1];
      }
      r[1] = n;
      for (int j = 0; j < K; ++j)
        r[lengths + j] = meta[j + 1];
    }
    for (int i = lane; i < size; i += width) {
      r[owner + i] = -1.;
      if (path == 0) {
        r[prior + i] = dense[2 + i];
        r[logits + i] = dense[2 + N + i];
      }
    }
    for (int j = lane; j < n; j += width) {
      s.slot[ids[j]] = j;
      s.count[j] = s.mask[j] = 0;
      s.first[j] = slots;
      r[paid + j] = ids[j];
    }
    if constexpr (width > 1)
      __syncthreads();
    const int a = meta[1], b2 = a + meta[2], c = b2 + meta[3],
              end = c + meta[4];
    for (int t = lane; t < end; t += width)
      record(s, s.slot[labels[t]], (t >= a) + (t >= b2) + (t >= c), t);
    if constexpr (width > 1)
      __syncthreads();
    for (int j = lane; j < n; j += width) {
      const int m = s.mask[j];
      const int list = m == 1 ? 0 : m == 2 ? 1 : m == 4 ? 2 : m == 8 ? 3 : K;
      r[owner + ids[j]] = j * (K + 1) + list;
    }
    for (int t = lane; t < end; t += width) {
      const int j = s.slot[labels[t]], m = s.mask[j];
      const bool exclusive = !(m & (m - 1));
      const int count = exclusive && s.first[j] == t ? s.count[j] : 0;
      r[tickets + t] = j * (slots + 1) + count;
    }
  }
  for (int j = lane; j < n; j += width) {
    r[x + j] = reply[2 * j] / 45605201.;
    r[q + j] = reply[2 * j + 1] / 1e9;
  }
}
} // namespace delivery

extern "C" __global__ void delivery_build(double *rows, const double *state,
                                          const int *plan, const int *replies,
                                          const double *quad, double *out,
                                          int path) {
  __shared__ delivery::Index scratch;
  delivery::fill<128>(rows, state, plan, replies, blockIdx.x, path, threadIdx.x,
                      scratch);
  __syncthreads();
  ticket::team<32>(rows, quad, out);
}

// The common in-place student step needs a working copy of a cached target.
extern "C" __global__ void delivery_restore(const double *saved, double *out) {
  const int start = blockIdx.x * (ticket::N + 1);
  for (int i = threadIdx.x; i <= ticket::N; i += 128)
    out[start + i] = saved[start + i];
}
