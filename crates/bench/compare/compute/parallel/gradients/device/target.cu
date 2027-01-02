// The sparse score table contains just the unique paid actions.
namespace ticket {
#ifdef POOLED_TICKETS
constexpr bool pooled = true;
#else
constexpr bool pooled = false;
#endif
constexpr int N = 362, K = 4, L = 64;
constexpr int prior = 3, owner = prior + N, logits = owner + N;
constexpr int paid = logits + N, x = paid + K * L, q = x + K * L;
constexpr int lengths = q + K * L;
constexpr int tickets = lengths + K, stride = tickets + K * L;
constexpr double s = 6171993. / 45605201.;

struct Fit {
  double c, d, z, v;
};

struct Factor {
  double c, scale, value;
};

// Only the first lane uses the result. All lanes reach each shuffle.
template <int lanes> __device__ inline double sum(double v) {
  if constexpr (lanes == 32)
    for (int d = 16; d > 0; d /= 2)
      v += __shfl_down_sync(0xffffffffu, v, d);
  return v;
}

template <int lanes> __device__ Fit fit(const double *r, int list, int lane) {
  double count = 0., mass = 0., a = 0., b = 0., u = 0., v = 0.;
  for (int j = lane; j < int(r[1]); j += lanes) {
    const int i = int(r[paid + j]);
    if (int(r[owner + i]) % (K + 1) == list)
      continue;
    const double p = r[prior + i], t = r[x + j], h = t * r[q + j];
    count += 1.;
    mass += p;
    a += t;
    b += h;
    u += p * t;
    v += p * h;
  }
  count = sum<lanes>(count);
  mass = sum<lanes>(mass);
  a = sum<lanes>(a);
  b = sum<lanes>(b);
  u = sum<lanes>(u);
  v = sum<lanes>(v);
  if (lane)
    return {};
  const double c = a / count, d = b / a, tail = c * (1. - mass);
  return {c, d, u + tail, (v + tail * d) / (u + tail)};
}

__device__ inline double slope(const double *r, int i) {
  return (r[x + i] - s) / (1. - s);
}

// Products include every ticket, even when several have the same index.
// Divide by a single positive factor to exclude one occurrence at a time.
template <int lanes, int pitch = 1>
__device__ Factor correct(const double *r, const double *quad, double *out,
                          int list, int lane, Fit f,
                          double *scratch = nullptr) {
  const int n = int(r[lengths + list]), order = (n + 1) / 2;
  constexpr int radix = (pooled ? K * L : L) + 1;
  int offset = pooled ? 0 : L * list;
  if constexpr (pooled)
    for (int k = 0; k < list; ++k)
      offset += int(r[lengths + k]);
  const double *ids = r + tickets + offset;
  double total = 0., change = 0.;
  // Split integration points only. Every product still spans the whole list.
  for (int first = 0; first < (pooled ? order : 1); first += 32) {
    const double *points = quad + order * (order - 1) + 2 * first;
    const int count = pooled && order - first > 32 ? 32 : order - first;
    double local = 0.;
    for (int t = lane; t < count; t += lanes) {
      double p = points[2 * t + 1];
      for (int k = 0; k < n; ++k)
        p *= 1. - points[2 * t] * slope(r, int(ids[k]) / radix);
      if constexpr (lanes == 1)
        scratch[t * pitch] = p;
      else
        local = p;
    }
    for (int j = 0; j < n; ++j) {
      const int code = int(ids[j]), i = code / radix, m = code % radix;
      if (!m)
        continue;
      double acc = 0.;
      for (int t = lane; t < count; t += lanes) {
        const double product = lanes == 1 ? scratch[t * pitch] : local;
        acc += product / (1. - points[2 * t] * slope(r, i));
      }
      const double h = m * sum<lanes>(acc);
      if (!lane) {
        const double w = h * (r[x + i] - f.c);
        double &target = out[int(r[paid + i])];
        target = first ? target + .25 * w : .25 * w;
        total += w;
        change += h * (r[x + i] * r[q + i] - f.c * f.d);
      }
    }
  }
  const double keep = .25 * (1. - total);
  return {f.c, keep / f.z, keep * f.v + .25 * change};
}

// Only an exclusive action switches to the mean in just its own list.
template <int lanes>
__device__ void emit(const double *r, double *out, const Factor *f, int lane) {
  double observed = 0., unseen = 0., value = 0.;
#pragma unroll
  for (int j = 0; j < K; ++j) {
    observed += f[j].scale;
    unseen += f[j].scale * f[j].c;
    value += f[j].value;
  }
  for (int i = lane; i < int(r[0]); i += lanes) {
    const int code = int(r[owner + i]);
    if (code < 0) {
      out[i] = r[prior + i] * unseen;
      continue;
    }
    const int h = code % (K + 1);
    const double m = r[x + code / (K + 1)];
    double t = observed * m;
    if (h != K)
      t += f[h].scale * (f[h].c - m);
    out[i] = r[prior + i] * t + (h != K ? out[i] : 0.);
  }
  if (!lane)
    out[N] = value;
}

template <int pitch>
__device__ void row(const double *r, const double *quad, double *out, Factor *f,
                    double *scratch) {
  for (int j = 0; j < K; ++j)
    f[j] = correct<1, pitch>(r, quad, out, j, 0, fit<1>(r, j, 0), scratch);
  emit<1>(r, out, f, 0);
}

template <int lanes>
__device__ void team(const double *rows, const double *quad, double *dst) {
  const double *r = rows + stride * blockIdx.x;
  double *out = dst + (N + 1) * blockIdx.x;
  const int tid = threadIdx.x, list = tid / lanes, lane = tid % lanes;
  __shared__ Factor factors[K];
  if constexpr (lanes == 1) {
    __shared__ double scratch[K * 32];
    if (list < K)
      factors[list] = correct<1, K>(r, quad, out, list, 0, fit<1>(r, list, 0),
                                    scratch + list);
  } else {
    __shared__ Fit base[K];
    Fit t = fit<32>(r, list, lane);
    if (!lane)
      base[list] = t;
    __syncthreads();
    Factor f = correct<32>(r, quad, out, list, lane, base[list]);
    if (!lane)
      factors[list] = f;
  }
  __syncthreads();
  emit<128>(r, out, factors, tid);
}
} // namespace ticket

extern "C" __global__ void ticket_row(const double *rows, const double *quad,
                                      double *dst, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  __shared__ ticket::Factor f[32][ticket::K];
  __shared__ double scratch[32 * 32];
  if (i < count)
    ticket::row<32>(rows + ticket::stride * i, quad, dst + (ticket::N + 1) * i,
                    f[threadIdx.x], scratch + threadIdx.x);
}

extern "C" __global__ void ticket_fold(const double *rows, const double *quad,
                                       double *dst) {
  ticket::team<1>(rows, quad, dst);
}

extern "C" __global__ void ticket_warp(const double *rows, const double *quad,
                                       double *dst) {
  ticket::team<32>(rows, quad, dst);
}

// All methods feed this same consumer. Bounded logits avoid overflow.
extern "C" __global__ void ticket_step(const double *rows, double *dst) {
  using namespace ticket;
  const double *r = rows + stride * blockIdx.x;
  double *out = dst + (N + 1) * blockIdx.x;
  const int n = int(r[0]), tid = threadIdx.x;
  double e[3]{}, denom = 0.;
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    const int i = tid + 128 * j;
    if (i < n)
      e[j] = exp(r[logits + i]);
    denom += e[j];
  }
  __shared__ double parts[4];
  denom = sum<32>(denom);
  if (tid % 32 == 0)
    parts[tid / 32] = denom;
  __syncthreads();
  denom = parts[0] + parts[1] + parts[2] + parts[3];
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    const int i = tid + 128 * j;
    if (i < n)
      out[i] = r[logits + i] + (out[i] - e[j] / denom) / 16.;
  }
  if (!tid)
    out[N] = r[2] + (out[N] - r[2]) / 16.;
}
