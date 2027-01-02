// One warp per list. Reuse the signed kernel's distribution writer.
namespace paired_ticket {
using namespace ticket;
struct Pilot {
  double c, base, b, gap, value;
  bool full;
};
struct Term {
  double alpha, beta, plus, minus;
};

__device__ Pilot pilot(const double *r, int h, int lane) {
  double count = 0., b = 0., a = 0., v = 0., c = 0., gap = 0.;
  for (int j = lane; j < int(r[1]); j += 32) {
    int i = int(r[paid + j]);
    if (int(r[owner + i]) % (K + 1) == h)
      continue;
    double p = r[prior + i], m = r[x + j];
    count += 1.;
    b += p;
    a += p * m;
    v += p * m * r[q + j];
    c += m;
    gap += p * (m - s);
  }
  count = sum<32>(count);
  b = sum<32>(b);
  a = sum<32>(a);
  v = sum<32>(v);
  c = sum<32>(c);
  gap = sum<32>(gap);
  if (lane)
    return {};
  c /= count;
  return {c, a + (1. - b) * c, b, gap, v / a, count == r[1]};
}

__device__ Term term(const double *r, int j, const Pilot *pilots) {
  const double alpha = slope(r, j);
  const int h = int(r[owner + int(r[paid + j])]) % (K + 1);
  if (h == K)
    return {alpha, 0., 0., 0.};
  Pilot f = pilots[h];
  double g = 1. - (1. - s) * f.b;
  double m = r[x + j], v = r[q + j];
  double left = g * m, right = f.gap + s * f.b * (1. - m);
  double beta = 1. - (g / (g + f.gap)) * (1. - alpha);
  double score = (left * v + right * f.value) / (left + right);
  return {alpha, beta, 1. + score, 1. - score};
}

__device__ Factor pair(const double *r, const double *quad, double *out,
                       const Term *terms, int h, int lane, Pilot f) {
  if (f.full)
    return {f.c, .25 / f.base, .25 * f.value};
  int start = 0;
  for (int j = 0; j < h; ++j)
    start += int(r[lengths + j]);
  const double *ids = r + tickets + start;
  int n = int(r[lengths + h]), order = (n + 1) / 2;
  constexpr int radix = K * L + 1;
  const double *points = quad + order * (order - 1);
  double total = 0., up = 0., down = 0.;
  for (int first = 0; first < order; first += 32) {
    const int node = first + lane;
    double u = 0., product = 0.;
    if (node < order) {
      u = points[2 * node];
      double w = points[2 * node + 1];
      product = w;
      double other = 1., pos = 0., neg = 0.;
      double terminal = 1., a = 0., b = 0., count = 0.;
      for (int k = 0; k < n; ++k) {
        Term v = terms[int(ids[k]) / radix];
        product *= 1. - u * v.alpha;
        double carry = 1. - u * v.beta, release = other * v.beta;
        pos = pos * carry + release * v.plus;
        neg = neg * carry + release * v.minus;
        other *= carry;
        terminal *= 1. - v.beta;
        a += v.plus;
        b += v.minus;
        count += double(v.plus + v.minus > 0.);
      }
      up += w * pos;
      down += w * neg;
      if (node == 0) {
        up += terminal * (a / count);
        down += terminal * (b / count);
      }
    }
    for (int k = 0; k < n; ++k) {
      int code = int(ids[k]), j = code / radix, copies = code % radix;
      if (!copies)
        continue;
      double a = sum<32>(product / (1. - u * terms[j].alpha));
      if (!lane) {
        double delta = copies * a * (r[x + j] - f.c);
        total += delta;
        double &y = out[int(r[paid + j])];
        y = first ? y + .25 * delta : .25 * delta;
      }
    }
  }
  up = sum<32>(up);
  down = sum<32>(down);
  if (lane)
    return {};
  return {f.c, .25 * (1. - total) / f.base, .25 * ((up - down) / (up + down))};
}
} // namespace paired_ticket

extern "C" __global__ void ticket_joint(const double *rows, const double *quad,
                                         double *dst) {
  using namespace paired_ticket;
  static_assert(ticket::pooled, "joint kernel requires shared ticket capacity");
  const int tid = threadIdx.x, h = tid / 32, lane = tid % 32;
  const double *r = rows + stride * blockIdx.x;
  double *out = dst + (N + 1) * blockIdx.x;
  __shared__ Pilot pilots[K];
  __shared__ Term terms[K * L];
  __shared__ Factor factors[K];
  Pilot f = pilot(r, h, lane);
  if (!lane)
    pilots[h] = f;
  __syncthreads();
  for (int j = tid; j < int(r[1]); j += 128)
    terms[j] = term(r, j, pilots);
  __syncthreads();
  Factor result = pair(r, quad, out, terms, h, lane, pilots[h]);
  if (!lane)
    factors[h] = result;
  __syncthreads();
  emit<128>(r, out, factors, tid);
}
