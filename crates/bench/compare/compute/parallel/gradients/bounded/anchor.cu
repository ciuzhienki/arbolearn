// Compiled after the existing pooled ticket kernel.
namespace bounded_ticket {
using namespace ticket;
struct Atom {
  double release, plus, minus;
};
struct Pilot {
  double plus, minus;
  int start, count;
};

// Build the reduced list. The four warps have disjoint intervals. All
// arithmetic on the two complementary score coordinates is nonnegative.
__device__ Pilot prepare(const double *r, int h, Atom *atoms) {
  double b = 0., gap = 0., plus = 0., minus = 0.;
  for (int j = 0; j < int(r[1]); ++j) {
    int i = int(r[paid + j]);
    if (int(r[owner + i]) % (K + 1) == h)
      continue;
    double p = r[prior + i], m = r[x + j], v = r[q + j];
    b += p;
    gap += p * (m - s);
    plus += p * m * (1. + v);
    minus += p * m * (1. - v);
  }
  double a = plus + minus;
  plus *= 2. / a;
  minus *= 2. / a;
  double g = 1. - (1. - s) * b;
  int offset = 0, n = 0;
  for (int j = 0; j < h; ++j)
    offset += int(r[lengths + j]);
  for (int j = 0; j < int(r[lengths + h]); ++j) {
    int slot = int(r[tickets + offset + j]) / (K * L + 1);
    int i = int(r[paid + slot]);
    if (int(r[owner + i]) % (K + 1) != h)
      continue;
    double m = r[x + slot], v = r[q + slot];
    double left = g * m, right = gap + s * b * (1. - m);
    double retain = (g / (g + gap)) * ((1. - m) / (1. - s));
    atoms[offset + n++] = {
        1. - retain, (left * (1. + v) + right * plus) / (left + right),
        (left * (1. - v) + right * minus) / (left + right)};
  }
  return {plus, minus, offset, n};
}

__device__ double integrate(Pilot p, const Atom *atoms, int lane,
                            const double *quad) {
  if (!p.count)
    return (p.plus - p.minus) / (p.plus + p.minus);
  int order = (p.count + 1) / 2;
  const double *points = quad + order * (order - 1);
  double plus = 0., minus = 0.;
  for (int j = lane; j < order; j += 32) {
    double u = points[2 * j], weight = points[2 * j + 1];
    double prefix = 1., pos = 0., neg = 0.;
    for (int k = 0; k < p.count; ++k) {
      Atom v = atoms[p.start + k];
      double carry = 1. - u * v.release;
      pos = pos * carry + prefix * v.release * v.plus;
      neg = neg * carry + prefix * v.release * v.minus;
      prefix *= carry;
    }
    plus += weight * pos;
    minus += weight * neg;
  }
  if (!lane) {
    double product = 1., pos = 0., neg = 0.;
    for (int k = 0; k < p.count; ++k) {
      Atom v = atoms[p.start + k];
      product *= 1. - v.release;
      pos += v.plus;
      neg += v.minus;
    }
    plus += product * (pos / p.count);
    minus += product * (neg / p.count);
  }
  plus = sum<32>(plus);
  minus = sum<32>(minus);
  return (plus - minus) / (plus + minus);
}
} // namespace bounded_ticket

extern "C" __global__ void ticket_joint(const double *rows, const double *quad,
                                         double *dst) {
  using namespace bounded_ticket;
  static_assert(ticket::pooled, "joint kernel requires shared ticket capacity");
  ticket::team<32>(rows, quad, dst);
  __syncthreads();
  const int tid = threadIdx.x, h = tid / 32, lane = tid % 32;
  const double *r = rows + stride * blockIdx.x;
  __shared__ Atom atoms[K * L];
  __shared__ Pilot pilots[K];
  __shared__ double value[K];
  if (!lane)
    pilots[h] = prepare(r, h, atoms);
  __syncthreads();
  double v = integrate(pilots[h], atoms, lane, quad);
  if (!lane)
    value[h] = v;
  __syncthreads();
  if (!tid)
    dst[(N + 1) * blockIdx.x + N] =
        .25 * ((value[0] + value[1]) + (value[2] + value[3]));
}
