#include "host.hpp"
#define __ffs __builtin_ffs
#include "layout.cu"

static long long int __double_as_longlong(double v) {
  long long bits;
  std::memcpy(&bits, &v, 8);
  return bits;
}
#define __clz __builtin_clz
static unsigned __ballot_sync(unsigned full, bool p) {
  unsigned result = unsigned(p) << (threadIdx.x & 31);
  for (int d = 1; d < 32; d *= 2)
    result |= unsigned(__shfl_down_sync(full, double(result), d));
  for (int d = 1; d < 32; d *= 2)
    result |= unsigned(__shfl_up_sync(full, double(result), d));
  return result;
}
static int __syncthreads_count(int p) {
  static int flags[256];
  flags[threadIdx.x] = p;
  __syncthreads();
  int n = 0;
  for (int v : flags)
    n += v;
  __syncthreads();
  return n;
}
#include "repair.cu"
using Data = std::vector<double>;
using Row = std::array<double, 10>;
constexpr int H = 2048, M = 256;
constexpr double a = .5 + 0x1p-53;

// Rows use the chronological coefficient order.
static Row row(int t, int i) {
  if (i == 0)
    return t ? Row{0, 0, a, .5, 0, 0, .5, 0, 0, .5}
             : Row{0, 0, 0, 0, -1, 1, .5, -1, 1, .5};
  if (i == 1)
    return {t >= H - 8 ? 0x1p-53 : 0., 0, 0, 0, 0, 0, .5, 0, 0, .5};
  if (i <= 4) {
    int period = i == 2 ? 8 : 6, j = t / 8;
    if (i != 4 && (M - j) % period == 0 && j != 124)
      return {0, 0, 1, 0, 0, 0, .5, 0, 0, .25};
    return {0, 0, 0, 0, 0, 0, .5, -0x1p-12, 1, .25};
  }
  double r = ((t + 7 * i) % 29 - 14) / 16.;
  return {r, 1., 0., -1., -r, -1. / 64., .25, r, 1. / 64., .75};
}

static bool same(const Data &x, const Data &y) {
  return x.size() == y.size() && !std::memcmp(x.data(), y.data(), 8 * x.size());
}

static void layout(const Data &src, Data &dst, int b, bool unpack) {
  blockDim.x = 128;
  auto copy = unpack ? blocks_unpack : blocks_pack;
  for (blockIdx.x = 0; blockIdx.x < dst.size() / 128; ++blockIdx.x)
    for (threadIdx.x = 0; threadIdx.x < 128; ++threadIdx.x)
      copy(src.data(), dst.data(), H, b, 8);
}

static double *stats;
template <bool sparse>
static void diagnose(const double *rows, const double *tail, double *out,
                     double *links, int h, int b, int k, int start) {
  auto run = sparse ? blocks_sparse_stats_8 : blocks_direct_stats_8;
  run(rows, tail, out, links, stats, h, b, k, start);
}

static void diagnostics(int b, bool sparse) {
  const int fixed[][12] = {{1, -1, -1, -1, 0, 0, 0, 251, 251, 251, 251, 0},
                           {0, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0},
                           {32, 32, 32, 0, 3, 24, 96, 251, 0, 0, 0, 0},
                           {41, 1, -1, -1, 1, 8, 41, 251, 124, 6, 6, 0}};
  for (int i = 0; i < b; ++i) {
    const double *v = stats + i * 12;
    for (int f = 0; f < 12; ++f) {
      assert(std::isfinite(v[f]));
      if (i < 2 || (i < 4 && sparse))
        assert(v[f] == fixed[i][f]);
    }
    assert(v[11] == 0 && v[10] <= v[9] && v[9] <= v[8] && v[8] <= v[7]);
    assert(v[4] >= 0 && v[4] <= (sparse ? 3 : 0));
  }
}

static void check(int b) {
  Data rows(10 * H * b), tail(3 * b), packed(rows.size(), NAN);
  for (int i = 0; i < b; ++i) {
    tail[i] = i == 1 ? 1. : 0.;
    tail[b + i] = i == 1 ? 0. : i == 5 ? -0. : 1.;
    tail[2 * b + i] = (i >= 2 && i <= 4) ? 0x1p-24 : i >= 5 ? 1. / 64. : 1.;
    for (int t = 0; t < H; ++t) {
      const Row input = row(t, i);
      for (int f = 0; f < 10; ++f)
        rows[(10 * t + f) * b + i] = input[f];
    }
  }
  layout(rows, packed, b, false);
  Data ref(6 * H * b, NAN), truth(3 * M * b, NAN), out(ref);
  blockIdx.x = 0;
  blockDim.x = 32;
  for (threadIdx.x = 0; threadIdx.x < 32; ++threadIdx.x) {
    serial_full(rows.data(), tail.data(), ref.data(), H, b);
    serial_links_8(rows.data(), tail.data(), out.data(), truth.data(), H, b, 4,
                   2);
  }
  assert(same(ref, out));
  for (const auto *data : {&truth, &ref})
    for (double v : *data)
      assert(std::isfinite(v));

  const Program methods[] = {blocks_newton_8, blocks_direct_8, blocks_sparse_8,
                             diagnose<false>, diagnose<true>};
  for (auto run : methods) {
    Data native(ref.size(), NAN), links(truth.size(), NAN), counts(12 * b, NAN);
    stats = counts.data();
    args = {
        run, packed.data(), tail.data(), native.data(), links.data(), H, b, 4,
        2};
    const bool measured = run == blocks_direct_8 || run == blocks_sparse_8;
    for (blockIdx.x = 0; blockIdx.x < unsigned(b); ++blockIdx.x)
      run_cta(M, (blockIdx.x & 1) ^ measured);
    std::fill(out.begin(), out.end(), NAN);
    layout(native, out, b, true);
    if (run == blocks_newton_8) {
      for (int j = 0; j < M; ++j) {
        assert(links[j] == (j < 251 ? 2 * a : 1.));
        assert(truth[j] == 1.);
      }
      assert(out[2 * b] > 0. && ref[2 * b] == 0.);
      if (b == 32)
        assert(out[1] != ref[1]);
    } else {
      assert(same(out, ref) && same(links, truth));
      if (!measured)
        diagnostics(b, run == diagnose<true>);
    }
  }
}

int main() {
  assert(chain_repair::changed(-0., 0.));
  assert(fma(.5, 1., a) == 1. && fma(.5, 2 * a, a) == 2 * a);
  check(1);
  check(32);
  std::cout << "Bitwise repair checks passed\n";
}
