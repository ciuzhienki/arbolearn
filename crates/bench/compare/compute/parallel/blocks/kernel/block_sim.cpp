// One host thread schedules a separate stack for every lane of a CTA.
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <ucontext.h>
#include <vector>
using std::fabs;
using std::fma;
using std::sqrt;

struct Dim {
  unsigned x;
};
static Dim threadIdx{}, blockDim{}, blockIdx{};
enum class Stop { ready, shuffle, barrier, finished };
struct Lane {
  ucontext_t ctx{};
  Stop stop = Stop::ready;
  double data = 0.;
  int shift = 0;
  int call = 0;
};
static std::array<Lane, 256> lanes;
static ucontext_t scheduler{};
static std::array<std::array<char, 32768>, 256> stacks;
static void suspend(Stop state, int line) {
  auto &lane = lanes[threadIdx.x];
  lane.stop = state;
  lane.call = line;
  if (swapcontext(&lane.ctx, &scheduler))
    std::abort();
}
static double shuffle(unsigned mask, double x, int shift, int line) {
  assert(mask == 0xffffffffu && shift != 0 && std::abs(shift) < 32);
  auto &lane = lanes[threadIdx.x];
  lane.data = x;
  lane.shift = shift;
  suspend(Stop::shuffle, line);
  return lane.data;
}
#define __device__
#define __forceinline__ inline
#define __global__
#define __shared__ static
#define BLOCKS_HOST
#define __shfl_up_sync(mask, x, d) shuffle(mask, x, -(d), __LINE__)
#define __shfl_down_sync(mask, x, d) shuffle(mask, x, d, __LINE__)
#define __syncthreads() suspend(Stop::barrier, __LINE__)
#include "serial.cu"
// The second source consumes the row definitions from the serial solver.
#include "blocks.cu"
namespace chain_blocks {
double staged[4096];
}

using Program = void (*)(const double *, const double *, double *, double *,
                         int, int, int, int);
struct Args {
  Program run;
  const double *rows, *tail;
  double *out, *links;
  int h, b, k, start;
};
static Args args{};
static void start_lane() {
  args.run(args.rows, args.tail, args.out, args.links, args.h, args.b, args.k,
           args.start);
  lanes[threadIdx.x].stop = Stop::finished;
}
static void initialize(unsigned j) {
  auto &lane = lanes[j];
  lane.stop = Stop::ready;
  if (getcontext(&lane.ctx))
    std::abort();
  lane.ctx.uc_link = &scheduler;
  lane.ctx.uc_stack.ss_sp = stacks[j].data();
  lane.ctx.uc_stack.ss_size = stacks[j].size();
  lane.ctx.uc_stack.ss_flags = 0;
  makecontext(&lane.ctx, start_lane, 0);
}
static void run_cta(unsigned n, bool flip) {
  std::fill_n(chain_blocks::staged, 4096,
              std::numeric_limits<double>::quiet_NaN());
  blockDim.x = n;
  for (unsigned j = 0; j < n; ++j)
    initialize(j);
  for (unsigned cycle = 0; cycle < 20000; ++cycle) {
    unsigned done = 0, waiting = 0;
    for (unsigned i = 0; i < n; ++i) {
      unsigned j = flip ? n - 1 - i : i;
      if (lanes[j].stop != Stop::ready)
        continue;
      threadIdx.x = j;
      if (swapcontext(&scheduler, &lanes[j].ctx))
        std::abort();
    }
    for (unsigned w = 0; w < n; w += 32) {
      Stop kind = lanes[w].stop;
      for (unsigned j = w; j < w + 32; ++j) {
        assert(lanes[j].stop == kind);
        if (kind != Stop::finished)
          assert(lanes[j].call == lanes[w].call);
      }
      if (kind == Stop::finished)
        done += 32;
      else if (kind == Stop::barrier)
        waiting += 32;
      else {
        assert(kind == Stop::shuffle);
        double val[32];
        for (int r = 0; r < 32; ++r) {
          auto &lane = lanes[w + r];
          assert(lane.shift == lanes[w].shift);
          int partner = r + lane.shift;
          val[r] = partner >= 0 && partner < 32 ? lanes[w + partner].data
                                                : lane.data;
        }
        for (int r = 0; r < 32; ++r) {
          lanes[w + r].data = val[r];
          lanes[w + r].stop = Stop::ready;
        }
      }
    }
    if (done == n)
      return;
    assert(done == 0);
    if (waiting == n) {
      for (unsigned j = 0; j < n; ++j) {
        assert(lanes[j].call == lanes[0].call);
        lanes[j].stop = Stop::ready;
      }
    }
    flip = !flip;
  }
  throw std::runtime_error("CTA did not complete");
}
#define ENTRY(L)                                                               \
  case L: {                                                                    \
    Program p[4] = {blocks_newton_##L, blocks_posterior_##L,                   \
                    blocks_jacobi_##L, blocks_midpoint_##L};                   \
    return p[rule];                                                            \
  }
static Program find(int l, int rule) {
  assert(rule >= 0 && rule < 4);
  switch (l) {
    ENTRY(1);
    ENTRY(4);
    ENTRY(8);
    ENTRY(16);
    ENTRY(64);
  }
  throw std::runtime_error("L");
}
struct Guard {
  std::vector<double> a;
  int n;
  explicit Guard(int size)
      : a(size + 128, std::numeric_limits<double>::quiet_NaN()), n(size) {}
  double *ptr() { return a.data() + 64; }
  void send() {
    for (int i = 0; i < n + 128; ++i) {
      assert((i < 64 || i >= n + 64) ? std::isnan(a[i]) : std::isfinite(a[i]));
    }
    std::cout.write(reinterpret_cast<char *>(ptr()), n * 8);
    assert(std::cout);
  }
};
int main() {
  int h, b, k, start, l, method;
  while (std::cin.read(reinterpret_cast<char *>(&h), 4)) {
    for (int *t : {&b, &k, &start, &l, &method})
      if (!std::cin.read(reinterpret_cast<char *>(t), 4))
        return 1;
    assert(h > 0 && h <= 2048 && b >= 1 && b <= 64 && k >= 0 && k <= 256 &&
           (start >= 0 && start <= 2));
    Program entry = find(l, method);
    int m = h / l;
    assert(m >= 1 && m <= 256 && !(m & (m - 1)) && h % l == 0);
    std::vector<double> rows(10 * h * b), tail(3 * b);
    for (auto *a : {&rows, &tail})
      if (!std::cin.read(reinterpret_cast<char *>(a->data()), a->size() * 8))
        return 2;
    Guard out(6 * h * b), links(3 * b * m);
    args = {entry, rows.data(), tail.data(), out.ptr(), links.ptr(),
            h,     b,           k,           start};
    for (int i = 0; i < b; ++i) {
      blockIdx.x = i;
      run_cta(std::max(32, m), i % 2);
    }
    out.send();
    links.send();
  }
}
