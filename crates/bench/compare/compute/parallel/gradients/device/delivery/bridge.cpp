#include "../host.cpp"
#include "feed.cu"
#include <omp.h>
#include <sched.h>

static_assert(sizeof(int) == 4);

extern "C" int placements() {
  int cpus[4] = {-1, -1, -1, -1};
#pragma omp parallel num_threads(4)
  cpus[omp_get_thread_num()] = sched_getcpu();
  std::sort(cpus, cpus + 4);
  return cpus[0] < 0 ? 0 : int(std::unique(cpus, cpus + 4) - cpus);
}

// Only the single-thread lane simulator uses this context.
struct Context {
  double *rows, *out;
  const double *state, *quad, *saved;
  const int *plan, *replies;
  int path;
  bool step;
};
static Context sim;

static void bridge_lane(const double *, const double *, double *, double *, int,
                        int, int, int) {
  if (sim.step)
    ticket_step(sim.rows, sim.out);
  else if (sim.path == 3)
    delivery_restore(sim.saved, sim.out);
  else
    delivery_build(sim.rows, sim.state, sim.plan, sim.replies, sim.quad,
                   sim.out, sim.path);
}

static void cached_step(const double *r, const double *saved, double *out) {
  using namespace ticket;
  double p[N], z = 0.;
  for (int i = 0; i < int(r[0]); ++i) {
    p[i] = exp(r[logits + i]);
    z += p[i];
  }
  for (int i = 0; i < int(r[0]); ++i)
    out[i] = r[logits + i] + (saved[i] - p[i] / z) / 16.;
  out[N] = r[2] + (saved[N] - r[2]) / 16.;
}

extern "C" int deliver(double *rows, const double *state, const int *plan,
                       const int *replies, const double *quad, double *out,
                       const double *saved, int count, int path, int train,
                       int threads) {
  using namespace ticket;
  if (threads == 0) {
    sim = {rows, out, state, quad, saved, plan, replies, path, false};
    args = {bridge_lane, nullptr, nullptr, nullptr, nullptr, 0, 0, 0, 0};
    for (int pass = 0; pass <= train; ++pass) {
      sim.step = pass;
      for (blockIdx.x = 0; blockIdx.x < unsigned(count); ++blockIdx.x)
        run_cta(128, blockIdx.x % 2);
    }
    return 0;
  }
  int used = 0;
#pragma omp parallel for schedule(static)                                      \
    num_threads(threads) if (threads > 1) reduction(max : used)
  for (int i = 0; i < count; ++i) {
    used = omp_get_num_threads();
    double *dest = out + (N + 1) * i;
    const double *r = rows + stride * i;
    if (path == 3) {
      cached_step(r, saved + (N + 1) * i, dest);
    } else {
      delivery::Index index;
      delivery::fill<1>(rows, state, plan, replies, i, path, 0, index);
      evaluate(r, quad, dest, 1, 0, train);
    }
  }
  return used;
}
