// The host check uses the existing single-thread CTA scheduler.
#include "host.hpp"
using std::exp;
#include "target.cu"

static void simulate(const double *r, const double *quad, double *out, double *,
                     int count, int mode, int, int) {
  if (mode == 1)
    ticket_row(r, quad, out, count);
  else if (mode == 2)
    ticket_fold(r, quad, out);
  else if (mode == 3)
    ticket_warp(r, quad, out);
  else
    ticket_step(r, out);
}

extern "C" void evaluate(const double *r, const double *quad, double *out,
                         int count, int mode, int train) {
  using namespace ticket;
  if (mode) {
    args = {simulate, r, quad, out, nullptr, count, mode, 0, 0};
    const unsigned blocks = mode == 1 ? (count + 31) / 32 : count;
    for (blockIdx.x = 0; blockIdx.x < blocks; ++blockIdx.x)
      run_cta(mode == 1 ? 32 : 128, blockIdx.x % 2);
    if (train) {
      args.b = 4;
      for (blockIdx.x = 0; blockIdx.x < unsigned(count); ++blockIdx.x)
        run_cta(128, !(blockIdx.x % 2));
    }
    return;
  }
  for (int j = 0; j < count; ++j) {
    Factor f[K];
    double scratch[32];
    row<1>(r, quad, out, f, scratch);
    if (train) {
      double p[N], z = 0.;
      for (int i = 0; i < int(r[0]); ++i) {
        p[i] = exp(r[logits + i]);
        z += p[i];
      }
      for (int i = 0; i < int(r[0]); ++i)
        out[i] = r[logits + i] + (out[i] - p[i] / z) / 16.;
      out[N] = r[2] + (out[N] - r[2]) / 16.;
    }
    r += stride;
    out += N + 1;
  }
}

extern "C" int pooled() { return ticket::pooled; }

extern "C" const char *compiler() { return __VERSION__; }

#ifdef __x86_64__
#include <cpuid.h>
extern "C" const char *processor() {
  static char brand[49]{};
  for (unsigned i = 0; i < 3; ++i) {
    unsigned words[4];
    if (!__get_cpuid(0x80000002u + i, words, words + 1, words + 2, words + 3))
      return "unknown";
    std::memcpy(brand + i * 16, words, 16);
  }
  return brand;
}
#endif
