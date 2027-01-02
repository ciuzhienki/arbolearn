#include "host.hpp"
using std::exp;
#define POOLED_TICKETS
#include "../device/target.cu"
#include "anchor.cu"

static void invoke(const double *r, const double *quad, double *out, double *,
                   int, int op, int, int) {
  if (op)
    ticket_step(r, out);
  else
    ticket_joint(r, quad, out);
}

extern "C" void simulate(const double *rows, const double *quad, double *out,
                         int count, int step) {
  for (int op = 0; op <= step; ++op) {
    args = {invoke, rows, quad, out, nullptr, count, op, 0, 0};
    for (int j = 0; j < count; ++j) {
      blockIdx.x = j;
      run_cta(128, (j + op) % 2);
    }
  }
}
