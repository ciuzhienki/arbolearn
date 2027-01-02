// Linux lane simulator for forward.cu. One host thread and one stack per lane.
#include <array>
#include <cstdlib>
#include <ucontext.h>

struct Dim {
  unsigned x;
};
static Dim threadIdx{}, blockIdx{};
enum class Stop { run, vote, shuffle, sync, done };
struct Lane {
  ucontext_t context{};
  Stop stop;
  int line;
  unsigned data;
};
static std::array<Lane, 256> lanes;
static char stacks[256][32768];
static ucontext_t scheduler;

static unsigned pause_at(Stop kind, unsigned mask, unsigned x, int line) {
  if (mask != ~0u)
    std::abort();
  auto &lane = lanes[threadIdx.x];
  lane.stop = kind;
  lane.data = x;
  lane.line = line;
  if (swapcontext(&lane.context, &scheduler))
    std::abort();
  return lane.data;
}
#define __device__
#define __forceinline__ inline
#define __global__
#define __shared__ static
#define __clz(x) __builtin_clz(x)
#define __popc(x) __builtin_popcount(x)
#define __syncthreads() pause_at(Stop::sync, ~0u, 0, __LINE__)
#define __ballot_sync(mask, x) pause_at(Stop::vote, mask, x, __LINE__)
#define __shfl_sync(mask, x, k)                                                \
  pause_at(Stop::shuffle, (k) == 31 ? (mask) : 0u, x, __LINE__)
#include "forward.cu"
#include "packet.hpp"

struct Args {
  void (*kernel)(const U *, const double *, const U *, const Start *, U *,
                 double *, int);
  const Request *v;
  const U *source;
  Result *dst;
  U *cache;
};
static Args args{};
static void launch_lane() {
  auto &v = *args.v;
  if (args.kernel)
    args.kernel(v.cuts.data(), v.reward.data(), args.source, v.start.data(),
                args.dst->trace.data(), args.dst->earned.data(), v.b);
  else
    trace_pack(v.cuts.data(), v.ticket.data(), args.cache, v.b);
  lanes[threadIdx.x].stop = Stop::done;
}
static void setup(int j) {
  auto &lane = lanes[j];
  lane.stop = Stop::run;
  require(!getcontext(&lane.context));
  lane.context.uc_link = &scheduler;
  lane.context.uc_stack.ss_sp = stacks[j];
  lane.context.uc_stack.ss_size = sizeof stacks[j];
  lane.context.uc_stack.ss_flags = 0;
  makecontext(&lane.context, launch_lane, 0);
}

static void execute(int blocks, int threads, Args call) {
  args = call;
  for (int b = 0; b < blocks; b++) {
    blockIdx.x = b;
    for (int j = 0; j < threads; j++)
      setup(j);
    for (int phase = 0;; phase++) {
      require(phase < 256);
      for (int i = 0; i < threads; i++) {
        int j = (phase + b) & 1 ? threads - 1 - i : i;
        if (lanes[j].stop != Stop::run)
          continue;
        threadIdx.x = j;
        require(!swapcontext(&scheduler, &lanes[j].context));
      }
      int done = 0, waiting = 0;
      for (int w = 0; w < threads; w += 32) {
        Stop state = lanes[w].stop;
        U mask = 0;
        for (int k = 0; k < 32; k++) {
          auto &item = lanes[w + k];
          require(item.stop == state &&
                  (state == Stop::done || item.line == lanes[w].line));
          if (item.data)
            mask |= 1u << k;
        }
        if (state == Stop::done)
          done += 32;
        else if (state == Stop::sync)
          waiting += 32;
        else {
          require(state == Stop::vote || state == Stop::shuffle);
          U answer = state == Stop::vote ? mask : lanes[w + 31].data;
          for (int k = 0; k < 32; k++) {
            lanes[w + k].data = answer;
            lanes[w + k].stop = Stop::run;
          }
        }
      }
      if (done == threads)
        break;
      require(!done);
      if (waiting == threads)
        for (int j = 0; j < threads; j++) {
          require(lanes[j].line == lanes[0].line);
          lanes[j].stop = Stop::run;
        }
    }
  }
}
int main(int argc, char **argv) {
  require(argc == 2 || (argc == 3 && std::string(argv[2]) == "--cache"));
  Request v(integer(argv[1]));
  Result gold(v.n), out(v.n), time(v.n);
  std::vector<U> cache(v.n / 8, ~0u), tickets(2 * v.n);
  v.transpose(tickets);
  gold.poison();
  execute(1, 32, {trace_direct, &v, v.ticket.data(), &gold, nullptr});
  time.poison();
  execute(1, 32, {trace_time, &v, tickets.data(), &time, nullptr});
  out.restore(time, v.b);
  out.check(gold);
  execute(v.n / 128, 128, {nullptr, &v, nullptr, nullptr, cache.data()});
  for (auto entry : {trace_warp, trace_block, trace_ready}) {
    out.poison();
    execute(v.b, entry == trace_warp ? 32 : 256,
            {entry, &v, entry == trace_ready ? cache.data() : v.ticket.data(),
             &out, nullptr});
    out.check(gold);
  }
  gold.send();
  if (argc == 3)
    deliver(cache);
}
