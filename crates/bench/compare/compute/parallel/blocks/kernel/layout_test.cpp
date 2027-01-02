// Host checks for the address permutation and bit-preserving copies.
#include <cassert>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

struct Dim {
  unsigned x;
};
static Dim blockIdx, threadIdx, blockDim;
#define __global__
#define __device__
#define __forceinline__ inline
#define __ffs __builtin_ffs
#include "layout.cu"

constexpr unsigned threads = 128;

static unsigned expected(unsigned plain, unsigned h, unsigned b, unsigned l,
                         unsigned fields) {
  const unsigned i = plain % b;
  const unsigned t = plain / b / fields;
  const unsigned f = plain / b % fields;
  return ((i * l + t % l) * fields + f) * (h / l) + t / l;
}

// Check both directions independently of the inverse function.
static void transfer(unsigned h, unsigned b, unsigned l, unsigned fields) {
  const unsigned n = h * b * fields;
  constexpr double poison = -12345.;
  std::vector<double> src(n), dst(n + 256, poison);
  for (unsigned p = 0; p < n; ++p)
    src[p] = double(p);
  const std::uint64_t probes[] = {0x8000000000000000ULL, 0x7ff8000000001234ULL,
                                  1, 0x7ff0000000000000ULL,
                                  0xfff0000000000000ULL};
  std::memcpy(src.data(), probes, sizeof probes);
  const auto move = fields == 10 ? blocks_pack : blocks_unpack;
  blockDim.x = threads;
  const unsigned blocks = (n + threads - 1) / threads;
  for (blockIdx.x = 0; blockIdx.x <= blocks; ++blockIdx.x) {
    for (threadIdx.x = 0; threadIdx.x < threads; ++threadIdx.x)
      move(src.data(), dst.data() + 128, h, b, l);
  }
  for (unsigned p = 0; p < n; ++p) {
    const unsigned q = expected(p, h, b, l, fields);
    assert(!std::memcmp(&src[fields == 10 ? p : q],
                        &dst[128 + (fields == 10 ? q : p)], 8));
  }
  for (unsigned p = 0; p < 128; ++p) {
    assert(dst[p] == poison && dst[128 + n + p] == poison);
  }
}

// One bit per chronological cell suffices to check a permutation.
static void coverage(unsigned h, unsigned b, unsigned l, unsigned fields) {
  const unsigned n = h * b * fields;
  std::vector<bool> seen(n);
  chain_layout::Pair warp[32];
  for (unsigned tid = 0; tid < n; ++tid) {
    auto pair = chain_layout::locate(tid, h, b, l, fields);
    assert(pair.plain < n && pair.blocked < n);
    assert(!seen[pair.plain]);
    seen[pair.plain] = true;
    assert(pair.blocked == expected(pair.plain, h, b, l, fields));
    // Four aligned consecutive words on each side fill a 32-byte sector.
    const unsigned lane = tid & 31;
    warp[lane] = pair;
    assert(pair.plain == (warp[lane & ~3u].plain | (lane & 3)));
    if (b == 1 && h / l == 2)
      assert(pair.blocked == (warp[lane & ~9u].blocked | ((lane & 1) << 1) |
                              ((lane >> 3) & 1)));
    else
      assert(pair.blocked == (warp[lane & ~24u].blocked | ((lane >> 3) & 3)));
  }
  if (n <= 1048576)
    transfer(h, b, l, fields);
}

static void invalid() {
  blockIdx.x = threadIdx.x = 0;
  blockDim.x = threads;
  const int shapes[][3] = {
      {-1, 1, 1},   {0, 1, 1},         {3, 1, 1},   {4096, 1, 64}, {128, 0, 8},
      {128, -1, 8}, {2048, 104858, 8}, {128, 1, 0}, {128, 1, -1},  {128, 1, 2},
      {8, 1, 16},   {2048, 1, 1},      {2048, 1, 4}};
  for (auto move : {blocks_pack, blocks_unpack}) {
    const double value = 1.;
    double guard = 0.;
    for (const auto &shape : shapes) {
      move(&value, &guard, shape[0], shape[1], shape[2]);
      assert(guard == 0.);
    }
  }
}

int main() {
  static_assert(sizeof(double) == 8);
  invalid();
  const auto first = chain_layout::locate(8, 16, 1, 8, 10);
  assert(first.plain == 80 && first.blocked == 1);
  const auto second = chain_layout::locate(16, 128, 32, 64, 6);
  assert(second.plain == 32 && second.blocked == 2);
  for (unsigned fields : {6u, 10u}) {
    for (unsigned h : {128u, 512u, 2048u}) {
      for (unsigned l : {8u, 16u, 64u}) {
        for (unsigned b : {1u, 32u, 256u, 1024u})
          coverage(h, b, l, fields);
      }
    }
    for (unsigned b : {1u, 2u, 7u, 8u, 31u, 33u}) {
      for (unsigned l : {1u, 4u, 8u, 16u, 64u}) {
        transfer(128, b, l, fields);
        transfer(l, b, l, fields);
      }
    }
  }
  std::cout << "Layout coverage and direct transfers OK\n";
}
