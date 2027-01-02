// x86-64, AVX2 and carry-less multiply. Input and output use packet.hpp.
#include "packet.hpp"
#include <chrono>
#include <immintrin.h>

using V = __m256i;
using Bits = std::uint64_t;

static void scalar(const Request &v, Result &dst) {
  for (int i = 0; i < v.b; i++) {
    U s = v.start[i];
    for (int t = 0; t < H; t++) {
      int j = i * H + t;
      U p = v.cuts[s * H + t], a = v.ticket[j] < p;
      U n = v.ticket[v.n + j] < v.cuts[(2 + 2 * s + a) * H + t];
      dst.trace[j] = s | (a << 1) | (n << 2);
      dst.trace[j + v.n] = a ? p : M - p;
      dst.earned[j] = v.reward[(2 * s + a) * H + t];
      s = n;
    }
  }
}
static inline V load(const U *p) { return _mm256_loadu_si256((const V *)p); }
static inline V pick(V bit, V no, V yes) {
  return _mm256_blendv_epi8(no, yes, bit);
}
static inline V below(V x, V y) {
  // The exact difference lies in [-2^31, 2^31-1].
  return _mm256_srai_epi32(_mm256_sub_epi32(x, y), 31);
}
template <bool across> static inline V cut(const Request &v, int t, int plane) {
  auto p = v.cuts.data() + t + plane * H;
  if constexpr (across)
    return _mm256_set1_epi32(int(*p));
  else
    return load(p);
}
struct Maps {
  V a0, a1, n0, n1;
};
template <bool across>
static inline Maps table(const Request &v, const U *tickets, int t, int j) {
  V u = load(tickets + j), z = load(tickets + j + v.n);
  auto p = [&](int i) { return cut<across>(v, t, i); };
  V a0 = below(u, p(0)), a1 = below(u, p(1));
  return {a0, a1, below(z, pick(a0, p(2), p(3))),
          below(z, pick(a1, p(4), p(5)))};
}
template <bool across>
static inline void emit(const Request &v, Result &dst, int t, int j, V s, V a,
                        V n) {
  V p = pick(s, cut<across>(v, t, 0), cut<across>(v, t, 1));
  V mass = pick(a, _mm256_sub_epi32(_mm256_set1_epi32(INT32_MIN), p), p);
  auto bit = [](V m, int k) {
    return _mm256_and_si256(m, _mm256_set1_epi32(k));
  };
  V tag = _mm256_or_si256(bit(s, 1), _mm256_or_si256(bit(a, 2), bit(n, 4)));
  _mm256_storeu_si256((V *)(dst.trace.data() + j), tag);
  _mm256_storeu_si256((V *)(dst.trace.data() + j + v.n), mass);
  for (int k = 0; k < 8; k += 4) {
    auto take = [&](V m, __m256d x, __m256d y) {
      auto four =
          k ? _mm256_extracti128_si256(m, 1) : _mm256_castsi256_si128(m);
      return _mm256_blendv_pd(x, y,
                              _mm256_castsi256_pd(_mm256_cvtepi32_epi64(four)));
    };
    auto r = [&](int q) {
      const double *base = v.reward.data() + q * H + t;
      if constexpr (across)
        return _mm256_broadcast_sd(base);
      else
        return _mm256_loadu_pd(base + k);
    };
    _mm256_storeu_pd(dst.earned.data() + j + k,
                     take(s, take(a, r(0), r(1)), take(a, r(2), r(3))));
  }
}

// The alternate layout has consecutive tapes at one time. Broadcast the model.
static void across(const Request &v, const U *tickets, Result &dst) {
  V state[4];
  for (int b = 0; b < v.b; b += 8) {
    int tmp[8];
    for (int j = 0; j < 8; j++)
      tmp[j] = -int(v.start[b + j]);
    state[b / 8] = _mm256_loadu_si256((V *)tmp);
  }
  for (int t = 0; t < H; t++)
    for (int b = 0; b < v.b; b += 8) {
      int j = t * v.b + b;
      auto m = table<true>(v, tickets, t, j);
      V s = state[b / 8], n = pick(s, m.n0, m.n1);
      emit<true>(v, dst, t, j, s, pick(s, m.a0, m.a1), n);
      state[b / 8] = n;
    }
}

struct Pack {
  Bits a0, a1, n0, n1;
};
static inline Bits bits(V m) {
  return unsigned(_mm256_movemask_ps(_mm256_castsi256_ps(m)));
}
static inline Pack pack(const Request &v, int j) {
  Pack m{};
  for (int i = 0; i < 64; i += 8) {
    auto x = table<false>(v, v.ticket.data(), (j + i) % H, j + i);
    m.a0 |= bits(x.a0) << i;
    m.a1 |= bits(x.a1) << i;
    m.n0 |= bits(x.n0) << i;
    m.n1 |= bits(x.n1) << i;
  }
  return m;
}
static inline Bits states(Bits a, Bits pass, U start) {
  // Multiply by all ones over GF(2), then shift to exclusive parity.
  auto product = _mm_clmulepi64_si128(_mm_cvtsi64_si128(std::int64_t(a)),
                                      _mm_set1_epi64x(-1), 0);
  Bits parity = Bits(_mm_cvtsi128_si64(product)) << 1;
  Bits g = parity & ~pass;
  return (((g | pass) + g + start) ^ pass) ^ parity;
}
static inline V expand(Bits x) {
  V shifts = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
  V bits = _mm256_srlv_epi32(_mm256_set1_epi32(int(x & 255)), shifts);
  return _mm256_srai_epi32(_mm256_slli_epi32(bits, 31), 31);
}
template <bool prepared>
static void carry(const Request &v, const Pack *cache, Result &dst) {
  for (int b = 0; b < v.b; b++) {
    U initial = v.start[b];
    for (int t = 0; t < H; t += 64) {
      int j = b * H + t;
      Pack p = prepared ? cache[j / 64] : pack(v, j);
      Bits pass = p.n0 ^ p.n1;
      Bits s = states(p.n0, pass, initial);
      Bits a = p.a0 ^ ((p.a0 ^ p.a1) & s);
      Bits n = p.n0 ^ (pass & s);
      initial = n >> 63;
      for (int i = 0; i < 64; i += 8)
        emit<false>(v, dst, t + i, j + i, expand(s >> i), expand(a >> i),
                    expand(n >> i));
    }
  }
}
static void exhaustive() {
  for (U code = 0; code < 65536; code++) {
    Bits a = 0, b = 0;
    for (int i = 0; i < 8; i++) {
      a |= Bits((code >> (2 * i)) & 1) << i;
      b |= Bits((code >> (2 * i + 1)) & 1) << i;
    }
    for (U s = 0; s <= 1; s++) {
      Bits words = states(a, b, s);
      U x = s;
      for (int i = 0; i < 8; i++) {
        require(x == ((words >> i) & 1));
        x = ((a >> i) & 1) ^ (((b >> i) & 1) & x);
      }
      require(x == ((words >> 8) & 1));
    }
  }
}

int main(int argc, char **argv) {
  if (argc == 1) {
    exhaustive();
    return 0;
  }
  require(argc == 2 || argc == 4);
  Request v(integer(argv[1]));
  Result gold(v.n), dst(v.n), transposed(v.n);
  scalar(v, gold);
  std::vector<Pack> cache(v.n / 64);
  std::vector<U> tickets(2 * v.n);
  v.transpose(tickets);
  auto prepare = [&]() {
    for (int j = 0; j < v.n; j += 64)
      cache[j / 64] = pack(v, j);
  };
  prepare();
  const char *names[] = {"direct", "carry",  "pack", "ready",
                         "split",  "across", "time"};
  int count = v.b == 1 ? 5 : 7;
  auto run = [&](int arm) {
    switch (arm) {
    case 0:
      scalar(v, dst);
      break;
    case 1:
      carry<false>(v, nullptr, dst);
      break;
    case 2:
      prepare();
      break;
    case 3:
      carry<true>(v, cache.data(), dst);
      break;
    case 4:
      prepare();
      carry<true>(v, cache.data(), dst);
      break;
    case 5:
      v.transpose(tickets);
      across(v, tickets.data(), transposed);
      dst.restore(transposed, v.b);
      break;
    case 6:
      across(v, tickets.data(), transposed);
      break;
    }
  };
  auto check = [&](int arm) {
    if (arm == 2)
      carry<true>(v, cache.data(), dst);
    if (arm == 6)
      dst.restore(transposed, v.b);
    dst.check(gold);
  };
  for (int arm = 0; arm < count; arm++) {
    dst.poison();
    transposed.poison();
    run(arm);
    check(arm);
  }
  if (argc == 4) {
    int cycles = integer(argv[2]), repeat = integer(argv[3]);
    std::vector<long long> ns;
    ns.reserve(count * count * cycles);
    for (int cycle = 0; cycle < count * cycles; cycle++)
      for (int slot = 0; slot < count; slot++) {
        int arm = (slot + cycle) % count;
        run(arm);
        auto start = std::chrono::steady_clock::now();
        for (int j = 0; j < repeat; j++) {
          run(arm);
          asm volatile("" ::: "memory");
        }
        auto end = std::chrono::steady_clock::now();
        ns.push_back(
            std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
                .count());
        check(arm);
      }
    int k = 0;
    for (int cycle = 0; cycle < count * cycles; cycle++)
      for (int slot = 0; slot < count; slot++)
        std::fprintf(stderr, "%d\t%d\t%s\t%d\t%lld\n", cycle, slot,
                     names[(slot + cycle) % count], repeat, ns[k++]);
  }
  gold.send();
}
