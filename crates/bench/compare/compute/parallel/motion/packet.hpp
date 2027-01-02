// Fixed little-endian wire contract for the CPU and the CUDA lane check.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

using U = unsigned;
using Start = unsigned long long;
constexpr int H = 2048;
constexpr U M = 1u << 31;
static_assert(sizeof(U) == 4 && sizeof(Start) == 8 && sizeof(double) == 8);

inline void require(bool ok) {
  if (!ok)
    throw std::runtime_error("trace contract");
}
template <class T> void receive(std::vector<T> &data) {
  require(std::fread(data.data(), sizeof(T), data.size(), stdin) ==
          data.size());
}
template <class T> void deliver(const std::vector<T> &data) {
  require(std::fwrite(data.data(), sizeof(T), data.size(), stdout) ==
          data.size());
}
inline int integer(const char *arg) {
  int n = std::stoi(arg);
  require(n > 0 && n <= 1024 && std::to_string(n) == arg);
  return n;
}
struct Request {
  int b, n;
  std::vector<U> cuts;
  std::vector<double> reward;
  std::vector<U> ticket;
  std::vector<Start> start;
  explicit Request(int b)
      : b(b), n(b * H), cuts(6 * H), reward(4 * H), ticket(2 * n), start(b) {
    U one = 1;
    require(*(unsigned char *)&one == 1 && (b == 1 || b == 8 || b == 32));
    receive(cuts);
    receive(reward);
    receive(ticket);
    receive(start);
    require(std::fgetc(stdin) == EOF && !std::ferror(stdin));
    for (U x : cuts)
      require(x <= M);
    for (double x : reward)
      require(std::isfinite(x));
    for (U x : ticket)
      require(x < M);
    for (Start s : start)
      require(s <= 1);
  }
  void transpose(std::vector<U> &to) const {
    for (int t = 0; t < H; t++)
      for (int i = 0; i < b; i++) {
        int x = i * H + t, y = t * b + i;
        to[y] = ticket[x];
        to[n + y] = ticket[n + x];
      }
  }
};
struct Result {
  std::vector<U> trace;
  std::vector<double> earned;
  explicit Result(int n) : trace(2 * n), earned(n) {}
  void poison() {
    std::fill(trace.begin(), trace.end(), ~0u);
    std::memset(earned.data(), 0xff, 8 * earned.size());
  }
  void restore(const Result &time, int b) {
    int n = b * H;
    for (int i = 0; i < b; i++)
      for (int t = 0; t < H; t++) {
        int x = i * H + t, y = t * b + i;
        trace[x] = time.trace[y];
        trace[n + x] = time.trace[n + y];
        earned[x] = time.earned[y];
      }
  }
  void check(const Result &gold) const {
    require(trace == gold.trace && earned.size() == gold.earned.size() &&
            !std::memcmp(earned.data(), gold.earned.data(), 8 * earned.size()));
  }
  void send() const {
    deliver(trace);
    deliver(earned);
  }
};
