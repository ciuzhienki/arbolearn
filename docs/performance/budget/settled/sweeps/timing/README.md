# When Does Proving the Winner Save Time?

The [fixed-sweep experiment](../README.md) showed that hard bounds can save complete simulator trials. Here the [release executable](../../../../../../crates/bench/compare/settled/sweeps/timing/measure.rs) times both public recommendation methods on the same inputs, with all allocation and bound checks included.

**Bounded recommendation was faster in 137 of 144 paired blocks on complete CartPole and Pendulum episodes. It was slower in 95 of 96 blocks on the inexpensive controls.** The known-safe binary task saved 44.4% of its trials and still took longer. For cheap simulators, prefer `recommend`. Use `recommend_bounded` for costly trials only when the caller can guarantee the complete backed-up return range, including on draws the planner might skip.

## One Paired CPU Run

A is `recommend` and B is `recommend_bounded`. Speedup is the median of the 24 paired A/B block-time ratios. Each P95 is the nearest-rank latency of a call returning one or 32 actions. P95 is in microseconds. Throughput counts total roots per second. Both columns show A → B. Faster pairs count wins for B out of 24.

| Task | Roots per Call | A/B | P95 | Throughput | Faster Pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| CartPole 8 × 16 | 1 | 1.217 | 1,367 → 1,186 | 1,481 → 1,746 | 21 |
| CartPole 8 × 16 | 32 | 1.100 | 27,600 → 23,362 | 1,455 → 1,614 | 24 |
| Pendulum 8 × 16 | 1 | 1.125 | 3,452 → 3,140 | 336.94 → 373.18 | 20 |
| Pendulum 8 × 16 | 32 | 1.136 | 92,299 → 74,728 | 376.95 → 432.84 | 24 |
| Pendulum 48 × 4 | 1 | 1.157 | 5,105 → 4,381 | 238.86 → 275.68 | 24 |
| Pendulum 48 × 4 | 32 | 1.129 | 142,489 → 128,313 | 245.43 → 276.94 | 24 |
| Binary, safe payout known | 1 | 0.707 | 5.10 → 6.98 | 301,320 → 214,292 | 0 |
| Binary, safe payout known | 32 | 0.766 | 145.96 → 199.68 | 305,717 → 230,762 | 1 |
| All tied, loose bounds | 1 | 0.331 | 2.02 → 6.12 | 485,142 → 161,338 | 0 |
| All tied, loose bounds | 32 | 0.319 | 116.20 → 334.03 | 358,154 → 114,938 | 0 |

The [protocol](protocol.md) requires a speedup above one in each combination of seed block and order, plus no P95 regression. All six controller cells passed, with lower P95 in each. Both inexpensive tasks had higher P95 at both batch sizes. The 32-root controller cases have only 24 calls per method. Their P95 is the second slowest and warrants replication. These timings describe one x86-64 CPU, pinned to logical core zero, using Rust 1.100.1 and standard Cargo release settings. The temporary VM ran no other experiments during measurement. After timing, all 1,920 records from the fixed-sweep test matched the earlier run exactly. Contention on the underlying host could still vary.

Both methods returned identical physical actions in all 640 checks outside the timing window. Trial counts and environment steps matched the earlier independent replay on every common root. The [work table](../../../../../../crates/bench/measurements/index.md#budget-settled-timing) stores one copy after checking both batch sizes. The [block times](../../../../../../crates/bench/measurements/index.md#budget-settled-timing) and [call quantiles](../../../../../../crates/bench/measurements/samples.md) (`latency.csv`) feed the [summary](../../../../../../crates/bench/measurements/samples.md) (`summary.csv`), including paired quartiles, per-order medians, P50, P95, and throughput. Timings reuse the same two blocks of 32 roots. They say nothing about unseen policy quality or GPU speed.

## Compare the Two Runs

The [first shared loop](../../../../../../crates/bench/measurements/samples.md) (`first/summary.csv`) checked for a new root inside the slot loop. The current caller owns the frontier, starts each root once, and computes its two possible visit probabilities once per batch. The first run recorded 143 wins in 144 controller pairs and none in 96 inexpensive pairs. Both runs passed the same six controller cells. The trial counts and environment steps matched exactly.

These were separate virtual machines. In five of six controller cells, **both** methods had higher absolute P95 in the second run. Compare A and B within each run. The [controlled regression study](../../../../regression/sweeps/README.md) compares loop versions on the same machine.

## Reproduce

Recompute both tables from archived measurements using only the Python standard library.

```sh
study=crates/bench/compare/settled/sweeps/timing
report=docs/performance/budget/settled/sweeps/timing
for run in "$report" "$report/first"
do
  python3 -BS "$study/report.py" "$run" | cmp - "$run/summary.csv" || exit 1
done
```

To collect fresh data, run on an otherwise idle Linux host from a clean checkout. The temporary example is removed on exit. The final directory contains the raw probe output and compact tables.

```sh
(
  set -eu
  study=crates/bench/compare/settled/sweeps/timing
  out=$(mktemp -d)
  probe=examples/measure.rs
  test ! -e "$probe" && test ! -L "$probe" || exit 1
  (set -C; cat "$study/measure.rs" > "$probe")
  trap 'rm -f "$probe"' EXIT
  export CARGO_INCREMENTAL=0 CARGO_TARGET_DIR="$out/target"
  cargo build --locked --release -p arbolearn --example measure
  cpu=$(python3 -BS -c 'import os; print(min(os.sched_getaffinity(0)))')
  for cell in cart:1 binary-safe:32 pendulum48:1 tie:32 pendulum8:1 \
              cart:32 binary-safe:1 pendulum48:32 tie:1 pendulum8:32
  do
    task=${cell%:*}
    batch=${cell#*:}
    taskset -c "$cpu" "$out/target/release/examples/measure" "$task" "$batch" > "$out/$task-$batch.csv"
  done
  python3 -BS "$study/report.py" "$out" "$out" > "$out/summary.csv"
  printf '%s\n' "$out"
)
```
