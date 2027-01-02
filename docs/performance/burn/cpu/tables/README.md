# Burn Graph Tables and Tape Metadata

**The table change helped one additional x86-64 workload.** No individual case in the four-build screen showed a significant gain or slowdown after correction. Adding the tape change to the table change gave inconsistent results. The project still uses the published dependency.

## Compare the Changes

Each release build used a private copy of `burn-autodiff` 0.22.1 at the same path. The [measurements](../../../../../crates/bench/measurements/index.md#burn-cpu-tables) cover the original (`old`), two independent changes, and their combination (`both`).

- [Graph tables](../../../../../crates/bench/compare/burn/runtime-maps.patch) (`map`) use the existing `hashbrown` dependency for step and action tables, ancestry traversal, and graph memory. The keys are internal node IDs or references to them. The graph locator keeps its ordered maps. The earlier [collections experiment](../../../../../crates/bench/compare/cubecl/autodiff/autodiff-collections.patch) switched the crate's entire collection module, including checkpoint storage and distributed gradient maps.
- [Tape metadata](../../../../../crates/bench/compare/burn/tape-metadata.patch) (`meta`) builds a parent tree only when a selected step explicitly requests recomputation. Only such a request can reach a backup action. The earlier [tree experiment](../../../../../crates/bench/compare/cubecl/autodiff/autodiff-tree.patch) checked backup actions too.

**The metadata experiment still counted edges on this CPU.** We tried to skip those counts by checking the backward mode. With `std`, Burn 0.22.1 selects `BackwardMode::Distributed` in `src/tensor.rs` even for local training. The [hooks experiment](../../../../../crates/bench/compare/cubecl/autodiff/autodiff-hooks.patch) checked for actual distributed parameters. That earlier change could skip both the counts and the registration hook on local models. Here the active change closely resembles `tree`.

The [earlier timing table](../../../../../crates/bench/measurements/index.md#burn-control) includes the same two tasks, two methods, and 17 × 31 shape. Across these four cases the median training ratio was 0.9153 for `hash`, 0.9837 for `hooks`, and 0.9820 for `tree`. Use phase `hash` for collections and [the rerun](../README.md#longer-prediction-blocks) for the other two. Those builds ran 12 updates. The collection comparison had gradient checks off and kept both workers alive together. This experiment uses 35 updates, gradient checks, and isolated processes. The historical ratios cannot isolate the effects of changing the patch scope.

## Read the Results

We divided each candidate block median and nearest-rank P95 by the matching original value. We took the median of 12 ratios per case and then the median across the four cases. Throughput divides 595 training transitions or the number of live prediction states by the pooled median duration per build. Higher throughput and lower latency favor the candidate.

| Host | Change | Training Median | Training P95 | Training Throughput | Prediction Median | Prediction P95 | Prediction Throughput |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AArch64 | `map` | 0.9741 | 0.9758 | 1.0313 | 1.0063 | 1.0091 | 0.9878 |
| | `meta` | 1.0051 | 1.0074 | 0.9853 | 1.0000 | 0.9972 | 0.9943 |
| | `both` | 0.9664 | 0.9680 | 1.0374 | 1.0000 | 1.0000 | 1.0000 |
| x86-64 | `map` | 0.9731 | 0.9685 | 1.1168 | 0.9803 | 0.9862 | 1.4539 |
| | `meta` | 0.9897 | 0.9794 | 1.2437 | 0.9812 | 0.9839 | 1.0304 |
| | `both` | 0.9717 | 0.9639 | 1.0236 | 0.9974 | 0.9858 | 0.9172 |

One-sided sign tests kept ties in the denominator. We applied Holm correction to 48 comparisons per host and direction across three changes, four cases, two operations, and two latency metrics. The strongest gains won 11 of 12 pairs on each host (adjusted p = 0.1523).

Three of four cases per host favored `map` for the training median in both run orders. We also checked the geometric mean across four cases within each block after seeing the data. All 12 AArch64 blocks favored `map` over `old` on both training metrics. On x86-64 the counts fell to seven for the median and ten for P95. Comparing `both` directly with `map` gave training ratios of 1.0019 and 1.0039 on AArch64 and 1.0219 and 1.0023 on x86-64.

**Treat pooled throughput on x86-64 with caution.** Even the unchanged prediction path showed two timing ranges. For inventory with fixed returns, the original build had four block medians below 2.3 µs and eight above 3.5 µs. The table change had eight below and four above. These shifts can move the pooled median between ranges. The paired latency ratios also vary with the mix of fast and slow workers. These observations cannot identify the cause.

Peak worker RSS by build ranged from 8.42 to 8.62 MiB on AArch64 and 7.59 to 7.70 MiB on x86-64. Runnable wait peaked at 0.63% in training and 8.31% in prediction on AArch64, versus 6.44% and 18.96% on x86-64. We retained every block.

Within each host, all builds agreed on returned loss traces, legal Q values, greedy actions, policy scores, and final online and target weights. Across hosts only the loss traces differed, by at most 9.54 × 10⁻⁷. These repeated fits used one replay seed and one network.

## Check a Different Workload

A separate [40-pair run](../../../../../crates/bench/measurements/index.md#burn-cpu-tables) used Cliff Double DQN, seed 137, with 23 examples per step and 53 hidden units. Both hosts ran the same binaries as in the screen. Each paired observation used two new processes, with each build first 20 times. Ratios divide the table change by the original. Wins count strictly shorter times. The adjusted one-sided sign tests retain ties in the denominator and cover all eight rows together.

| Host | Operation | Metric | Median Ratio | Wins Out of 40 | Adjusted `p` |
| --- | --- | --- | ---: | ---: | ---: |
| AArch64 | Fit | Median | 0.9841 | 26 | 0.1614 |
| AArch64 | Fit | P95 | 0.9850 | 27 | 0.1154 |
| AArch64 | Predict | Median | 1.0000 | 19 | 1.0000 |
| AArch64 | Predict | P95 | 1.0000 | 20 | 1.0000 |
| x86-64 | Fit | Median | 0.9744 | 32 | 0.0007 |
| x86-64 | Fit | P95 | 0.9688 | 29 | 0.0225 |
| x86-64 | Predict | Median | 0.9848 | 27 | 0.1154 |
| x86-64 | Predict | P95 | 0.9807 | 23 | 0.6444 |

Training throughput rose from 314,066 to 319,600 transitions/s on AArch64 and from 515,650 to 528,486 on x86-64. Peak RSS changed from 10.54 to 10.52 MiB and 8.34 to 8.29 MiB respectively. Losses, Q values and both sets of weights agreed exactly on each host.

Prediction bypasses the changed tables. Its x86-64 median also improved in 27 of 40 pairs. Dividing each fit ratio by the corresponding prediction ratio left only 24 x86-64 pairs below one for each latency metric. This sensitivity check cannot attribute a small gain to a particular internal map. A useful upstream test would isolate graph traversal in the same executable, vary the number of tape nodes and retain an unchanged prediction control.

## Repeat the Experiment

Use the [private build procedure](../../../../../crates/bench/compare/cubecl/README.md#try-alternative-burn-internals) and the two patches above. Build `q_control` with `--release --features cpu-fast,mlp-plan`. Save the four binaries under their short names in `bins`. Apply the [table tests](../../../../../crates/bench/compare/burn/runtime-maps-tests.patch) to each test copy and the [metadata tests](../../../../../crates/bench/compare/burn/tape-metadata-tests.patch) only with the metadata patch. The combined copy passed all six tests. They cover reference lifetimes, traversal, recomputation, and simulated distributed parameters.

Run the [controller](replay.py) from the repository root on a dedicated CPU.

```bash
taskset -c 2 python3 -BS docs/performance/burn/cpu/tables/replay.py "$bins" > paired.csv
```

The controller runs lake and inventory with fixed returns and Double DQN. Seed 41 supplies 35 batches of 17 rows at hidden width 31. Each host first runs 16 workers twice through both operations. It then starts 192 independent processes in three shuffled Williams squares with order seed 181702. Within each case, every build occupies each position three times and immediately follows each other build three times. Each build precedes each other build six times.

Each timed worker warms up with 15 fits and 1,201 predictions, then times 99 fits and 4,001 predictions. Each request returns its final numerical output. Separate verification fits provide the weights before and after timing. The CSV lists one-based positions in `slots` and per-block times in nanoseconds. The `outputs` digest covers both operations and both sets of weights. Linux peak RSS includes earlier requests in the process.

Run the additional workload on the same core with the two named binaries.

```bash
taskset -c 2 python3 -B crates/bench/compare/training/control.py "$bins/map" \
    --reference "$bins/old" --task cliff --engine burn --method double \
    --steps 35 --batch 23 --hidden 53 --sync 8 --seed 137 --workers 1 \
    --blocks 40 --isolate-workers --repeat 65 --infer-repeat 1401 --warmup 15 \
    --warmup-ms 125 --first-operation train --order-seed 76222 --gate \
    --check-trace --diagnostics --json "$out/pairs.json"
```
