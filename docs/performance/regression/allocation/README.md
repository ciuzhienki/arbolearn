# Cross Root Allocation and Model Layout

On 27 December 2026 UTC the same inputs produced different latency rankings on three CPU hosts. On [HW1](../../../../crates/bench/measurements/hardware.md), Rust had lower median and P95 point estimates on all 36 workloads. For 255 roots with 64 visits, JAX had lower medians on both x86-64 hosts ([HW7](../../../../crates/bench/measurements/hardware.md) and [HW2](../../../../crates/bench/measurements/hardware.md)). That gap persisted across all 12 comparisons in the [AMD release retest](#amd-release-retest).

## What Varies

Use three [affine models](../../../../crates/device/bench/_regression/workloads.py). The binary model has two features and two actions, the middle one has five of each, and the wide model has 11 features and 17 actions. Use a depth limit of 24. For each model, cross the following settings.

* Use either sequential halving with up to 16 candidates or the same allocation rule throughout the tree. The latter names start with `root-`.
* Use policy tracking, UCT, or PUCT at nodes without halving.
* Let JAX gather one transition matrix by action, or run the alternative model. The binary alternative uses an explicit formula. The others evaluate all action heads together and then select one output. Rust always uses the indexed model. The two invocations provide separate observations of Rust latency.

Each pair on [Arm and Intel](../../../../crates/bench/measurements/index.md#regression-allocation) and [AMD](../../../../crates/bench/measurements/index.md#regression-allocation) carries a digest of the actual initial states, parameters, and search options before packing. All matching digests agreed across workers, reference representations, and hosts. All 108 original comparisons matched on actions and visit counts. The largest float64 discrepancy among the remaining four outputs was 2.22 × 10⁻¹⁶.

## Latency and Throughput

Each row summarizes 12 comparisons. The latency columns span the smallest and largest paired Rust/JAX ratios. Divide each block statistic before taking the median across 16 blocks. Throughput columns give the range of millions of visits per second from each worker's pooled median. Ranges include both the easiest and the most expensive allocation rules.

| CPU | Roots × Visits | Median Ratio | P95 Ratio | Rust Visits | JAX Visits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Arm | 65 × 32 | 0.588 to 0.770 | 0.581 to 0.762 | 1.76 to 2.71 | 1.05 to 2.07 |
| Arm | 255 × 64 | 0.691 to 0.996 | 0.686 to 0.980 | 0.61 to 2.37 | 0.46 to 2.01 |
| Arm | 131 × 32 | 0.422 to 0.823 | 0.420 to 0.820 | 0.72 to 1.29 | 0.30 to 0.98 |
| Intel | 65 × 32 | 0.981 to 1.406 | 1.074 to 1.372 | 1.64 to 4.31 | 1.86 to 4.04 |
| Intel | 255 × 64 | 1.348 to 2.096 | 1.551 to 2.030 | 0.78 to 2.84 | 1.03 to 3.53 |
| Intel | 131 × 32 | 0.638 to 1.297 | 0.773 to 1.327 | 0.60 to 1.47 | 0.50 to 1.54 |
| AMD | 65 × 32 | 0.956 to 1.095 | 0.957 to 1.407 | 1.69 to 2.92 | 1.81 to 2.96 |
| AMD | 255 × 64 | 1.153 to 1.478 | 1.279 to 1.628 | 0.70 to 2.51 | 0.85 to 3.43 |
| AMD | 131 × 32 | 0.692 to 1.063 | 0.781 to 1.226 | 0.92 to 1.64 | 0.64 to 1.57 |

The one-sided sign test with Holm correction flagged 15 medians and 20 P95s on Intel. On the AMD host it flagged 19 medians and 16 P95s, including both metrics for all 12 comparisons at 255 × 64. The family includes both metrics and all 18 cases in each invocation. On Intel only one median and three P95s had family interval upper bounds at or below 1.05. All bounds met that margin on Arm. The block intervals describe these runs. Load, CPU architecture, and software versions can differ between hosts.

Peak process RSS included interpreter startup, setup, and compilation. Rust used 42.6 to 44.7 MiB on Arm and 41.6 to 42.6 MiB on Intel. JAX used 368.3 to 421.7 MiB and 346.0 to 399.4 MiB respectively. Both used JAX 0.12.2. The Arm host used Python 3.14.4 and NumPy 2.3.5. The Intel host used Python 3.13.13 and NumPy 2.5.5. The Rust extension digests start with `c42fcb06b6c8` and `b646ec02dfe2`. These two builds predate sharing the short tracking path with roots without halving.

The HW2 run used that shared path (extension `182083ddec0b`). It used Python 3.14.2, JAX 0.12.2 and NumPy 2.5.5. Peak RSS ranged from 41.8 to 42.5 MiB for Rust and 350.3 to 405.5 MiB for JAX. The worker ran on one logical CPU of a shared virtual machine. Keep the x86-64 runs separate. The repeated gap motivates profiling the common path, but these runs cannot isolate the effect of the processor or the code change.

## AMD Release Retest

Both invocations in the [retest](../../../../crates/bench/measurements/index.md#regression-allocation) failed the [latency gate](../../regression.md#how-the-gate-decides). At 255 × 64 the default Rust release build took 4.1% to 29.1% longer than JAX at P50. The one-sided sign test detected a slowdown in all 12 comparisons after Holm correction. The two other P50 failures were `root-tracking-binary` and `root-tracking-binary-formula`.

Both HW2 sessions used Python 3.14.2, JAX 0.12.2 with JIT enabled, and NumPy 2.5.5. In all 36 comparisons the workload digest, model settings, and error measurements matched the [original AMD run](../../../../crates/bench/measurements/index.md#regression-allocation). Actions and visits still agreed exactly with JAX.

The new extension (`e52af008ce27`) packs surviving actions at each [halving cut](../../../../crates/device/src/kernel/halving.rs). Tracking and PUCT can reuse the counts, priors, and Q values from the current [decision row](../../../../crates/device/src/kernel/tracking.rs) to [complete missing values](../../../../crates/device/src/kernel/backup/completion.rs).

The table uses the same paired block ratios as the original runs. Counts give the number of significant Rust slowdowns out of 12 at a family level of 0.05. Each invocation covers 18 cases and both metrics.

| Roots × Visits | P50 Ratio | P95 Ratio | P50 Failures | P95 Failures |
| ---: | ---: | ---: | ---: | ---: |
| 65 × 32 | 0.836 to 1.079 | 0.841 to 1.052 | 2 | 0 |
| 255 × 64 | 1.041 to 1.291 | 0.910 to 1.268 | 12 | 5 |
| 131 × 32 | 0.643 to 0.981 | 0.603 to 0.987 | 0 | 0 |

The five P95 failures were `tracking-multi`, `root-uct-multi`, `tracking-multi-packed`, `uct-multi-packed`, and `puct-multi-packed`. In total the gate flagged 14 medians and five P95s, compared with 19 and 16 in the original run. A separate check of the 95% family intervals placed 22 median and ten P95 upper bounds at or below 1.05. The original counts were 13 and three. Passing the sign test alone gives no such bound.

The next table gives latency in milliseconds and throughput in millions of visits per second. Each worker pools 656 calls per case for these estimates. Peak process RSS ranged from 41.4 to 42.2 MiB for Rust and 347.5 to 403.1 MiB for JAX.

| Roots × Visits | Rust P50 | JAX P50 | Rust P95 | JAX P95 | Rust Visits | JAX Visits |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 65 × 32 | 0.650 to 1.212 | 0.685 to 1.147 | 0.712 to 1.690 | 0.765 to 1.646 | 1.72 to 3.20 | 1.81 to 3.04 |
| 255 × 64 | 6.060 to 18.895 | 4.737 to 18.142 | 6.328 to 23.616 | 5.212 to 21.411 | 0.86 to 2.69 | 0.90 to 3.45 |
| 131 × 32 | 2.544 to 4.215 | 2.634 to 6.562 | 2.729 to 5.570 | 3.161 to 7.984 | 0.99 to 1.65 | 0.64 to 1.59 |

Each session paired Rust with JAX independently. For `root-tracking-multi` the pooled JAX P95 alone fell from 31.960 ms to 21.411 ms between sessions. These runs cannot isolate the effect of either kernel change from differences in load on the shared host.

The [build comparison](builds/README.md) holds the Rust source fixed and pairs compiler settings within each run. At 255 × 64 separate JAX tests still flagged ten of the 12 medians with the [native CPU target](../../../../crates/bench/measurements/index.md#regression-allocation) and nine with [the FMA target feature](builds/README.md#fma-target-feature-against-jax).

The [CPU projection comparison](projections/README.md) uses default release settings on AMD and Arm. It covers all 52 Rust cases, including the small searches that slowed down and the separate FMA experiment. The [later JAX comparisons](projections/README.md#jax-comparisons-on-amd) still found a median slowdown in all four UCT cases at 255 × 64.

The [prior scan comparison](masks/README.md) isolates validation and normalization from the rest of the search. It includes legal moves from two games, late exclusions, chance rows, and weights close to the limits of binary64.

## Reproduce

Follow the [release setup](../../regression.md#reproduce) in a fresh checkout. The workers prepare root predictions and parameters before the first call. Rust consumes root indices on each call. Both return all six arrays on the host. Each worker makes one initial call and five warmups. Each timed block contains 41 calls. The [driver](../../../../crates/device/bench/regression.py) isolates workers, alternates their order, and checks that JAX used JIT. A detected slowdown exits with status 1 after writing the report.

Use Bash on a single available logical CPU. The first command replays the archived block statistics with the [checker](../affine-check.py). The final command checks the raw reports and exports a fresh CSV for one host.

```bash
check=docs/performance/regression/affine-check.py
for matrix in pairs amd amd-compact amd-native; do
    python3 -BS "$check" --csv "docs/performance/regression/allocation/$matrix.csv"
done
out=$(mktemp -d)
export PYTHONPATH="research/jax${PYTHONPATH:+:$PYTHONPATH}"
names=( {tracking,uct,puct}-{binary,multi,wide} root-{tracking,uct,puct}-{binary,multi,wide} )
other=()
for name in "${names[@]}"; do
    if [[ $name == *-binary ]]; then other+=("$name-formula"); else other+=("$name-packed"); fi
done
run=(taskset -c 1 python3 crates/device/bench/regression.py --seed 20261227 --blocks 16 --repeat 41 --gate)
"${run[@]}" --json "$out/indexed.json" --case "${names[@]}"
"${run[@]}" --json "$out/other.json" --case "${other[@]}"
python3 -BS "$check" --allocation "$out/indexed.json" "$out/other.json" > "$out/pairs.csv"
```
