# Exact Means for Repeated Observations

An interrupted option can reach the same successor after different durations. The [empirical model](../../../src/rl/mdp/_empirical.rs) used to round each conditional reward and discount after every observation. In the [regression](../../../tests/option_model_replay.rs), three prefixes earn 2⁵⁴, 1, and −2⁵⁴. Depending on order the control reports 0, 1/3, or 1. At zero it chooses a primitive worth 1/4. The candidate chooses the option worth 1/3 in all six orders.

The [halving root](../../../src/sampled/_schedule/halving/batch.rs) already used a full exact accumulator per action. Both callers now share a [sample total](../../../src/root/_samples/total.rs). A repeated value or a sum and its exact residual fit inline. Before an update would lose a bit, the total switches to a 560-byte accumulator. Readout uses one word when the two parts combine exactly. Otherwise [long division](../../../src/root/_samples.rs) stops after the significant bits and the rounding bit. Any nonzero remainder or lower word still breaks a tie.

## Reproduce

Use a disposable copy of the revision introducing the [probe](../../../crates/bench/examples/sample_totals.rs). The [control patch](sample-totals-control.patch) restores online model means, full storage during halving, and full division. Build both versions with the same toolchain.

```sh
cargo build --release -p arbolearn-bench --example sample_totals --target-dir target/candidate
git apply --check docs/performance/regression/sample-totals-control.patch
git apply docs/performance/regression/sample-totals-control.patch
cargo build --release -p arbolearn-bench --example sample_totals --target-dir target/control
git apply --reverse docs/performance/regression/sample-totals-control.patch
target/control/release/examples/sample_totals --halving extreme 8192
target/candidate/release/examples/sample_totals --halving extreme 8192
```

Repeat with each case and size in the CSV files. Use `--empirical variable 1024` for a model case. The original runs used separate executables for the same two workloads. These measurements predate the later change to successor probabilities. The reconstruction keeps that change in both builds. Every tested model has a single successor with probability 24/24.

Each process discards three warmups and reports the 11th and 20th of 21 ordered measurements. Run eight pairs for sizes below 8,192 and four otherwise. Start with the control in pairs 1, 4, 5, and 8. Divide control time by candidate time in each pair and take the median of the ratios. **Above one favors the candidate.** Each cell gives the median ratio first and the P95 ratio second.

## Halving

The [144 pairs](../../../crates/bench/measurements/index.md#regression-sample-totals) cover setup, submissions, elimination, final readout, and disposal. With seed 421 and `n` actions, the `15n + 1` draws include one unpaired return. Times are block means in nanoseconds per search. Fingerprints cover action IDs, visits, means, and probabilities before and after pairing. All matched across hosts and builds.

| Actions | AArch64 Fixed | Variable | Extreme | `x86-64` Fixed | Variable | Extreme |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 2.859 / 2.731 | 1.641 / 1.614 | 1.657 / 1.628 | 2.800 / 2.616 | 1.177 / 1.200 | 1.027 / 0.943 |
| 128 | 2.915 / 2.817 | 1.672 / 1.661 | 1.615 / 1.607 | 2.855 / 2.741 | 1.291 / 1.273 | 1.263 / 1.082 |
| 8,192 | 3.399 / 3.353 | 1.789 / 1.787 | 1.565 / 1.564 | 3.286 / 3.493 | 2.050 / 1.687 | 1.213 / 1.187 |
| 65,536 | 3.555 / 3.638 | 1.940 / 1.957 | 1.432 / 1.410 | 3.979 / 4.308 | 2.263 / 1.946 | 1.472 / 1.312 |

The first compact version still used full division and lost time on variable and extreme inputs. This repeat compares the complete change with the original control. Fixed returns improved both statistics in all 48 pairs. AArch64 also improved every variable and extreme pair. On x86-64 the candidate won 21 of 24 variable pairs and 19 of 24 extreme pairs at the median. With eight actions and extreme returns it lost five P95 comparisons. Its median ratio was 0.942 when it ran first and 1.151 when it ran second.

## Peak Memory

Each Linux process read its own `VmHWM` just before exiting. The files include peaks in KiB for the whole process, including validation outside the timer. Other systems can run the probe without this reading. At 65,536 actions the median peaks were as follows.

| Returns | AArch64 Control | AArch64 Candidate | `x86-64` Control | `x86-64` Candidate |
| --- | ---: | ---: | ---: | ---: |
| Fixed | 46,280 | 12,284 | 45,152 | 10,914 |
| Variable | 46,558 | 11,378 | 45,214 | 10,850 |
| Extreme | 46,152 | 48,368 | 45,150 | 48,018 |

Extreme returns begin with 2⁵⁴, 1, and an odd multiple of 2⁻⁵⁴. Each action needs its full accumulator by the third draw. These allocations alone occupy 35 MiB at the largest size. The root keeps all slots until it finishes, including eliminated actions.

## Cost of Accurate Model Fitting

The [160 model pairs](../../../crates/bench/measurements/index.md#regression-sample-totals) rotate 24 observations by the state index modulo 24. Fit and freeze times are in microseconds. At 8,192 states, consecutive integer rewards gave 3,753 incorrect control means. Fractional rewards with varying discounts gave 7,167 reward and 4,779 discount mismatches. Under cancellation every reward differed. The candidate matched `Branch::from_returns` bit for bit in all pairs. Both share division code, so a [separate test](../../../src/root/_samples.rs) checks against full bitwise division.

At 8,192 states the candidate cost more time in every case at the median of paired ratios. Cancellation added a median 3.50 ms on AArch64 and 3.09 ms on x86-64. These workload timings do not measure training or policy quality.

| Observations | AArch64 Total Time Ratio | `x86-64` Total Time Ratio |
| --- | ---: | ---: |
| Fixed | 0.987 / 0.987 | 0.963 / 0.997 |
| Integer counts | 0.945 / 0.942 | 0.834 / 0.917 |
| Variable | 0.926 / 0.926 | 0.895 / 0.904 |
| Cancellation | 0.945 / 0.947 | 0.948 / 0.927 |
