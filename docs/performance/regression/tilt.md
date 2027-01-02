# Tiny Probabilities in Single-Precision Trees

A [two-action search](../../../crates/device/tests/single.rs) gives each action 1,000 visits. Rewards are 0 and −1, priors are `2^-149` and 1, and the Gumbel transform gives a score gap of −105. In `f32`, `exp(-105)` rounds to zero. Dividing by `2^-149 + exp(-105)` before rounding gives 0.15173338. The old search still chose action zero but reported zero probability for action one and zero policy value. The correct policy value is about −0.15173338. Even a normal prior of `1e-35` lost a probability of about `2.51e-11`.

The [current calculation](../../../crates/device/src/kernel/tilt.rs) keeps the peak prior exact. For a positive prior and a product below the smallest normal `f32`, it can save the negative score gap in the weight slot. The [table search](../../../crates/device/src/kernel/policy.rs) rereads only marked rows. It restores tiny weights in `f64` before rounding each probability. A gap at or below −208 cannot survive normalization even with the smallest positive prior at the peak.

## Check the Rounding

The [deep search](../../../crates/bench/measurements/index.md#regression-tilt) has 17 distinct roots with five slots each. Columns from `sigma` onward store `f32` bit patterns. A CPU callback recorded the fresh predictions used to reconstruct the scale. The first repair changed 14 of 85 probabilities. All 31 tiny products now give the nearest `f32` probability to the double-precision reference for the same priors and gaps. Actions, visits, both values, and completed Q stayed identical.

The first repair stored tiny weights in units of `2^-149`. Keeping the peak exact restored a [tracking tie](../../../crates/device/src/kernel/tail_tests.rs) after counts of 2 and 1. At the original priors and gap of −105, rounding the scaled weight still put the second probability one `f32` step too low. Multiplying the probabilities by 10,067 and subtracting counts of 8,539 and 1,527 gave deficits of 0.5 and 0.49987793. Restoring the gap gives two deficits of 0.5. The larger prior wins.

Ordinary weights still add in `f32`. Take a prior of 1/4, four copies of `2^-26`, and a final prior of `3/4 − 2^-24`. Only the last gap differs from zero, at −88. Each small addition to 1/4 rounds back to 1/4. The last probability ends up three `f32` steps above the double-precision reference. Adding the four small terms first gives the reference. This scalar example illustrates order dependence. It sets no error bound.

## Cost on HW5

Rust 1.100.1 and CubeCL 0.11.4 ran on [HW5](../../../crates/bench/measurements/hardware.md) with driver 580.82.07. The [four blocks](../../../crates/bench/measurements/index.md#regression-tilt) rotated four builds through every position. `orig` lost tiny weights. `high` always carried two sums. `compact` kept the peak exact and reread marked rows. `lift` revisited the priors to recover tiny products. Each corrected build gave the same six output fingerprints on these workloads. Neither timing study exercised the [cooperative recurrent kernel](../../../crates/device/src/kernel/model/warp/track.rs).

Each process prepared one batch per case, timed the first call separately, warmed up for 350 ms plus two calls, then timed 67 calls. Each rebuilt the trees and returned all six columns to the host. Times include synchronization and decoding. Memory counts cover tree buffers alone. The table shows median times in milliseconds across four processes and median changes within blocks relative to `high`. Median and P95 use ranks 34 and 64 per process.

| Case | Roots × Actions | Visits | Depth | Compact Median / P95 | Median / P95 Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Binary | 1,024 × 2 | 64 | 9 | 1.615 / 1.777 | +1.33% / +7.15% |
| Short | 512 × 7 | 48 | 6 | 5.955 / 6.013 | +0.19% / +0.33% |
| Irregular | 257 × 19 | 47 | 7 | 4.457 / 4.490 | −0.62% / −0.71% |
| Wide | 128 × 131 | 32 | 4 | 21.613 / 21.668 | −1.89% / −2.12% |
| Deep | 256 × 5 | 256 | 14 | 51.170 / 51.265 | −0.01% / −0.25% |

The wide median beat `high` in all four blocks but trailed `orig` by 2.00%. Binary timing drifted. In one `compact` run the first eight calls took 23% longer at the median than the last eight. Four blocks cannot establish a general speedup.

## Restore the Gap

A [second run](../../../crates/bench/measurements/index.md#regression-tilt) paired `compact` (A) with the current calculation (B) in order AB, BA, BA, AB. Both used the [same probe](../../../crates/device/examples/tilt.rs), shapes, and timing protocol. Each process checked all six columns for repeatability. Only the `improved` fingerprint crossed build boundaries. It matched for every case, including the earlier deep search.

Each CSV row keeps the 67 samples in call order in nanoseconds. Times below are medians across four processes in milliseconds. Changes use the median of the four paired ratios. Throughput divides all timed roots by the sum of call times.

| Case | Compact Median / P95 | Guard Median / P95 | Median / P95 Change | Throughput Change |
| --- | ---: | ---: | ---: | ---: |
| Binary | 1.617 / 1.738 | 1.610 / 1.863 | +0.06% / +2.47% | +4.88% |
| Short | 5.963 / 6.076 | 5.870 / 5.933 | −1.52% / −2.44% | +1.68% |
| Irregular | 4.471 / 4.514 | 4.400 / 4.493 | −1.62% / −0.85% | +1.39% |
| Wide | 21.690 / 21.872 | 21.380 / 21.441 | −1.39% / −2.06% | +1.48% |
| Deep | 51.370 / 51.528 | 51.036 / 51.204 | −0.65% / −0.58% | +0.59% |

Binary P95 rose overall. Pairwise changes were +20.04%, +8.87%, −3.94%, and −13.20%. These four pairs on one synthetic table family leave the effect uncertain.

## Reproduce

The [analysis](tilt.py) uses the Python standard library. The Rust commands check the current implementation and repeat its measurements. The CUDA test run passed 299 library tests, 17 single-precision tests, and 28 recurrent tests. It skipped 39 ignored tests.

```sh
python3 docs/performance/regression/tilt.py
cargo test --locked --release --manifest-path crates/device/Cargo.toml --lib tail_tests
ARBOLEARN_TEST_CUDA=1 cargo test --locked --release --manifest-path crates/device/Cargo.toml --features cuda --lib --test single --test recurrent -- --test-threads=1
cargo run --locked --release --manifest-path crates/device/Cargo.toml --features cuda --example tilt
```
