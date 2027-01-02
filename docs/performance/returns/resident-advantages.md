# V-Trace Advantages at the Limits of Double Precision

Two operations on a single edge could lose a finite advantage before the trajectory scan began. The [regressions](../../../crates/device/tests/advantages.rs) use the same root policy, recorded action, and bootstrap on CPU and CUDA.

- **Subnormal discount.** Let `e = f64::EPSILON` and `d = (rho * task_discount) * gamma`, where `rho` is the clipped ratio of the current action. For `d = 2^-1023 × (1 + 2e)` and a child value of `2^1023 × (1 − 2e)`, the product rounds to one. Adding it to a centered reward of −1 then gives zero. The [checked Rust edge](../../../src/rl/returns/_vtrace.rs) now uses [`Backup::apply`](../../../src/utility.rs) to fuse that addition, matching the [CUDA lookup](../../../crates/device/src/cuda/targets/traces.rs). The two paths recover `−4e²` for `rho = 1` and `rho = 0.5`. An effective discount of zero still ignores the child.
- **Overflow before rounding.** Let `m = 2^1023`. With reward `m`, baseline `−0.49999999999999994 × m`, discount 0.5, child `0.9999999999999998 × m`, and unit ratio, rounding the reward difference first puts the sum at the overflow threshold. Retaining the low part gives `f64::MAX`. The [scalar test](../../../src/rl/returns/_vtrace/_tests.rs) also raises the child to `m` and checks that a true overflow still fails.

For an unpriced edge the ordinary path keeps the same compensated subtraction and fused multiply-add. A non-finite result triggers the existing [two-word calculation for policy costs](../../../crates/device/src/cuda/targets/traces/charges.rs) with zero cost. The CPU replaces only failed coordinates. For a [priced advantage](../../../src/rl/returns/_vtrace/_regularized.rs), the CPU also includes the low part after multiplying by the ratio.

**Even the low word can lose a small correction.** Consider a reward of `2^970`, baseline `−f64::MAX`, unit ratio and discount, and child value −1. The exact sum is one below the overflow midpoint `2^1024 − 2^970` and rounds to `f64::MAX`. Rescaling keeps the intermediate values finite, but the low word must already hold the scaled equivalent of `−2^970`. Adding the scaled −1 to that word rounds it away. A separate arithmetic simulation of both retries gave overflow here. The GPU tests did not exercise this case.

## Cost of the Overflow Retry on HW5

The [timing test](../../../crates/device/tests/target_policy/trajectories/resident.rs) uses ordinary finite inputs without a policy cost. Every call takes the ordinary path. The three builds differ in the recovery code available to the CUDA kernel.

- **A** includes the subnormal fix. On overflow it retries the original subtraction with the reward and baseline each multiplied by `rho` first. The child uses the stored discount `d`.
- **B** adds the two-word retry at the original scale, then tries one eighth if necessary.
- **C** goes straight to one eighth in the unpriced kernel. Only an overflow on the ordinary path can reach this branch. A policy charge can cancel a large term, so priced kernels keep both attempts. C passed all eight CPU and CUDA advantage tests, including a clipped result of `0.5 × f64::MAX` and a true overflow reported at row zero.

### First Lookup

**Both retries increased the first lookup time.** The first shape has eight steps and one lane. Each comparison used a fresh set of 16 process pairs with the same A executable. The smaller penalty for C comes from a separate run. The table gives medians in milliseconds. No process pair compared B directly with C.

| Candidate | Median for A | Median for Candidate | Paired Ratio | Slower Pairs |
|---|---:|---:|---:|---:|
| B | 39.72 | 55.38 | 1.385 [1.335, 1.502] | 16 / 16 |
| C | 38.81 | 46.10 | 1.210 [1.140, 1.288] | 14 / 16 |

The timed call starts after preparing the policy and recording. It includes any first-use compilation, device execution, validation, and transfer of the result to the host. These timings cannot separate those costs.

### Warm Lookups

Each column gives the median of the process statistics, with A first and its paired candidate second. Latencies are in microseconds. Throughput counts millions of decisions per second at each process's median latency. The payload counts only the resident recording. Peak device memory and CPU latency were outside this comparison.

| Steps × Lanes | Roots | Payload (Bytes) | Builds | Median | P95 | Throughput |
|---|---:|---:|---|---:|---:|---:|
| 8 × 1 | 64 | 272 | A / B | 56.48 / 56.39 | 73.34 / 73.31 | 0.1416 / 0.1419 |
| 8 × 1 | 64 | 272 | A / C | 54.81 / 57.02 | 73.44 / 73.63 | 0.1460 / 0.1403 |
| 257 × 127 | 4,096 | 1,053,856 | A / B | 159.63 / 159.77 | 176.73 / 180.66 | 204.49 / 204.30 |
| 257 × 127 | 4,096 | 1,053,856 | A / C | 162.93 / 163.18 | 183.73 / 185.07 | 200.34 / 200.02 |
| 2,048 × 8 | 64 | 528,584 | A / B | 104.78 / 104.75 | 120.10 / 121.73 | 156.37 / 156.42 |
| 2,048 × 8 | 64 | 528,584 | A / C | 102.06 / 104.51 | 119.54 / 120.92 | 160.55 / 156.77 |
| 256 × 1,024 | 8,192 | 8,464,192 | A / B | 578.10 / 577.69 | 608.56 / 612.69 | 453.46 / 453.87 |
| 256 × 1,024 | 8,192 | 8,464,192 | A / C | 584.07 / 617.59 | 616.82 / 645.07 | 448.82 / 424.47 |

Divide the candidate latency by A **within each process pair** before taking the median ratio. Values above one mean the candidate took longer. The scan control starts with the edges already constructed. Both methods return the complete host column.

| Steps × Lanes | Ratio | Median | P95 | Scan Median / P95 |
|---|---|---:|---:|---:|
| 8 × 1 | B / A | 0.999 [0.942, 1.050] | 1.034 [0.920, 1.178] | 1.018 / 1.056 |
| 8 × 1 | C / A | 1.017 [0.965, 1.094] | 1.027 [0.890, 1.165] | 1.021 / 1.071 |
| 257 × 127 | B / A | 0.991 [0.952, 1.062] | 1.024 [0.939, 1.079] | 0.992 / 1.016 |
| 257 × 127 | C / A | 1.003 [0.947, 1.076] | 1.033 [0.909, 1.134] | 0.990 / 1.062 |
| 2,048 × 8 | B / A | 1.001 [0.944, 1.084] | 1.016 [0.919, 1.088] | 0.995 / 0.972 |
| 2,048 × 8 | C / A | 1.005 [0.994, 1.060] | 1.011 [0.928, 1.101] | 1.025 / 1.022 |
| 256 × 1,024 | B / A | 0.987 [0.961, 1.044] | 1.000 [0.937, 1.041] | 0.995 / 1.009 |
| 256 × 1,024 | C / A | 1.033 [0.977, 1.093] | 1.051 [0.958, 1.093] | 1.017 / 1.012 |

All warm lookup intervals include one. C's recorded lookup ratios are consistently above one, with the largest increases at 256 × 1,024. Its median rose by 3.3% and its P95 by 5.1% in paired comparisons. A modest slowdown remains possible.

An earlier four-pair pilot of B against A showed a much larger P95 increase at 257 × 127. The ratios were 0.684, 4.044, 0.970, and 2.405, with a median of 1.688. The scan control also spiked to 9.829 in the second pair. The other three pilot shapes had P95 ratios between 0.929 and 0.948. The cause remains unresolved. In the follow-up B had lower P95 in 7 of 16 pairs.

The brackets use the fourth and thirteenth ordered ratios out of 16. This gives 97.87% coverage for a single population median under independent draws from a continuous distribution. All pairs ran on the same GPU, so timing drift can affect coverage. The 64 warm calls in a process estimate its median and nearest-rank P95. They do not add independent process pairs. With only four pilot pairs even the entire sample range gives 87.5% nominal coverage.

## Reproduce

Run the new `advantages` regressions on C. Use the same timing test source and release settings for all three builds. Save each test executable before building the next one. On an idle GPU run the four pilot pairs in order AB, BA, AB, BA. For the first follow-up repeat BA, BA, AB, AB four times. For the second repeat CA, CA, AC, AC four times. Start a fresh process for each letter.

```sh
cargo test --release --manifest-path crates/device/Cargo.toml --features cuda --locked --test advantages
cargo test --release --manifest-path crates/device/Cargo.toml --features cuda --locked --test target_policy --no-run
"$test_binary" --ignored --nocapture --test-threads=1 resident_advantage_pairs
```

The test fixes the seed at 9742, uses 16 actions, and sets gamma to 0.97 and lambda to 0.85. It alternates `recorded` and `ready` for eight warmup rounds and 64 timed rounds per shape. Each first result must match the independent [CPU recurrence](../../../crates/device/tests/target_policy/trajectories.rs) to absolute error below `1e-12`. Every later result must equal that first array. The largest reported error was `4.441e-16`. Policy, value, and output checksums matched across all 72 processes.

Each `resident` row reports steps, lanes, roots, method, median and P95 in microseconds, throughput, maximum absolute error, payload bytes, the three checksums, and the first recorded lookup in microseconds. The last field repeats on the scan row.
