# Narrow Affine Projections on CPU

The [CPU projection loop](../../../../../crates/device/src/nn/affine/host.rs) now keeps accumulators for all output widths from one through eight. At 255 roots and 64 visits, all six cases had lower median wall time on both machines. The median ratio to the previous loop was 0.9013 on AMD and 0.9394 on Arm. A separate experiment with runtime FMA dispatch in the tree backup slowed down 35 of 52 cases on AMD. The library keeps the projection change alone.

## What Changed

The previous loop already handled widths one, two, four, and eight this way. [Build 58](../../../../../crates/bench/compare/settled/short-affine.patch) adds widths three, five, six, and seven. It preserves the order of additions within each column. An affine transition projects the state, then projects the policy and value. The five-feature, five-action cases use the new path for both operations.

[Build 59](../../../../../crates/bench/compare/settled/backup-fma.patch) changes only [tree backup](../../../../../crates/device/src/kernel/backup.rs). It checks for AVX and FMA once per ascent on x86-64 and uses the same `mul_add` expression on both paths. Build 60 combines 58 and 59. All workers used default release settings. The `native` prefix in worker names identifies an extension directory. The [compiler target experiments](../builds/README.md) used different builds.

The table gives the first 12 digits of each extension's SHA-256 digest. [HW2](../../../../../crates/bench/measurements/hardware.md) used NumPy 2.5.5. [HW1](../../../../../crates/bench/measurements/hardware.md) used NumPy 2.3.5.

| Host | Baseline | 58 | 59 | 60 |
| --- | --- | --- | --- | --- |
| AMD x86-64 | `fe09fea636ac` | `0df3fb3625a1` | `1b66bff18125` | `9798016f9e2f` |
| Arm AArch64 | `6a7b5aac9c50` | `60b29f30691d` | | |

## Paired Results

The three runs on 27 December 2026 UTC used the same [52 cases](../../../../../crates/bench/measurements/samples.md) (`../builds/cases.csv`) and [worker protocol](../builds/README.md#builds-and-controls). Each process checked all six output arrays at startup and the final timed result of every block. All output digests matched the case list on both hosts. The driver shuffled cases and worker order within each block. Runs `cb58` on AMD and `cost58` on Arm used seed 819207 and 13 blocks of 23 samples. Run `cb60` on AMD used seed 834700 and 13 blocks of 21 samples.

For each case, divide the candidate's block statistic by the control's in the same block. Take the median of those 13 ratios and then the median over cases. P95 uses the second largest sample in each block. The last two columns count wall time ratios above one among the 52 cases. These are point estimates from shared hosts.

| Run | Candidate / Control | CPU P50 | Wall P50 | Wall P95 | Slower P50 | Slower P95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `cb58` | 58 / Baseline | 0.9943 | 0.9947 | 0.9916 | 17 | 17 |
| `cost58` | 58 / Baseline | 0.9851 | 0.9852 | 0.9831 | 11 | 10 |
| `cb60` | 58 / Baseline | 0.9860 | 0.9862 | 0.9870 | 14 | 15 |
| `cb60` | 59 / Baseline | 1.0126 | 1.0125 | 1.0114 | 35 | 35 |
| `cb60` | 60 / Baseline | 0.9816 | 0.9815 | 0.9746 | 18 | 18 |
| `cb60` | 60 / 58 | 1.0027 | 1.0028 | 1.0026 | 28 | 29 |

Exactly 26 cases use a new projection width for the state or the action head. The table splits the wall P50 ratios for build 58 relative to the baseline by that condition. The last column covers the six cases with five features and five actions, a subset of the first group.

| Run | New Widths | Faster at New Widths | Other Widths | Faster at Other Widths | 255 × 64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `cb58` | 0.9258 | 24 of 26 | 1.0033 | 11 of 26 | 0.9013 |
| `cost58` | 0.9394 | 22 of 26 | 0.9940 | 19 of 26 | 0.9394 |
| `cb60` | 0.9181 | 25 of 26 | 0.9998 | 13 of 26 | 0.8912 |

The largest P50 regression for build 58 on AMD was case 0 in `cb58`. This case uses one root with 16 visits and tracking throughout the tree. Its ratio was 1.0501. On Arm the largest was 1.0063 for case 51 with 97 actions. The worst case on AMD changed to case 33 in `cb60`, with a ratio of 1.0216. The order and process mix varied between runs.

Build 59 alone improved only 17 of 52 medians. Case 33, PUCT with 257 roots and 17 visits, reached 1.1456. All six medians at 255 × 64 were slower. Adding runtime dispatch to build 58 split those six cases evenly and raised the median ratio across all 52 to 1.0028. Comparing 60 directly with 58 measures the extra change within the same run.

## JAX Comparisons on AMD

Both [build 58](../../../../../crates/bench/measurements/index.md#regression-allocation) and [build 61](../../../../../crates/bench/measurements/index.md#regression-allocation) failed the latency gate at 255 × 64. Build 58 used default release settings. Build 61 used the same source with `RUSTFLAGS='-C target-feature=+fma'` for the build, including Rust dependencies. Its extension digest starts with `4805fe8aa081`. Neither build includes the runtime dispatch patch from 59. The [target feature limitations](../builds/README.md#builds-and-controls) still apply.

The two runs used the [12-case protocol](../builds/README.md#fma-target-feature-against-jax) with seed 20261227, Python 3.14.2, NumPy 2.5.5, and JAX 0.12.2 with JIT enabled. All input digests and six output error measurements matched build 52. Actions and visit counts agreed exactly with JAX. The largest absolute error was 2.22 × 10⁻¹⁶.

Each cell gives the median Rust/JAX ratio across 16 paired blocks of 41 calls. **Bold** marks significant slowdowns after Holm correction over 24 tests per run. The two sessions paired Rust with JAX separately. Differences between columns cannot isolate the effect of a compiler setting.

| Case | 58 P50 | 58 P95 | 61 P50 | 61 P95 |
| --- | ---: | ---: | ---: | ---: |
| `tracking-multi` | **1.124** | **1.096** | 0.991 | 0.863 |
| `tracking-multi-packed` | **1.078** | 1.015 | 0.984 | 0.894 |
| `uct-multi` | **1.133** | 1.012 | **1.099** | 1.042 |
| `uct-multi-packed` | **1.128** | 1.056 | **1.071** | 0.894 |
| `puct-multi` | **1.074** | 0.937 | **1.045** | 1.022 |
| `puct-multi-packed` | **1.083** | 1.016 | 1.003 | 0.812 |
| `root-tracking-multi` | 1.012 | 0.964 | 0.901 | 0.885 |
| `root-tracking-multi-packed` | 1.015 | 0.998 | 0.879 | 0.859 |
| `root-uct-multi` | **1.145** | 1.096 | **1.116** | 1.093 |
| `root-uct-multi-packed` | **1.147** | 1.064 | **1.063** | 1.006 |
| `root-puct-multi` | 0.988 | 0.817 | 0.970 | 0.801 |
| `root-puct-multi-packed` | 0.963 | 0.896 | 0.957 | 0.901 |

Build 58 had eight P50 failures and one P95 failure. Build 61 had five P50 failures, covering all four UCT cases and `puct-multi`. No P95 slowdown reached significance for 61. Only two P95 upper bounds met the 1.05 margin for the 95% family intervals. Seven median bounds met that margin. The corresponding counts for 58 were one P95 and four medians.

The visits columns report millions of visits per second from each worker's pooled median. Peak process RSS includes setup and compilation.

| Build | Rust Visits | JAX Visits | Rust RSS (MiB) | JAX RSS (MiB) |
| ---: | ---: | ---: | ---: | ---: |
| 58 | 0.89 to 2.94 | 0.90 to 3.36 | 41.7 to 42.1 | 359.4 to 402.7 |
| 61 | 1.01 to 3.10 | 0.90 to 3.46 | 41.5 to 42.0 | 359.2 to 401.0 |

## Verify the Archive

The [archive](../../../../../crates/bench/measurements/index.md#regression-allocation) retains all 5,408 worker measurements in 416 rows. Each row stores vectors in block order for the calling thread's CPU time and elapsed wall time. One sample averages `max(1, 1800 // (batch * budget))` searches. Each block has an odd sample count. The median and P95 each select one sample. Storing its total duration in integer nanoseconds preserves the original per-search times exactly.

The [reader](../builds/replay.py) reconstructs worker order from each seed and checks the original CSV bytes against a SHA-256 digest. Run from the repository root with the Python standard library.

```bash
reader=docs/performance/regression/allocation/builds/replay.py
python3 -BS "$reader" --projections
for run in cb58 cost58 cb60; do
    python3 -BS "$reader" --raw "$run" | sha256sum
done
archive=docs/performance/regression/allocation
for build in 58 61; do
    python3 -BS "$archive/builds/multi.py" --csv "$archive/projections/amd$build-multi.csv"
done
```

For a [fresh two-build comparison](../builds/README.md#run-a-fresh-control), use separate source copies with the same compiler settings. The current source includes build 58. Reverse `crates/bench/compare/settled/short-affine.patch` with `patch -R -p1` in the baseline copy. Apply `crates/bench/compare/settled/backup-fma.patch` with `patch -p1` to a copy of the baseline for build 59 or to a copy of 58 for build 60. Install each extension in its own directory. The standard live control uses fresh workers per case and 16 blocks of 41 calls.

For a fresh JAX comparison, use the [single invocation for all 12 cases](../builds/README.md#replay-the-archive) once per extension. Use a separate output directory for each run. Only run build 61 on a host that supports its target features.
