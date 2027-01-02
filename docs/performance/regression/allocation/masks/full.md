# Full CPU Searches With Scan 98

Across 52 affine searches per CPU, [scan 98](README.md#three-changes-to-the-same-loop) reduced the median paired P50 by 1.3% to 1.8% relative to the original Rust scan. Four comparisons showed significant P50 regressions. The separate comparison with JAX still found higher Rust latency on both x86 hosts. These results apply to CPU searches with these affine models.

## Search Results

Each row compares scan 98 with one reference on one host. The P50 and P95 columns give the median of the case ratios. Below one favors scan 98. Rate is the median ratio of visits per second, where higher is better. Slower counts significant regressions. Within 5% counts cases where the upper endpoint of the 95% family interval is at most 1.05. Both counts give P50/P95.

| CPU | Reference | Cases | P50 | P95 | Rate | Slower | Within 5% |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Arm | Rust | 52 | 0.9873 | 0.9851 | 1.0134 | 2/1 | 52/48 |
| AMD | Rust | 52 | 0.9820 | 0.9833 | 1.0187 | 2/0 | 48/17 |
| Intel | Rust | 52 | 0.9835 | 0.9867 | 1.0101 | 0/0 | 6/11 |
| Arm | JAX | 12 | 0.6313 | 0.6257 | 1.5847 | 0/0 | 12/12 |
| AMD | JAX | 12 | 1.0389 | 0.9989 | 0.9628 | 10/1 | 6/2 |
| Intel | JAX | 12 | 1.2707 | 1.4895 | 0.8187 | 1/12 | 0/0 |

The [Rust panel](../../../../../crates/bench/measurements/samples.md) (`../builds/cases.csv`) ranges from one to 1,023 roots and two to 97 actions. The following cases account for every significant slowdown against the Rust control. Bold marks significant ratios.

| CPU | Case | Roots × Visits | Features × Actions | Allocation | P50 | P95 |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| Arm | 3 | 65 × 32 | 2 × 2 | Halving and tracking | **1.0055** | 1.0059 |
| Arm | 8 | 257 × 17 | 3 × 3 | Tracking throughout | **1.0214** | **1.0238** |
| AMD | 16 | 63 × 10 | 64 × 9 | Tracking throughout | **1.0129** | 0.9920 |
| AMD | 31 | 1 × 16 | 2 × 2 | Halving and PUCT | **1.0614** | 1.0535 |

The [JAX panel](../README.md#what-varies) fixes 255 roots, 64 visits, five features, and five actions. It crosses three allocation rules with two root schedules and two representations of the JAX model. On AMD, only the two `root-puct` cases avoided a significant P50 regression. The largest AMD gap was `root-uct-multi` at 1.123/1.133. On Intel that same case had the only significant P50 regression, and all 12 P95s were higher. A separate check of `uct-multi` with identical Rust builds found about 4 ms at P50 and 8 ms at P95 for both Intel workers, leaving the cause of the tail variation unresolved.

## Decision and Backend Checks

The [shared implementation](../../../../../crates/device/src/kernel/prior.rs) now uses scan 98. It reduced median latency in 132 of 156 paired cases. The four significant losses above span different workloads. Retain them in the regression suite. The implementation uses the same arithmetic for all row sizes and devices.

The [chance test](../../../../../crates/device/tests/recurrent/weights.rs) checks the expected payoff over 65 visits. The first expansion predicts zero and the remaining 64 visits split between two outcomes. The test covers masked slots, subnormal weights, a sum of finite weights that overflows, an infinite entry, and an empty probability distribution. It runs with both tree precisions. On [HW5](../../../../../crates/bench/measurements/hardware.md), the `forest`, `model`, `recurrent`, and `search` suites passed 133 tests with two ignored. This checks CUDA semantics. The latency results above cover only the CPU.

## Measurement and Resources

The [192 case summaries](../../../../../crates/bench/measurements/samples.md) (`full.csv`) retain the first 12 digits of each workload SHA-256. Full workload digests matched between workers and across hosts. On every Rust pair, the final outputs agreed byte for byte in all six fields, including shapes, types, and signed zeros. Actions and visits agreed exactly with both oracles. Across all runs the largest absolute error was 2.22 × 10⁻¹⁶. The `max_abs_error` column uses the separate NumPy transition check for the Rust panel and the independent JAX search for the JAX panel.

Each worker ran on one logical CPU on 27 December 2026 UTC. The two builds used Rust 1.100.1. The JAX comparison used version 0.12.2 with JIT enabled. Each memory range gives peak resident MiB across cases, including imports, compilation, and checks. The two scan columns belong to separate runs. Build IDs are the first 12 digits of the native extension SHA-256.

| CPU | Control ID | Scan ID | Control | Scan vs. Control | Scan vs. JAX | JAX |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Arm | `93f6e68f7fc8` | `08256c331959` | 42.8 to 46.4 | 42.8 to 45.8 | 42.8 to 44.6 | 375.8 to 420.1 |
| AMD | `1a139aaa4f73` | `4128b36accf6` | 41.6 to 42.8 | 41.3 to 42.9 | 41.8 to 42.4 | 358.3 to 401.2 |
| Intel | `9d34eb220502` | `f14fd1dacb38` | 41.2 to 43.0 | 41.4 to 43.4 | 41.6 to 42.2 | 355.8 to 395.5 |

The [driver](../../../../../crates/device/bench/regression.py) alternated worker order across 16 blocks of 41 calls after an initial call and five warmups. For each case, divide the 21st and 39th ordered durations by their paired reference values, then take the median of the 16 ratios for each statistic. Throughput uses the pooled median of 656 calls. The [one-sided sign test](../../../regression.md#how-the-gate-decides) applies Holm correction separately by CPU and seed. Seeds 777 and 52441 cover 16 and 36 Rust cases. Seed 20261227 covers all 12 JAX cases. The CSV keeps slower block counts, adjusted probabilities, and upper bounds for both latency metrics.

## Reproduce

Use the [release environment](../../../regression.md#reproduce) and an available logical CPU. From the repository root, build the archived [control](../../../../../crates/device/bench/masks/control.rs) and [candidate](../../../../../crates/device/bench/masks/98.patch) in a temporary copy of the same revision. The scanner snapshots omit unit tests. Other changes to the surrounding search can affect timing. Each gate writes its reports before returning status 1 on a slowdown.

```bash
work=$(mktemp -d)
mkdir "$work/tree"
tar --exclude=target --exclude=.venv --exclude=__pycache__ -cf - \
    Cargo.toml src crates/bench/{Cargo.toml,src} envs validation device/{Cargo.toml,src,python} |
    tar -x -C "$work/tree"
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS CARGO_PROFILE_RELEASE_LTO
bench=crates/device/bench/masks
target="$work/tree/device/src/kernel/prior.rs"
cp "$bench/control.rs" "$target"
python3 -m pip install --no-cache-dir --target "$work/control" --no-deps "$work/tree/device/python"
patch -s -F0 -o - "$bench/control.rs" <"$bench/98.patch" >"$target"
python3 -m pip install --no-cache-dir --target "$work/scan" --no-deps "$work/tree/device/python"
export PYTHONPATH="$work/scan:$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
cpu=1
taskset -c "$cpu" python3 docs/performance/regression/allocation/builds/replay.py \
    --measure "$work/control" "$work/panels"
taskset -c "$cpu" python3 crates/device/bench/regression.py --seed 20261227 --blocks 16 \
    --repeat 41 --gate --json "$work/multi.json" --case {,root-}{tracking,uct,puct}-multi{,-packed}
```
