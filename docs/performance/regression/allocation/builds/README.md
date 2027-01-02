# CPU Build Settings for Affine Search

On [HW2](../../../../../crates/bench/measurements/hardware.md), the build with `+fma` had lower median wall time than the default release build in all 52 cases in run 52. The median ratio across cases was 0.922. These short runs describe one shared virtual machine. In a [separate test against JAX](#native-cpu-target-against-jax), the native CPU target still failed the latency gate.

## Builds and Controls

All four builds used the same Rust source and the default features of the [Python extension](../../../../../crates/device/python/Cargo.toml), `pool` and `vector-tanh`. Each build changed at most one release setting. The last column gives the first 12 digits of the extension's SHA-256 digest.

| Build | Setting | Extension |
| --- | --- | --- |
| 48 | Default release | `e52af008ce27` |
| 50 | `RUSTFLAGS='-C target-cpu=native'` | `a4d93c08bc44` |
| 51 | `CARGO_PROFILE_RELEASE_LTO=thin` | `f8a02ecb34c4` |
| 52 | `RUSTFLAGS='-C target-feature=+fma'` | `70a77c339815` |

On this target `+fma` also enables prerequisite features. Changing the target rebuilds Rust dependencies and can change code generation throughout the extension. These measurements cannot isolate the contribution of a single instruction. The default build remains unchanged. Only run a specialized build on a machine that supports its target features.

On 27 December 2026 UTC each run pinned one persistent interpreter per build to logical CPU 1. Each interpreter prepared all [52 cases](../../../../../crates/bench/measurements/samples.md) (`cases.csv`) with one search worker and a depth limit of 24. Cases with width two used the [shuffled binary model](../../../../../crates/device/bench/affine.py) with seed 777. The others used [random affine models](../../../../../crates/device/bench/affine_wide.py) with seed 52441. A `root-` prefix uses the interior rule at the root. The other cases use sequential halving with up to 16 candidates.

The driver shuffled the case order in each block and the worker order within each case. It ran one worker at a time. The shuffle seeds were 241577, 131303, and 851720 for runs 50, 51, and 52 respectively. Each worker hashed the bytes of the six output arrays in row order at startup and after the last timed call of each block. The digests matched across builds and runs for every case. Use the case number to join the data. The 52 cases produced 48 distinct output digests.

## Paired Latency

Each sample averaged `max(1, 1800 // (batch * budget))` complete searches. Each block began with a warmup of the same size. The driver measured CPU time on the calling thread and elapsed wall time separately. The [nearest-rank P95](../../../../../crates/device/bench/_timing.py) is the maximum sample in every block here because each had fewer than 20 samples.

Divide each build's block statistic by its control for the same case and block. Take the median within each case, then the median over the 52 cases. The last two columns count cases with a wall time ratio above one. Each comparison uses only builds measured together.

| Run | Blocks × Samples | Build / Control | CPU P50 | Wall P50 | Wall P95 | Slower P50 | Slower P95 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 11 × 17 | 50 / 48 | 0.9409 | 0.9410 | 0.9436 | 2 | 0 |
| 51 | 10 × 13 | 50 / 48 | 0.9373 | 0.9377 | 0.9423 | 0 | 1 |
| 51 | 10 × 13 | 51 / 48 | 0.9900 | 0.9898 | 0.9866 | 9 | 10 |
| 51 | 10 × 13 | 51 / 50 | 1.0517 | 1.0513 | 1.0412 | 46 | 44 |
| 52 | 11 × 15 | 50 / 48 | 0.9446 | 0.9438 | 0.9501 | 5 | 6 |
| 52 | 11 × 15 | 52 / 48 | 0.9216 | 0.9216 | 0.9246 | 0 | 1 |
| 52 | 11 × 15 | 52 / 50 | 0.9611 | 0.9611 | 0.9611 | 4 | 6 |

In run 52 the wall P50 ratios for 52 / 48 ranged from 0.8729 to 0.9599. Case 50, UCT at the root with 97 actions, had a wall P95 ratio of 1.0275. These counts are descriptive. For one build comparison the [gate](../../../regression.md#how-the-gate-decides) would test 52 cases and two wall time metrics. Even 11 unanimous signs give a first Holm probability of `104 / 2048 = 0.05078125`, above 0.05. Ten blocks give even less resolution.

## Native CPU Target Against JAX

The [build 50 comparison](../../../../../crates/bench/measurements/index.md#regression-allocation) used the [allocation protocol](../README.md#reproduce) with 16 blocks of 41 calls, Python 3.14.2, NumPy 2.5.5, and JAX 0.12.2 with JIT enabled. All 36 workload digests and error measurements matched the [default release retest](../../../../../crates/bench/measurements/index.md#regression-allocation). Actions and visits agreed exactly. The largest absolute error was 2.22 × 10⁻¹⁶. These runs used seed 20261227 and separate sessions. Compare Rust with JAX within each session.

The gate flagged 11 P50 slowdowns and one P95 slowdown after Holm correction. At 255 × 64, ten of 12 medians failed. Only `root-tracking-multi` and `root-tracking-multi-packed` had lower paired medians than JAX. The remaining median failure was `root-tracking-binary-formula`. The P95 failure was `puct-multi-packed`, with a ratio of 1.151. Across all cases 24 median and ten P95 family interval upper bounds met the 1.05 margin.

Rust sustained 0.97 to 3.55 million visits per second and JAX 0.64 to 3.49 million, using each worker's pooled median. Peak process RSS ranged from 41.6 to 42.4 MiB for Rust and 347.8 to 404.1 MiB for JAX.

## FMA Target Feature Against JAX

[Build 52](../../../../../crates/bench/measurements/index.md#regression-allocation) failed the gate on the five-feature, five-action model at 255 roots and 64 visits. Rust had significantly higher P50 latency in nine of 12 cases, including all four UCT cases. The largest gap was 20.6% for `root-uct-multi`. Five P95 ratios exceeded one. Only `root-uct-multi-packed` showed a significant P95 slowdown, at 12.0% with an adjusted probability of 0.0314.

The table compares the same 12 cases in the [original AMD run](../../../../../crates/bench/measurements/index.md#regression-allocation) and builds [48](../../../../../crates/bench/measurements/index.md#regression-allocation), [50](../../../../../crates/bench/measurements/index.md#regression-allocation), and [52](../../../../../crates/bench/measurements/index.md#regression-allocation). Each cell is the median of 16 Rust/JAX block ratios. Each block contains 41 calls. The sessions ran separately. Only the Rust and JAX observations within a session form pairs.

| Case | Original P50 | 48 P50 | 50 P50 | 52 P50 | 52 P95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `tracking-multi` | 1.478 | 1.204 | 1.086 | 1.062 | 0.959 |
| `tracking-multi-packed` | 1.397 | 1.138 | 1.073 | 0.998 | 0.990 |
| `uct-multi` | 1.435 | 1.291 | 1.201 | 1.116 | 1.099 |
| `uct-multi-packed` | 1.363 | 1.270 | 1.170 | 1.123 | 0.953 |
| `puct-multi` | 1.459 | 1.220 | 1.160 | 1.109 | 1.038 |
| `puct-multi-packed` | 1.420 | 1.210 | 1.146 | 1.087 | 1.072 |
| `root-tracking-multi` | 1.274 | 1.041 | 0.945 | 0.936 | 0.876 |
| `root-tracking-multi-packed` | 1.264 | 1.066 | 0.914 | 0.938 | 0.945 |
| `root-uct-multi` | 1.369 | 1.282 | 1.215 | 1.206 | 1.083 |
| `root-uct-multi-packed` | 1.328 | 1.258 | 1.184 | 1.172 | 1.120 |
| `root-puct-multi` | 1.153 | 1.085 | 1.077 | 1.038 | 0.911 |
| `root-puct-multi-packed` | 1.160 | 1.110 | 1.058 | 1.023 | 0.948 |

Build 52 used one Holm family of 24 tests. Earlier gates used two invocations with 36 tests each. As a sensitivity check, the [reader](multi.py) applies the same 24 tests to the saved blocks from each earlier run. The four sessions in table order have 12, 12, 10, and 9 P50 failures and 12, 7, 1, and 1 P95 failures. The narrower family adds two P95 failures for build 48 compared with its original five. The original gate decisions stand.

For build 52 the 95% family interval upper bounds met the 1.05 margin for five medians and two P95s. Both `root-puct` medians showed a significant slowdown while staying within the margin. Their upper bounds were 1.0499 and 1.0293.

The input digests and six output errors matched build 50 in every case. Rust and JAX agreed exactly on actions and visit counts. Rust sustained 0.98 to 2.91 million visits per second and JAX 0.92 to 3.50 million. Peak process RSS ranged from 41.5 to 42.1 MiB for Rust and 359.6 to 399.8 MiB for JAX.

## Replay the Archive

Run the [reader](replay.py) from the repository root with the standard library. Each row in [blocks.csv](../../../../../crates/bench/measurements/index.md#regression-allocation) holds a vector of positions and four timing vectors in block order. The position counts from zero across all workers and cases within one block. The reader checks these positions against the shuffled schedule and verifies the original CSV digest for each run. The three files contain 4,420 observations of a build on a case and block. Individual sample times were unavailable.

```bash
archive=docs/performance/regression/allocation/builds
python3 -BS "$archive/replay.py"
python3 -BS "$archive/replay.py" --raw 52 | sha256sum
python3 -BS "$archive/../../affine-check.py" --csv "$archive/../amd-native.csv"
python3 -BS "$archive/multi.py"
```

To repeat the build 52 gate, use the [allocation setup](../README.md#reproduce) with that build on a compatible host. Run all 12 cases in one invocation. The driver saves its report before returning status 1 on a slowdown.

```bash
archive=docs/performance/regression/allocation/builds
out=$(mktemp -d)
export PYTHONPATH="python${PYTHONPATH:+:$PYTHONPATH}"
taskset -c 1 python3 crates/device/bench/regression.py --seed 20261227 --blocks 16 --repeat 41 --gate \
    --json "$out/multi.json" --case {,root-}{tracking,uct,puct}-multi{,-packed}
python3 -BS "$archive/multi.py" --report "$out/multi.json" > "$out/multi.csv"
```

## Run a Fresh Control

Use the [live comparison](../../../regression.md#compare-rust-revisions) to check a candidate on the same workload shapes and inputs. The reader registers the cases for this process and invokes the [standard driver](../../../../../crates/device/bench/regression.py) once per input seed. Each invocation has its own Holm family. The driver starts two workers per case, alternates their order, and checks every output. It collects 16 blocks of 41 individual calls and writes the raw timings. This stricter protocol differs from the short exploratory runs above.

Use a Python environment with NumPy. Choose an available logical CPU and a fresh output directory. This example builds 48 and 50 locally. For 51 or 52 replace the single environment setting on the second install with the one in the table. The command returns status 1 if either invocation detects a slowdown.

```bash
(
    set -e
    archive=docs/performance/regression/allocation/builds
    work=$(mktemp -d)
    echo "$work"
    unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS CARGO_PROFILE_RELEASE_LTO
    python3 -m pip install --target "$work/control" --no-deps ./crates/device/python
    RUSTFLAGS='-C target-cpu=native' python3 -m pip install --target "$work/candidate" --no-deps ./crates/device/python
    PYTHONPATH="$work/candidate${PYTHONPATH:+:$PYTHONPATH}" taskset -c 1 \
        python3 "$archive/replay.py" --measure "$work/control" "$work/results"
)
```
