# Choosing the First Action in a Halving Round

On 27 December 2026, picking the leader in one pass cut median CPU search latency by about 6% on two workloads across twelve fresh process groups on AMD. The larger binary search still took 29% longer than JAX at the median in a separate comparison on that host.

After the initial expansion, all surviving actions start a round with the same positive visit count. With standardized Q values the [root selector](../../../../crates/device/src/kernel/halving.rs) can read that count once and use the cached scale for the whole row. When no cut is due, it compares each action's score directly and leaves the scratch scores untouched. An immediate cut still needs the full ranking. Both paths share the fused score and the tie breaker. The final policy still uses the [full calculation](../../../../crates/device/src/kernel/policy.rs).

## The Original Gap

The [earlier affine results](../affine.md) found a slowdown with 1,024 roots and 32 visits per root. We repeated that comparison on one logical CPU of [HW7](../../../../crates/bench/measurements/hardware.md). `parallel` is the name of this input. Both engines used one CPU throughout.

| Original Rust / JAX | P50 | P95 | P50 in Reverse Order | P95 in Reverse Order |
| --- | ---: | ---: | ---: | ---: |
| `single-tree` | 0.107 | 0.137 | 0.128 | 0.177 |
| `forest` | 1.082 | 1.083 | 1.106 | 1.059 |
| `parallel` | 1.516 | 1.609 | 1.645 | 1.493 |

Ratios are medians of paired block ratios. Reversing the case order started fresh workers. The simultaneous 95% intervals for the `parallel` median were 1.400 to 1.597 and 1.235 to 1.936. Both P95 intervals also lay above one. The [data](../../../../crates/bench/measurements/index.md#regression-cpu-search) include all four original runs. Both ordered and shuffled inputs at 257 × 31 and 1,023 × 45 remained slower than JAX after Holm adjustment.

## Fresh Processes on AMD

We compared four builds on one logical CPU of [HW2](../../../../crates/bench/measurements/hardware.md). The [driver](../../../../crates/bench/compare/cpu/search/cpu_restarts.py) rotates the case order and uses [balanced sequences](../../../../crates/device/bench/_timing.py) for both process startup and the order of timed blocks. Each group starts a new worker per build and case. Within a group we took the median of four paired block ratios, each based on 21 calls per worker. The table shows the median across twelve groups. The brackets give simultaneous 95% sign intervals across all 18 comparisons. A group is the sampling unit. Adjacent groups can still share host conditions.

| Leader / Original | Roots × Visits | P50 | P95 |
| --- | ---: | ---: | ---: |
| `parallel` | 1,024 × 32 | 0.941 [0.924, 0.975] | 0.950 [0.785, 1.006] |
| `tracking-multi` | 255 × 64 | 0.939 [0.933, 0.952] | 0.943 [0.894, 1.296] |
| `root-uct-multi` | 255 × 64 | 0.991 [0.954, 1.000] | 0.983 [0.689, 1.089] |

All twelve groups favored the leader at P50 on each case. The two-sided sign tests gave Holm-adjusted p = 0.00879. None of the P95 changes passed that test. `root-uct-multi` uses UCT at the root and never enters sequential halving. Its small shift warns that changes in code layout or process state can also move the measurements.

Two experimental builds cached the root log prior and noise in otherwise unused output slots. The cache alone gave P50 ratios of 0.978, 0.995 and 1.011 in table order. Combined with the leader change it gave 0.930, 0.928 and 1.006. Against the leader alone, the combination saved about 1% at the median on the first two cases but cost 1.5% on the negative control. We kept the simpler change. The archive retains the measurements for both rejected builds.

All 108 comparisons with the original Rust build matched byte for byte across six output arrays. A separate NumPy transition implementation with the Rust tree driver agreed within 5.56 × 10⁻¹⁷. That check exercises the transition model. JAX supplies an independent search implementation.

## Direct JAX Comparisons

One invocation on each host interleaved the leader, the original Rust build, and JAX. Each cell shows paired P50 / P95 ratios. Lower is faster for the leader. An asterisk marks a slowdown after a one-sided sign test and Holm adjustment across all 28 Intel tests or all 12 AMD tests. The Intel run also included `forest`, `uct-multi`, `tracking-wide` and `shuffled-257`. Ratios for those cases remain in the replay.

| Host | Case | Leader / Original | Leader / JAX |
| --- | --- | ---: | ---: |
| Intel | `parallel` | 0.924 / 0.933 | 1.178\* / 1.296\* |
| Intel | `tracking-multi` | 0.975 / 0.944 | 1.076\* / 1.034 |
| Intel | `root-uct-multi` | 0.986 / 0.963 | 1.114\* / 1.130 |
| AMD | `parallel` | 0.944 / 0.937 | 1.294\* / 1.226\* |
| AMD | `tracking-multi` | 0.936 / 0.942 | 1.073\* / 1.001 |
| AMD | `root-uct-multi` | 1.000 / 1.022 | 1.162\* / 1.165 |

On Intel the original build's pooled `parallel` median changed from 16.374 ms in the first run to 10.295 ms in the three-way run. Its code was unchanged. Only within-run comparisons estimate the effect of the change.

On AMD the leader's pooled P95 for `root-uct-multi` was 8.411 ms versus 5.578 ms for the original. Seventeen of the leader's 19 calls at or above the cutoff came from blocks ten and eleven. The paired P95 ratio was 1.022 with a simultaneous interval of 0.806 to 1.580. Both summaries retain every call.

| AMD `parallel` | Pooled P50 | Pooled P95 | Throughput | Peak RSS (MiB) | First Call |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 12.355 | 13.855 | 2.652 | 42.7 | 12.49 |
| Leader | 11.663 | 11.999 | 2.810 | 42.9 | 11.75 |
| JAX | 9.009 | 9.810 | 3.637 | 385.5 | 2,580.51 |

Latencies are in milliseconds. Throughput is millions of visits per second, computed from the pooled median. RSS includes setup and compilation. The first call includes JIT compilation and precedes five warmups. The timed calls reuse predictions and model parameters. Rust receives the root indices per call. JAX returns the six arrays with `device_get`. Actions and visit counts matched exactly. Across all direct runs the largest absolute float64 difference rounded to 4.44 × 10⁻¹⁶.

## Samples from the Rust Extension

The [sampler](../../../../crates/bench/compare/cpu/search/pc_sample.py) ran separately on AMD between the restart study and the JAX comparison. The [sample counts](../../../../crates/bench/measurements/index.md#regression-cpu-search) cover three windows per build of four CPU seconds each for `parallel` and two seconds each for the other cases. Each column counts hits in the original / leader build.

| Case | All Extension Hits | `policy::improve` | Tracking | Backup |
| --- | ---: | ---: | ---: | ---: |
| `parallel` | 1,007 / 985 | 89 / 2 | 322 / 343 | 150 / 149 |
| `shuffled-257` | 483 / 485 | 42 / 5 | 155 / 160 | 73 / 84 |
| `tracking-multi` | 491 / 498 | 39 / 19 | 196 / 229 | 47 / 47 |

The leading symbol in every window was `tracking::allocate` for binary decisions or `tracking::decide::<5>` for five actions. Symbols include inlined code. Only samples inside the extension count. External math routines can fall outside it. The 10 ms sampling period was close to one call on `tracking-multi` and could repeatedly catch a similar phase. These counts suggest where to investigate next. They cannot assign exclusive time to individual operations.

A [follow-up on unvisited actions](unvisited/README.md) reduced comparisons but slowed five-action tracking under both root policies.

## Replay and Rerun

Run `python3 -BS docs/performance/regression/cpu-search/check.py` from the repository root. The standard-library [replay](check.py) checks workload and build identities, reads each block's median and nearest-rank P95 in nanoseconds, and recomputes paired ratios and adjusted probabilities. The archive also records pooled quantiles, tail counts per block, first calls, maximum errors, and peak RSS. The raw observations and output bytes were checked at measurement time.

Both machines used Rust 1.100.1, Python 3.13.13, NumPy 2.5.5, JAX 0.12.2 and `jaxlib` 0.12.2. Use Linux with those Python packages, GNU patch, and a quiet CPU. Run this in Bash from the checkout root. The [control patch](../../../../crates/bench/compare/cpu/search/round-control.patch) restores the older selector in a disposable copy. Both builds use the same source and target paths.

```bash
set -eo pipefail
work=$(mktemp -d)
tree="$work/tree"
probe=crates/bench/compare/cpu/search
cpu=$(python3 -BS -c 'import os; print(min(os.sched_getaffinity(0)))')
mkdir "$tree"
tar --exclude=target --exclude=__pycache__ -cf - Cargo.toml src crates/device/Cargo.toml \
    crates/device/src crates/device/python/Cargo.toml crates/device/python/Cargo.lock crates/device/python/src \
    crates/device/python/python/arbolearn_native | tar -xf - -C "$tree"
export CARGO_TARGET_DIR="$work/target" CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=2
export PYO3_PYTHON="$(command -v python3)" PYO3_BUILD_EXTENSION_MODULE=1
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS
patch -s -F0 -d "$tree" -p1 < "$probe/round-control.patch"
for build in baseline leader
do
    if [ "$build" = leader ]; then
        patch -s -R -F0 -d "$tree" -p1 < "$probe/round-control.patch"
    fi
    cargo build --release --locked --manifest-path "$tree/device/python/Cargo.toml"
    cp -a "$tree/device/python/python" "$work/$build"
    cp "$work/target/release/lib_native.so" "$work/$build/arbolearn_native/_native.so"
done
python3 "$probe/cpu_restarts.py" --cpu "$cpu" --control "$work/baseline" \
    --trial "leader=$work/leader" --case parallel tracking-multi root-uct-multi \
    --output "$work/restarts.json"
for build in baseline leader
do
    python3 "$probe/pc_sample.py" --cpu "$cpu" --control "$work/$build" \
        --case parallel --seed 20261225 --seconds 4 --output "$work/$build.json"
done
export PYTHONPATH="$PWD/python:$work/leader" JAX_PLATFORMS=cpu
export JAX_ENABLE_X64=1 JAX_DISABLE_JIT=0 XLA_PYTHON_CLIENT_PREALLOCATE=false
taskset -c "$cpu" python3 crates/device/bench/regression.py --warmup 5 --blocks 12 \
    --repeat 31 --seed 20261227 --workers 1 --gate --json "$work/amd.json" \
    --against-native "$work/baseline" --case parallel tracking-multi root-uct-multi
```

The two-build rerun tests six restart comparisons. Adding `--trial NAME=DIR` for each extra build extends the family. The JAX gate writes its JSON before exiting with status 1 on a slowdown. To repeat the Intel trial, use 16 blocks of 41 calls and `--case parallel forest tracking-multi uct-multi root-uct-multi tracking-wide shuffled-257`. For the original Intel runs use the baseline on `PYTHONPATH`, omit `--against-native`, and follow the [original and panel commands](../affine.md#reproduce). Reverse the three original names for the order check. The Intel rule run used `--case tracking-multi uct-multi root-uct-multi tracking-wide`, 16 blocks of 41 calls, and seed 20261227.
