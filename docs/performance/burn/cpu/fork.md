# Why Repeated Learner Copies Slowed Training

**Each same-device fork left four transfer steps on the original model's graph.** After 128 fits, the original path retained 512 transfer steps. [Detaching the four MLP parameters](../../../../crates/burn/src/dqn/_clone.rs) kept that count at zero. The effect depends on how often the caller copies a live learner.

## Follow One Copy

The [control worker](../../../../crates/burn/bench/q_control.rs) keeps an initial learner and clones it before each fit. The clone needs an independent gradient graph. With Burn 0.22.1, the previous `Module::fork` call did more work than the copy needed.

1. In `burn-core/src/module/param/tensor.rs`, `Param::fork` calls `to_device` before `detach`. Flex keeps the same underlying CPU storage.
2. In `burn-autodiff/src/ops/tensor.rs`, `float_to_device` still registers a child of each tracked parameter. Detaching the result starts a new graph. The transfer stays on the source graph.
3. After each backward pass, `GraphCleaner::cleanup_orphaned_entries` in `runtime/graph.rs` copies the graph locator and checks its entries. A reference from the live source keeps its graph in use. New copies add entries. Each subsequent backward pass sees a larger table.

The [probe](../../../../crates/bench/compare/burn/fork-probe.patch) counts registered steps after each sampled sweep. It visits each graph once, classifies transfers by the step's Rust type name and reports busy locks. This classification depends on the Burn version and compiler.

The [164 observations](../../../../crates/bench/measurements/index.md#burn-cpu-ownership) cover one and 17 updates per fit on AArch64. Each process started cold and completed 128 fits. No lock was busy at any observation. For the old path, every sample had four transfers per fit started. Both fit lengths ended with the same counts.

| Copy | Executable SHA-256 Prefix | Locator Entries | Distinct Graphs | Registered Steps | Transfers | Largest Graph |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Fork | `2eace2175414` | 520 | 8 | 520 | 512 | 129 |
| Detach | `37d585dde8e9` | 8 | 8 | 8 | 0 | 1 |

The two output streams for each fit length matched byte for byte after replacing `setup_ns` with zero and `times_ns` with an empty array. They include 1,117 initial weights, the replay data, all losses from the **last** fit and 44 final Q values. The probe adds work during training. We excluded its timings.

Both paths share parameter storage on Flex. `Tensor::detach` keeps the leaf's gradient setting. Flex uses copy-on-write for shared storage in `storage_mut`. The [clone tests](../../../../crates/burn/src/dqn/_tests/_clone.rs) retain an earlier loss and a policy snapshot through repeated fits, compare independent optimizer histories, and check frozen parameters. The change applies to copies of `Dqn<Mlp>` on the same device.

## Count Retained Objects Separately from Allocations

The [heap profiles](../../../../crates/bench/measurements/index.md#burn-cpu-ownership) count host allocations with `gperftools` in separate AArch64 processes. They use lake Double DQN, seed 41, batch size 23, hidden width 53, and target refresh every eight updates. The profiler starts after seven warmup calls. Its counters cover only allocations since that point.

### Compare Builds from the Same Source

The six blocks of 20 calls used the same executables as the AArch64 timing comparison below. In the CSV, select `repeat=20` and subtract the counters at call 27 from those at call 127. This excludes the first block. The table shows totals for the next 100 calls.

| Operation | Updates | Change in Live Objects | Change in Live Bytes | Allocations | Bytes Allocated |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fork (`3ff83bb9bb19`) | 1 | 2,057 | 221,152 | 61,311 | 16,143,176 |
| Detach (`8ce68cd1a7eb`) | 1 | 0 | 768 | 52,402 | 14,689,736 |
| Fork | 37 | 2,057 | 221,152 | 1,668,711 | 459,478,776 |
| Detach | 37 | 0 | 768 | 1,499,602 | 425,366,136 |
| Predict (both builds) | 0 | 0 | 768 | 2,502 | 1,107,736 |

**Detaching kept the live object count constant at both fit lengths.** It reduced allocation counts by 14.53% for one update and 10.13% for 37 updates. Allocated bytes fell by 9.00% and 7.42%, respectively. Prediction counters matched at every snapshot. The extra 768 live bytes in prediction and detached training match the timing vector growing from 32 to 128 slots of eight bytes.

### Check Growth over a Longer Run

The longer runs used 12 blocks of 80 calls (`repeat=80`). All four counters for each of the six cases matched the shorter runs at call 87. The table compares live counts at calls 87 and 967. The last columns divide the change in cumulative allocations within a block by 80.

| Executable | Operation | Updates | Live at 87 | Live at 967 | Allocations per Call in Block 2 | Block 12 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `0bbddf015401` | Fork | 1 | 1,801 | 19,914 | 641.35 | 1,107.61 |
| | Fork | 37 | 1,821 | 19,934 | 17,743.60 | 34,994.86 |
| | Predict | 0 | 2 | 2 | 25.01 | 25.00 |
| `8ce68cd1a7eb` | Detach | 1 | 136 | 136 | 524.01 | 524.00 |
| | Detach | 37 | 156 | 156 | 14,996.01 | 14,996.00 |
| | Predict | 0 | 2 | 2 | 25.01 | 25.00 |

The original runs retained 18,113 additional objects and 1,922,592 additional bytes over the same 880 calls at either fit length. The increase in allocation calls per fit was 37 times larger with 37 updates. This agrees with adding four nodes per copy and visiting the locator after every update. The retained byte count rose by 7,168 in both prediction runs and both detached training runs. The worker's timing vector growing from 128 to 1,024 slots of eight bytes accounts for that size.

Both long runs used the same replay and feature settings. The fork executable came from an earlier source snapshot. Use these runs to compare growth within each process and the six shorter runs to compare builds.

## Revisit the Earlier Timing Evidence

The [ownership experiments](ownership.md) used the old fork on both sides. Each process ran 43 timed fits after three warmup calls and 115 ms of extra warmup. The number of fits in that extra interval could differ between workers.

For each [timing series](../../../../crates/bench/measurements/index.md#burn-cpu-ownership), take the median time of the last quarter of each process's calls and divide it by the median time of the first quarter. Round the window length down, giving ten calls at each end for training. The CSV stores both window medians in nanoseconds as `late/early` and the median ratio across 12 processes. The exploratory [one-sided sign test](../../../../crates/device/bench/_regression/paired.py) keeps ties in the denominator. Holm correction covers the 48 combinations of host, shape, task and operation separately for each experiment and side.

| Host | Side | Training Cases | Median of Case Ratios | Training Slowdowns | Prediction Slowdowns |
| --- | --- | ---: | ---: | ---: | ---: |
| AArch64 | A | 36 | 1.210 | 36 | 0 |
| | B | 36 | 1.231 | 36 | 0 |
| x86-64 | A | 36 | 1.237 | 2 | 0 |
| | B | 36 | 1.240 | 3 | 0 |

On AArch64 all 12 processes slowed in every training case on both sides (adjusted p = 0.01172). On x86-64 the direction varied more between processes. The timing data alone cannot separate graph growth from scheduling or clock changes.

## Compare Copies After a Fixed Warmup

The [new timing runs](../../../../crates/bench/measurements/index.md#burn-cpu-ownership) gave each worker 20 warmup calls with no additional time allowance. A detached the parameters and B used the old fork. Both used the same source tree and unmodified Burn 0.22.1 on each host. The x86-64 builds used a local copy of `burn-autodiff` and AArch64 used the registry package. The table identifies the executables by SHA-256 prefix.

**All 24 training cases had lower paired medians and P95s with detachment.** Each case used 12 fresh process pairs, six in each order. The timing columns give the range across 12 cases per host. Each case contributes the median of its 12 A/B ratios for the block median or nearest-rank P95. The last two columns count gains after [Holm correction](ownership.md#reconstruct-the-comparison) at 5% across 48 tests per operation.

| Host | A | B | Median A/B | P95 A/B | Median Gains | P95 Gains |
| --- | --- | --- | --- | --- | ---: | ---: |
| AArch64 | `8ce68cd1a7eb` | `3ff83bb9bb19` | 0.743--0.961 | 0.664--0.955 | 12 | 11 |
| x86-64 | `1c87d5f7d718` | `cea3aad599db` | 0.560--0.984 | 0.694--0.984 | 2 | 2 |

The median [late/early ratio](../../../../crates/bench/measurements/index.md#burn-cpu-ownership) across training cases fell from 1.191 to 0.996 on AArch64 and from 1.179 to 0.991 on x86-64. All 12 AArch64 fork cases showed significant drift. Neither detached build nor the x86-64 fork passed that threshold. The unchanged prediction path showed no significant drift or paired gains. No training or prediction result triggered the slowdown check (12 tests per host and shape).

Throughput uses the pooled call median. Training throughput ratios ranged from 1.039 to 1.324 on AArch64 and 0.929 to 1.768 on x86-64. On x86-64, cliff at batch 1 lost 7.12%, inventory at 17 lost 1.55%, and lake at 255 lost 1.58%. The direction of the paired median changed with run order in all three cases and in inventory at 255. Even the unchanged inventory prediction path at batch 1 gave a paired ratio of 0.634. The x86-64 estimates need care.

The workers reported less than 9.5% runnable wait on every request. Taking the highest worker RSS per build in each case gave differences of at most 0.24 MiB. We kept all measurements and lacked CPU clock samples.

Workload and replay digests matched the three earlier experiments. The two builds agreed on reported Q values, losses, weights, policy scores, and repeat checks. These results cover repeated fits from a live snapshot. They do not establish the speed of a single long fit or performance against JAX.

## Reproduce the Diagnosis

Use Linux with Rust 1.100.1, the locked dependencies available offline, and `gperftools` for heap profiling. Start at the repository root. Set `src` to an absolute path to pristine `burn-autodiff-0.22.1` sources. The commands copy the relevant workspace files and the dependency into a fresh directory outside any Git working tree. Apply the patch only to this copy. The measured patch SHA-256 prefix was `57ada4d26f8d`. Removing one space from each of three blank context lines gave the archived patch `6ba659be2de6`. Both produced identical Rust files.

```bash
set -euo pipefail
repo=$PWD
work=$(mktemp -d)
tar --exclude=target --exclude=__pycache__ -cf - \
    Cargo.toml Cargo.lock src examples crates/device crates/envs crates/validation crates/burn \
    crates/bench/runner/Cargo.toml crates/bench/runner/src crates/bench/compare/paired crates/bench/compare/settled |
    tar -C "$work" -xf -
cp -R "${src:?set src to the unpacked burn-autodiff-0.22.1 directory}/." "$work/autodiff"
probe="$repo/crates/bench/compare/burn/fork-probe.patch"
(
    cd "$work/autodiff"
    export GIT_CEILING_DIRECTORIES="$work"
    git apply --check "$probe"
    git apply "$probe"
)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1
export CARGO_INCREMENTAL=0 CARGO_TARGET_DIR="$work/target"
cd "$work"
source_file=crates/burn/src/dqn/_clone.rs
cp "$source_file" detach.rs
sed -e 's/{Module, ModuleMapper, Param}/Module/' \
    -e '/^use burn::tensor::Tensor;/d' \
    -e '/^\/\/ The copy stays/,/^}$/d' \
    -e 's/\.map(&mut FreshTape)/.fork(\&copy.device.clone().autodiff())/' \
    detach.rs > fork.rs
rustfmt --edition 2024 fork.rs
grep -F 'copy.online.fork(' fork.rs
for mode in plain probe
do
    export CARGO_BUILD_JOBS=2
    if [[ "$mode" == probe ]]; then
        export CARGO_BUILD_JOBS=1
        printf '\n[patch.crates-io]\nburn-autodiff = { path = "../../autodiff" }\n' >> crates/burn/Cargo.toml
    fi
    for copy in fork detach
    do
        cp "$copy.rs" "$source_file"
        cargo build --release --offline --manifest-path crates/burn/Cargo.toml \
            --features cpu-fast,mlp-plan --example q_control
        cp "$CARGO_TARGET_DIR/release/examples/q_control" "$mode-$copy"
    done
done
```

In the same shell select a logical CPU for each probe. We used CPU 1 for the graph counts and CPU 2 for heap profiling. Each call to the worker below uses a fresh process.

```bash
for copy in fork detach
do
    for steps in 1 17
    do
        spec=$(printf '{"steps":%s,"batch":23,"hidden":53}' "$steps")
        printf '%s\n' '{"train":128}' |
            taskset -c 1 "./probe-$copy" "$spec" --serve \
                > "$copy-out-$steps.txt" 2> "$copy-probe-$steps.log"
    done
    for window in 20-6 80-12
    do
        for item in 1-train 37-train 37-infer
        do
            prefix="$work/$item-$copy-$window"
            taskset -c 2 python3 -B "$repo/crates/bench/compare/training/control_profile.py" \
                --program "$work/plain-$copy" --output "$prefix" --cpu --workers 1 \
                --engine burn --task lake --method double --seed 41 --sync 8 \
                --batch 23 --hidden 53 --steps "${item%-*}" --operation "${item#*-}" \
                --heap --warmup 7 --repeat "${window%-*}" --memory-blocks "${window#*-}" \
                > "$prefix.json"
        done
    done
done
```

Each `fork_probe` line lists the backward call, locator entries, distinct graphs, registered steps, transfers, largest graph, and busy locks. Divide the backward call by the step count and round up to recover the fit number. The heap counters are under `samples[].host`.

Back at the repository root, repeat the [paired control command](ownership.md#reconstruct-the-comparison) for the four sizes using the `borrow` prediction counts and order seed. Use `$work/plain-detach` as the candidate, `$work/plain-fork` as the reference, and `--warmup 20 --warmup-ms 0`. Place the eight reports from both hosts in `$reports`. Give [the drift reader](../../../../crates/bench/compare/burn/drift.py) all reports from a comparison together. Each `--series` starts a separate family per side. The reader validates the original timings before splitting the calls.

```sh
python3 -B -S "$repo/crates/bench/compare/burn/drift.py" \
    --series detach "${reports:?set reports to the paired report directory}"/*.json
```
