# Where Ordinary Burn Spends CPU Time

**The fixed return path still took 76--79% of the Double DQN median on AArch64.** Its P95 share was 76--80%. The shared work warrants a closer look. This diagnostic follows the [full fit comparison](combined.md) without timing JAX again.

## Separate Successor Evaluation from Shared Work

Each host ran one release build of `q_control` with `cpu-fast,mlp-plan`, one worker on CPU 2, and ordinary Burn. We kept the replay, legal action order, and initial weights fixed within each task. Seed 41 supplied 35 batches of 17 rows with hidden width 31, discount 0.95, learning rate 0.004, and target refresh every eight updates.

Value iteration supplied the fixed action labels before timing. DQN evaluated the target network 35 times. Double DQN added 31 online evaluations. It reused the target scores on updates 9, 17, 25, and 33. Every batch included successors, with 461 live rows on lake, 591 on cliff, and 595 on inventory. The methods also change labels and gradients, so elapsed differences include more than forward passes.

We ran all six orders twice in shuffled cycles with order seed 976416. Each process ran 13 warmup fits and 41 timed fits with resident inputs, a fresh learner per fit, and a single host read of the losses. The [paired results](../../../../crates/bench/measurements/index.md#burn-cpu-ablation) retain 12 pairs of block medians and nearest-rank P95s per contrast in nanoseconds. A ran before B in six pairs and after B in six. The `first` column records their relative order. Each pair in `pairs_ns` lists A/B. Columns below give median differences in microseconds per fit. Separate medians need not add up.

| Host | Task | DQN Minus Fixed | Double Minus DQN | Double Minus Fixed |
| --- | --- | ---: | ---: | ---: |
| AArch64 | Lake | 233 | 141 | 378 |
| | Cliff | 260 | 208 | 494 |
| | Inventory | 212 | 164 | 381 |
| x86-64 | Lake | 148 | 162 | 319 |
| | Cliff | 369 | 154 | 588 |
| | Inventory | 153 | 130 | 280 |

On AArch64, DQN took longer than fixed labels and Double DQN took longer than either alternative in every pair. All 18 contrasts had adjusted p = 0.0044. On x86-64 only cliff Double versus fixed P95 passed. The smallest adjusted p for a median was 0.054. The lake DQN to fixed median ratio changed from 1.152 to 0.973 by order. We used one-sided exact sign tests for increases with Holm correction across 18 tests per host at 5%.

The [timing summary](../../../../crates/bench/measurements/index.md#burn-cpu-ablation) pools calls for latency. Throughput divides 595 rows by the pooled median in seconds. The fixed share is the median of the fixed to Double ratio, or one minus `fraction_a`. Runnable wait reached 0.76% on AArch64 and 10.56% on x86-64. We kept every block. Comparing the last ten calls with the first ten showed no slowdown after a separate correction over nine tests per host. The learner returned matching final weight hashes, Q values, and policy scores across hosts within each method. The largest loss difference was below 0.00000191. The table measures `max_loss_diff` against AArch64. These repeated fits cover one training seed.

## Profile Shared Work on AArch64

The [heap snapshots](../../../../crates/bench/measurements/index.md#burn-cpu-ablation) come from separate lake runs under `tcmalloc`. From fit 13 to 31, the original build (`6548f67f2a7a`) with fixed labels allocated 11,690 objects and 2,071,295 bytes per fit on average. DQN added 1,225 objects and 250,308 bytes. Double DQN added another 1,275 objects and 328,240 bytes. Each method retained the same object count and 192 extra bytes over that interval. Peak memory requires a separate measurement.

After 13 warmups, a separate lake run sampled 2,100 fixed fits at 750 Hz. The [CPU profile](../../../../crates/bench/measurements/samples.md) (`ablation/profile.csv`) uses 2,308 weighted samples from 2,116 records. We subtracted the executable load base from sampled addresses before matching symbol ranges. We also subtracted one byte from caller return addresses. The direct children of `fit_prepared` and `Pending::step` identify the phases. Phase and leaf counts each partition all samples. Stack counts can overlap. The profiler found 400 leaf samples in the C library and 31 unresolved executable addresses. These do not identify the cost of allocation.

| Phase | Samples | Share |
| --- | ---: | ---: |
| Batch loss | 562 | 24.4% |
| Backward and gradient checks | 881 | 38.2% |
| Optimizer | 772 | 33.4% |
| Finish | 11 | 0.5% |
| Other work in the fit | 35 | 1.5% |
| Outside the fit | 47 | 2.0% |

Of the 772 optimizer samples, 365 reached the dynamic update. Preparing the Flex inputs appeared in 144, including 46 with a visible clone. The dense Adam calculation appeared in 57. These counts cover one network, one batch size, and one host.

## Check the Allocation Hypotheses

We profiled the private builds on AArch64. Subtract adjacent cumulative [heap counters](../../../../crates/bench/measurements/index.md#burn-cpu-ablation) and divide by six fits. Compare matching windows across builds. Live counts and bytes matched at every snapshot within each comparison.

Each build followed the same 108-process schedule. Losses, Q values, final weight hashes, and policy scores matched the original build for all nine task and method combinations. The builds ran separately. The allocation changes alone cannot establish latency gains.

### Move the Adam Inputs

The candidate (`a2dcbd893517`) took ownership of the parameter, gradient, and both Adam moments. It matched all available dispatch handles together before packing. The first update created zero moments. Only plain Flex float32 tensors with matching nonempty shapes qualified. On a mismatch it restored every tensor with its original automatic differentiation context and passed control to the existing fallback. Snapshots still rely on copy-on-write storage.

Against `6548f67f2a7a` on lake, all four windows for each method showed 552 fewer allocations and 6,624 fewer bytes per fit. That is 3.89--4.72% of allocated objects and 0.25--0.32% of allocated bytes. Four parameters use two input tensors each on the first update and four each on the remaining 34. This matches the cost of cloning one stride vector per input for two rank-one and two rank-two parameters.

### Time the Ownership Change

The [paired comparison](../../../../crates/bench/measurements/samples.md) (`ablation/adam.csv`) matched the [Flex Adam path](../../../../crates/burn/src/_adam/fused.rs) against the earlier Burn build that cloned each tensor. Each case uses 12 fresh process pairs, six in each order. We divided the candidate block median and nearest-rank P95 by their reference counterparts. Each row summarizes the median paired ratios across cases. Ratios below one favor moving the inputs.

| Batch × Hidden Width | Methods on All Three Tasks | Arm Median | Arm P95 | X86-64 Median | X86-64 P95 |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 × 7 | Fixed, Double | 0.989 | 0.991 | 0.956 | 0.962 |
| 17 × 31 | DQN, Double | 0.989 | 0.984 | 0.970 | 0.973 |
| 63 × 95 | Double | 0.999 | 1.000 | 1.006 | 0.990 |

All 360 pairs agreed on the returned 35 losses, legal Q values, greedy actions, and policy scores. A separate verification fit matched online and target weights. Each process returned the last result of each request. These timings cover one training seed.

The one-sided sign tests for slowdowns used Holm correction per host and shape across both operations and both metrics. None passed at 5%. Reversing the direction in a separate exploratory test also gave no significant gains. The smallest adjusted p for a gain was 0.076.

Throughput in the CSV divides 35 batches of transitions by the pooled median across 468 calls per side. On x86-64 inventory at 63 × 95, the paired median ratio was 1.032 and the throughput ratio was 0.708. The paired latency ratio was 0.987 when the candidate ran first and 1.236 when it ran second. All six cases at this shape changed direction by order.

Peak worker RSS including prediction reached 10.71 MiB on Arm and 10.18 MiB on x86-64 for the new build. Runnable wait across both builds peaked at 1.35% and 15.25% during training and 12.36% and 32.09% during prediction. We kept every pair.

A [second comparison](ablation/confirmation/README.md) used 24 fresh pairs per task at 63 × 95. The inventory throughput ratio changed from 0.708 to 1.029 on x86-64. An independent integer sum on the same CPU slowed down alongside both workers.

To repeat this part, build `q_control` from each version with `--release --features cpu-fast,mlp-plan`. For each row, provide `batch`, `hidden`, an array `methods` (use `returns` for fixed labels), and `infer` of 1,203, 903, or 501, respectively. Use a dedicated CPU.

```bash
taskset -c "$cpu" python3 crates/bench/compare/training/control.py "$candidate" \
    --reference "$baseline" --task lake cliff inventory --engine burn \
    --steps 35 --method "${methods[@]}" --sync 8 --workers 1 --blocks 12 \
    --isolate-workers --repeat 39 --first-operation train --warmup 15 \
    --warmup-ms 0 --order-seed 876905 --diagnostics --gate --check-trace \
    --batch "$batch" --hidden "$hidden" --infer-repeat "$infer" \
    --json "$reports/b$batch.json"
```

### Borrow Read-Only Inputs

**The timing check failed on prediction.** Both AArch64 builds used the same local copy of `burn-tensor` 0.22.1 with a private `Tensor::as_dispatch` method. The reference (`c1a17a680f97`) left the callers unchanged. The candidate (`e23c55732469`) borrowed Flex inputs in gradient validation, the first-maximum root rule, and the reward backup. It required a disabled automatic differentiation context even for integer indices. It kept the fallback for unsupported inputs.

On lake, all four windows showed 140 fewer allocations and 1,680 fewer bytes per fixed fit. Both DQN methods saved 350 allocations and 5,040 bytes per fit. Four gradient checks per update account for 140 stride vectors. Each of the 35 batches includes terminal and continuing rows. Three root inputs and three backup inputs per batch account for the other 210 vectors.

The [timing comparison](../../../../crates/bench/measurements/samples.md) (`ablation/borrowed.csv`) reused these executables at 17 × 31. We kept all 180 fresh process pairs, ten in each order per case. The reported losses, Q values, greedy actions, policy scores, and verification weights matched. Peak runnable wait was 1.14% in training and 19.43% in prediction. Each row below takes the median of three task ratios for training. Throughput uses 595 transitions per fit and the pooled median duration per build.

| Method | Paired Median Ratio | Paired P95 Ratio | Throughput Ratio |
| --- | ---: | ---: | ---: |
| Fixed | 0.998 | 1.000 | 1.000 |
| DQN | 0.978 | 0.986 | 1.022 |
| Double DQN | 0.984 | 0.990 | 1.006 |

One-sided sign tests kept ties in the denominator. We applied Holm correction across 36 comparisons for slowdowns and separately for exploratory gains. No training change passed at 5%. The smallest adjusted p for a training gain was 0.213.

The unchanged prediction path served as a negative control. Its paired median rose in all nine cases. The cliff run with fixed labels had a 1.15% higher median and a 1.12% higher P95. Each rose in 17 of 20 pairs with two ties (adjusted p = 0.0464 each). The comparison cannot isolate an effect of borrowing on latency. This remains an experiment. A typed borrowing API could avoid depending on Burn's internal dispatch variants.

To repeat the comparison, use disposable copies of the project and the dependency. At the dependency root, run `git apply` with the [accessor patch](../../../../crates/bench/compare/burn/burn-tensor.patch). Select that copy through `[patch.crates-io]` in `crates/burn/Cargo.toml` for both builds. Build the reference first. Apply the [caller patch](../../../../crates/bench/compare/burn/borrowed.patch) at the project root for the candidate only. Both measured builds predate the Adam change above.

The measured SHA-256 prefixes were `b66bff3be056` and `e7525f5d0c9b` for the accessor and caller patches. Removing one space on three blank context lines per patch gave `341b1faa11ca` and `6785ca2d1a40`. Both versions produced identical Rust files. The two dependency tests passed with the original registry manifest. The caller suite passed 205 tests and skipped one.

Run the first command in the dependency copy on an AArch64 CPU with FP16 support. The compiler flag applies only to that test. Use the release build settings above for both executables. Set `candidate`, `baseline`, and `reports` before running the timing command at the project root.

```bash
RUSTFLAGS="-C target-feature=+fp16" cargo test --locked --offline \
    --no-default-features --features std,flex,extension,autodiff --lib dispatch_borrow
```

```bash
taskset -c 2 python3 crates/bench/compare/training/control.py "$candidate" \
    --reference "$baseline" --task lake cliff inventory --engine burn \
    --method returns dqn double --seed 41 --steps 35 --sync 8 --workers 1 \
    --batch 17 --hidden 31 --blocks 20 --isolate-workers --first-operation train \
    --repeat 39 --infer-repeat 2403 --warmup 15 --warmup-ms 100 --order-seed 712698 \
    --diagnostics --gate --check-trace --json "$reports/b17.json"
```

## Repeat the Diagnostic

Set `bin` to a release build of `q_control` with `cpu-fast,mlp-plan` and `reports` to an empty directory. The executable SHA-256 prefixes were `6548f67f2a7a` on AArch64 and `611f59cf87c5` on x86-64. Run the [schedule](ablation/replay.py) from the repository root. Each line records one worker. For each task and group, take the median and nearest-rank P95 of each worker's 41 calls before pairing the methods. The `work` digest covers the replay and initial weights after removing only the method field.

```bash
taskset -c 2 python3 -BS docs/performance/burn/cpu/ablation/replay.py "$bin" > "$reports/runs.jsonl"
```

For the separate Linux profiles, install the `gperftools` libraries and keep executable symbols. The table retains aggregate stack counts. Exact symbol attribution depends on the build and inlining.

```bash
profile_cpu_fit() {
    local name=$1
    shift
    taskset -c 2 python3 -BS crates/bench/compare/training/control_profile.py \
        --cpu --workers 1 --program "$bin" --output "$reports/$name" \
        --task lake --engine burn --boundary fit --operation train \
        --steps 35 --batch 17 --hidden 31 --sync 8 --seed 41 "$@" > "$reports/$name.json"
}
for method in returns dqn double
do
    profile_cpu_fit "$method" --method "$method" --heap --warmup 7 --repeat 6 --memory-blocks 4
done
profile_cpu_fit main --method returns --cpu-samples --frequency 750 --warmup 13 --repeat 2100
nm -n --print-size --defined-only -C "$bin" > "$reports/symbols.txt"
```
