# Isolated Burn CPU Comparisons

The [single-core comparison on x86](isolated/README.md) covers small and uneven batches, JAX scan settings, peak process memory and a repeat of the most sensitive tail measurement.

All 20 reruns on the AArch64 host passed the same 15% scheduler check that every first-round run failed. With longer prediction blocks, 16 runs exited successfully. The four runs with inline strides triggered the timing gate, one at each size. The specific tasks and methods that triggered it changed between rounds.

The [timing table](../../../../crates/bench/measurements/index.md#burn-control) retains all 360 operation rows from each round. Select `phase=upstream` for the first round and `phase=upstream rerun` for the second. The [heap table](../../../../crates/bench/measurements/samples.md) (`../host.csv`) records allocations in separate processes.

The [matched CPU training runs](combined.md) compare a complete fit, groups of updates, and single steps across three tasks on both hosts. See the [comparison with JAX](boundary.md) for the effect of returning each loss separately on a different, fixed workload. The [activation checkpoint experiment](checkpoints.md) covers recurrent training.

The [CPU profile](ablation.md) separates the cost of computing targets from the shared loss, backward pass, and optimizer. The [greedy policy study](stability/README.md) checks whether lower prediction error led to higher returns.

Three [CPU training experiments](ownership.md) tested a fused gradient pass, optimizer state reuse, and parameter borrowing. Borrowing saved 296 allocations in a 37-update fit, with no consistent speedup across hosts.

A [Burn automatic differentiation study](tables/README.md) compares changes to graph tables and tape metadata. It includes a separate 40-pair check with a new task, seed, and model width.

## Builds and Replay

Each row compares two release builds of `q_control` on one logical CPU. The names below follow the `q_` prefix. The last two columns give the first 12 hexadecimal digits of each binary's SHA-256 digest.

| Trial | Change | Candidate | Reference | Candidate SHA-256 | Reference SHA-256 |
| --- | --- | --- | --- | --- | --- |
| `grad` | Traverse gradients once | `after0413` | `before0409` | `14905dcbb17b` | `b0a8e175be46` |
| `hooks` | [Skip distributed hook setup on ordinary graphs](../../../../crates/bench/compare/cubecl/autodiff/autodiff-hooks.patch) | `hook0330` | `ref0317` | `bf409b6cc38e` | `90d6c1c0031c` |
| `names` | [Reuse optimizer path buffers](../../../../crates/bench/compare/cubecl/optimizer-path.patch) | `path0317` | `ref0317` | `38bda1927445` | `90d6c1c0031c` |
| `stride` | [Store up to five signed strides inline](../../../../crates/bench/compare/cubecl/flex-layout.patch) | `stride0429` | `ref0317` | `a5baa27d0856` | `90d6c1c0031c` |
| `tree` | [Build the parent tree only for recomputation](../../../../crates/bench/compare/cubecl/autodiff/autodiff-tree.patch) | `tree0429` | `ref0317` | `97d3bc5b2579` | `90d6c1c0031c` |

The four dependency experiments each started from the same reference. Apply one patch per private copy using the [Burn 0.22.1 build procedure](../../../../crates/bench/compare/cubecl/README.md#try-alternative-burn-internals) with `cpu-fast,mlp-plan`. Use `burn-autodiff` for `hooks` and `tree`, `burn-optim` for `names` and `burn-flex` for `stride`. The separate `grad` comparison requires the retained executables or corresponding source snapshots. Its digests identify the builds, but no public patch or fixed source revision is available for this pair.

Run the [controller](../../../../crates/bench/compare/training/control.py) from the repository root. Set `base` to the directory containing the executables. Use each build pair with each size below. This example reproduces `cpu-grad-1`. For the second round, use the longer `infer` count and set `tag=cpu-rerun-$trial-$n`. Use a fresh output path for each run.

```sh
trial=grad a=after0413 b=before0409
n=1 h=7 calls=61 infer=1301
tag=cpu-$trial-$n
python3 crates/bench/compare/training/control.py "$base/q_$a" \
    --reference "$base/q_$b" --engine burn --first-operation train \
    --task lake cliff inventory --method double dqn returns --workers 1 \
    --steps 12 --batch "$n" --hidden "$h" --diagnostics \
    --max-runnable-share 0.15 --gate --order-seed 76210 --blocks 14 \
    --isolate-workers --warmup-ms 48 --warmup 4 \
    --repeat "$calls" --infer-repeat "$infer" --json "$base/$tag.json"
```

Each fit replayed 12 updates with seed 41 and target synchronization every eight updates. Inference used resident inputs. Both operations started from the initial model. The controller ran one worker at a time, balancing which build ran first within each group of two pairs. Each worker ran four initial warmup calls per operation and at least 48 ms of extra work on that operation before its measured block.

The rerun covered all 20 comparisons, including cases that had met the scheduler limit. Within each size, run the candidates in table order, wrapping around after `tree`. The reruns started with `grad`, `hooks`, `names`, and `stride` at batches 1, 17, 63, and 255 respectively. The order seed controls the two workers within each comparison.

## Short Requests and the Scheduler Check

Each round used 14 fresh process pairs per task and method. Each size contributed 1,260 measured requests per operation across the five comparisons. The first-round counters recorded one active worker thread per request. In that round, 1,184 of 5,040 prediction requests exceeded the limit, affecting 130 of 180 cases. All 5,040 training requests met the limit. In the rerun every request met it. The highest wait share during training was 3.14% in the rerun.

Paired entries show the first round followed by the rerun. Each block duration sums the worker's call times in milliseconds. The last two columns cover prediction only.

| Batch × Hidden | Fits per Block | Predictions per Block | Shortest Fit Block | Shortest Prediction Block | Requests over Limit | Peak Rerun Wait |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 × 7 | 61 | 1,301 / 10,001 | 24.93 / 25.15 | 3.30 / 25.30 | 251 / 0 | 12.55% |
| 17 × 31 | 59 | 1,201 / 8,401 | 28.62 / 28.65 | 3.68 / 25.65 | 296 / 0 | 7.24% |
| 63 × 95 | 37 | 769 / 5,801 | 30.05 / 30.28 | 3.42 / 25.67 | 137 / 0 | 4.57% |
| 255 × 129 | 23 | 281 / 5,001 | 54.77 / 54.67 | 1.44 / 25.44 | 500 / 0 | 5.81% |

For each request, the controller divides total worker runnable wait by runnable wait plus scheduled CPU time. Missing counters or a share above 15% on either side invalidate the run. The controller writes the results and exits with status 2 even when a timing regression also fires. All pairs stay in the statistics.

The [scheduler counters](../../../../crates/bench/compare/training/control_config.py) span the request and reply. The worker also converts predictions, scores the policy and writes JSON outside the prediction timer. The controller shares the worker's CPU. In `cpu-grad-1`, the second reference block for inventory Double DQN accumulated 1.871 ms of runnable wait, yet its slowest prediction took 20.64 µs. Across the first round, 593 candidate and 591 reference requests exceeded the limit. These measurements cannot identify the competing task or place all the wait inside prediction.

The longer counts targeted a shortest prediction block near 25 ms at first-round rates. The controller's median thread CPU time for a prediction request ranged from 0.68 to 1.25 ms across sizes in the rerun. It includes communication and JSON processing and can overlap a worker's runnable wait. Only the rerun recorded controller wall and thread CPU time and Linux thread states, so the change in wait share cannot isolate the cause of the first-round delays.

## Timing Signals

For each [paired comparison](../../regression/pairs.md), divide candidate latency by reference latency within each process pair and take the median of the 14 ratios. Compute the P95 ratio from each block's P95. The round summaries give each of the 36 cases per trial equal weight and report the median of each ratio column. Values above one indicate longer candidate times.

The controller applies Holm correction at 5% to 36 one-sided sign tests per invocation across nine task and method combinations, two operations, and two latency metrics. The first Holm step requires at least 13 slower pairs out of 14. Each build pair and size has its own test family in each round. A non-rejection establishes neither equivalence nor a speedup.

### First Round

| Trial | Fit Median | Fit P95 | Prediction Median | Prediction P95 | Prediction Cases Failing the Scheduler Check |
| --- | ---: | ---: | ---: | ---: | ---: |
| `grad` | 0.9845 | 0.9804 | 1.0000 | 0.9987 | 28 |
| `hooks` | 0.9918 | 0.9903 | 1.0042 | 1.0043 | 26 |
| `names` | 0.9958 | 0.9961 | 1.0000 | 1.0000 | 26 |
| `stride` | 0.9889 | 0.9895 | 1.0197 | 1.0162 | 26 |
| `tree` | 0.9927 | 0.9924 | 1.0000 | 1.0000 | 24 |

All four first-round rejections concerned `stride` prediction medians. Only the cliff case met its own scheduler limit. All four ratios stayed above one in the rerun, but none of those tests rejected again.

| Batch | Task | Method | First Ratio | Adjusted Probability | Maximum Wait Share | Rerun Ratio |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 17 | lake | DQN | 1.0390 | 0.00220 | 29.70% | 1.0193 |
| 17 | lake | returns | 1.0392 | 0.03204 | 30.41% | 1.0326 |
| 255 | lake | DQN | 1.0233 | 0.03296 | 30.18% | 1.0115 |
| 255 | cliff | DQN | 1.0091 | 0.03296 | 14.56% | 1.0060 |

### Longer Prediction Blocks

All four `stride` invocations exited with status 1. The other 16 exited with status 0. The final column counts matched cases where the candidate's fit median ratio was below one in **both** rounds.

| Trial | Fit Median | Fit P95 | Prediction Median | Prediction P95 | Lower Fit Median Twice |
| --- | ---: | ---: | ---: | ---: | ---: |
| `grad` | 0.9860 | 0.9836 | 0.9944 | 0.9925 | 29/36 |
| `hooks` | 0.9847 | 0.9893 | 1.0000 | 1.0000 | 27/36 |
| `names` | 0.9894 | 0.9896 | 0.9984 | 1.0000 | 20/36 |
| `stride` | 0.9835 | 0.9851 | 1.0151 | 1.0120 | 27/36 |
| `tree` | 0.9871 | 0.9909 | 1.0000 | 1.0000 | 26/36 |

Seven tests rejected in the rerun, all for `stride` prediction. The table includes both metrics for each affected case. The test columns give Holm-adjusted probabilities. The P95 test at batch 63 did not reject.

| Batch | Task | Method | Median Ratio | Median Test | P95 Ratio | P95 Test |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 1 | inventory | returns | 1.0435 | 0.03296 | 1.0278 | 0.03296 |
| 17 | inventory | Double DQN | 1.0231 | 0.00220 | 1.0225 | 0.00220 |
| 63 | inventory | Double DQN | 1.0268 | 0.03296 | 1.0224 | 0.86060 |
| 255 | cliff | Double DQN | 1.0101 | 0.00220 | 1.0100 | 0.00220 |

### What Repeated

Match the two phases by candidate, size, task, method, seed, and operation. All 360 matches have the same recorded candidate, reference, and replay digest prefixes. Keep the full set, including first-round scheduler failures, and compute ratios separately within each round.

The reduced allocation count for `stride` came with a consistent risk to prediction latency. In 33 of 36 cases the median ratio exceeded one twice, and in 32 the P95 ratio exceeded one twice. The median across the nine prediction cases exceeded one at every size in both rounds.

For training, only `grad` and `hooks` had both median and P95 ratios below one at every size in both rounds when summarized across the nine cases per size. At batch 255 their rerun median ratios were 0.9958 and 0.9964 respectively. Treat this as a screen for further experiments. The two trials use different references, and the gate tests for slowdowns. These measurements cannot rank the changes against each other or predict the effect of combining them.

Across both rounds the recorded legal Q values, losses, final online and target weights, and policy returns agreed exactly. Repeated Q reports also agreed. The protocol returns the last call's numerical output in each request.

## Heap Traffic

Run the [heap profiler](../../../../crates/bench/compare/training/control_profile.py) separately on Linux with `gperftools` `libtcmalloc`. Use each of the seven binaries at all four sizes. Set `n` and `h` as above and choose a fresh prefix for every capture.

```sh
binary=after0413
name=inspect-$binary-$n
python3 crates/bench/compare/training/control_profile.py --program "$base/q_$binary" \
    --cpu --workers 1 --task lake --method double --heap --engine burn \
    --steps 12 --batch "$n" --hidden "$h" --warmup 5 --repeat 8 \
    --memory-blocks 4 --output "$base/$name" > "$base/$name.json"
```

The 28 `inspect-*` rows cover lake Double DQN only. Subtract the snapshot at call 13 from the snapshot at call 37 and divide by 24 fits. This excludes five warmups and the first block of eight fits. The table gives the decrease in cumulative allocations per fit from each trial's own reference.

| Trial | Batch | Fewer Objects | Fewer Bytes |
| --- | --- | ---: | ---: |
| `grad` | All | 96 | 1,152 |
| `hooks` | All | 60 | 5,712 |
| `names` | All | 92 | 1,392 |
| `stride` | 1 | 1,606 | 9,288 |
| `stride` | 17, 63, 255 | 1,630 | 9,576 |
| `tree` | All | 60 | 6,096 |

Every capture showed zero net change in live object count and eight additional live bytes per fit over that interval. Allocation savings alone establish neither a lower peak footprint nor a latency improvement.

## Reuse Packed Flex Tensors

The [Flex helper](../../../../crates/burn/src/_matrix.rs) moves an owned `f32` tensor through dense projections and Adam when its logical rows cover the whole contiguous buffer. This saves a stride allocation even when Flex 0.22.1 would already share the data. Offset views, partial buffers, and transposed matrices still use `to_contiguous()`.

On AArch64, lake Double DQN saved **1,012 allocations and 12,144 bytes per 37-step fit**. Each resident prediction saved four allocations and 48 bytes. The [heap procedure](autodiff.md#reproduce-the-comparison) used four separate processes for the two binaries and operations. From call 7 to 31, training requested 370,560 allocations (104,090,000 bytes), down from 394,848 (104,381,456 bytes). Prediction requested 604 allocations (265,968 bytes), down from 700 (267,120 bytes). Live bytes and objects matched at every snapshot.

The [24 timing rows](../../../../crates/bench/measurements/samples.md) (`packed.csv`) cover three tasks and two workloads per host and operation. Each entry below spans the six cases' median paired ratios of candidate latency to reference latency. Every training interval included one. This run recorded scheduler wait without enforcing a limit. Each prediction case exceeded 15% on at least one request. These results give no reliable speed estimate. Q values, losses, final online and target weights, and policy returns matched exactly.

| Host | Operation | Median Ratio | P95 Ratio | Peak Wait Share |
| --- | --- | ---: | ---: | ---: |
| AArch64 | Train | 0.9654--1.0133 | 0.9343--1.0390 | 0.82% |
| AArch64 | Predict | 0.9787--1.0019 | 0.9795--1.0001 | 59.16% |
| x86-64 | Train | 0.8869--1.0243 | 0.8444--1.0437 | 11.24% |
| x86-64 | Predict | 0.9356--0.9719 | 0.7867--1.0010 | 68.04% |

Build `q-candidate` and `q-clean` in separate copies using Rust 1.100.1 and `cargo build --offline --manifest-path crates/burn/Cargo.toml --features cpu-fast,mlp-plan --release --example q_control`. For `q-clean`, replace the three calls to `packed_f32(x)` in [projection](../../../../crates/burn/src/_network/dense/flex.rs) and [Adam](../../../../crates/burn/src/_adam/fused.rs) with `x.to_contiguous()`. Remove the unused helper, its tests, and its import. Set `bin` to the executable directory and `reports` to a fresh directory. Export the four reports together with [`control_table.py --phase packed`](../../../../crates/bench/compare/training/control_table.py).

```bash
export RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
compare_flex_storage() {
    local request=$1
    shift
    taskset -c 2 python3 -B crates/bench/compare/training/control.py "$bin/q-candidate" \
        --reference "$bin/q-clean" --task lake cliff inventory --engine burn --workers 1 \
        --blocks 18 --isolate-workers --repeat 43 --infer-repeat 311 --first-operation train \
        --warmup 3 --warmup-ms 126 --order-seed 92900 --diagnostics --gate \
        --json "$reports/$(uname -m)-$request.json" "$@"
}
compare_flex_storage fit-DOUBLE --method double --steps 37 --batch 23 --hidden 53
compare_flex_storage step-DQN --method dqn --steps 29 --batch 7 --hidden 37 --boundary step
```
