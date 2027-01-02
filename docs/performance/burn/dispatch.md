# Reducing Burn Dispatch Costs

The [original gap](../burn.md#why-the-original-run-was-so-slow) was about 125× on [HW5](../../../crates/bench/measurements/hardware.md). Several operations looked slow for different reasons. Keep the CPU allowance, training boundary, transfers and warmup work fixed within a pair. The ratios here divide the time with a change by the time without it, or by JAX time where specified. Each entry summarizes ratios calculated per pair. Dividing the two overall medians can give a different answer.

## When a Shorter Spin Helps

A single CPU sometimes has to run both the producer and the consumer of the CubeCL work queue. One can use its time slice waiting for the other. The [queue experiment](../burn.md#a-queue-boundary-reproduces-the-delay-without-a-model) isolated this effect. Does changing the wait also help real training?

The [preview build instructions](../../../crates/bench/compare/cubecl/preview/README.md#test-the-single-cpu-queue-change-in-the-burn-preview) reproduce a direct comparison on Burn 0.23.0-pre.4 and CubeCL 0.12.0-pre.4. The [patch](../../../crates/bench/compare/cubecl/device-single-cpu.patch) changes only the single-CPU case. A lockfile check rules out other package changes. The main build still uses unmodified released dependencies.

Each fit used 12 updates of 17 rows, hidden width 31, resident data, fresh moments and a final host read of all losses. Lake and inventory ran with both Double DQN and fixed returns. The eager tests also covered cliff. The table spans the task and target combinations in [ab.csv](../../../crates/bench/measurements/samples.md). The CPU count is the affinity available to each process.

| Trial | CPUs | Cases | Pairs × Calls per Case | Equal Clock Endpoints | Median Ratio | P95 Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `skip-cuda-1`, eager | 1 | 6 | 7 × 6 | 42/42 | 0.506--0.524 | 0.461--0.529 |
| `skip-cuda-2`, eager | 2 | 6 | 7 × 6 | 42/42 | 0.977--1.009 | 0.916--1.006 |
| `skip-graph`, replay | 1 | 4 | 10 × 41 | 40/40 | 0.963--1.004 | 0.855--0.955 |

All final weights and losses agreed exactly. Each case reused two processes with alternating timed blocks on HW5. Each worker ran two warmup calls per operation. Extra warmup before each block lasted at least 140 ms for eager execution and 700 ms for replay. Six calls give a noisy estimate of P95. The large effect occurred with repeated eager submission on one CPU. A graph submits a whole fit with one replay. It exposes much less of that queue traffic.

## Reduce the Number of Operations

The remaining trials use Burn 0.22.1 and CubeCL 0.11.4. They compare the same learner in release mode. The [dense projection](../../../crates/burn/src/_network/dense/project.rs) registers one Burn operation for a linear layer and its optional ReLU. The eager CUDA implementation applies the [activation derivative](../../../crates/burn/src/_network/dense/cube.rs) in a single pass. It must mask an inactive derivative even if the upstream value is NaN.

The [mean](../../../crates/burn/src/_loss/mean.rs) uses Burn's own forward reduction. Its backward pass scales the incoming scalar before expanding it to the input shape. This applies to multiple heads, including a column slice of a joint policy and value head. On Flex the reduction over one dimension can add values in a different order from a full reduction. The [first CPU comparison](../../../crates/bench/measurements/index.md#burn-control) (`mean-cpu`) found a loss difference of up to 3.82e-6, with equal weights, actions, and Q values. The current Flex path keeps the full reduction order.

The [gradient check](../../../crates/burn/src/_adam/check/cuda.rs) already visits the reduced gradients. It can also copy the bits of the scalar loss into one slot of the fit's private vector. A failing gradient sets a NaN bit pattern in the same slot. Both writes use atomic OR so any order preserves a failure. Every replay must start from positive zero. Scalar fallback retains any packed prefix in update order. [Tests](../../../crates/burn/src/_adam/check/cuda/tests.rs) exercise failures across groups, views with gaps, and replay.

### Compare the Same Graphs

These [node traces](../../../crates/bench/measurements/samples.md) (`traces.csv`) each cover eleven complete lake fits. Each fit runs 35 Double DQN steps with 17 rows and 31 hidden units. Both models and the replay are resident. Kernel sums and device spans include profiler overhead. The span includes gaps in device work. The final host read transfers 35 float32 values per fit.

| Change | Trace | Kernels per Fit | Kernel Sum (Milliseconds) | Span (Milliseconds) | Upload / Download (Bytes/Fit) |
| --- | --- | ---: | ---: | ---: | ---: |
| Original projection | `gradient-fixed` | 1,225 | 2.478 | 3.221 | 0 / 140 |
| Activation derivative | `gradient-trained` | 1,190 | 2.426 | 2.982 | 0 / 140 |
| Before the mean change | `mean-trained` | 1,190 | 2.432 | 3.489 | 0 / 140 |
| Shared scalar derivative | `mean-reduce` | 1,085 | 2.282 | 3.587 | 0 / 140 |
| Before packing losses | `checked-reduce` | 1,085 | 2.279 | 2.927 | 0 / 140 |
| Packed losses | `checked-packed` | 1,016 | 2.188 | 2.825 | 0 / 140 |

The following [comparisons without profiling](../../../crates/bench/measurements/samples.md) (`ab.csv`) reused two processes per case. The workers alternated which went first and ran two warmup calls per operation. Each worker spent at least 800 ms on warmup fits before each timed training block. Each pair consists of one block per worker.

In `paired-gradient`, lake, cliff, and inventory each ran DQN, Double DQN, and fixed targets. The two binaries returned identical weights, losses, and Q values. All 90 training pairs matched endpoint clocks. Each worker ran 10 blocks of 35 fits per case. The median ratios were 0.975--0.983 and P95 ratios were 0.975--0.998. The 51-call prediction blocks also matched clocks but had a much wider P95 range of 0.980--1.533. Only training exercises the derivative.

For the scalar derivative (`mean-vs-trained`), median training ratios were 0.918--0.953 and P95 ratios were 0.917--0.954. The 90 pairs ran with matching clock endpoints. Each timed block contained 39 fits. Losses, Q values, final parameters, and greedy actions agreed exactly. The profiled span went *up* in the same comparison. A later run of the same binary gave a lower span. This is why the timing and profiling runs are separate.

Packing removes 35 slice assignments per fit. It replaces individual initializations with one clear. Both captures contain 3,465 matrix products, 11 graph launches, and 11 loss downloads. The traces report 12 and 13 synchronization calls respectively, with no driver allocations inside either range. Both reported 1,590 MHz at the endpoints. A missing host barrier or a smaller training payload would invalidate this comparison.

Without profiling, packing the losses (`packed-vs-reduce`) reduced the training median to 0.948--0.964 and the paired P95 to 0.944--0.967 of the separate losses. The later combined row objective (`joint-vs-packed`) changed the median by -0.44% to +0.23%. It reduces CPU allocations, as described below. Each trial includes all 90 matched training pairs across the nine task and target combinations. The nine prediction P95 ratios spanned 0.842--1.036 and 0.908--1.145 respectively. Neither change applies to predictions.

### Stage Changing Inputs Together

Recording a whole fit fixes its samples and starting parameters. To test changing data, the [gradient experiment](../../../crates/burn/bench/q_control/gradient.rs) refreshes the current observations, action indices, new labels, and four model tensors on every step. It replays only the supervised gradient and its finite check. Ordinary Burn code computes the labels and runs Adam. The [refresh kernel](../../../crates/burn/src/_cube/refresh.rs) copies up to eight inputs together, preserving element types and strides. Verify the entire group before launching a copy.

In `update-packed` and `update-joint`, nine fits took 12 steps each. Staging seven inputs together saved six kernels at each step, taking the count from 3,996 to 3,348. Both still performed 972 matrix products, 108 graph launches, 217 synchronization calls, and 108 four-byte downloads. Neither allocated device memory or loaded a new module in the measured window. The endpoints were 705 and 885 MHz respectively. These profiles establish counts only.

In `gradient-vs-packed`, alternating the builds without profiling gave training median ratios of 0.793--0.943 and P95 ratios of 0.801--0.937. Each worker ran nine blocks of 31 fits per case. Of the 81 training pairs, 73 matched clock readings exactly. All pairs entered the calculation. The full fit (`joint-fit`) still used 1,016 kernels per fit. It never refreshes changing batches during replay. Both comparisons returned identical losses, scores, actions, and weights.

The [replay experiments](replay.md) follow the target network through a fit, test different CPU placements, and reuse one backward graph with changing labels on two architectures.

## Compare Against a Compiled JAX Fit

Each side sees identical initial weights, targets, batches, and action order. JAX compiles a scan. Burn records the full fit. Both start with a new optimizer, finish all updates and read every loss before the timer stops. Separate predictions return every score to the host. For the full contract see [the control protocol](../burn.md#compare-the-same-observable-work).

The following [isolated process pairs](../../../crates/bench/measurements/samples.md) (`control.csv`) used the activation derivative build `3894faef84cb` on HW5 with two logical CPUs. All used seed 41 and JAX 0.12.2. The JAX worker digest was `7cc2240a8688` for `prime-primary` and `ba6b181ee2ac` for the other three trials.

Each process compiled or captured its own work. Each operation had two warmup calls. Each worker then spent at least 1,100 ms on additional training before each timed block. The first block contained 45 fits and the second contained 51 short predictions. Predictions used the initial weights on a device warmed by training. The four clock endpoints of each pair had to be within 5% of the highest. This check can miss excursions inside a block.

| Trial | Rows × Hidden | Steps | Training Pairs Passing Clocks | Median vs JAX | P95 vs JAX |
| --- | ---: | ---: | ---: | ---: | ---: |
| `prime-primary` | 17 × 31 | 35 | 30/30 | 0.977--1.067 | 0.954--1.042 |
| `prime-awkward` | 63 × 95 | 12 | 42/42 | 0.763--0.793 | 0.729--0.752 |
| `prime-small` | 1 × 7 | 12 | 12/42 | Inconclusive | Inconclusive |
| `prime-round` | 31 × 47 | 1 | 0/42 | Inconclusive | Inconclusive |

Cliff and inventory still had slower 35-step training medians (Holm-adjusted `p = 0.01172` each). No 35-step P95 regression passed that test. For the two rows that passed the clock checks, Burn used 352--370 MiB peak RSS and 142--146 MiB resident GPU memory. JAX used 778--790 MiB and 376 MiB. These figures give the maximum per task across workers. The driver samples resident GPU memory after both operations, before checking weights. Temporary allocations can exceed those readings. The greedy actions agreed on every reported state, including in the two failed clock checks. These are short replays of one seed.

For example, rerun the 63 × 95 trial with the [release binary](../burn.md#reproduce-the-fit) under test. The report records its digest. Later binaries include additional changes.

```sh
python3 crates/bench/compare/training/control.py "$bin" --cuda --workers 2 \
    --task lake cliff inventory --method double --seed 41 --steps 12 --batch 63 --hidden 95 \
    --engine graph --inference graph --first-operation train --precondition-with-training \
    --warmup 2 --warmup-ms 1100 --blocks 14 --repeat 45 --infer-repeat 51 \
    --gate --diagnostics --max-clock-spread 0.05 --json /tmp/control.json
```

### Repeat after Reducing Launches

The `packed-primary` and `joint-primary` trials used the same isolated protocol with 35 steps, 17 rows, and a hidden width of 31. The Rust executables were `c83d42ed6395` and `f2fe022c5f18` respectively. Both used JAX worker `ba6b181ee2ac` and 14 pairs per task. Each trial passed the 5% clock check on all 42 training and 42 prediction pairs. The table gives pooled latency across 630 fits per task. Rates are thousands of transitions per second, using the pooled median. The final two columns give medians of ratios within pairs.

| Build | Task | Burn Median / P95 (Milliseconds) | JAX Median / P95 (Milliseconds) | Burn / JAX Rate | Median Ratio | P95 Ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Packed | Lake | 2.271 / 2.309 | 2.594 / 3.169 | 262 / 229 | 0.875 | 0.862 |
| Packed | Cliff | 2.562 / 2.916 | 2.648 / 2.810 | 232 / 225 | 0.966 | 0.932 |
| Packed | Inventory | 2.503 / 2.520 | 2.676 / 2.791 | 238 / 222 | 0.933 | 0.915 |
| Combined | Lake | 2.268 / 2.287 | 2.569 / 3.282 | 262 / 232 | 0.883 | 0.752 |
| Combined | Cliff | 2.552 / 2.897 | 2.616 / 2.754 | 233 / 227 | 0.972 | 0.952 |
| Combined | Inventory | 2.496 / 2.712 | 2.642 / 2.901 | 238 / 225 | 0.943 | 0.971 |

Peak RSS ranged from 350.2 to 351.3 MiB for Burn and 785.6 to 789.1 MiB for JAX. Resident GPU memory was 146 and 376 MiB. Maximum absolute errors were `6.20e-6` for legal Q values, `1.91e-6` for losses, and `5.96e-7` for parameters. No greedy action changed. The short prediction blocks had paired median ratios of 0.085--0.089.

**Cliff still has a higher pooled P95.** The paired statistic describes a typical worker pair. The pooled statistic counts every call and can expose rare scheduling stalls. The following breakdown comes from individual worker diagnostics. The CSV summarizes each task. In both runs the third, sixth, and tenth Burn processes contributed most of the 32 fits at or above the pooled P95 (30 in the first run and 29 in the second). In those blocks, the CubeCL service thread spent 72--80 ms queued for a CPU. About 44% of total runnable demand was waiting. The GPU reported 1,590 MHz at both endpoints. Thread waits can overlap and include some work outside the timer. Do not deduct them from latency.

The [timing report](../../../crates/device/bench/_regression/paired.py) records the number of calls equal to and above the pooled P95 in each block. `--diagnostics` also samples the last CPU at both ends of each live thread's request when Linux exposes the task statistics. These endpoints cannot rule out migration. To check for effects of periodic background work, `--order-seed 76210` reverses the order of half the adjacent two-pair groups, rounded down. Each complete group runs both orders. The first process remains Rust to generate the replay. The training seed is independent of the order seed.

### Warm a Small GPU Workload

The `clock-small-rust`, `clock-small-peer`, and `clock-small-self` trials used the earlier activation build at 1 × 7 and 12 steps. To repeat the protocol, set `--batch 1`, `--hidden 7`, and `--blocks 7` in the command above. Replace `--gate` with `--check-trace --no-isolate-workers` and set `--warmup-source` to `rust`, `peer`, or `self`. Each worker warms its own executable. The option selects only who supplies the extra 1,100 ms of training before each measured block.

Using Rust for both gave 21/21 matching training pairs and 21/21 matching prediction pairs. Using JAX gave 11/21 and 19/21. Warming separately gave 12/21 and 12/21. With common Rust warmup the training median ratios were 0.707--0.783. Each case reused both processes across seven pairs of alternating blocks. These timings cannot establish latency under isolated cold starts.

## CPU Cost of One Loss Node

The [row objectives](../../../crates/burn/src/_loss/rows.rs) can attach the row loss and its scalar mean to one node on Burn's tape. DQN selects one score per row. Policy distillation and planning use the same reduction with categorical labels. Incoming derivatives still multiply the slope. Trainable labels use the ordinary tensor expression so their gradient remains connected.

[CPU comparisons](../../../crates/bench/measurements/index.md#burn-control) named `joint-burn-*` use one Arm core. They compare the combined node with the previous Burn operation followed by a separate mean. Each of three tasks runs DQN, Double DQN, and fixed returns. Each case used 14 fresh pairs of processes with alternating order. Both processes in a pair coexisted. Each ran two warmup calls per operation and 12 updates per fit. All 45 comparisons returned identical Q values, losses, actions, and final weights. The last column counts training rows per second with the combined node.

| Rows × Hidden | Fits per Block | Median Ratio | P95 Ratio | Rows per Second |
| --- | ---: | ---: | ---: | ---: |
| 1 × 7 | 73 | 0.945--0.969 | 0.943--0.984 | 22,275--28,168 |
| 17 × 31 | 73 | 0.953--0.984 | 0.949--0.989 | 278,130--401,510 |
| 63 × 95 | 73 | 0.965--0.981 | 0.967--0.985 | 405,840--902,360 |
| 255 × 129 | 26 | 0.984--1.002 | 0.977--1.003 | 435,860--1,256,600 |
| 16 × 768 | 26 | 0.938--0.993 | 0.887--0.988 | 45,258--124,840 |

The [heap records](../../../crates/bench/measurements/samples.md) (`host.csv`) cover 30 lake fits with Double DQN between the second and last samples. They follow five warmups and ten further fits. At 17 × 31, `arm-burn-17-heap` averaged 5,696 allocations and 974,210 cumulative bytes per fit. `arm-joint-17-heap` averaged 5,410 and 924,674. Neither increased the live object count. The benchmark's separate host schedule made 107 allocations and requested 152,126 bytes per fit. Its flat MLP buffers serve a narrower family of networks.

The [instruction samples](../../../crates/bench/measurements/samples.md) (`profiling/samples.csv`) classify the top stack address in the same binaries at a requested 900 Hz. Matrix multiplication accounted for 9% of the combined node run at 17 × 31 and 61% at 255 × 129. Fusion of small host operations has less room to help as the products get larger. For details on the grouping, see [CPU execution](../burn.md#cpu-execution).

### Why Process Memory Changed

The initial 17 × 31 comparison reported roughly 1 MiB more peak RSS for the new build. Two probes separated effects that can coexist.

1. [Worker memory](../../../crates/bench/measurements/samples.md) (`memory.csv`) records the Linux `VmHWM` counter and a page walk via `smaps_rollup` after the timed operations, before weight verification. Each row summarizes 14 independent workers per case across nine cases. The peak counter can lag the page walk. The observed resident and anonymous columns are snapshots. `other` is resident minus anonymous for each worker. `anon_huge` is part of anonymous memory. Missing fields indicate that the earlier probe did not read that field.
2. [File mappings](../../../crates/bench/measurements/samples.md) (`mappings.csv`) compare the original binaries (`a` and `b`) and two separate copies of each (`a1`, `a2`, `b1`, `b2`). Each side ran 14 fresh processes on each of the three tasks. The columns split the resident pages by mapping name into the worker executable, other files, and unnamed or bracketed regions. The last two fields report large pages separately.

The old build is `6282f9d454bd` and the new one `32e900e5ef8f`. In the `page-*` series, each of two cores ran 504 processes per build at 17 × 31. All four groups of 126 workers per build and core gave the same median anonymous memory, 584 KiB for the old build and 588 KiB for the new one. On a third core, 51 of 252 old workers and 32 of 252 new workers reported anonymous huge pages. The median non-anonymous component on that core differed by 1.56 MiB. Even two copies of the **old binary** differed by 1,152 KiB in median executable RSS (4,124 vs 5,276 KiB) while the other file mappings stayed at 1,588 KiB. Keep peak RSS alongside allocator traffic, page composition, and program identity. Neither the RSS difference nor the reduced allocation count alone measures live tensor storage.
