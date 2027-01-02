# Continuing DQN Training on the A16

Carrying a live learner through a group of CUDA updates reduced median latency by a factor of **5.16 on FrozenLake and 2.59 on CliffWalking** relative to the existing per-update gradient recording. An optimized JAX scan still finished Lake faster. With default XLA settings and unroll one, three of four independent Cliff runs failed the numerical gate. This [experiment](../../../../../crates/bench/compare/cubecl/optimizer-state/live/README.md) uses a private Burn 0.22.1 optimizer patch. The published Rust dependency and default training path are unchanged.

The [projection comparison](layouts/README.md) follows the remaining Lake gap through the online and target networks. It also tests the revised layout on short fits in three environments.

A later [comparison using published Burn](published/README.md) held the revised projection layout fixed. Both Rust workers reproduced the same losses and snapshots with no clear latency difference. With JAX unroll four, nine of 12 Cliff fits failed the numerical check. [Separate memory runs](published/README.md#whole-device-memory-in-separate-runs) measured the same sampled GPU memory increase for both Rust workers.

## Starting With a Trained Learner

The [earlier study](../a16-gradient-roots/jax/README.md) restarted a fit. Here two ordinary updates establish nonzero Adam moments and leave the target behind the online model. The measured groups must preserve both networks, moments, and clocks. One more ordinary Adam step checks the handoff back to the learner.

| Task | Method | Seed | Updates per Group | Batch | Hidden | Target Period | Last Step |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Lake | Double DQN | 41 | 35 | 17 | 31 | 8 | 2,523 |
| Cliff | DQN | 9109 | 8 | 128 | 127 | 7 | 579 |

The input consists of two resident groups in alternation. Every third rate starting with index zero is 0.002. The others, including the ordinary steps, are 0.004. Discount is 0.95. Each process warms up for eight groups and measures 64 more. The timed call starts before sending the controls. It ends when losses have returned, checks have succeeded and the caller can reuse the state. Each worker retains the old state until the new one is valid. There is no donation. Compilation, capture, initial uploads, snapshots and the ordinary updates are outside the timer.

Rust imports current state into private graph buffers and publishes owned state after validation. JAX receives the same f32 inputs and uses the existing [JAX control learner](../../../../../crates/bench/compare/training/control_jax.py). It prepares the host schedule before timing, then copies each control block inside the timer. Rust computes bias correction as it builds the block. The worker records publication on the Rust stream. JAX explicitly waits for the returned state. These host operations differ even with the same group boundary.

## Rust Comparison

Each of [12 processes](../../../../../crates/bench/measurements/index.md#burn-a16-live-groups) per task runs two learners. The gradient arm records a gradient and prepares the root for each step. The live arm records the whole group. The order repeats ABBA. Each arm retains its own state. Both P50 and P95 favored the group in all 12 processes per task. The [pilot](../../../../../crates/bench/measurements/index.md#burn-a16-live-groups) is separate.

| Task | P50 in Milliseconds, Gradient / Live | P95 in Milliseconds, Gradient / Live | Updates per Second, Gradient / Live |
| --- | ---: | ---: | ---: |
| Lake | 9.959 / 1.925 | 10.946 / 1.996 | 3,470 / 18,150 |
| Cliff | 1.961 / 0.756 | 2.291 / 0.812 | 3,961 / 10,492 |

This first executable retained maximum differences. It checked absolute parameter errors and loss errors divided by one plus the absolute reference loss against 0.00002. The largest Lake parameter error after the handoff was 5.07 × 10⁻⁷. The reported Cliff gaps were zero. The separate workers below retain each loss and six weight snapshots for a stricter comparison.

## JAX Comparison

Each [record](../../../../../crates/bench/measurements/index.md#burn-a16-live-groups) contains a fresh Rust and JAX process. Their order reverses every pair. The table reports medians of 12 process statistics per setting. P95 is nearest rank within a process. Throughput divides all timed updates in that process by the sum of its group durations. RSS is peak **host** resident memory over the entire child process, including setup. No matched device memory peak was collected in this experiment.

| Lake Setting | P50 in Milliseconds, Rust / JAX | P95 in Milliseconds, Rust / JAX | Updates per Second, Rust / JAX | RSS MiB, Rust / JAX |
| --- | ---: | ---: | ---: | ---: |
| 61, deterministic XLA, unroll 1 | 1.944 / 2.357 | 2.033 / 2.591 | 17,957 / 14,568 | 506 / 973 |
| 65, default XLA, unroll 4 | 1.919 / 1.570 | 1.951 / 1.826 | 18,220 / 21,568 | 505 / 1,107 |

Panel 61 still had the Rust gradient learner in the same process. Panel 65 isolates the Rust candidate and uses the fastest of three pilot scan settings (1, 4 and 35). The differences between panels combine several changes. For panel 65 the paired median Rust/JAX ratio was **1.217** for P50 and **1.068** for P95. The separate 95% sign intervals are [1.158, 1.293] and [1.034, 1.283]. Both ratios exceeded one in all 12 pairs. These comparisons use the process as the replicate. Pooling all 768 groups would understate uncertainty.

All 24 Lake pairs passed at `abs(Rust - JAX) <= 5e-6 + 5e-5 * abs(JAX)`. The default XLA processes produced seven distinct fingerprints of the f32 losses and snapshots. The deterministic processes produced one. The greedy actions agreed at all 11 live states at the last group, on its target and after the ordinary handoff. The [Rust evaluator](../../../../../crates/burn/bench/q_control/problem.rs) returned 0.105832 at reset and 0.217703 averaged across live states for the online policy.

## Where Lake Spends Time

The [Nsight summary](../../../../../crates/bench/measurements/index.md#burn-a16-live-groups) uses the end of loss transfer 8 through the end of transfer 72. Each group contains one 560-byte control upload and one 140-byte loss download in both workers. Graph and node tracing used separate pairs of processes. Their timings include instrumentation overhead.

| Measurement per 35 Updates | Rust | JAX |
| --- | ---: | ---: |
| Graph submissions | 1 | 10 |
| Graph parameter update calls | 0 | 53 |
| Graph spans, union in µs | 1,644.4 | 894.0 |
| Interval under graph tracing in µs | 2,084.7 | 1,730.4 |
| Kernel count excluding copies | 811.02 | 738 |
| Kernel durations summed in µs | 1,734.3 | 902.3 |
| Device-to-device copies | 0 | 70 |
| Interval under node tracing in µs | 2,862.6 | 2,028.3 |

The 315 Rust `ampere_sgemm` calls alone sum to 1,009.3 µs per group. The 245 JAX symbols beginning with `gemm_fusion` sum to 310.8 µs. Fused operations cover different computations. Kernel durations may overlap. The counts motivate testing shared matrix products and epilogues across models before attempting more launch reduction.

Rust had 65 host event waits over 64 groups, including one extra in group 56 at the parameter cleanup boundary. JAX submitted host callbacks and stream waits. Zero explicit driver synchronization calls in that process does not imply asynchronous timing. The JAX worker reads losses on the host and waits for the model. Host waits overlap device work. Neither trace showed CUDA allocation or module-load calls or recorded JIT activity in the warm window. Host allocations, allocation from existing pools and compilation before the window remain possible.

## When a Single ReLU Derivative Matters

With deterministic XLA the [checked trace](../../../../../crates/bench/measurements/index.md#burn-a16-live-groups) matched the original Cliff snapshots and every reported loss. Projecting saved f32 weights and inputs in f64 located a sign difference for state 10 and unit 106 at step 372. The inputs to the ReLU were −1.018 × 10⁻⁷ and +1.676 × 10⁻⁷. The largest weight difference rose from 3.025 × 10⁻⁶ to 2.062 × 10⁻⁴ on that update.

A [backward-only intervention](../../../../../crates/bench/measurements/samples.md) (`intervention.json`) changed the derivative on the three matching rows of this single update. All cases use one compiled JAX program with a dynamic mask. Leaving the mask empty reproduced every original loss and the full diagnostic weight history. Forcing the positive derivative as a placebo reproduced the same history. Closing only that gate gave the same weight history as forcing all 2,701 differing sampled gates.

| Derivative | First Loss Outside Tolerance | Loss Violations out of 579 | Largest Loss Gap | Final Weight Gap |
| --- | ---: | ---: | ---: | ---: |
| Original or placebo | 390 | 130 | 0.0004310 | 0.0187372 |
| Close one gate | None | 0 | 0.00000572 | 0.00000443 |

This intervention explains the amplification in the reproduced trajectory. It does not identify the original source of every rounding difference. No threshold, special gradient or modified activation is used by the learner.

## Independent Processes and Policy Quality

Panel 70 uses default XLA, unroll 1, and four fresh Cliff pairs. Each JAX worker reported identical trajectories on two runs within the process. The four processes produced four different fingerprints. In a [separate trace attempt](../../../../../crates/bench/measurements/samples.md) (`rejected-trace.json`), instrumentation failed to reproduce the saved trajectory starting at loss 16. That run cannot support the preceding gate attribution.

For each saved online network, both backends use the same f64 CPU projection of f32 weights. The Rust evaluator follows greedy actions in the saved legal order for 256 transitions in expectation. This measures the deployed policy implied by the snapshots. It does not measure device-specific rounding during inference.

| Pair | First Failing Loss | Changed Actions of 37 at Step 578 | Mean Return at 578, Rust / JAX | Mean Return at 579, Rust / JAX |
| --- | ---: | ---: | ---: | ---: |
| 1 | 192 | 8 | −9.1516 / −9.4753 | −9.1516 / −9.4753 |
| 2 | 197 | 5 | −9.1516 / −9.1516 | −9.1516 / −8.8442 |
| 3 | None | 0 | −9.1516 / −9.1516 | −9.1516 / −9.1516 |
| 4 | 197 | 4 | −9.1516 / −9.1516 | −9.1516 / −8.8442 |

All these online policies scored −19.99996 at reset. Starting uniformly over live states exposes differences in both directions. Equal reset scores conceal changed behavior. Keep the [earlier multi-seed stability check](../../cpu/stability/README.md) alongside these diagnostics. A repeatedly reused two-group stream and four processes cannot establish task-level superiority. No performance ranking is reported for the failing panel.
