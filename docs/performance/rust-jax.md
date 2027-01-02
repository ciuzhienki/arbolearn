# Choosing Rust or JAX

Start with the pure Rust core for CPU search and learning. It has no external runtime dependencies. The [native Python extension](../design/device.md#call-rust-from-python) is the default in the [take-away example](../../examples/accelerator/take_away.py). It reports a missing extension or unsupported device. Use `--backend auto` to retain the earlier fallback and `--backend jax` for the [independent research reference](../../research/jax/README.md). A worker count above one selects Rust CPU search when the device is unspecified, including in auto mode. An explicit GPU request conflicts with multiple workers. The example runs one first call and five repeats by default. Select `--device cpu` to avoid CUDA startup for short runs. Rust CUDA and Burn builds need their own device libraries. Those results concern a different installation from the dependency-free core.

| Workload | First Choice Based on the Evidence | Boundary |
|---|---|---|
| CPU decisions, graph search, or exact finite models | Rust | Check [solver semantics](../design/learning.md) before comparing stopping criteria. |
| Independent Tree Batches on the tested Milan CPU and T4 | Rust device planner with a supported model | On one CPU some shapes were close. Include the first call on T4. |
| CPU fixed MLP replay with 64 known batches | Measure `--engine schedule` alongside Burn | Specialized benchmark, one earlier seed. Full-score agreement needs the numerical checks below. |
| Repeated fixed Double DQN replay of the tested T4 shape | Rust graph with `cube-lt` | Two confirmation panels against a tuned JAX scan. Keep the stock graph as a control. |
| Live changing replay, different models, or hardware | Measure the actual update boundary | Fixed-replay gains give no estimate for collection, re-planning, changing shapes, or recovery. |
| Experiments with compiled JAX transitions, device-resident JAX inputs, or independent mathematical comparisons | Select the JAX reference explicitly | It can keep the complete loop and a nested state on the device. |

The training choices describe the [Q benchmark](burn.md), which exposes specialized engines under profiling features. They do not select an optimizer for an ordinary `Dqn`. Model preparation, reduction order, and the speed of a complete fit all matter. A faster prediction kernel can coexist with a slower training run.

## Independent Tree Batches

Each cell gives **Rust / JAX** times in milliseconds for one planner call. The first call includes lazy compilation inside the call. Later shapes share a process, so only the first shape can show its entire first-use cost. The log retains the median and p95 of 15 warm calls, rounded to four decimal places. The last column is the Mctx warm median as external context. Mctx uses a different search rule. Its time alone cannot establish equal quality.

| Device and Rust Workers | Roots × Actions × Visits | First | Median | P95 | Mctx |
|---|---|---:|---:|---:|---:|
| Milan 1 | 32 × 2 × 32 | 0.787 / 4165 | 0.583 / 1.242 | 0.829 / 1.482 | 1.956 |
| Milan 1 | 1024 × 2 × 128 | 199.3 / 3328 | 206.74 / 202.45 | 222.41 / 219.35 | 1212.02 |
| Milan 1 | 256 × 8 × 64 | 11.45 / 3912 | 12.65 / 23.38 | 14.10 / 27.65 | 80.91 |
| Milan 1 | 256 × 32 × 64 | 22.45 / 3843 | 20.36 / 58.63 | 24.15 / 73.40 | 164.91 |
| Milan 1 | 1024 × 8 × 64, depth one | 3.406 / 2641 | 3.468 / 3.565 | 4.126 / 3.993 | 56.13 |
| Milan 4 | 32 × 2 × 32 | 1.370 / 1242 | 0.342 / 1.067 | 0.615 / 1.257 | 1.713 |
| Milan 4 | 1024 × 2 × 128 | 44.75 / 1031 | 46.14 / 193.04 | 58.41 / 213.89 | 2987.10 |
| Milan 4 | 256 × 8 × 64 | 3.358 / 1001 | 3.714 / 22.930 | 6.608 / 25.403 | 217.19 |
| Milan 4 | 256 × 32 × 64 | 6.310 / 1002 | 5.758 / 56.042 | 6.253 / 61.600 | 298.94 |
| Milan 4 | 1024 × 8 × 64, depth one | 1.620 / 623 | 1.710 / 3.545 | 2.188 / 4.355 | 144.81 |
| T4 | 32 × 2 × 32 | 4460 / 1220 | 1.114 / 17.407 | 2.544 / 30.605 | 20.626 |
| T4 | 1024 × 2 × 128 | 44.37 / 1289 | 21.295 / 227.279 | 22.095 / 247.217 | 682.25 |
| T4 | 256 × 8 × 64 | 9.327 / 1115 | 9.218 / 38.993 | 23.950 / 63.309 | 56.389 |
| T4 | 256 × 32 × 64 | 16.74 / 1312 | 16.296 / 26.955 | 35.603 / 48.566 | 70.079 |
| T4 | 1024 × 8 × 64, depth one | 0.992 / 724 | 0.896 / 2.008 | 1.138 / 3.483 | 24.934 |

The [planner](../../crates/device/bench/planners.py) reported identical moves, best-action rates, and displayed regret for Rust and JAX in every row. This checks the decisions on these inputs. Raw visits and all internal floating values cannot be recovered from those summaries. Rust won four of five single-CPU medians and three of five p95 comparisons. The four-worker and T4 runs exposed 20 host CPUs to the process. The single-CPU run exposed one. The four-worker result is a configuration comparison with no guarantee of equal thread usage. JAX was 0.12.2 and Mctx 0.0.71.

On the first T4 shape the larger Rust first call costs about 3.24 seconds extra. With a 16.29 ms warm saving it takes about 200 calls to break even if both medians persist. This estimate omits process startup and cache changes. The logs do not contain per-shape memory peaks. For a **separate** 1,024-root, 32-visit search, [measured host peaks](../alpha/evidence.md#warm-measurements) were 281 / 850 MiB with sampled device residency 114 / 248 MiB. Do not extrapolate these numbers to longer trees. [Other models and precisions](planners.md) include decisions that differ.

## Q Inference and Learning

The earlier [five input archives](../../crates/bench/compare/python/engines/inputs.sha256) contain a single Lake, Cliff, and Inventory workload each for the applicable rows. All use seed 41, batch size 64, 64 hidden units, 64 updates, a target refresh every eight steps, learner discount 0.95, and rate 0.004. Double DQN is used except in the DQN row. One CPU worker or two T4 host workers were requested. Inference runs first. The JAX CPU worker uses inline dispatch. The GPU run leaves dispatch on auto. Only step mode packs live successors. These earlier records omit full parameter comparisons and ran with repeat checks disabled. A fit is a complete training sequence. Step mode also returns results at the individual update boundary.

Each time ratio is the median across the three tasks of the median of 12 paired block ratios. A block has 21 calls, with the 20th ranked value for p95. Lower than one favors Rust. Setup plus the first inference, first training sequence, and peak host RSS are task medians for each arm separately. The first training sequence follows inference and excludes setup. Timers cover the worker operations. Import, installation, problem construction, and independent scoring lie outside them.

| Device and Worker | Fit or Step Sequence P50 / P95 Ratios | Inference P50 / P95 Ratios | Ready (`ms`), Rust / JAX | First Train (`ms`), Rust / JAX | Peak MiB, Rust / JAX |
|---|---:|---:|---:|---:|---:|
| Milan Burn fit | 1.537 / 1.254 | 0.252 / 0.164 | 7.77 / 152 | 6.07 / 1400 | 11.6 / 404 |
| Milan Burn DQN fit | 1.728 / 1.531 | 0.271 / 0.225 | 7.00 / 147 | 5.14 / 1315 | 11.7 / 402 |
| Milan schedule fit | 0.592 / 0.500 | 0.209 / 0.155 | 4.75 / 148 | 1.92 / 1280 | 11.1 / 404 |
| Milan Burn step | 0.372 / 0.367 | 0.170 / 0.213 | 6.06 / 177 | 8.45 / 3349 | 11.7 / 410 |
| Milan schedule step | 0.124 / 0.113 | 0.228 / 0.174 | 5.26 / 165 | 2.42 / 2824 | 11.1 / 410 |
| T4 Burn fit | 8.904 / 9.128 | 0.191 / 0.191 | 1299 / 842 | 1198 / 1011 | 343 / 3933 |
| T4 stock graph fit | 2.245 / 2.104 | 0.204 / 0.190 | 1728 / 776 | 28.29 / 967 | 342 / 3931 |

**One strict score check failed in each row.** Across inference and training per row the retained records contain 192 losses, 494 legal scores, and 122 decisions. Maximum absolute differences were 3.815 × 10⁻⁶ for losses and 3.338 × 10⁻⁵ for Q. All greedy decisions and reported mean and start returns agreed. The largest absolute error and the strict failure need not occur at the same score. Inventory training row 7, slot 2, zero based, differed by 1.026 × 10⁻⁵ to 1.039 × 10⁻⁵. This exceeds `5e-6 + 5e-5 * abs(JAX)` at that score. The earlier checks sampled only a prefix of long trajectories. The [diagnosis](../../crates/bench/compare/training/turing/study/validation.md) isolated the bias correction in Adam. Changing the reference to matched integer powers reduced that case to 8.94 × 10⁻⁸. Matching the two single-precision calculations can also mask a common error. Against [nominal double-precision Adam](../../crates/bench/compare/training/turing/reference.py) on that input, native JAX had a maximum Q gap of 8.07 × 10⁻⁷. Rust and matched JAX each had a gap of 2.28 × 10⁻⁵. The [optional wider correction](../../crates/bench/compare/training/turing/study/accuracy_results.md) addresses a different question about arithmetic accuracy.

## Confirmed Fixed Replay on T4

For the same 64-step shape, measure the [Lt graph](../../crates/bench/compare/training/turing/README.md) with `--engine graph --inference graph` and the listed features. The [registered comparison](../../crates/bench/compare/training/turing/study/confirmation.md) selected a matching JAX scan with unroll eight from four complete alternatives in validation. Training runs first. The input replay is ready before timing, the Rust graph captures during setup, and compilation can fall in JAX's first measured fit. The warm fit includes the 64 updates and loss reads. Collection, evaluation, and weight export are separate.

| Session | Warm (`ms`), Lt / JAX | Median Ratio and Interval | P95 Ratio and Interval | Setup + First Fit (Seconds), Lt / JAX | Host peak MiB, Lt / JAX | Median sampled GPU MiB, Lt / JAX |
|---|---:|---:|---:|---:|---:|---:|
| A | 3.527 / 4.196 | 0.877 [0.824, 0.881] | 0.867 [0.793, 0.875] | 1.047 / 4.915 | 1240 / 4022 | unavailable |
| C | 3.541 / 4.248 | 0.869 [0.867, 0.870] | 0.844 [0.835, 0.850] | 0.953 / 5.249 | 364 / 1090 | 154 / 376 |
| C repeated with CUDA 12 filenames | 3.539 / 4.336 | 0.853 [0.850, 0.856] | 0.828 [0.826, 0.833] | 0.957 / 5.273 | 401 / 1090 | 154 / 376 |

Each confirmation used 12 seeds with both process orders on all three tasks, 41 timed calls per block after warmup. Warm times are the medians of the 72 block medians for each worker. Setup plus first fit and memory are medians across the corresponding starts. The ratios use geometric means of the six matched comparisons per seed, then the median and ranks 2 and 11 of the twelve seed results. Serial correlation or common device conditions can weaken interval coverage. Relative to the stock Rust graph the Lt median ratios were 0.35525 and 0.35587. These are direct comparisons. Combining them with the earlier inference-first study would mix seeds, software, and preparation costs.

Session B ended without a complete panel. The [replacement session C](../../crates/bench/compare/training/turing/study/recovery.md) ran on a different service and host from A. C used one of two visible T4s with four virtual CPUs and 30 GiB of host memory. The driver changed from `620.70.10` to `580.178.04`. In C the two workers loaded different CUDA library major versions. The [library check](../../crates/bench/compare/training/turing/libraries.md) repeated C with the same inputs and matching major filenames on the C driver. This adds a diagnostic, with no new independent seeds. Sampled residency can miss the peak. The large differences in host RSS across sessions preclude a general memory multiplier. All complete numerical gates passed against the matched integer powers (`--jax-powi`) on the two panels and diagnostic. Maximum absolute differences were 3.815 × 10⁻⁶ for losses, 1.431 × 10⁻⁶ for Q, and 2.682 × 10⁻⁷ for parameters. Actions and returns agreed. This establishes a conditional choice for this repeated workload. At shape 128 × 63 × 95 an earlier epilogue implementation lost to JAX. Changing the projection or shape warrants a fresh comparison. An already warm JAX service pays no new compilation cost. For each matched pair, divide (Lt setup + first fit − one warm Lt fit) by (one warm JAX fit − one warm Lt fit) and round up. This counts the first Lt fit once. Every pair saved warm time. Of the 72 estimates per panel, A had a median of 1,753 fits (range 541 to 4,624) and C a median of 1,488.5 (1,185 to 6,666).

[Sharing fixed target projections](../../crates/bench/compare/training/targets/README.md) preserved all recorded output bits in a further comparison on the two measured builds and reduced T4 warm times. It increased first-fit time, and the second HW4 panel missed its median gate. This remains a separate experiment.

## Why Keep the JAX Path Explicit

A compiled [JAX transition](../design/accelerator.md) can use arbitrary nested state, masked actions, random keys, chance afterstates, and JAX operators throughout the search. The Rust extension supplies specific device models, finite tables, and CPU callbacks. Transferring a changing model to a table or batching callbacks changes what is measured. On [HW6](host.md#timing-and-choices), JAX took 144.37 ms versus 362.17 ms for Rust host trees with the same neural evaluator at packet size one. All 256 actions and visits agreed. Increasing the Rust packet to four took 172.35 ms versus 149.73 ms in the new JAX run, and changed 29 choices. Preserving an executable reference also makes disagreements in rounding and training visible.

## Recheck

* Run `scripts/check/learning` for the regular Rust checks. With the extension installed run `scripts/check/learning bindings`. In the [optional reference environment](../../research/jax/README.md), `scripts/check/learning jax` checks CPU precision modes and compares against a Rust oracle. These checks do not read timing archives.
* Use the two public groups below to check the tables, including the earlier accuracy exception. With the original five archives available, `python3 -BS crates/bench/compare/python/engines/replay.py DIRECTORY` also verifies the full archive digests.
* The [T4 reproduction steps](../../crates/bench/compare/training/turing/study/graph.md) distinguish audit, worker rebuild, and new measurements. The [planner](planners.md) and [Q](burn.md) guides describe fresh comparisons. Use the [hardware descriptions](../../crates/bench/measurements/hardware.md) and record CPU visibility, device libraries, precision, data movement, and first operation before comparing a rerun.

Fetch only these groups. The review uses CPU and NumPy. It checks the recorded starts, results, and paired timings without training. The public subsets omit private launch settings and logs. They cannot establish full archive identity, build times, or process exit status. The reviewer checks published digests for A, C, and the diagnostic. It reconstructs the assignments from records. This cannot verify that a secret key generated the schedule. The original A key was lost.

```sh
python3 -EsB scripts/data fetch --group engines --group training-turing
python3 -BS scripts/measurements.py run --group engines --group training-turing -- \
    python3 -BS crates/bench/compare/published.py engines training-turing
```
