# Share One Online Projection Across Two Decisions

In a Double DQN update, one online network scores the training states and chooses actions at successor states. Two calls use the same parameters. Their derivatives differ. **Only the training rows should contribute to the gradient.** The [compiled JAX scan](adjoints.md#inspect-the-compiled-fit) combined some matrix products that Burn had scheduled separately.

The [fixed replay](../../../../crates/burn/bench/q_control/graph.rs) can prepare one matrix of current and live successor states before recording. The [projection](../../../../crates/burn/src/_network/dense/project.rs) evaluates both sets of rows together. The training prefix keeps its input, activation, and gradient. The remaining rows feed the [same root readout](../../../../crates/burn/bench/q_control/joint.rs) as an independent call, with no gradient path. This matters for inputs that contain NaN or infinity. Multiplying an unused activation by a zero derivative can still return NaN.

The optimization requires `profile-graph`, `cube-lt` and eager CUDA. Independent calls still handle online learning, unsupported layouts and rules that need no online successor scores. A fresh model and its target can have equal values without sharing a recorded projection. Only a refresh inside the fit permits direct reuse on the following update. The actual target decides whether to use the prepared rows.

## Count the Work and the Copies

For the tested Double DQN fits, let S count steps and L count steps with live successors. Each step has two training projections and three backward products. Each live step adds two target products. The [trace check](../../../../crates/bench/compare/training/control_profile_checks.py) expects `5S + 2L` products per fit. Three 128-step fits with at least one live row per step now need 2,688 launches for these products, down from 3,366. This matches the count in the two wide JAX traces. The two implementations still use different matrix shapes.

The first version used ordinary slices. A second version kept an aligned view of the start of a packed matrix. In [paired runs](../../../../crates/bench/measurements/samples.md) (`../ab.csv`), `joined-combo-wide` took 0.897, 0.896 and 0.958 times the prior median on lake, cliff, and inventory. On one row, `joined-combo-one` took 1.010, 1.025 and 1.087 times the prior median. All three one-row regressions survived Holm correction. Inventory also regressed at P95. These runs used the clock checks, replay protocol, and process counts described below.

A storage assertion failed on a 3 × 3 CUDA matrix. Each row had three visible floats and a fourth slot for padding. A view based on logical length missed the fast path. The revised view checks the physical extent against the row stride. Only complete rows qualify. Trimming the end keeps the allocation, start address, and strides. The suffix still uses Burn's slice operation. Tests exercise nested views, retained aliases, transposed inputs, errors in either input, and infinite successor scores.

The [separate dependency probes](../../../../crates/bench/compare/cubecl/prefix.md) found that a delayed read can observe a later in-place write even with Burn's original aligned views. The recorded fit reads its outputs before the next launch. Neither experimental dependency patch enters these timings.

| [HW5](../../../../crates/bench/measurements/hardware.md) Trace | Fits × Steps | Kernel Counts | GPU Busy Time in ms |
| --- | ---: | ---: | ---: |
| Lake 63 × 95 | 3 × 128 | 8,316 / 7,638 | 29.87 / 26.53 |
| Cliff 63 × 95 | 3 × 128 | 8,316 / 7,638 | 31.73 / 27.89 |
| Lake 17 × 31 | 11 × 35 | 7,623 / 7,282 | 19.61 / 18.07 |
| Inventory 1 × 7 | 11 × 35 | 6,083 / 5,742 | 11.67 / 11.17 |

Each entry gives the previous and revised values in that order. Compare `combo` and `pitched` in the [traces](../../../../crates/bench/measurements/samples.md) (`../traces.csv`). The one-row fit went from 1,364 slice copies in `joined-one` to 341 in `pitched-one`. The remaining copies read successor rows. GPU busy time measures the union of kernel intervals under profiling. Separate timing runs measure end-to-end latency.

### Check the Revised View Against the Earlier Burn Build

The [paired comparisons](../../../../crates/bench/measurements/samples.md) (`../ab.csv`) `verified-combo-wide` and `verified-combo-one` compare the revised fit including parameter checks (`6799d3b408be`) to the [earlier grouped build](adjoints.md#repeat-the-comparison-after-both-gradient-changes) (`9704ada59251`). Use the protocol below with `--reference` pointing to the earlier executable. All 66 clock checks passed. Each entry divides the revised time by the earlier time.

| Run | Lake Median / P95 | Cliff Median / P95 | Inventory Median / P95 |
| --- | ---: | ---: | ---: |
| Wide | 0.894 / 0.896 | 0.880 / 0.880 | 0.904 / 0.903 |
| One row | 0.969 / 0.961 | 0.942 / 0.953 | 0.962 / 0.948 |

The one-row losses and scores differed by at most 0.00000012. Wide training produced identical weights, Q values, and losses. The revised fit reversed the one-row slowdown in all three tasks. Inference uses a separate path. Its median ratios ranged from 1.006 to 1.037 and no one-sided regression passed the Holm check.

## Repeat the Pairing with JAX

The [timing data](../../../../crates/bench/measurements/samples.md) (`../control.csv`) use the [fixed fit protocol](adam.md#repeat-the-protocol) on HW5 with two logical CPUs per worker, JAX 0.12.2 and seed 41. Both workers keep the replay on the device, run all updates in one call and return all losses. A fit starts with the same weights and empty moments. Both workers finish the transfer before stopping the clock. Process order varies by block. Use `--order-seed 76210`, `--max-clock-spread 0.05` and `--gate`. All 66 pairs passed the clock check. The table gives paired Rust / JAX latency ratios and the two absolute rates and memory readings. Lower latency ratios favor Rust. RSS is the peak for the worker. GPU memory is a resident sample.

| Run | Task | Median | P95 | Transitions per Second | RSS (MiB) | GPU (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `pitch-jax-wide` | Lake | 0.909 | 0.879 | 972,144 / 885,769 | 374 / 785 | 156 / 376 |
| | Cliff | 0.968 | 0.920 | 884,410 / 855,637 | 370 / 793 | 164 / 380 |
| | Inventory | 0.900 | 0.874 | 935,264 / 842,510 | 374 / 786 | 156 / 376 |
| `pitch-jax-one` | Lake | 0.637 | 0.616 | 35,218 / 22,466 | 348 / 772 | 142 / 376 |
| | Cliff | 0.636 | 0.617 | 32,946 / 21,012 | 360 / 769 | 142 / 376 |
| | Inventory | 0.784 | 0.734 | 32,871 / 25,911 | 348 / 769 | 142 / 376 |

Wide uses 10 fresh process pairs per task, 128 updates, 63 rows, and 95 hidden units. One uses 12 pairs, 35 updates, one row, and seven hidden units. Both refresh the target every eight updates. Warm inference median ratios ranged from 0.084 to 0.089 on a small resident query. The largest absolute Q gap at seed 41 was below 0.000058. Mean and start returns matched on all six fits.

The timing gate checks for regressions. Passing it does not establish a significant speedup. Compilation and capture occur at different points. For example, on wide lake, worker setup took 1,249 ms in Rust and 539 ms in JAX. The first training calls took 8.3 ms and 1,589 ms respectively. Include both costs when estimating time to the first result. These measurements apply to repeated, fixed fits on this device.

### Change the Process Order and Include the Adam Checks

A second set of 66 fresh pairs used `--order-seed 76211` with the [checked build](safety.md) (`6799d3b408be`). It used 29 timed fits per wide worker after 1,400 ms of warmup and 79 per one-row worker after 1,300 ms. Every pair passed the same clock test. These fits start from new optimizer state and do not load checkpoints.

| Run | Lake Median / P95 | Cliff Median / P95 | Inventory Median / P95 |
| --- | ---: | ---: | ---: |
| `check-jax-wide` | 0.913 / 0.906 | 0.970 / 0.952 | 0.905 / 0.894 |
| `check-jax-one` | 0.638 / 0.612 | 0.649 / 0.627 | 0.786 / 0.750 |

All six pairs of final policies agreed at every evaluated state. The largest absolute weight gap stayed below 0.00000427. The [measurements](../../../../crates/bench/measurements/samples.md) (`../control.csv`) include both throughput and memory. The new order tests sensitivity to timing conditions. The learning seed stayed fixed.

## Compare Decisions as Well as Scores

The [action probe](ties.md) compares a shared projection with separate calls. On 400 combinations of inputs, random output weights and identical columns kept the same greedy actions. When we perturbed matching columns by one or four floating-point steps, 160 of 10,180 successor comparisons changed the selected action. Even a tiny online score difference can select very different frozen target values. The recorded fit is a benchmark option. Ordinary training keeps the original matrix shapes. The probe leaves the root tie rule intact.

We then repeated the [30-policy check](adjoints.md#check-thirty-policies-across-three-tasks) on three tasks and seeds 76200 through 76209. The [records](../../../../crates/bench/measurements/index.md#burn-precision) use build `6799d3b408be` with [Adam checks](safety.md). The four `verified` traces have the same launch counts as `pitched`, and busy times differ by less than 0.04 ms per trace. The quality runs use the same weights and replay with two ways of computing the powers in the JAX reference.

| Run | JAX Powers | Maximum Q Gap | Maximum Loss Gap | Maximum Weight Gap | Changed Actions |
| --- | --- | ---: | ---: | ---: | ---: |
| `verified-quality` | Native | 0.009993 | 0.000493 | 0.035201 | 0 |
| `verified-powi` | Integer | 0.000003815 | 0.000004769 | 0.000000626 | 0 |

Upper bounds round up. The largest native weight difference occurred on inventory seed 76203. With matching powers, the weight gap for that fit fell to 0.000000179. All 30 policies agreed on start and mean return under both references. Each worker repeated its losses and Q scores exactly within the run. These checks cover 128 steps. They cannot exclude later policy drift or changes in other environments.
