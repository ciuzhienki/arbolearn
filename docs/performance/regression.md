# Regression Checks for Planning and Returns

Use the [Rust runtime check](../../scripts/check/learning) to audit dependencies. The native core, device runtime, and Burn learners can all be built and tested with Cargo. The optional Python drivers share [timing statistics](#how-the-gate-decides) but use different sampling units.

* The [planning and returns driver](../../crates/device/bench/regression.py) measures complete calls with host results. Each implementation keeps one worker alive for all blocks of a case.
* The [training and inference driver](regression/pairs.md) compares Burn with JAX or a second Rust executable. Its timing gate starts fresh workers for every pair.

The [root policy study](regression/retained/README.md) compares visit counts and both directions of KL improvement on the same discrete and sampled branches. It includes the cases where the new readout increased latency for policies that pay a KL cost.

[Sweep overhead](regression/sweeps/README.md) measures the impact of sharing the readout loop on callers that always request all observations or use the original visit rule. It includes two compiler layouts, full report comparisons, and the remaining slowdown on a cheap terminal reward.

## Reproduce

Use a release build of the [native extension](../design/device.md#call-rust-from-python) in a Python 3.12 or newer environment with NumPy. Install JAX for the desired device and expose [the independent reference](../../research/jax/arbolearn_jax) on `PYTHONPATH`. Run from the repository root.

```sh
scripts/check/learning runtime
mkdir -p target
export PYTHONPATH="research/jax${PYTHONPATH:+:$PYTHONPATH}"
python3 crates/device/bench/regression.py --blocks 16 --repeat 57 --gate \
  --json target/paired-cpu.json
```

For CUDA, build the extension with `cuda` and add `--cuda 0`. Give the run a different JSON path. A missing requested backend is an error. GPU workers wait for all requested results on the host. The comparison sets `XLA_PYTHON_CLIENT_PREALLOCATE=false` unless overridden. Both workers remain alive during timing.

On Linux the CPU run inherits the first allowed core by default. Use `taskset` to choose that set in advance. With `--workers N` the two engines get the same N cores. The driver sets BLAS and OpenMP to one thread and records the affinity mask and thread settings. Rust uses its parallel APIs where available. A prepared return buffer or a single dependent trajectory may still run serially. Pinning does not reserve cores against unrelated jobs.

### Compare Rust Revisions

`--native-only` times Rust alone and checks the result against a separate NumPy calculation. For the affine model this checks the transition formulas through the Rust search driver. Use JAX to compare independent tree implementations.

Save a previous build in a separate import directory. For example, run the first command before switching revisions and installing the new wheel in the active environment. A live control alternates calls to both builds on the same hardware. Each worker imports one extension and records its binary digest. The driver checks both sets of results.

Use an empty directory for the saved build. `--against-native` accepts either an installed `arbolearn_native` package or an older `mcts_native` package. Keep each installation in its own directory so the control worker can select a single package.

```sh
python3 -m pip install --target target/previous --no-deps ./crates/device/python
python3 crates/device/bench/regression.py --native-only --against-native target/previous \
  --blocks 20 --repeat 77 --gate --json target/revisions.json
```

When comparing two native builds, `control_identical` checks each returned field directly after both timing workers have exited. It compares data types, shapes, and bytes in logical row order, including the sign of zero. Two builds can have equal maximum error against the reference while differing from each other. These direct comparisons are diagnostic. The usual accuracy tolerances still apply.

For a historical check, use `--baseline target/paired-cpu.json` on the same machine with the same input seed, timing options, resource settings, and NumPy version. Write to a fresh path. A subset of the original cases can be selected. The comparison checks the metadata, including the explicit device selection (`"cuda": null` for CPU). Each live and saved block must contain the requested number of positive integer durations in nanoseconds. The driver pairs blocks by position. Clock drift or a change in background traffic between runs can look like a regression. Confirm such a result by interleaving the actual builds.

For each selected case, the reader checks any recorded `max_abs_error` and `control_error` tables against the same output fields and limits as a live comparison. It rejects partial tables, negative or non-finite errors and mismatched actions or visits. Older timing-only records remain usable for latency comparisons. They provide no evidence of numerical agreement.

## Workloads and Measurement Boundaries

The [CPU search controls](regression/cpu-search.md) compare UCT, PUCT and tracking on AArch64 and x86-64, including regressions outside the branch under study.

The [affine search comparison](regression/affine.md) varies root count, visit budget and input order on two CPU architectures. The [root benchmarks](regression/roots.md) isolate selection, action probabilities and table updates from the rest of a search.

The [workloads](../../crates/device/bench/_regression/workloads.py) cover a single legal decision, an irregular Double DQN batch, two-critic masked policies, short and broad action and state traces, and complete searches on a continuous affine model. Use `--case` to run any subset.

| Work | Timed Inputs | Host Result and Throughput Unit |
|---|---|---|
| `one`, `double`, `double-batch` | Scores, legal mask, and optional independent critic | Selected values, roots/s |
| `masked`, `batch`, `resident` | Same fields, prepared once for `resident` | Boltzmann probabilities and values, roots/s |
| `tree-backup`, `retrace`, `actions` | Time-major transitions. `actions` freezes inputs and clipped coefficients | All action returns, steps/s |
| `trajectory`, `segments`, `rollouts`, `scan` | One GAE stream or clipped V-trace lanes with independent resets. `scan` prepares both engines once | All advantages or state returns, steps/s |
| `single-tree`, `forest`, `parallel` | Initial states and the same affine weights prepared once | Actions, visits, values, improved policies and branch Q, visits/s |

The two trace orders are separate comparisons. Serial JAX uses a reverse scan. Parallel JAX composes the same affine edges with an associative scan. Both receive the same inputs as Rust. The prepared state reference can cache the TD errors at the benchmark discount. The Rust `TraceBatch` also retains enough information to change gamma between calls. Fresh rows pay for preparation on every invocation. Both orders include host result transfer. `--scan-order serial` or `--scan-order parallel` restricts the comparison.

A fresh [worker](../../crates/device/bench/_isolated.py) owns each case and implementation. Setup and first call are reported separately. The worker copies the first result after stopping the timer so that later calls can safely reuse output buffers. Each warmup and timed call must reproduce that snapshot's shapes, data types, and values exactly. Checking and sending results to the parent happen outside the timer. After warmup the driver balances execution order across blocks. Across implementations, every binary64 output must be finite and agree within `2e-12` absolute error. Actions and visits must agree exactly.

The JSON retains raw nanoseconds. The reported median and nearest-rank P95 use all timed calls. Throughput divides the number of roots, steps, or visits by median time. Host memory is the process high-water mark in MiB, including imports, compilation, and result checks. Linux uses `VmHWM`. The fallback uses `ru_maxrss`. The GPU figure is a per-process `nvidia-smi` reading after synchronization, which can be unavailable on a container host. It measures retained device memory at that instant. A temporary allocation may have been larger.

## How the Gate Decides

### Pooled Calls and Paired Blocks

The [timing code](../../crates/device/bench/_regression/paired.py) answers two questions. What latency did a call encounter across the run? How consistently did Rust take longer than its control?

| JSON Fields | Calculation |
|---|---|
| `median_us`, `p95_us` | Pool every measured call for one implementation. P95 is the observation at rank `ceil(0.95 × count)` in ascending order. |
| `pooled_p95` | Keep the cutoff in nanoseconds. Count ties in `equal_by_block` and strictly larger values in `above_by_block`. |
| `paired` or `previous` | For each block pair, divide the Rust median by the control median. Repeat with each block's own P95. Each metric retains its `ratios` and their `median_ratio`. |

A single slow worker can dominate the pooled tail. In a [test case](../../crates/bench/compare/tests/test_regression.py), nine Rust blocks contain twenty calls each at 9 nanoseconds. One block contains nine calls at 9 nanoseconds, three at 13, and eight at 14. The control always takes 10 nanoseconds. The pooled P95 is 13 nanoseconds against 10, yet the median paired P95 ratio is 0.9. Inspect both summaries and retain all blocks.

### Tests and Intervals

Each pair contributes one sign per metric. The one-sided sign test counts ratios strictly above one. Ties stay in the denominator. Holm adjusts the resulting `p` values across the family. The driver sets `regression` when `holm_p` is at most 0.05. The planning driver includes every selected workload, both metrics, and each timed control. It reports the adjustment even without `--gate`. With `--gate`, a regression returns status 1 after writing the requested JSON. Accuracy and output contract failures stop the run.

Two-sided sign intervals estimate the **median ratio**. The individual 95% `interval` sets `slower` to true when its lower bound exceeds one. For simultaneous 95% coverage, `family_interval` uses Bonferroni, allocating `0.05 / (2 × family_size)` to each tail. Either interval can be `null` if even the sample extremes give insufficient coverage. Use `regression` for the Holm decision. With eight pairs and twelve tests, eight slowdowns give `p = 1/256`, enough for Holm's first step, while the two-sided family interval is unavailable.

These guarantees assume independent pairs within each series and a common median for the interval. Persistent workers, thermal drift, and background jobs can correlate adjacent blocks. Choose the comparison family, block count, and call count before measuring. The gate requires at least 20 calls per block and enough pairs for a unanimous slowdown to reach Holm's first threshold. More calls refine each block's P95. More independent pairs improve the resolution of the sign test.

**A non-rejection does not establish equivalence.** If the application tolerates a 5% slowdown in a given metric, compare the upper family bound with 1.05. If the bound is missing or too wide, report the uncertainty and repeat independently. See [training](training.md), [search budget effects](budget.md) and the [full root-rule matrix](target-runs.md) for changes in policy quality.

## Reference Run on 2026-12-25

The [69 comparisons](../../crates/bench/measurements/samples.md) (`regression/2026-12-25.csv`) use JAX 0.12.2, float64, 16 paired blocks of 57 calls and one logical host core per worker. Both engines return complete host results. [HW5](../../crates/bench/measurements/hardware.md) and x86-64 runs used the same VM in succession. The AArch64 run used a different machine. Treat each platform as a separate comparison family. These measurements precede caching the standard deviation during descent. They include the return correction near a matching successor estimate. The Arm run includes a later NEON scheduling change.

| Platform | Paired Median Ratios | Paired P95 Ratios | Rust peak RSS in MiB | JAX peak RSS in MiB | Max Absolute Error |
|---|---:|---:|---:|---:|---:|
| AArch64 | 0.058 to 0.689 | 0.053 to 0.678 | 40.4 to 55.9 | 217.8 to 402.5 | 1.78e-15 |
| x86-64 | 0.066 to 1.279 | 0.091 to 1.198 | 65.9 to 80.6 | 492.0 to 677.9 | 1.78e-15 |
| HW5 | 0.071 to 0.875 | 0.074 to 0.789 | 203.2 to 281.1 | 701.9 to 850.0 | 2.66e-15 |

Ranges span workloads. Each CSV row gives the throughput unit, all-call times, process memory and paired ratios with their sign intervals. HW5 resident memory sample varied from 104 to 118 MiB for Rust and 106 to 248 MiB for JAX. A single root used 110 and 106 MiB respectively. These readings cannot establish the peak during compilation, search, or transfer.

Only `parallel` on x86-64 crossed the slowdown threshold. This case searches 1,024 distinct continuous states with 32 visits each on **one** worker. The median ratio was 1.279 [1.244, 1.517] and the P95 ratio was 1.198 [1.147, 1.494]. Two other x86-64 median ratios slightly exceeded one. The intervals included one for both the prepared action scan versus serial JAX and the 65-root forest. Timings can change across hosts and runs. Recheck the same cases after a kernel change.
