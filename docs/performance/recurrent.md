# From Python Predictions to Rust Search

Start with [a callback](../design/device.md#expand-python-states-on-demand) when a simulator is available in Python. Measure how many predictions it repeats. If each state and action always give the same transition, a key lets all roots in a call share that result. If the entire model fits in a table, Rust can do every expansion without a callback. For continuous states, compare a compiled recurrent model with the original function.

## What the Timers Include

The callback and affine experiments use JAX 0.12.1 in double precision and a release build of the Rust extension. Each experiment ran in a container with four logical CPUs, then in a separate container with [HW6](../../crates/bench/measurements/hardware.md). Host processors and load vary between containers. Compare columns within a row. Each shape gets a first call followed by seven timed calls in rotating order. Tables give warm medians in milliseconds for 128 visits per root. The scripts also test budgets of 8 and 32.

Each call starts with the model ready, runs a fresh search, and returns all six fields to the host. Python supplies Rust with the indices of the starting states. JAX already has the initial predictions on its device. The [timing code](../../crates/device/bench/_timing.py) checks the action and every visit count exactly, and the other four fields to absolute tolerance `1e-12` on every call. The scripts print the total time to build all Rust models in a case separately. A worker count is a limit. Small jobs can run on the caller.

## Repeated Discrete States

In [take-away](../../crates/device/bench/recurrent.py) two players remove one or two stones. Rows cycle through eight starting positions with 8 to 15 stones. This is a favorable case for sharing predictions.

- **Callback** passes Python objects for each requested edge. **Arrays** uses a vectorized NumPy function on a batch of states. Both expand without a key.
- **Cached** uses the Python rules with a key for the stone count and player. A cache hit reuses the transition. Visits, values and allocation still belong to each tree.
- **Table** and **CUDA** use the same precomputed graph on CPU and GPU respectively. JAX evaluates the dynamics in compiled code.

| Container | Roots | JAX | Callback | Arrays | Cached | Cached / 4 | Table | Table / 4 | CUDA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CPU | 1 | 0.668 | 0.360 | 3.673 | 0.274 | 0.244 | 0.064 | 0.057 | n/a |
| CPU | 128 | 8.982 | 52.735 | 13.344 | 5.375 | 5.301 | 3.913 | 1.658 | n/a |
| CPU | 512 | 35.697 | 329.024 | 36.124 | 21.781 | 22.602 | 16.805 | 5.348 | n/a |
| CPU | 2,048 | 330.769 | 1,680.728 | 116.001 | 91.245 | 64.130 | 64.913 | 17.028 | n/a |
| HW6 | 1 | 38.990 | 0.512 | 3.687 | 0.351 | 0.311 | 0.081 | 0.074 | 2.937 |
| HW6 | 128 | 55.791 | 67.596 | 18.504 | 7.191 | 7.168 | 5.263 | 1.614 | 4.434 |
| HW6 | 512 | 56.294 | 444.193 | 59.515 | 33.122 | 18.035 | 20.883 | 5.827 | 4.691 |
| HW6 | 2,048 | 57.971 | 3,073.460 | 260.571 | 193.274 | 86.600 | 85.673 | 21.625 | 5.268 |

On HW6 at 2,048 roots, JAX beats even the four-worker cached callback. It runs the model and search together on the GPU. The CPU callback has to form and consume requests at the Python boundary. A table changes this result because the model fits on the search device. When a transition depends on a fresh random draw or on the visit index, a state key alone would change the problem.

A second CPU run added nested states to the callback. The same game used a tuple of 32-bit stone counts and 8-bit player indices. It also converted masked logits to prior weights for each prediction. At 2,048 roots and 128 visits the nested version took 147.166 ms, compared with 111.637 ms for one array and 355.532 ms for JAX. At 128 roots it took 20.582 ms, compared with 13.046 ms and 9.927 ms. All six output fields agreed. Grouping a small number of requests into several arrays and computing the weights in NumPy adds work even when the underlying rules are cheap.

In a separate paired CPU comparison, [partitioning the trees](../../crates/device/src/kernel/model/batch.rs) into blocks of 32 reduced the single-worker median at 512 roots from 46.85 to 37.83 ms for arrays and from 33.52 to 26.46 ms with a cache. Adding three more workers gave 56.47 and 20.02 ms respectively. Only the numeric tree work can run in parallel. The Python callback still runs on the calling thread.

### Enumerate Once

A follow-up run used [`Recurrent.materialize`](../design/device.md#enumerate-a-finite-callback) on the same Python rules. The state limit was 32. Times are in milliseconds. Each search started from 2,048 roots with 128 visits each. Actions and visits matched exactly and the other four fields agreed within `1e-12`. Both table columns use four workers on CPU and the GPU on HW6. The cached callback uses up to four CPU workers in either container.

| Container | Enumerate Once | Search Enumerated Table | Search Hand-Built Table | Cached Callback | JAX |
|---|---:|---:|---:|---:|---:|
| CPU | 0.605 | 17.425 | 16.982 | 64.301 | 360.457 |
| HW6 | 0.624 | 5.269 | 5.098 | 77.823 | 55.114 |

Enumeration is one measurement with the runtime already initialized. The other columns show warm medians. In this run the first search on the enumerated GPU table took 6.065 ms. The small gap between the two table versions measures run variation with the same search kernel. If the model changes every call, count the cost of building and transferring the table each time. If only a few states are reachable within budget, live expansion can save most of that work.

### Check Repeated Roots on One Arm Core

On [HW1](../../crates/bench/measurements/hardware.md) with JAX 0.12.2 and a release extension, set `JAX_PLATFORMS=cpu`. Give both implementations the same CPU affinity and a single worker.

```sh
export PYTHONPATH=research/jax:crates/device/python/python:examples/accelerator
taskset -c 2 python3 crates/device/bench/recurrent.py --workers 1 --repeat 107 \
    --batch 1 16 128 512 2048 --budget 8 32 128 \
    --require-no-slower cached table materialized
```

[Repeated roots](../design/device.md) with identical deterministic inputs can use a single visit loop per initial state. Here there are at most eight distinct starts. The table, enumerated table and cached callback passed both timing checks at all 15 shapes after this change. Selected warm medians and p95s are in milliseconds. The setup of each model, including discovery for the enumerated table, is outside the timing.

| Roots | Visits | JAX | Cached | Table | Enumerated |
|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 0.277 / 0.305 | 0.093 / 0.116 | 0.027 / 0.042 | 0.037 / 0.040 |
| 512 | 8 | 1.315 / 1.386 | 0.359 / 0.405 | 0.140 / 0.162 | 0.145 / 0.169 |
| 512 | 32 | 7.279 / 7.402 | 0.503 / 0.583 | 0.188 / 0.210 | 0.193 / 0.214 |
| 2048 | 128 | 293.796 / 304.161 | 1.186 / 1.324 | 0.762 / 0.871 | 0.817 / 0.869 |

Before coalescing, a 17-repeat run passed 10 of 15 cases with caching and 14 with each table. With 223 repeats at 512 × 8 the cached call took 1.526 / 1.581 ms against 1.374 / 1.493 for JAX. It expanded each distinct edge once but still computed the same path for many rows. The [cross-block test](../../crates/device/tests/callback/repeated.rs) checks the entire request sequence against a separate tree per row.

The result depends on repeated inputs. With no key the caller can use its own simulation stream per visit. In the initial sweep, Python objects, NumPy arrays, and nested arrays passed only 3, 1, and 1 of 15 cases, respectively. These paths keep an independent search for every row. For compiled rules with an independent tree per row see [native recurrent search](standard.md).

## Distinct Continuous States

The [second model](../../crates/device/bench/affine.py) starts each root at a distinct point `(x, 1)` with `-1 < x < 1`. For sign `s` equal to −1 or +1 it predicts

```text
next state = ((x + s) / 2, t / 2)
reward     = -s * x
discount   = 0.875
logits     = (x / 4, -x / 4)
value      = t / 4
```

The sign of the new coordinate recovers the last action. The second coordinate gives the depth. Inverting all the moves recovers the root. Dyadic starting points keep this exact through depth 24. Different paths cannot share expansions, so caching cannot account for the difference.

JAX and the Rust [affine model](../design/device.md#fit-affine-dynamics) use the same matrices. **Formula** lets JAX evaluate the individual expressions without indexing a matrix. **Arrays** runs the matrices in NumPy for the Rust callback. The final three columns use the Rust recurrent engine.

| Container | Roots | JAX | Formula | Arrays | CPU | CPU / 4 | CUDA |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU | 1 | 0.524 | 0.513 | 4.502 | 0.102 | 0.094 | n/a |
| CPU | 128 | 17.773 | 18.014 | 17.758 | 9.629 | 2.863 | n/a |
| CPU | 512 | 69.303 | 70.577 | 56.933 | 39.162 | 11.163 | n/a |
| CPU | 2,048 | 858.264 | 816.585 | 205.453 | 153.484 | 40.566 | n/a |
| HW6 | 1 | 109.405 | 107.620 | 6.442 | 0.235 | 0.215 | 6.826 |
| HW6 | 128 | 150.232 | 150.021 | 36.752 | 20.545 | 5.383 | 8.402 |
| HW6 | 512 | 143.312 | 143.263 | 121.443 | 81.167 | 20.789 | 8.535 |
| HW6 | 2,048 | 155.787 | 152.900 | 421.938 | 327.863 | 82.864 | 9.282 |

Removing matrix indexing in JAX left the gap largely unchanged. For these small deterministic models a CPU handles individual trees well and native CUDA pays off at larger batch sizes. This experiment says little about an expensive neural network, arbitrary JAX functions, or a training step that already keeps its outputs on the GPU.

First calls can dominate short jobs. At one root and eight visits HW6 affine search took 1,825 ms on native CUDA and 1,643 ms in JAX on the first call, then 0.338 and 2.369 ms respectively. The single-worker Rust CPU median in that container was 0.051 ms.

## Close the Control Loop

Use the [same scalar transitions](#distinct-continuous-states) in the actual environment and in the search tree. At each turn choose an action, apply it to the current state, then plan again with the same visit budget. The maximum search depth is 24. Both implementations use f64 and return one action per row and turn. The Rust [device loop](../design/cuda.md#run-a-control-loop-on-the-device) uses compiled dynamics. The [JAX control](../../crates/device/bench/feedback.py) wraps the search and transition in `lax.scan` under `jit`. Neither downloads intermediate predictions.

```sh
cargo build --manifest-path crates/device/Cargo.toml --release --locked --features cuda --example feedback
exe="${CARGO_TARGET_DIR:-crates/device/target}/release/examples/feedback"
PYTHONPATH=research/jax JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
  python3 crates/device/bench/feedback.py "$exe" --repeat 31 \
    --case 1 0 1 --case 73 32 11 --case 32 8 16 --case 256 32 8 \
    --case 4096 16 8 --case 1024 128 4 --case 8192 32 2
```

[HW5](../../crates/bench/measurements/hardware.md) with JAX 0.12.2 matched every one of the 56,612 actions on each run. Each entry is milliseconds for the **whole trajectory**, including the final read. These are warm medians and nearest-rank p95s. The Rust process ran first for each shape. Rebuilding the same initial conditions and comparing all decisions checks repeatability. Output serialization, verification, and process startup are outside the timer.

| Rows | Visits | Turns | Rust Median | Rust P95 | JAX Median | JAX P95 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 1 | 0.15 | 0.19 | 0.50 | 0.66 |
| 73 | 32 | 11 | 10.70 | 16.76 | 159.27 | 176.67 |
| 32 | 8 | 16 | 7.87 | 8.30 | 31.74 | 50.54 |
| 256 | 32 | 8 | 10.99 | 21.00 | 111.29 | 117.15 |
| 4,096 | 16 | 8 | 5.46 | 7.00 | 61.38 | 82.52 |
| 1,024 | 128 | 4 | 42.31 | 81.54 | 700.11 | 803.94 |
| 8,192 | 32 | 2 | 10.13 | 10.22 | 70.38 | 93.28 |

First-call cost depends on compilation and initialization. Each Rust shape started in a fresh process and included CUDA setup, input upload, and kernel compilation. JAX initialized the device and uploaded its inputs before its first timed call. With positive budgets Rust took 1.78 to 4.07 seconds on the first call and JAX took 5.12 to 8.42 seconds. With zero visits Rust took 3.73 seconds against 0.50 seconds. That run still compiled the model for a zero budget. The result motivates [separate root reporting](../../crates/device/src/kernel/steps.rs). These observations are specific to a cheap scalar model.

### Include Setup for Both Backends

[Root reporting](../../crates/device/src/kernel/steps.rs) now skips traversal, the transition model, and exploration for a batch with zero visits. The result includes the legal prior, fixed value, and the ranked tie break. Launch a separate process pair per shape to include device initialization on both sides. The script marks the first case in a process with `first_jax_case`. Only that case can include the first JAX device setup.

```sh
for shape in "1 0 1" "1024 0 4" "32 8 16" "256 32 8" "4096 16 8" "256 128 1" "1 1 1"; do
  set -- $shape
  PYTHONPATH=research/jax JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
    python3 crates/device/bench/feedback.py "$exe" --repeat 45 --case "$@"
done
```

Every timing pair is Rust / JAX in milliseconds on HW5 with JAX 0.12.2. The first pair includes device setup and the first trajectory. The next excludes setup. Neither includes imports, process startup, or input generation. All 39,682 actions agreed on the first and all 45 warm calls. The last two columns summarize those warm calls.

| Rows | Visits | Turns | Setup + First | First | Median | P95 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 1 | 1031 / 2114 | 683 / 1102 | 0.16 / 0.71 | 0.59 / 1.50 |
| 1,024 | 0 | 4 | 1004 / 2408 | 651 / 1542 | 0.54 / 1.35 | 1.08 / 1.44 |
| 32 | 8 | 16 | 3784 / 3137 | 3410 / 2611 | 7.24 / 23.76 | 8.01 / 38.63 |
| 256 | 32 | 8 | 1820 / 5196 | 1519 / 4707 | 10.49 / 130.59 | 11.52 / 152.05 |
| 4,096 | 16 | 8 | 3321 / 7852 | 2952 / 6984 | 6.98 / 60.09 | 9.41 / 75.41 |
| 256 | 128 | 1 | 1867 / 3591 | 1568 / 3101 | 10.22 / 166.66 | 23.81 / 180.09 |
| 1 | 1 | 1 | 3600 / 5147 | 3240 / 4254 | 0.21 / 0.97 | 0.62 / 1.13 |

The warm median and p95 favored Rust throughout. First-call costs varied. At 32 rows and 8 visits JAX returned sooner, even including setup. These are individual starts on the same host. CUDA driver and compiler caches can survive process exit.

The 32-row result prompted four more starts with the same shape after [combining validation and summation of priors](../../crates/device/src/kernel/prior.rs). Setup plus the first call took 5,549 / 7,060, 3,518 / 7,308, 2,475 / 3,122 and 2,658 / 6,406 ms. The four warm medians ranged from 5.50 to 8.00 ms for Rust and 23.95 to 30.05 ms for JAX, with 39 repetitions per start. Actions still agreed. The change in cold ordering is reproducible on these four starts. The large variation between processes prevents attributing it to the prior scan alone.

## Reuse the Visited Branches

[`forest.py`](../../crates/device/bench/forest.py) uses the affine task above with depth at most 24. The first three timing columns compare the original report from the JAX scalar formula, ordinary Rust search, and Rust search with `retain_tree=True` followed by `result(arrays=True)`. All six fields pass the same checks as above. The JAX interface returns only the root report. The remaining columns compare identical training targets within Rust.

The four interior rules are greedy, visits, epsilon 0.25 and temperature 0.75. Each uses temperature 0.5 at the root. Every call returns all four policy matrices and value vectors to the host. **Four searches** starts over for each interior rule. **One search** keeps one [forest](../design/device.md#reuse-a-searched-tree) for all four. **Reuse** starts with that forest already available. The outputs of all three paths matched exactly on every timed call. The times are medians of nine rounds in rotating order after warmup, in milliseconds. The CPU uses up to four workers. These were separate runs from the measurements above.

| Backend | Roots | Visits | Tree MiB | JAX | Rust | Retain | Four Searches | One Search | Reuse |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CPU | 1 | 128 | 0.010 | 0.620 | 0.179 | 0.208 | 0.666 | 0.207 | 0.060 |
| CPU | 128 | 128 | 1.260 | 22.166 | 4.992 | 5.195 | 21.307 | 6.161 | 0.981 |
| CPU | 2,048 | 32 | 5.156 | 86.494 | 8.745 | 9.013 | 40.249 | 13.206 | 3.988 |
| CPU | 2,048 | 128 | 20.156 | 863.788 | 71.267 | 70.062 | 298.977 | 81.698 | 8.248 |
| HW6 | 1 | 128 | 0.010 | 102.353 | 6.946 | 6.890 | 28.736 | 8.429 | 1.596 |
| HW6 | 128 | 128 | 1.260 | 135.239 | 8.561 | 8.483 | 35.812 | 10.800 | 2.472 |
| HW6 | 2,048 | 32 | 5.156 | 14.308 | 1.584 | 1.566 | 7.006 | 2.630 | 1.261 |
| HW6 | 2,048 | 128 | 20.156 | 150.996 | 9.095 | 9.000 | 37.609 | 11.379 | 2.765 |

With 2,048 roots and 128 visits, sharing the search cut total time by a factor of 3.66 on the CPU and 3.31 on HW6. A single root left most of the GPU idle. `tree_bytes` counts just the integer and floating-point tree planes. Here each node needs 80 bytes. The report, inputs, and result buffers need additional space. If only the root distribution changes, use a [root snapshot](targets.md#keep-the-evidence-from-search) and release the trees.

This run used the default conditional chance backup. The [optional completion rules](budget/chance.md#preserve-predictions-in-a-partial-tree) change the estimates used during revaluation. They need no additional stored tree planes. The [stochastic benchmark](budget/chance.md#check-a-batch-on-cpu-and-cuda) checks every action score and times those options separately.

Later versions read a single supported continuation directly and reuse child visit counts. A [separate comparison](../../crates/bench/compare/compute/parallel/point/results.md) found that five warm readouts took about 15% less time on HW1 Arm, 29% less on a reserved HW4 CPU core and 27 to 32% less on HW4 CUDA. The first CUDA search and read together changed little. The original x86 run missed a timing limit under variable contention.

The [braking study](budget/braking.md#change-the-readout-only) shows why this is useful as a diagnostic. Changing the backup rule can introduce timeouts even with the same visits. Revaluation leaves search allocation unchanged and cannot reveal what an unvisited move would have done.

### Check on HW5

With JAX 0.12.2 on HW5, reusing a forest for four rules gave a speedup of 2.49× to 3.21× over running four Rust searches. At 2,048 roots and 128 visits the retained tree occupied 21,135,360 bytes. One search with all four readouts took 19.73 ms, compared with 63.40 ms for four searches. Reading the existing tree alone took 4.49 ms. The ordinary single search took 14.96 ms and its JAX counterpart took 203.10 ms.

In the affine benchmark, CUDA beat the warm JAX search at all twelve combinations of batch and budget below. At 1,024 roots with 128 visits their medians were 11.72 and 189.34 ms. With one root and eight visits the single-worker CPU ran in 0.083 ms, CUDA in 0.636 ms, and JAX in 3.689 ms. These comparisons apply to models with a native transition function. They say little about Python callbacks.

```sh
python crates/device/bench/forest.py --cuda 0 --budget 32 128 --batch 1 128 2048 --repeat 11
python crates/device/bench/affine.py --cuda 0 --budget 8 32 128 --batch 1 16 128 1024 --repeat 7 --workers 2
```

## Mixed Players at Depth One

[`joint.py`](../../crates/device/bench/joint.py) alternates the player to move across a two-player table. Each row uses the acting player's visited Q values at temperature 0.75. Both players receive their expectation under that **same** policy. JAX compiles search and readout together. Rust retains a forest and calls `targets`. For the last two columns both start with the search report available. Only the policy and payoff matrices return to Python.

Each row has 4,096 roots. A small table cycles through 64 states. The large table uses every state once per search. The number of candidates equals the visit budget. These are medians in milliseconds from 21 calls in rotating order after two warmups, with four logical CPUs or HW6. Each call checks both outputs to absolute tolerance `1e-12`. The script also checks all six search fields before and after the timing loop.

| Device | States | Actions | Visits | JAX Search and Labels | Rust Search and Labels | JAX Labels | Rust Labels |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU | 64 | 16 | 8 | 10.711 | 3.304 | 0.559 | 0.268 |
| CPU | 64 | 64 | 16 | 49.435 | 7.200 | 1.203 | 0.557 |
| CPU | 4,096 | 64 | 16 | 45.646 | 7.429 | 1.115 | 0.814 |
| HW6 | 64 | 16 | 8 | 1.723 | 1.416 | 1.025 | 0.293 |
| HW6 | 64 | 64 | 16 | 3.959 | 3.097 | 1.746 | 0.715 |
| HW6 | 4,096 | 64 | 16 | 3.710 | 3.255 | 1.482 | 0.681 |

The one-step [forest](../design/device.md#reuse-a-searched-tree) can release its child storage once the report is complete. The CPU keeps a four-byte actor index per row. CUDA already has that index in the report. Both still need workspace during search. On deterministic calls with the same action mask, the [table](../../crates/device/src/table/order.rs) can reuse a ranked prefix. A new mask or root noise changes the ordering. The [plan](../../crates/device/src/plan.rs) supplies independent mask and noise columns only when needed. At 4,096 roots and 64 actions the deterministic input went from 5,292,092 to 311,356 bytes. Adding noise used 2,408,508 bytes.

A separate [HW6 timing](../../crates/device/src/cuda/tests.rs) for the 64-action case measured 0.27 ms to prepare a warm plan, 0.22 ms to upload, 0.70 ms to search and 0.52 ms to read labels for repeated states. Preparing the **first** plan took 0.38 ms for 64 states and 5.30 ms for 4,096. The second case has to populate the order cache for 4,096 rows. For a single call the cost can exceed the entire warm JAX path. Benchmark the model lifetime that the application actually uses.

### Reading the Full Report

Add `--grouped` to measure consecutive reads separately. At 4,096 roots, 64 states, and 64 actions, HW6 took 0.725 ms for the two labels and 4.985 ms for all six fields. Reading every score transfers more bytes and converts device planes to contiguous rows. In a paired test against the same downloaded buffers, the [blocked conversion](../../crates/device/src/results/packed.rs) took 3.98 ms versus 10.40 ms for the row decoder, with a separate 0.96 ms transfer. An uneven 4,093 by 67 case took 3.31 versus 7.60 ms. Invalid numbers still use the row decoder to locate the first error.

On CPU, `trees.result(arrays=True)` now shares the original Rust columns. A separate comparison alternated two release wheels in one Python process for 51 timed calls after four warmups. At the same size two runs took 0.009 and 0.008 ms per read, down from 0.574 and 0.482 ms when copying. Keeping one of these arrays alive also retains the other five columns. A one-root read cost about one microsecond more. The time to build a new tree and produce labels changed little, from 8.96 to 9.09 ms and from 8.46 to 8.49 ms.

For recorded trajectories [retain only the decisions](../design/planning.md#replay-multiple-players). Compare [return preparation and scanning](vtrace.md#multiple-players) separately.

## Check a Second CPU Architecture

Use the commands below on the Arm host with JAX 0.12.2 and four CPUs under a 3.5 CPU quota. Add `--repeat 13 --workers 4` to `recurrent.py`, `affine.py`, `forest.py`, and `joint.py`. Include `crates/bench/compare/python` in `PYTHONPATH` for the last script.

The first two sweeps cover 1, 16, 128, 512, and 2,048 roots at 8, 32, and 128 visits. With four workers, the memoized recurrent evaluator, table search, and native affine model each beat the JAX search median by over 5% on all 15 matching shapes. A single-worker memoized evaluator won 14, with one close comparison. The Python object and array callbacks each lost 12 of 15. At 2,048 roots with 128 visits the Python object callback took 1,584.2 ms, JAX took 290.3 ms, the cached evaluator took 62.4 ms with four workers, and the materialized table took 24.1 ms.

On that shape in the forest test, four independent Rust searches took 368.1 ms. One retained search with four readouts took 99.3 ms including 9.7 ms for reuse. A single JAX search in that test took 667.3 ms. The five mixed-player search medians ranged from 0.042 to 10.46 ms on Rust and 0.226 to 42.00 ms on JAX. These are separate workloads. Compare implementations within a script.

## Reproduce

Install the [native wheel](../design/device.md#call-rust-from-python), JAX, and NumPy. Build the wheel with the `cuda` feature for the second command. Run from the repository root. Adjust CPU numbers for the available affinity mask.

```sh
export PYTHONPATH=research/jax:examples/accelerator:crates/bench/compare/python
for task in recurrent affine forest joint; do
  JAX_PLATFORMS=cpu taskset -c 0-3 python crates/device/bench/"$task".py
  JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false python crates/device/bench/"$task".py --cuda 0
done
```

Run the two HW6 phase comparisons with the following command.

```sh
cargo test --locked --release --manifest-path crates/device/Cargo.toml --features cuda --lib -- compare_joint_phases compare_report_phases --ignored --test-threads=1 --nocapture
```

## Store Only States That Can Expand

At a finite horizon each leaf needs its incoming visits, return, and evaluation. It will never supply a child. The [planner](../../crates/device/src/plan/blocks.rs) can reserve an initial group of slots for possible parents and keep the leaves in separate slots. Only parents receive child links, priors, and recurrent states. A cooperative CUDA warp also uses one temporary state per row to compute a leaf.

With 65 actions, four initial candidates, 800 visits and `max_depth: Some(2)`, at most five nodes can expand. Even if all 265 nodes are reached, a 128-component `u64` state now requires 5,120 bytes per tree for persistent states. Storing all states took 271,360 bytes. This ratio applies only to the state array. The integer tree takes 1,916 words including a single cursor, down from 18,815. [Workspace tests](../../crates/device/src/cuda/batched/storage.rs) count input and exchange buffers separately.

Rows share a common parent capacity. For a horizon of `d` transitions, the last level has at most `width × actions^(d - 1)` leaves. It also cannot exceed `budget - (d - 1)`, floored at zero, because the first path to that level needs at least `d - 1` earlier visits. Reserve the smaller bound per row, including when few parents actually expand. Use the dense layout when the extra space for unequal rows and their cursors would offset the savings. [Tests](../../crates/device/src/kernel/_tests/horizon.rs) replay the same search in both layouts and compare every player's estimates.

To compare the same branching factor and horizon in both implementations, use the [latent network benchmark](../../crates/device/bench/latent.py) from the repository root. The synthetic model uses floating-point states. The integer byte counts above come from a separate typed-state test.

```sh
PYTHONPATH=research/jax python3 crates/device/bench/latent.py --widths 128 --actions 65 \
  --candidates 4 --depth 2 --budget 800 --batch 16 --repeat 31 --cuda 0
```

The planner compares the combined bytes for six integer node fields, the real-valued fields, outgoing actions, state vectors, and cursors. It includes one extra scratch state per row in the projection kernel. At two actions, depth seven and 200 visits, the dense representation has 201 nodes. For 128 double-precision state components the planner can afford to pad to 255 nodes because only 127 need cached states. A table with no separate state vector keeps the original 201 nodes.

An uncached Rust callback can release a horizon state as soon as it receives the reply. [The callback test](../../crates/device/tests/callback/limit.rs) counts live states independently of allocator reuse. A keyed cache must retain its prediction because another path may use the same edge at a shallower depth.

## Measure Wide Interior Decisions

In a learned model, a child at the horizon still contributes a value, a reward, a discount, and a live or terminal indicator. The [latent evaluator](../../crates/device/src/nn/_latent.rs) can skip the logits at this depth for a projected `f64` tree. A single-precision tree still checks prior underflow. The [test](../../crates/device/tests/latent.rs) compares all reported columns and replays the forest against a full model with no projection cache.

A separate [CPU change](../../crates/device/src/kernel/tracking.rs) stores counts, priors and completed values for up to 128 actions in a local buffer. All unvisited actions share a single exponential even when their priors differ. The following paired results use [HW9](../../crates/bench/measurements/hardware.md), doubles, 97 warm calls, and JAX 0.12.2. Each entry gives median and P95 in milliseconds. The preceding build already omitted unused policy heads.

| Hidden | Actions | Roots | Visits | Depth | Candidates | Local Buffer | Preceding Build | JAX |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 17 | 256 | 128 | 2 | 4 | 16.83 / 29.63 | 21.65 / 43.97 | 31.34 / 47.04 |
| 128 | 32 | 128 | 256 | 2 | 4 | 23.90 / 41.31 | 35.88 / 62.94 | 57.89 / 83.40 |
| 128 | 65 | 16 | 800 | 2 | 4 | 13.63 / 25.28 | 22.27 / 40.76 | 32.88 / 53.15 |
| 64 | 4 | 512 | 64 | 2 | 2 | 9.32 / 16.06 | 9.33 / 16.43 | 11.85 / 16.88 |
| 128 | 2 | 64 | 200 | 7 | 2 | 8.26 / 9.73 | 8.32 / 12.04 | 11.27 / 15.29 |
| 64 | 4 | 128 | 256 | 4 | 2 | 14.32 / 16.72 | 14.38 / 16.10 | 16.89 / 21.56 |
| 16 | 8 | 128 | 128 | 3 | 2 | 6.58 / 8.73 | 6.60 / 7.66 | 8.18 / 9.22 |

Only the first three rows exercise the new buffer. The last four serve as controls. Tail latency varied on the shared CPU. Before either change, the depth-four control recorded 14.35 / 25.95 ms against JAX at 16.67 / 23.97 ms over 91 calls. A second 55-call panel covered the default four actions with widths 16 through 512 at 32 visits and widths 32 through 256 at depth one. Rust had lower median and P95 on all 13 comparisons in that run.

```sh
python3 crates/device/bench/latent.py --widths 128 --actions 65 --candidates 4 \
  --depth 2 --budget 800 --batch 16 --repeat 97 --require-no-slower
python3 crates/device/bench/latent.py --widths 16 32 64 96 128 192 256 512 \
  --budget 32 --batch 1024 --repeat 55 --require-no-slower
python3 crates/device/bench/latent.py --widths 32 64 96 128 256 \
  --budget 8 --batch 512 --depth 1 --compare-kernels --repeat 55 --require-no-slower
```

### Share the Tracking Rule Across CUDA Lanes

For a projected latent search with 16 to 128 actions, [the CUDA traversal](../../crates/device/src/kernel/model/warp/track.rs) assigns the actions at an interior decision to groups of 32 lanes. Lanes share extrema and resolve ties by prior and then slot. The weight sum still runs in increasing slot order. One lane handles the original halving schedule at the root. Small batches use one tree per CUDA block to spread work across multiprocessors.

[Kernel tests](../../crates/device/src/cuda/tests/wide.rs) compare full output columns with the serial selection path on the same GPU. They exercise both tree precisions, exclusion masks, and equal scores. Run the following test on an otherwise idle CUDA device to include timings.

```sh
cargo test --manifest-path crates/device/Cargo.toml --release --features cuda --lib -- \
  cuda::tests::wide:: --include-ignored --test-threads=1 --nocapture
```

On HW5 with JAX 0.12.2, each entry below gives the median and nearest-rank P95 over 71 warm calls in milliseconds. Each row uses depth two. `Previous` uses the same horizon shortcut and selects interior actions on the leading lane. The four-action control retains that path. Synthetic latent parameters and search inputs are fixed for each comparison.

| Hidden | Actions | Roots | Visits | Candidates | Rust | Previous | JAX |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 65 | 16 | 800 | 4 | 33.107 / 33.492 | 126.606 / 128.317 | 118.369 / 120.823 |
| 128 | 65 | 64 | 800 | 4 | 37.241 / 37.691 | 150.220 / 150.848 | 136.231 / 137.354 |
| 128 | 32 | 128 | 256 | 4 | 8.832 / 8.947 | 25.740 / 25.985 | 50.354 / 51.130 |
| 64 | 4 | 512 | 64 | 2 | 6.757 / 13.640 | 6.752 / 17.316 | 10.688 / 23.649 |
| 32 | 17 | 256 | 128 | 4 | 6.176 / 7.953 | 13.495 / 17.607 | 23.167 / 29.902 |

Compilation and device initialization can dominate short jobs. The first call in this run favored JAX at 16 roots (5.16 s against 5.85 s for Rust) and 512 roots (3.62 s against 7.55 s). These are single observations with process and compilation cache effects. `--require-no-slower` checks only the two warm statistics.

```sh
JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
  python3 crates/device/bench/latent.py --widths 128 --actions 65 --candidates 4 \
  --depth 2 --budget 800 --batch 64 --repeat 71 --cuda 0 --require-no-slower
```

### Split the Model Step Across a Warp

[WarpDynamics](../../crates/device/src/cuda/warp.rs) lets a custom recurrent model distribute one prediction across 32 lanes. The [affine model](../../crates/device/src/nn/affine.rs) assigns whole output columns to lanes, keeping the order of the additions in each dot product. It shares the traversal with projected latent states. A single thread can still handle the entire model. This keeps narrow transitions inexpensive.

The [schedule test](../../crates/device/src/cuda/tests/cooperative.rs) runs both schedules on HW5 with four actions, 16 visits, and depth four. These repeated roots start at state zero. Every call checks the returned columns against the single-thread result. Times include the transfer back to the host. Exclude preparation and two warm calls, then alternate which schedule goes first for 33 pairs. Values are median / P95 in milliseconds.

| Roots | Width | One Thread per Tree | One Warp per Tree |
|---:|---:|---:|---:|
| 2,048 | 4 | 1.173 / 1.861 | 6.849 / 12.301 |
| 2,048 | 16 | 2.138 / 4.444 | 5.621 / 5.868 |
| 1,024 | 32 | 1.867 / 1.906 | 2.100 / 2.378 |
| 1,024 | 64 | 11.584 / 11.664 | 4.160 / 4.636 |
| 1,024 | 128 | 37.238 / 37.787 | 5.957 / 6.069 |
| 1,024 | 256 | 107.552 / 115.888 | 8.312 / 8.433 |
| 1,024 | 512 | 718.797 / 737.102 | 55.902 / 59.306 |

Use `.cuda(0).with_warp_dynamics()` for a wide model after measuring the crossover on the target device. The optional Python binding accepts `schedule="warp"` or `schedule="thread"` on a CUDA affine model.

```sh
ARBOLEARN_TEST_CUDA=1 cargo test --manifest-path crates/device/Cargo.toml --release \
  --locked --features cuda --lib -- compare_affine_schedules --ignored \
  --test-threads=1 --nocapture
```

### Share a ReLU Head Across a Warp

In the [head experiment](../../crates/device/src/cuda/tests/cooperative/head.rs) a transition writes the child vector, evaluates a frozen ReLU network, then converts the logits to prior weights. Run 1,024 roots with four actions, 16 visits and depth at most four on HW5. Input and hidden widths match. Alternate two prepared schedules over 33 timed calls after two warm rounds, checking all six columns after every call.

| Width | One Thread Median / P95 in Milliseconds | One Warp Median / P95 in Milliseconds |
|---:|---:|---:|
| 16 | 3.036 / 3.376 | 7.165 / 7.914 |
| 32 | 2.905 / 3.007 | 3.584 / 3.757 |
| 64 | 7.639 / 7.793 | 4.392 / 4.682 |
| 128 | 26.590 / 27.410 | 7.740 / 7.838 |
| 256 | 97.732 / 143.470 | 15.420 / 15.487 |
| 512 | 410.283 / 415.494 | 49.517 / 55.591 |

The scalar and cooperative outputs agree. Separate checks cover partial tiles and unequal widths. In particular the first output weight starts after `(inputs + 1) × hidden` scalars even when the number of logits and values differs from the hidden width. This compares Rust schedules only. Keep the scalar path for small heads and measure before opting into warp inference.

```sh
ARBOLEARN_TEST_CUDA=1 cargo test --release --locked --manifest-path crates/device/Cargo.toml \
    --features cuda --lib -- compare_mlp_schedules --ignored --nocapture --test-threads=1
```

### Ordered Host Projections

The [host affine kernel](../../crates/device/src/nn/affine/host.rs) keeps narrow outputs in registers and loads four consecutive input rows together for wider outputs. Each dot product still adds the terms in input order, including the bias last. A test checks the bits against scalar accumulation for different widths, offsets, and tails.

On a single AArch64 core, the following run used 128 roots, four actions, 16 visits, and f64. Each cell gives median / p95 wall time in ms over 97 warm calls. Both JAX 0.12.2 functions and the Rust extension ran on that CPU. Packing removes the need to gather a dense matrix per tree in the JAX baseline.

| Width | JAX | JAX Packed | Rust |
| ---: | ---: | ---: | ---: |
| 16 | 1.895 / 1.970 | 1.707 / 1.786 | 1.162 / 1.217 |
| 32 | 3.264 / 3.407 | 2.551 / 2.698 | 1.713 / 1.815 |
| 64 | 18.474 / 19.113 | 6.076 / 6.269 | 3.968 / 4.016 |
| 128 | 77.792 / 80.248 | 18.500 / 18.806 | 11.572 / 11.697 |
| 256 | 355.355 / 364.223 | 70.497 / 73.002 | 63.302 / 64.705 |

```sh
python crates/device/bench/affine_wide.py --cpu --batch 128 --budget 16 \
  --widths 16 32 64 128 256 --repeat 97 --require-no-slower
```

Under more concurrent work on this 3.5-CPU host, an earlier 33-call run missed p95 at width 16 (10.515 vs 1.974 ms packed). In a separate interleaved 451-call check the updated code took 1.188 / 1.284 ms, compared with 1.617 / 1.976 for the previous kernel and 1.831 / 2.272 for packed JAX. Seven updated calls had substantial off-CPU time with a median wall time of 10.899 ms in that subset. The CPU time per call fell from 1.624 to 1.193 ms at the median. This is consistent with scheduling stalls. The initial run did not record CPU time per call, so the cause of that particular miss remains uncertain. All wall-time summaries include stalls.

### Share a Transition Matrix Across Trees

On CPU, `with_host_batch(true)` advances up to 32 trees per worker until their next missing edges, then groups up to four requests for each action. The scalar head still processes each resulting state separately. The grouped matrix product keeps eight columns in registers. Starting at width 192 it streams four input rows together instead. Each output sums over inputs in the original order. The check covers multiple strips, partial columns, large odd widths, variable budgets, terminal edges, and masks.

The Rust benchmark alternates schedules and checks the complete outputs after every timed call. Here are median / p95 times in ms on one AArch64 core with 128 roots, four actions and 16 visits over 35 warm calls. The 17 initial states repeat across the block. This first run used output strips up to width 383, including the 256 case. This is a different input from the JAX comparison above.

| Width | Inline | Batched |
| ---: | ---: | ---: |
| 16 | 1.033 / 1.239 | 1.087 / 1.253 |
| 32 | 1.601 / 1.805 | 1.590 / 1.912 |
| 64 | 3.630 / 3.956 | 3.111 / 3.133 |
| 128 | 11.125 / 11.483 | 10.504 / 10.980 |
| 256 | 57.190 / 59.752 | 42.142 / 42.996 |
| 512 | 191.466 / 192.384 | 151.344 / 152.433 |

At width 512, traversing the whole matrix once per eight output columns was slower than inline inference (339.04 vs 215.21 ms median). Restricting each sweep to 32 input rows still lost (417.44 vs 232.86). Consecutive access removed the regression on this machine. Inline execution remains useful with narrow states, high action diversity, or small batches.

```sh
cargo test --manifest-path crates/device/Cargo.toml --release --locked --test affine -- \
  compare_affine_host_schedules --ignored --nocapture --test-threads=1
```

On the random initial states from `affine_wide.py`, compare both schedules with the gathered and packed JAX functions in the same process. Use one AArch64 core and 69 warm calls per case. At 512 inputs, the packed JAX median and p95 are lower than the inline times. Using batches closes both gaps. At 64 inputs, the inline and JAX packed p95 show the effect of tail variability.

| Width | JAX | JAX Packed | Inline | Batch |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 18.636 / 29.178 | 6.054 / 17.914 | 3.760 / 13.448 | 3.582 / 5.163 |
| 128 | 77.227 / 79.359 | 18.318 / 18.787 | 11.398 / 11.653 | 10.837 / 11.278 |
| 256 | 349.711 / 356.080 | 69.827 / 73.127 | 61.955 / 63.507 | 48.940 / 49.926 |
| 512 | 1594.420 / 1645.229 | 307.187 / 323.366 | 334.111 / 358.505 | 176.277 / 186.139 |

To locate the crossover, repeat the ignored Rust benchmark with `host_batch_crossover`. The sweep uses 1, 3, 8, 16, and 32 roots with 1, 2, 4, 8, and 16 actions at each width. One and three roots usually lose at 64 and 128 inputs. With 16 or 32 roots, output strips reduce median time in all 20 cases across those two widths. With 256 inputs and eight roots, streaming takes 0.79 to 0.94 times the inline median, compared with 0.95 to 1.53 times for output strips in the first run. At 512 inputs, streaming wins at eight roots for all five action counts.

The AArch64 default therefore batches blocks of at least 16 roots per worker at widths 64 to 191, or eight roots at 192 and above. It keeps inline evaluation with more than 16 actions. This interpolation between tested widths is a heuristic. CPU cache sizes, variation in effective budgets and the number of distinct actions in each round can change the crossover. Use `with_host_batch` for a direct comparison on another system.

Check that default with `--cpu --schedule auto --batch 128 --budget 16 --widths 16 32 64 128 192 256 512 --repeat 91 --require-no-slower` on one Arm core. All 14 warm medians and 13 of 14 p95s pass against both JAX layouts. At width 64 the automatic and explicit batch schedules run the same code, with medians of 3.518 and 3.471 ms. The automatic p95 of 15.166 ms exceeds packed JAX at 8.004 ms. The explicit batch p95 is 5.123 ms. A second run at width 64 alone over 301 warm calls gives 3.470 / 4.998 ms for automatic, 3.432 / 5.092 for explicit batch and 6.018 / 15.746 for packed JAX. These tails vary across runs on the shared CPU.

### Compare CUDA Inference with Both JAX Layouts

On the HW5 run 1,024 independent trees with four actions, a depth limit of four, and a budget of 16 visits. Use JAX 0.12.2 and f64 for both tree and model. Each cell shows median / p95 in ms. The command checks the designated Rust schedule against each JAX schedule on both statistics. The 16 and 32 runs check one thread per tree, and the wider runs check one warp per tree. The warmups and the chosen schedule vary by width. The same search results are checked before timing.

| Width | JAX | JAX Packed | Thread | Warp |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 7.475 / 13.325 | 8.000 / 14.386 | 2.876 / 5.340 | 4.299 / 9.558 |
| 32 | 6.849 / 13.172 | 7.284 / 14.034 | 4.803 / 11.251 | 3.715 / 8.557 |
| 64 | 9.463 / 19.979 | 9.951 / 20.794 | 13.713 / 35.981 | 4.508 / 10.945 |
| 128 | 17.908 / 18.937 | 21.542 / 22.735 | 54.843 / 60.940 | 8.323 / 8.691 |
| 256 | 39.399 / 40.666 | 51.418 / 54.200 | 221.196 / 229.822 | 20.303 / 21.490 |
| 512 | 183.333 / 188.825 | 172.833 / 177.909 | 1032.256 / 1057.931 | 81.266 / 84.509 |

```sh
python crates/device/bench/affine_wide.py --cpu --schedule batch --batch 128 \
  --widths 64 128 256 512 --repeat 69 --budget 16 --require-no-slower
python crates/device/bench/affine_wide.py --cuda 0 --schedule thread --batch 1024 \
  --widths 16 32 --repeat 67 --budget 16 --require-no-slower
python crates/device/bench/affine_wide.py --cuda 0 --schedule warp --batch 1024 \
  --widths 64 128 256 512 --repeat 57 --budget 16 --require-no-slower
```

### Check Distinct Roots on Arm with a Second Formula

Run `crates/device/bench/affine.py --batch 1 16 128 512 2048 --budget 8 32 128 --workers 1 --repeat 21 --require-no-slower CPU arrays` on one Arm core. The continuous starts are distinct. The native CPU model passed 15 of 15 median and p95 checks against the gathered JAX reference, and 14 against the formula. The Python arrays passed three cases against each reference. At 512 × 8 the native result took 1.365 / 1.387 ms against 1.352 / 1.403 for the formula. Repeating just this case with `--require-no-slower CPU --repeat 407` gave 1.327 / 1.527 against 1.350 / 1.693 ms. The initial median miss counts in the full sweep.
