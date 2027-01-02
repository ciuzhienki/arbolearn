# Paired Supervised Updates

The [grouped Adam comparison](archive/guard/README.md) uses one completion per 32 updates. See the [paired Burn runs](controls/guard/README.md) for the change within Rust and the [kernel counts](profiling/guard/README.md) for the mechanism.

The [Burn worker](../../../../burn/bench/supervised.rs) and [JAX peer](jax_peer.py) train the same two-layer ReLU network on synthetic data. The controller checks a hash of the exported f32 parameters, training rows and 512 independent evaluation rows. Each trial starts with a fresh process pair. The workers alternate first position across adjacent pairs. Both remain alive throughout their pair.

## Run

Use the comparison Python environment with NumPy and JAX. Run these commands from the repository root. The first command runs only host-side tests.

```sh
py=crates/bench/compare/.venv/bin/python3
folder=crates/bench/compare/training/supervised
"$py" -B -m unittest discover -s "$folder"
cargo build --manifest-path crates/burn/Cargo.toml --locked --release --example supervised \
  --no-default-features --features cpu-fast
worker=crates/burn/target/release/examples/supervised
"$py" -B "$folder/panel.py" "$worker" ce odd --pairs 2 > ce-odd.json
"$py" -B "$folder/panel.py" "$worker" ce odd --group --pairs 2 > ce-odd-group.json
"$py" -B "$folder/panel.py" "$worker" mse wide --pairs 2 > mse-wide.json
"$py" -B "$folder/panel.py" "$worker" soft tiny --powi > soft-tiny-audit.json
```

Change the executable path when using a shared Cargo target directory. For CUDA, replace `cpu-fast` with `cube-blas,cube-adam,cube-loss`, keep defaults disabled and add `--cuda` to the controller. CPU uses one logical CPU with inline JAX dispatch. GPU uses two logical CPUs, eager Burn with the full-precision vendor matrix provider, and JAX with advance memory reservation disabled. Both require checked gradients and f32 data. JAX uses the highest matrix multiplication precision. Use a release executable.

| Shape | Batch | Inputs | Hidden | Outputs |
| --- | ---: | ---: | ---: | ---: |
| tiny | 1 | 12 | 7 | 3 |
| odd | 17 | 12 | 31 | 3 |
| wide | 128 | 32 | 128 | 8 |

Each output uses four disjoint features. The regression label is `a + 0.75 b u + 0.5 (|v| − 0.5)`. For classification the largest output gets seven counts. Other outputs get zero in `ce` and one in `soft`. Both learners normalize each row in f64 before casting to f32. Held-out metrics use common f64 scoring of the raw predictions. Compare paired changes across distinct `--seed` values for generalization. Each seed gets one vote. Shape changes also change the number of distinct examples and possibly the output width.

For `joint`, the first ⌈outputs / 2⌉ columns form a soft classification problem. The largest of those columns gets seven counts. The remaining outputs keep their regression values. Add mean categorical loss per example to mean squared error per regression element. Both heads share a hidden representation, one Adam state, and a single update. The [joint CPU results](archive/joint/README.md) give numerical checks and both quality metrics. Fixed CUDA recordings currently accept only one objective.

## Choose the Completion Boundary

The 16 batches repeat in order. Every repeat starts from the exported model and fresh Adam state. The first update consumes batch zero and initializes the optimizer outside the timer. The next 32 updates use batch indices 1 through 15 and then 0 twice in that cyclic order. The measured interval includes reading all 32 losses and waiting for the final parameters and optimizer state. Both modes share the same fixture hash and use [the same JAX network and Adam](../control_jax.py).

| Boundary | Rust | JAX | Timed Loss Reads |
| --- | --- | --- | ---: |
| Default | `update_prepared` and a device barrier after each step | One JIT update per call and a wait for all state | 32 |
| `--group` | One `fit_prepared` call and a final device barrier | One JIT scan and a wait for all state | 1 |

In step mode both workers keep 16 batches resident. In group mode both workers stage a separate prefix and a complete sequence before timing. Rust prepares one tensor pair per step. JAX packs a contiguous sequence for the scan. Both keep the same number of input rows resident, including repeated batches, and reuse them across repeats. The 129-step numerical check uses a longer sequence and a separate scan shape. Its allocations can affect peak memory. Neither the setup counters nor the timed training calls capture the full cost of producing these sequences. Compare timings within each boundary.

## Read the JSON

* The workers warm up three runs each and repeat that warmup immediately before each measured block. Setup, weight export, prediction and IPC are outside the timers. The setup counters cover different work. In newer reports, `first_call_ns` measures the controller's round trip for the first three full warmup fits together, after the worker header. This includes IPC and any deferred compilation or recording. It excludes worker startup and cannot isolate compilation cost.
* `--repeat` defaults to 31 timed samples per block and `--pairs` to one. `times_ns` measures 32 updates per sample. Optional GPU clock endpoints in `sm_mhz` bracket the worker request, including IPC and final evaluation. They cannot establish equal clocks throughout the interval.
* `matched` checks initial parameters, steps 0, 1 and 33, all reported losses, the first batch against an independent f64 calculation, and the final repetition's parameters and raw evaluation scores at each prefix. Tolerances are 5e-6 absolute and 5e-5 relative. Class disagreements are counted separately. `trajectory_match` checks 129 steps. Either mismatch suppresses timing summaries and ratios for the entire panel. The JSON retains the raw measured times and the first mismatch with the observed and reference values. The loss witness uses a zero-based repetition and one-based step.
* Only `timing=descriptive` includes pooled latency and paired Burn/JAX median and P95 ratios. These describe observed blocks. They provide no calibrated performance verdict. `--powi` supplies precomputed f32 integer-power Adam corrections for a [numerical audit](../../../../../docs/performance/burn/precision.md) and omits training times.
* `memory` uses the [control comparison counters](../audits/control.py). `peak_mib` is the process RSS high-water mark through training and evaluation. `resident_mib`, anonymous memory and GPU residency are point samples after both. These quantities overlap. The controller reads Linux process counters and asks a worker for its own readings when needed. Missing values stay null. The paired memory table reports coverage and withholds a ratio if any pair is missing or a reading is zero.

### Exit Codes

By default, `panel.py` returns 0 only if both `matched` and `trajectory_match` pass. A mismatch at any checkpoint returns 1, including a failure only at step 129. Invalid input or execution failure returns 2. These rules also apply to `--powi`, which never produces a timing comparison.

Use `--legacy-exit` only to record `.exit` files for the [historical archive reader](archive/_audit.py). This mode preserves the original status from `execute(args)`, which checks through step 33 for the exit code. A failure confined to step 129 then returns 0. Both modes run every checkpoint and keep the same JSON verdicts and timing restrictions. For timing comparisons require `timing=descriptive`.

See the [single-CPU comparison](archive/README.md), [A16 comparison](archive/gpu/README.md), [quality across seeds](quality/README.md), and [squared loss measurements](squared/README.md).

The [host profile](profiling/host/README.md) counts allocations separately from CPU samples. Two single-variable comparisons test [scalar loss gradients](flex/README.md) and [one reverse pass through adjacent heads](flex/columns/README.md). The latter improves the median while increasing resident memory on this host.

## Compare Two Rust Builds

The [paired Rust controller](variants.py) uses the same first request, warmups, waits, loss reports, and numerical limits with two programs. It varies the seed and alternates which program runs first. Pass the same executable twice to isolate recording width. The first program is the candidate. See the [recorded controls](controls/README.md) and [timeline collection](windows.py).

```sh
folder=crates/bench/compare/training/supervised
crates/bench/compare/.venv/bin/python3 -B "$folder/variants.py" "$worker" "$worker" \
    --cuda --rolling 32 --reference-rolling 8 > widths.json
```

## Record a CUDA Gradient

Build with `--no-default-features --features cuda-graph,cube-blas,cube-adam,cube-loss` and pass `--cuda --gradient` to the controller. The recorded pass copies live inputs and parameters into private slots and reuses Burn's forward and backward computation. Adam and validation stay live. The recorder uses the supplied example only for its layout. Preparation is part of setup and a capture failure stops the comparison. Add `--group` for a single transaction with one final report. Each step still replays a gradient. The JAX worker and the completion schedules stay the same.

## Record a Sequence of Updates

Use `--no-default-features --features profile-rolling,cube-blas` and pass `--cuda --group --rolling 8`. The [sequence](../../../../burn/src/_capture/groups/sequence.rs) records the forward pass, gradient checks, and Adam updates together. Its width must divide the 32 measured steps. When the recording serves several groups it refreshes inputs at every replay. A recording for exactly one group binds immutable inputs in private buffers at setup. This applies to the prefix and, with `--rolling 32`, the timed suffix. Each replay still refreshes parameters, moments, and the step schedule. The first update runs separately. Each fit starts with fresh moments and the supplied weights. Use `--gradient` separately to study live updates. For an existing optimizer and a fixed pool of batches, the [Rust window](../../../../../docs/design/learning.md#continue-training-on-resident-groups) carries training across groups. See the [1,090-step comparison](../../cubecl/optimizer-state/published/labelled/timing/jax/README.md) for continuing trajectories and the [arithmetic controls](../../cubecl/optimizer-state/published/labelled/timing/jax/arithmetic/README.md) for checks against ordinary updates.

The 129-step check has four suffix groups at width 32. Its inputs change and still require copies. A frozen sequence cannot model an online workload that changes the training rows between fits. Keep cold costs and resident memory in view when comparing this case. [Paired controls](controls/README.md) isolate the effect of binding the inputs and varying the width.

For launch, copy, synchronization, and allocation counts, run [the profiler](capture.py) with the same executable and Nsight Systems available. The destination must be new. Each worker runs six warmup fits before the measured range. The profile includes only the 32 updates after the prefix and the final wait. The [A16 profiles](profiling/README.md) retain all three workloads. Read latency from separate runs of the controller.

```sh
folder=crates/bench/compare/training/supervised
crates/bench/compare/.venv/bin/python3 -B "$folder/capture.py" "$worker" ce odd "$out" --width 8
```
