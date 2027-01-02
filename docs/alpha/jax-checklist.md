# Comparing Rust, Burn, Device, JAX, and Mctx

**Plan for the next comparison.** A user should be able to tell how long the first decision takes, how many decisions justify batching or compilation, and whether a faster run changes the policy. [Earlier comparisons](evidence.md) leave all three questions open for a new build. The commands below are entry points for Bash at the root of a Linux checkout. Run each stage separately and retain its exit status.

## Establish a Baseline

- Run `scripts/check/learning --low-memory runtime`, then `scripts/check/learning --low-memory examples` without Python peers. Record the build time and disk cost separately. Time the [delivery example](../../examples/delivery.rs) (`cargo run --locked --example delivery`) from process start to a usable action and check the returns of 1 and 3. Repeat through evaluation with [local distillation](../../crates/burn/examples/distill.rs) and `-- --local`. Use prebuilt release binaries for steady-state comparisons. These measure the standalone experience.
- Freeze the source digest, dependencies, compiler flags, device, CPU set, worker counts, seeds, input hashes, timing boundaries, comparisons, and margins. Keep the [shipping configuration](foundations.md#what-should-search-spend) alongside acting without search and the strongest fixed alternative selected on separate development inputs. Compare equal budgets first, then match elapsed time at a stated quality target. Give each side the same tuning allowance. Reserve fresh tasks and seeds for generalization.
- Review the [earlier training failures](../../crates/bench/compare/training/supervised/alpha/README.md) without JAX when the [archive](../../crates/bench/measurements/README.md) is available. Missing inputs leave this step incomplete.

```sh
python3 -BS scripts/measurements.py run --group supervised-alpha -- \
  python3 -BS bench/compare/training/supervised/alpha/review.py
```

## Isolate the CPU Comparison

From the repository root, prepare a clean CPU environment with [pinned peers](../../crates/bench/compare/python/requirements/cpu.txt). Check the resolved packages, loaded plugins, JIT setting, and [actual backend](validation.md#cpu-reference-memory). Reject a fallback. The snippet selects the first allowed logical CPU. Change it if busy. Keep the following variables for the remaining CPU commands.

```sh
unset PYTHONHOME PYTHONPATH JAX_DISABLE_JIT
mkdir -p archives/lab
work=$(mktemp -d "$PWD/archives/lab/jax.XXXXXXXX")
uv venv --python 3.12 "$work/cpu"
py="$work/cpu/bin/python"
uv pip install --python "$py" -r crates/bench/compare/python/requirements/cpu.txt ./crates/device/python
export JAX_PLATFORMS=cpu PYTHONPATH=research/jax:examples/accelerator:crates/bench/compare/python
core=$(python3 -BS -c 'import os; print(min(os.sched_getaffinity(0)))')
```

Before a long run, compare the same [small decision](../../examples/accelerator/take_away.py) with `--backend native` and `--backend jax`, using `--device cpu --batch 1 --budget 32`. Record the action and visits. Repeat with the same [Burn export](../performance/planners.md#frozen-neural-evaluator) via `--weights`. Charge Rust for building the prediction table and JAX for evaluating the network during expansion. Count model rows and any rebuilds after training. Run the [binding checks](../../scripts/check/learning) with `PATH="$work/cpu/bin:$PATH" scripts/check/learning bindings` and record skips.

## Check Search Decisions Before Speed

```sh
d=crates/device/bench
taskset -c "$core" "$py" -B "$d/planners.py" --workers 1 --repeat 60
taskset -c "$core" "$py" -B "$d/planners.py" --workers 1 --repeat 60 --reconsider
taskset -c "$core" "$py" -B "$d/regression.py" --workers 1 --blocks 16 --repeat 57 \
  --case single-tree forest parallel tracking-multi tracking-multi-packed root-uct-multi \
  --gate --json "$work/affine.json"
```

| Comparison | What Must Agree |
| --- | --- |
| [Three planners](../../crates/device/bench/planners.py) | Match identical cyclic tables, empty trees, Gumbel values, zero noise, and the cap of 16. Require identical actions and visit counts against the [project JAX code](../../research/jax/arbolearn_jax/) and absolute error at most `2e-6` on the four floating fields. |
| [Mctx schedule](../performance/planners.md#compare-the-visit-schedule-with-unequal-priors) | Use `--reconsider` for the matched schedule with unequal priors. Require identical actions and visits. Compare root values, improved policies, and visited Q within `2e-6`. Missing Q and policy values follow different conventions. On the fixed schedule score Mctx separately by legality, optimal moves, and regret against value iteration. |
| [Affine search](../../crates/device/bench/_regression/workloads.py) | Compare Device with JAX using Standardized values and the same model and allocation. Require equal input digests, actions, and visits, plus finite f64 fields within `2e-12`. Keep both indexed and packed JAX results. |

The [table comparison](../performance/planners.md) prepares JAX roots before timing. Rust receives host indices. Its summary lacks individual call times. Treat the rotated calls as descriptive. The affine cases cover one, 65, and 1,024 roots plus alternative rules that previously [exposed CPU slowdowns](../performance/regression/cpu-search/rounds.md#direct-jax-comparisons). On x86-64 and AArch64 repeat with `--workers 4` after widening the affinity mask to four cores. Check [ties and precision](../performance/planners.md#precision-and-ties) separately.

For a game check, run `scripts/bench/compare -s -p strength -n 10 -l mcts -l mcts-puct -l mcts-uct -l mctx` as a smoke test. The [runner](../../scripts/bench/compare) manages separate Python environments and gives aggregate hit rates at 64, 256, and 1,024 visits. Its GPU peer supports timing only. To measure paired regret, retain each move and its [solved action values](../paired-benchmarks.md#endgames). Report the worst loss and count independent positions. Different rollout streams and policies limit this to a quality comparison.

Before quoting an advantage for a [resident forest](../../crates/bench/compare/compute/parallel/spread/README.md), time the same outputs from prepared state and from fresh inputs. Include one root, the 60-root take-away batch, an uneven last block, and a large one-step batch. Report independent roots per second and latency per batch. Include a duplicate to resolve short timings. If a peer has to rebuild a tree for a second read, separate that cost and explain which interface permits reuse.

Match the joint law of [scored draws](../../crates/bench/compare/compute/parallel/discoveries/README.md) and the required replies. Count scored rows, batches, and dependent rounds. Include direct lookup, a cached full teacher, and one-shot scoring. Report the deterministic choice and any full policy target separately. Reuse of unchanging replies must be available on both sides.

## Check Training and Inference

```sh
t=crates/bench/compare/training
a="$t/supervised/alpha"
target=${CARGO_TARGET_DIR:-crates/burn/target}
cargo build --locked --release --manifest-path crates/burn/Cargo.toml --target-dir "$target" \
  --no-default-features --features cpu-fast,mlp-plan --example supervised --example q_control
bin="$target/release/examples"
taskset -c "$core" "$py" -B "$a/run.py" "$bin/supervised" "$work/alpha"
python3 -BS "$a/review.py" "$work/alpha"
```

Run the review even after a numerical failure. Keep the 144 cases, including the [20 historical failures](../../crates/bench/measurements/samples.md) (`../../bench/compare/training/supervised/alpha/results.tsv`). Compare optimized Burn and the fixed MLP plan separately with native JAX. Use batches of 1, 17, and 128. Match the 32 timed updates, resident inputs, and loss reads. Pair step waits with compiled steps and grouped waits with a compiled scan. Check both orders at updates 0, 1, 33, and 129. Compare losses, parameters, and evaluation scores within [`5e-6 + 5e-5 × abs(reference)`](../../crates/bench/compare/training/control_metrics.py). Exclude failed cases from speed claims and retain their held-out scores and labels.

```bash
fit=(taskset -c "$core" "$py" -B "$t/control.py" "$bin/q_control" --workers 1
  --task lake cliff inventory --method double --seed 41 --steps 12 --sync 8
  --blocks 14 --repeat 45 --infer-repeat 51 --order-seed 76210 --gate)
"${fit[@]}" --reference "$bin/q_control" --json "$work/aa.json"
"${fit[@]}" --json "$work/pairs.json"
python3 -BS "$t/control_evidence.py" --margin 0.05 --check --aa "$work/aa.json" "$work/pairs.json"
```

This short [paired check](../performance/regression/pairs.md) uses a fixed replay, fresh optimizers, and an eight-step copy interval. The [default interval](foundations.md#what-should-a-learner-remember) is 100. Compare the full loss vector, legal Q, and exported weights. Only the last call of a request supplies its outputs. The timing gate can flag a slowdown even inside the practical margin. Save the [margin report](../../crates/bench/compare/training/control_evidence.py) and distinguish its exit codes for success (0), excessive slowdown (1), invalid input (2), and inconclusive evidence (3). Separately repeat the [1,024-update quality protocol](../../crates/bench/compare/training/quality/README.md) with identical initial parameters, legal order, replay, and target copies. Report starting and mean returns, loops, and worst regressions by independent seed. Keep precomputed Adam corrections diagnostic. Test [continuing updates](../performance/burn/profiling/a16-live-groups/published/README.md) and recovery with live optimizer and target state.

## Account for Startup and GPU Use

Measure process launch, imports, input preparation, compilation or graph capture, first synchronized output, and warm calls separately. Distinguish cold caches, process restarts with cached code, and a new shape. The supervised first request includes three warmup fits. Use private cache directories for cold trials and log cache hits and recompilations. Report JIT compilation separately whenever the worker exposes it. Record elapsed time from launch separately when existing timers omit it.

Only test CUDA after identifying a bottleneck. Use a separate [CUDA environment](../../crates/bench/compare/python/requirements/cuda.txt), [release wheel](../design/device.md#call-rust-from-python), and idle GPU. Replace the CPU platform override with `JAX_PLATFORMS=cuda` and set `XLA_PYTHON_CLIENT_PREALLOCATE=false`. Change `py` to the CUDA interpreter and use new output paths. Add `--cuda 0` to both search drivers with one worker. Give both peers the same two host CPUs for the main comparison. Repeat on one host CPU as an [affinity control](../../crates/bench/compare/compute/parallel/affinity/README.md) and report the two settings separately. For Burn use the [two-CPU graph comparison](../performance/regression/pairs.md#reproduce-a-timing-gate). Compare against a compiled scan and the [static JAX fit](../performance/burn.md#compare-the-same-observable-work) at fixed shapes. Check transfers and synchronization through the last required output. Separate host actions, full reports, and resident pipelines.

For N requests estimate total time as first completed request plus (N − 1) times warm mean latency. Include data movement and batch formation in the user path. Check N = 1, 10, 100, and 1,000 where affordable. Verify the estimated crossover with actual runs on both sides. Leave it unresolved if the measurements fail to bracket it. Report rows per elapsed second, CPU seconds, billed GPU time, peak RSS, and sampled device memory separately.

## Decide What the Evidence Supports

Keep raw pairs and failures outside Git under [the measurement rules](../../CONTRIBUTING.md#sharing-measurements). Report pooled P50 and nearest-rank P95, paired Rust/peer ratios, and simultaneous 95% intervals. Never count repeated timings as new decision samples. Use [Holm tests](../performance/regression.md#tests-and-intervals) for slowdowns. Treat persistent search blocks as potentially correlated. Confirm with fresh process pairs and an identical-build control. For the proposed 5% slowdown allowance on control training and inference, require both latency upper bounds at most 1.05 and the [pooled and deletion checks](../performance/regression/pairs.md#screen-a-preselected-slowdown-margin). For two-sided equivalence also require both lower bounds at least 1/1.05. Missing bounds, control drift, or insufficient precision leave parity unresolved. A speed result applies only to its passing workload, completion boundary, and platform.
