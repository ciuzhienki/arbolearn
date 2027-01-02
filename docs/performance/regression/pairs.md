# Paired Timing for Control Learners

Use [control.py](../../../crates/bench/compare/training/control.py) to compare Burn and JAX on the same replay. For two Rust builds, add `--reference` with the second executable. The [planning driver](../regression.md) shares the statistics but has its own command line.

## Reproduce a Timing Gate

Build the [release example](../burn.md#reproduce-the-fit) with graph support. Run from the repository root on one CUDA GPU with two available host CPUs. This example fixes the replay and changes the order of measurement across pairs.

```sh
bin=crates/burn/target/release/examples/q_control
out=$(mktemp -d)
python3 crates/bench/compare/training/control.py "$bin" --cuda --workers 2 \
    --task lake cliff inventory --method double --seed 41 --steps 12 \
    --engine graph --inference graph --first-operation train \
    --precondition-with-training --warmup 2 --warmup-ms 1100 \
    --blocks 14 --repeat 45 --infer-repeat 51 --order-seed 76210 \
    --gate --diagnostics --max-clock-spread 0.05 --json "$out/pairs.json"
```

* `--gate` implies `--fresh-pairs` and `--check-trace`. Each worker supplies one measured block per operation. Fresh CUDA pairs default to isolation. One worker exits before its peer starts. Fresh processes can still share cached code and a warm device.
* By default Rust and the peer take turns going first. [`--order-seed`](../../../crates/bench/compare/training/control_config.py) implies fresh pairs without changing the replay seed. It flips half the complete groups of two pairs, rounded down, while keeping the first group fixed. Each group uses both orders. Rust leads the first pair to establish the replay. If the count is odd, Rust also leads the last pair. Check `starts[].first` for the realized order.
* Keep the operation order, input residency, host transfers, and CPU affinity fixed. Save the command, build features, binary and worker digests, replay digest, and JSON. For CPU JAX, compare the requested `jax_cpu_dispatch` with the worker's `jax_cpu_async`. Use `--jax-cpu-dispatch inline` or `async` for a separate dispatch experiment.

The timing family has four tests per task, method and seed, covering median and P95 for training and inference. Here the family has twelve tests. With ten independent pairs, nine slowdowns give `p = 11/1024`, above the first Holm threshold of `0.05/12`. Eleven of twelve give `13/4096`, below it. Later ranks can have larger thresholds. For illustration, `timing_gate_diagnostics` calculates first-step power assuming a 90% chance of a slowdown per pair. This assumption has no effect on the [decision or intervals](../regression.md#tests-and-intervals).

With enough distinct replay seeds, `--policy-gate` adds two tests per task and method to the same family. Each seed supplies one comparison of mean return and one of starting-state return. Repeating a seed in fresh processes adds no policy observations. Only gated timing ratios receive `family_interval`. Policy deltas have individual `median_interval` values.

## Audit a Saved Comparison

The [CSV exporter](../../../crates/bench/compare/training/control_table.py) recomputes paired timings from the recorded nanoseconds. It also checks the per-seed policy results and rebuilds the Holm family selected by the original flags, including runs that used only `--policy-gate`. A genuine regression stays in the table. A contradiction between the underlying measurements and a recorded summary stops the export before any rows are printed.

```sh
python3 -B -S crates/bench/compare/training/control_table.py --phase control "$out/pairs.json" > "$out/pairs.csv"
```

Older reports can omit the raw predictions, losses, or thread counters. The exporter checks the evidence available on both sides and leaves unavailable optional summaries blank. When either worker retains predictions or losses, the other must provide the matching column. The retained result may come from just one block. Its error cannot exceed the reported maximum across blocks. Even a successful audit cannot recover discarded intermediate updates or establish a check that the original workers omitted.

## Compare Memory Across Worker Pairs

```sh
python3 -B -S crates/bench/compare/training/control_table.py --phase control \
    --memory "$out/pairs.json" > "$out/memory.csv"
```

Each worker trains and predicts before the driver reads its memory, ahead of the extra weight check and policy scoring. The usual latency CSV repeats the same worker maxima on both operations. `--memory` reports each counter once per trial. The `isolated` column indicates whether the other worker had exited or had yet to start.

* `peak_mib` is the Linux worker's RSS high-water counter through the sample. It includes runtime startup, setup, compilation, and warmup.
* `resident_mib`, `anonymous_mib` and `anon_huge_mib` come from a single `smaps_rollup` read. These counts overlap. Page totals can exceed the batched RSS counter.
* `gpu_resident_mib` is a point sample of GPU memory attributed to the worker PID by `nvidia-smi`. Driver overhead and reserved pools contribute. The sample can miss temporary allocations. Neither peak GPU usage nor leaks can be established from a single read.

Both exports check each recorded maximum against the available worker readings. The maximum skips unavailable reads. Its two sides can come from different starts. Check the per-side counts and `paired_observed` for overlap. An explicit null indicates an unavailable reading. A missing historical column leaves its coverage unknown.

For each fresh process pair, divide the Rust reading by its peer's reading. `paired_ratio` is the median of these ratios. It requires positive values on both sides of every pair. The ratio stays blank for `shared_process` runs, `unrecorded` counters, older `summary_only` records, `incomplete` coverage and `zero` readings. The ratio is descriptive and adds no timing or memory gate.

## Screen a Preselected Slowdown Margin

Choose the largest acceptable slowdown before collecting data. The optional [evidence report](../../../crates/bench/compare/training/control_evidence.py) requires this fraction explicitly. The example uses 5%, so the limit for Rust time divided by peer time is 1.05.

```sh
python3 -B -S crates/bench/compare/training/control_evidence.py \
    --margin 0.05 "$out/pairs.json" > "$out/evidence.csv"
```

The command audits the same JSON as the exporter above and keeps the original Holm probability and regression flag. A statistically detectable 1% slowdown can still meet a 5% margin. Conversely, a nonsignificant result can leave the margin unresolved. By default any valid set of rows exits successfully. The original `--gate` remains independent.

Add `--check` for a timing regression job. It writes the same CSV before returning the result. Keep the original numerical and policy checks in the job.

| Exit Code | Meaning |
| --- | --- |
| 0 | All comparison metrics met the margin. |
| 1 | At least one comparison exceeded the margin with sufficient evidence. |
| 2 | Arguments or measurements failed validation. |
| 3 | The result needs review. No comparison ran, a control had a warning, or a metric remains unresolved and none exceeded the margin with sufficient evidence. |

Any warning on a same-program control takes priority over the other timing results. Inspect its `reasons` before interpreting the comparison.

Each task, method, seed and operation has separate median and P95 rows. `paired_ratio` is the median of ratios computed within aligned process pairs. `family_low` and `family_high` give its simultaneous 95% sign interval across the original report's tests. `pooled_ratio` divides the two statistics computed over all calls. `drop_one_low` and `drop_one_high` give the range of pooled ratios after deleting each aligned pair in turn. These are sensitivity checks. The sign interval covers only the paired statistic.

| Status | Evidence for This Metric |
| --- | --- |
| `within` | The family upper bound, pooled ratio and every deletion ratio are at or below the limit. |
| `outside` | The family lower bound exceeds the limit. Pooled disagreement stays visible. |
| `unresolved` | Evidence is insufficient or a pooled check prevents a `within` result. |
| `control` | Both workers ran the same Rust executable and modes. |

Only gated process pairs with at least 20 calls per block and recorded family bounds can support either margin decision. The reasons distinguish `ungated`, `missing_family_interval` in older reports and `insufficient_pairs`. For 12 tests, eight pairs can reach the first Holm threshold but cannot give a finite two-sided family interval. A `pooled_conflict` puts the two point estimates on opposite sides of the limit. A `sensitive_to_one_pair` result changes sides on at least one deletion. For example, one stalled process out of 14 can dominate pooled P95 while the median paired P95 stays fast.

For an A/A control, repeat the original comparison with `--reference "$bin"` and write it to a separate file with `--json "$out/aa.json"`. Keep the device, workload, modes, pair count, warmup, and order settings fixed.

```sh
python3 -B -S crates/bench/compare/training/control_evidence.py \
    --margin 0.05 "$out/pairs.json" --aa "$out/aa.json"
```

`--aa` checks the full executable digests, both modes, and any recorded reference build metadata. Matching runs are also recognized in positional inputs. `control_shift` flags either point estimate above 1.05 or below 1/1.05 in this example. Investigate drift before drawing conclusions. The tool keeps reports separate. It neither pools machines nor adjusts a candidate's margin using a control. Check workloads and measurement conditions across files separately.

## Separate Startup from Warm Calls

Each worker runs its own initial `--warmup` calls per operation. The JSON retains their durations in `warmup_ns`. When workers coexist, initial warmup reverses the first measured order. For the chosen first operation, `ready_ns` adds setup and first call within each worker before taking the median. A training run may evaluate the model before the first explicit inference request.

`--warmup-ms` adds work before **each** measured block. It counts time inside worker calls. CUDA defaults to 1,000 ms with the timing gate and 250 ms for other fresh pairs. `--precondition-with-training` uses fits before both operations and requires CUDA, training first and a positive budget. Inspect `conditions` under `diagnostics` for actual calls and elapsed worker time. The [sampling summary](../../../crates/bench/compare/training/control_results.py) separates the first warmup call, the first measured call of each block and the sum of timed calls in that block.

For a [shared warmup check](../burn/dispatch.md#warm-a-small-gpu-workload), replace `--gate` with `--check-trace` and add `--no-isolate-workers --warmup-source rust` or `peer`. The chosen worker supplies only the extra work for both sides. This requires a positive CUDA budget. The report labels this `timing_scope` as `shared_warmup_sensitivity`. Compare with `self` under the same conditions. The timing gate accepts only `self`.

For the linked small workload, use `--batch 1 --hidden 7 --blocks 7`. Omit `--order-seed` and `--fresh-pairs` so both workers persist. Keep `--diagnostics` and omit `--max-clock-spread` to report endpoint matches without imposing a limit. Save a new JSON file for each run.

The trace check compares reported losses, legal Q values, and exported weights. Each request returns the final call's outputs. An intermediate discrepancy can disappear before the report.

## Check Coverage Before Interpreting Latency

Fresh CUDA pairs, `--diagnostics` on CUDA or `--max-clock-spread` request [SM clock readings](../../../crates/device/bench/_isolated.py) when NVML identifies one GPU. The driver samples immediately before and after each measured worker request. This window includes communication and can include scoring outside the timers. The four readings per pair give `(maximum − minimum) / maximum`. The example permits up to 5% spread per pair. Without a limit, `matched_ratios` uses exact matches. Equal endpoints can conceal changes inside the block. Every pair contributes to the gate.

On Linux, `--diagnostics` scans threads outside the clock reads. `--max-runnable-share` limits queued time divided by CPU plus queued time across matched threads per request. These times can overlap. Do not subtract them from latency. The last CPU observed at either end cannot rule out migration.

For a completed comparison, a missing observation or a limit violation under either explicit check gives status 2, taking precedence over a regression's status 1. The requested JSON retains both outcomes. Inspect the mismatches before drawing conclusions.

For a separate [Nsight capture](../burn.md#inspect-the-calls), `--sample-clocks` keeps only queries entirely between the first kernel start and last kernel end, or the corresponding graph endpoints. This window can include idle gaps. An empty list means no query qualified. A null value means the readings or their alignment were unavailable. Profiling can change latency.

### Sample Inside a Gradient Block

The separate [supervised update test](../../../crates/burn/bench/graph/planning.rs) alternates recorded and eager updates in one process. Set `test_bin` to the release Burn library test executable built without default features and with `cuda-graph,cube-loss,cube-adam`.

```sh
python3 crates/bench/compare/cubecl/gradient_clocks.py --interval-ms 10 \
    --json "$out/gradient.json" -- "$test_bin" \
    measure_recorded_supervised_updates --ignored --nocapture --test-threads=1
```

The [sampler](../../../crates/bench/compare/cubecl/gradient_clocks.py) retains raw readings and all 64-step blocks. `clocks.covered` requires consistent timestamps, valid readings on both sides, at least two complete interior reads, no missing readings in the span and a maximum gap bound of twice the requested period. The bound runs from the start of one query to the end of the next. Only complete interior reads determine the minimum and maximum MHz. Inspect `clocks.issues` for gaps or clock discontinuities. Coverage describes polling cadence. It cannot establish a hardware refresh period or independent trials.
