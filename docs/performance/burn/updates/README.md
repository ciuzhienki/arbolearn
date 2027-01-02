# Replaying One Update

The [step comparison](../../../../crates/bench/measurements/samples.md) (`../control.csv`) gives both learners the same resident Double DQN batches and a loss and state barrier after **each** update. The timed operation covers 12 updates. JAX compiles a step. Burn records the supervised forward pass, its backward pass, and validation. Successor selection and Adam remain live. The [fixed fit](../replay.md#a-fixed-sequence-of-updates) has a different compilation boundary.

[Search distillation](distill.md) uses the same recording for categorical and continuous actors. It keeps epoch order, short batches, and the trainer's per-step error handling.

[Training across group boundaries](continuous/README.md) keeps the model, optimizer, and target clock live between synchronization points. [Long runs](roots.md) show when Burn releases host graphs after recorded updates. [Fit length](scaling.md) compares the full training loop to JAX at two widths and two lengths. [Dense layers](epilogues.md) separates the effect of vendor epilogues from the cost of loading two copies of the same library.

For the fixed fit, see [grouped Adam](adam.md) and the [gradient and successor traces](adjoints.md). Grouping applies only while recording a complete fit with a private optimizer. The [shared projection](joint.md) joins current and successor rows. [Adam safety checks](safety.md) cover failed steps and restores.

For a non-power-of-two workload, see [the 37-step comparison](irregular.md). A learner can also call `CudaUpdate::fit` to train a group of batches in one transaction. [Grouped training traces](gaps.md) separate the number of CUDA waits, the transferred bytes, and the fraction of time the device is active.

## Check the Service and the Clocks

Three tasks used [HW5](../../../../crates/bench/measurements/hardware.md), two logical host CPUs, seed 41, and synchronization every eight updates. Each ratio is Rust time divided by peer time. The ranges cover the three medians of paired ratios. All pairs contribute, even if an endpoint clock differs by more than 5%. The [pair records](../../../../crates/bench/measurements/index.md#burn-cuda-updates) retain which ones failed that check.

| Trial | Peer | Rows × Hidden | Pairs per Task | Calls per Block | Median | P95 | Clock Matches |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `public-step` | JAX | 17 × 31 | 14 | 31 | 0.844--0.855 | 0.844--1.004 | 20/42 |
| `public-warm` | JAX | 17 × 31 | 8 | 31 | 0.805--0.831 | 0.784--0.886 | 24/24 |
| `actor-vs-public` | Earlier Rust | 17 × 31 | 10 | 39 | 0.929--0.952 | 0.872--1.045 | 4/30 |
| `actor-long` | Earlier Rust | 63 × 95 | 8 | 71 | 0.949--0.970 | 0.785--0.959 | 21/24 |

The process comparisons started fresh workers one at a time, using order seed 76210. Each side warmed itself for at least 1,100 ms, or 2,000 ms for `actor-long`. The `public-warm` diagnostic alternated blocks in persistent processes and used Rust to precondition the GPU. Its blocks share process state. None of these trials establishes a win over JAX under the isolated clock gate.

Clock filtering can select for host contention. The six matching cliff pairs in `public-step` had a median ratio of 1.258 and a P95 ratio of 1.300. Five of those six spent over 30% of Rust thread demand waiting to run. The share divides runnable wait by runnable wait plus scheduled CPU time. It excludes sleep. This is an exploratory split chosen after seeing the data.

| Trial | Rust Wait Share | Pairs | Matching Clocks | Median Rust Time | Median Ratio |
| --- | --- | ---: | ---: | ---: | ---: |
| `public-step` | Above 30% | 7 | 6 | 13.201 ms | 1.320 |
| `public-step` | At most 30% | 35 | 14 | 8.307 ms | 0.846 |
| `public-warm` | Above 30% | 7 | 7 | 12.639 ms | 1.164 |
| `public-warm` | At most 30% | 17 | 17 | 8.167 ms | 0.803 |

The association survives shared preconditioning. Other factors could also explain the delays. Keep every pair. Fix CPU placement and host eligibility before collecting new latencies. The [placement experiments](../replay.md#place-the-host-threads) vary the CPU assignment directly.

## Group Checks without Changing the Graph

The [Rust comparison](../../../../crates/bench/measurements/samples.md) (`../ab.csv`) combines two groups of synchronous service requests. The first checks staged writes before launching the graph. The second checks parameter writes and queues the scalar loss read. The caller still waits for that read, including when a write check fails. It commits the model and optimizer together on success.

Both builds agreed exactly on losses, weights, Q scores, and actions. In the [node traces](../../../../crates/bench/measurements/samples.md) (`../traces.csv`) `safe-grad` and `actor-grad` each made 108 replays across nine calls, 3,348 kernels including 972 matrix products, and 217 synchronization calls. Both downloaded 108 scalars (432 bytes), with no uploads, allocation calls, or module loads. GPU clocks differed. Use these traces for counts only.

The separate `input-ab` check included changing host inputs in inference. It compared the extra write checks against the earlier grouped path in 10 process pairs per task. All outputs agreed. Inference median ratios were 1.001--1.063 and P95 ratios were 0.999--1.020. Only 21 of 30 inference pairs matched clocks. Timing alone cannot establish that the checks are free.

The [policy experiment](../../../../crates/bench/measurements/index.md#burn-control) repeats pairs of 64 updates with seven changing batches. For `policy-actor` the recorded to eager ratios across 10 pairs were as follows.

| Network | Rows | Median | P95 | Blocks with Clock Coverage |
| --- | ---: | ---: | ---: | ---: |
| MLP | 1 | 0.333 | 0.428 | 14/20 |
| MLP | 17 | 0.411 | 0.516 | 19/20 |
| MLP | 63 | 0.424 | 0.543 | 17/20 |
| Residual | 17 | 0.267 | 0.334 | 15/20 |

The policy experiment compares two Burn paths in one process. It has no JAX arm.

## Reproduce the Paired Diagnostic

Build the [public CUDA provider](../../../../crates/bench/compare/cubecl/README.md#use-the-public-cuda-service-with-unmodified-dependencies). Use the same binary for the two JAX comparisons. New measurements have their own executable and replay fingerprints.

```sh
python3 crates/bench/compare/training/control.py "$bin" --cuda --workers 2 \
  --task lake cliff inventory --method double --batch 17 --hidden 31 \
  --steps 12 --sync 8 --engine gradient --inference graph --boundary step \
  --first-operation train --precondition-with-training --check-trace \
  --warmup 2 --warmup-ms 1100 --blocks 14 --repeat 31 --infer-repeat 769 \
  --max-clock-spread 0.05 --order-seed 76210 --gate --diagnostics \
  --json public-step.json
```

An unsuccessful gate can still produce a complete timing report. Inspect its status before aggregation. To repeat the shared diagnostic, omit `--gate` and `--order-seed 76210`, set `--blocks 8 --no-isolate-workers --warmup-source rust` and use `public-warm.json`. Export the pairs with `python3 crates/bench/compare/cubecl/conditions.py public-step.json public-warm.json`. The Rust comparisons pass the earlier executable to `--reference` and use the block counts above.
