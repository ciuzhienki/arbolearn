# Grouping Adam Updates in a Fixed CUDA Graph

The `group_record` prototype reduced the wide fit's paired median time by **5.4% to 7.7%** against the earlier Burn build. Burn had lower warm medians than JAX with one row but **higher medians on all three wide workloads**. These measurements apply only to the prototype.

## What Changed

Each timed call ran a complete Double DQN fit from the same weights and fresh Adam state. Both workers kept the seed 41 replay on the device, checked gradients, refreshed the target every eight updates, and completed the final update and loss read before the timer stopped. Burn recorded the fixed sequence in one graph and packed only live successors. JAX 0.12.2 compiled a dense scan.

In the [Burn comparison](../../../../crates/bench/measurements/samples.md) (`../ab.csv`) `rec-ab-wide`, the prototype `6d71fc50dc50` ran against `70feae795d44`. The paired median ratios were 0.923 on lake, 0.946 on cliff, and 0.930 on inventory. The corresponding P95 ratios were 0.922, 0.945, and 0.930. Reported Q values, losses, and exported weights agreed exactly. Neither binary reported the later `grouped_adam` flag.

The [node traces](../../../../crates/bench/measurements/samples.md) (`../traces.csv`) compare `ltv-*` (`334eaf0fd98c`) with `group-*` (`150afe319de0`). Each row uses the same task and replay digest on both sides. Counts are **per fit**, before / after. The host issued one graph launch either way. Inside the graph, one Adam kernel per update handled both weights and both biases in place of four kernels. One gradient check per update remained.

| Trace Suffix | Task | Updates × Rows × Hidden | Fits per Trace | Adam Kernels | All Kernels | Matrix Kernels |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `one` | Inventory | 35 × 1 × 7 | 11 | 140 / 35 | 728 / 623 | 307 |
| `small` | Lake | 35 × 17 × 31 | 11 | 140 / 35 | 833 / 728 | 307 |
| `wide` | Lake | 128 × 63 × 95 | 3 | 512 / 128 | 3,284 / 2,900 | 1,122 |

Each fit downloaded one loss vector of 140 or 512 bytes. The warm ranges had no uploads, driver allocations, or module loads. Node tracing affects latency. The timing runs below used separate processes without the profiler.

## Compare with JAX

The [training results](../../../../crates/bench/measurements/samples.md) (`../control.csv`) use `150afe319de0` and JAX worker `d61c0e5ed42b` on [HW5](../../../../crates/bench/measurements/hardware.md) with two logical CPUs. `group-jax-one` used 12 fresh pairs per task and `group-jax-wide` used 10. All [66 pairs](../../../../crates/bench/measurements/index.md#burn-cuda-updates) ran one worker at a time, with balanced order and 1,590 MHz at all four training endpoints. Endpoint readings can miss changes within a block.

Times pool warm calls and give **Burn / JAX** in milliseconds per fit. Rates divide transitions per fit by the pooled median. The ratio columns take the median across pairs of each block's Burn time divided by its peer's time.

| Shape | Task | Median | P95 | Median Ratio | P95 Ratio | Transitions per Second |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| One | Lake | 1.143 / 1.522 | 1.165 / 1.723 | 0.752 | 0.723 | 30,613 / 23,002 |
| One | Cliff | 1.253 / 1.620 | 1.276 / 1.711 | 0.774 | 0.748 | 27,935 / 21,608 |
| One | Inventory | 1.232 / 1.320 | 1.251 / 1.473 | 0.930 | 0.881 | 28,417 / 26,517 |
| Wide | Lake | 9.535 / 9.015 | 9.556 / 9.968 | 1.059 | 1.039 | 845,689 / 894,544 |
| Wide | Cliff | 10.528 / 9.330 | 10.548 / 9.554 | 1.129 | 1.112 | 765,969 / 864,348 |
| Wide | Inventory | 9.757 / 9.480 | 9.784 / 9.797 | 1.029 | 1.015 | 826,452 / 850,641 |

Each run applied Holm correction to 12 one-sided tests across training, prediction, and both metrics. The wide run failed on all three training medians and cliff P95 (adjusted p = 0.01172 each). Burn was slower in all ten pairs for each of those metrics. Lake and inventory P95 each had seven slower pairs despite lower pooled P95s (adjusted p = 1). The one-row run found no regression. The test cannot establish equivalence or prove a speedup.

Peak host RSS across workers reached 365 / 778 MiB for one row and 377 / 795 MiB for wide fits. Maximum sampled GPU residency was 144 / 376 and 158 / 380 MiB respectively. These snapshots can miss temporary allocations. Median setup plus first fit ranged from 507 to 628 ms for Burn and 1,431 to 1,646 ms for JAX with one row. The wide ranges were 1,222 to 1,281 ms and 1,980 to 2,092 ms. Each sum includes graph recording or first compilation and excludes process launch.

Maximum absolute gaps were below 0.0000573 for legal Q values, 0.00000573 for losses, and 0.00000427 for online and target weights from separate verification fits. All reported greedy actions agreed. One seed cannot establish policy stability.

## What the Guarded Build Verified

In `q_safe` (`708746ff9f56`), only the [fixed graph recorder](../../../../crates/burn/bench/q_control/graph.rs) gives a fresh, private optimizer a live [queue](../../../../crates/burn/src/_adam/cube.rs). It retains input and output storage until launch and groups up to four updates to distinct tensors. The destination device, service, stream, first-use status, and Adam coefficients must match. A mismatch or a fallback to ordinary Adam drains pending work. The [fit](../../../../crates/burn/src/_adam.rs) submits every remaining write before a target refresh or the next step. Dropping the queue owner disables deferral on all optimizer clones.

The [warm traces](../../../../crates/bench/measurements/samples.md) (`../traces.csv`) showed one graph launch and one loss download per fit. Each update ran one `step_kernel_group_` kernel and one `guard_` kernel. At the same replay digests as the prototype, `safe-one`, `safe-small`, and `safe-wide` reproduced 623, 728, and 2,900 kernels per fit respectively. The additional `safe-cliff` trace used the wide shape on cliff. Both wide traces recorded 1,122 matrix kernels and downloaded 512 bytes per fit. The two shorter traces each recorded 307 matrix kernels and downloaded 140 bytes per fit.

**Both public-path timing checks were inconclusive.** `safe-ab-burn` and `safe-ab-gradient` compared each incremental path against the same path in `70feae795d44`. Adam ran outside the recording. Each fit completed 12 updates one at a time with 17 rows and 31 hidden units. Across eight fresh pairs per task, the reported losses, Q values, greedy actions, and exported online and target weights agreed exactly. Only 8 of 24 training pairs for eager Burn and 7 of 24 for gradient replay met the 5% clock limit. Both runs therefore provide correctness evidence only.

## Repeat the Protocol

Use a fresh [release build](../../../../crates/bench/compare/cubecl/README.md#use-the-public-cuda-service-with-unmodified-dependencies) of the revised code. Run the graph and gradient checks on the target device. Check [library mappings](epilogues.md#check-both-workers-with-a-single-copy) for both workers and record new executable and replay digests.

```sh
bench=crates/bench/compare/training
python3 "$bench/control_profile.py" --program "$target/cube-lt" --workers 2 \
    --task lake --method double --engine graph --inference graph --boundary fit \
    --steps 128 --batch 63 --hidden 95 --sync 8 --warmup 115 --repeat 3 \
    --gemm-symbol gemm,gemv --sample-clocks --output "$target/adam-nodes" \
    > "$target/adam-nodes.json"
python3 "$bench/control.py" "$target/cube-lt" --cuda --workers 2 \
    --task lake cliff inventory --method double --seed 41 --sync 8 \
    --engine graph --inference graph --boundary fit --first-operation train \
    --precondition-with-training --warmup 2 --warmup-ms 1400 --blocks 10 \
    --steps 128 --batch 63 --hidden 95 --repeat 29 --infer-repeat 67 \
    --gate --diagnostics --isolate-workers --order-seed 76210 --max-clock-spread 0.05 \
    --json "$target/adam-wide.json"
```

Check `build.grouped_adam` and the [kernel counts](../../../../crates/bench/compare/training/control_profile_checks.py), including `step_kernel_` and `guard_`. For builds with `split_adam_kernels`, the checker also requires every update in the fixed graph to use `step_kernel_group_`. Other engines must have zero launches of this symbol. For one row, use `--steps 35 --batch 1 --hidden 7 --warmup-ms 1300 --blocks 12 --repeat 79 --infer-repeat 359` in a separate timing run. For a Burn comparison, add `--reference` with a matching build that updates parameters separately. Use a new output name for each run and retain the wide results even when the gate detects a regression.
