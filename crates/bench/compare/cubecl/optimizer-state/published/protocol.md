# Continue Training from Published Adam State

Freeze the following comparisons before reading the timed panels. The paired replay and smoke tests check the measurement path first. Use the [existing trajectories](../live/README.md), their original thresholds, two prefix updates, eight warmup groups, 64 measured groups, and one ordinary final update. Both Rust arms use the `alias` projection layout. All processes keep weights and batches on the device between calls. The model sees the same legal action order and the same alternating inputs.

## Comparisons

1. On Lake, run `alias published jax4`. Test whether the published optimizer can continue training in a recorded graph while preserving the full Rust trajectory. Compare it with the optimizer patch on the same graph and with the original JAX scan.
2. Run the same panel on Cliff. This uses DQN with a different batch size and refresh schedule. Retain any deviations from the published numerical limits.
3. On Lake, run `jax4 vjp naive` with the [two alternative JAX layouts](joint/README.md). Compare both with the original JAX scan. This changes the Double DQN projection. Cliff has no online successor selection.

Use the [balanced process runner](../live/layouts/run.py) and leave its seed at 95001. Run all six orders twice per panel in fresh processes on one exclusive card. Start one worker at a time. Keep compilation, profiling, CPU scoring, and file transfers outside the measurement window. Retain the two independent `jax4` sets. Report any disagreement between them separately. A direct comparison of two workers requires both in the same panel.

## Validation and Costs

Preserve the complete replay from the patched Rust reference as the anchor. The Rust checks require bitwise agreement on the losses and parameter snapshots, including the ordinary final update. Each JAX worker checks against both reference paths. Require absolute tolerance 5e−6 and relative tolerance 5e−5 as in the original worker. Any failed process disqualifies that arm for the entire panel. Keep diagnostics and the whole set of trials. Never estimate a speedup from the passing subset. A failed build or interrupted panel must be retried separately.

Use each process as a sampling unit. For every eligible comparison report latency at P50 and P95, update throughput, process peak RSS, and the paired ratios from the [original analysis](../live/summary.py). Separately report the one-time duration to adopt optimizer state. Include rebinding metadata and publishing results in group times. Do not add an adoption cost to every update. GPU allocator counters on one implementation cannot establish a cross-runtime device memory advantage.

Rescore all final policy checks on the CPU as in the original projection comparison. These two seeds test continuity and potential drift. A performance result here cannot establish stability on a population of tasks.
