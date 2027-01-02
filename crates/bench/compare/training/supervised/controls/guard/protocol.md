# Gradient Validation During a Grouped Adam Update

## Question

Can a grouped CUDA update check each reduced gradient while loading it for Adam, eliminating one launch per update without weakening validation? Compare a prototype with the separate [gradient check](../../../../../../burn/src/_adam/check/cuda.rs). Both must return the same sequence of pre-update losses and abort an entire publication on the same failures.

## Paired Work

Use one otherwise idle A16 and Rust release builds of the same source with `profile-rolling,cube-blas`. Only the prototype moves validation into the grouped optimizer. Keep the f32 bias correction, learning rate, target schedule, gradient limit, private slots, loss recording, and completion boundary unchanged. The same templates serve labelled and masked policy updates. Exercise those learners with library tests before drawing conclusions from the supervised timing panel.

Run [the paired worker](../../variants.py) with the prototype first and the original as the reference. Use `--cuda --rolling 8 --columns --reference-columns --seed 8501 --pairs 12 --repeat 31`. This fixes the [resident layout and timing boundary](../columns/protocol.md#boundary-and-checks) for both sides. Measure the three established workloads with 12 fresh seeds each and six pairs in each order. Permute task order within a seed and use separate worker processes. Keep setup and the first request apart from the 31 timed observations per worker.

## Decision

Keep every trial, including failures and clock changes. For each case require the original checks at steps 0, 1, 33, and 129 across all 12 pairs before summarizing performance. Inspect differences even within tolerance. Report medians of paired P50 and P95 ratios, counts below one, throughput, setup, first request, host RSS, and sampled device usage. A device sample cannot establish a peak. Do not infer a speedup against JAX by combining ratios from other panels.

Assess whether the mechanism consistently reduces work and whether timing changes justify additional code across tasks. Check gradients that are finite but overflow when squared, invalid gradients outside the first parameter group, and successful reuse after a rejected update. Preserve the independent validation path for updates outside grouped replay.
