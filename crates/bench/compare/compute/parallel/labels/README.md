# Reuse a Fixed Teacher in FrozenLake

[The example](../../../../../burn/examples/distill.rs) now computes one label per live state before collection. The model, discount, legal actions, search budget, and action rule stay fixed. Collection still determines which states enter the first audit fit. The second fit includes all live states.

## Results

[The plan](protocol.md) required identical behavior and at least 95% fewer teacher solves. Each of the 69 top-level calls in the recorded schedule finished successfully. The 1,024 actions and transitions, final random streams, ordered targets, 160 losses per fit, 709 parameters and student predictions matched across the original A, precomputed B, and borrowed lookup R. State 3 remained absent from the observed fit. [The fingerprints](../../../../measurements/samples.md) (`identity.json`) cover both fits.

Each solve used 32 visits. Counts follow from the recorded requests and the [CPU dispatch](../../../../../device/src/plan/repeated.rs) for this table and batch size. The example reduced collection and supplementation from 1,025 solves to 11, saving 98.93% of the 32,800 visits. Perfect grouping *within* each wave would still require 546 solves. Subsequent evaluation of the trained agent uses separate searches.

| Mode | Teacher B/A | Process B/A | Teacher B/R |
| --- | ---: | ---: | ---: |
| Local | 0.148 | 0.966 | 1.164 |
| Eight workers | 0.926 | 0.937 | 1.056 |
| Audit | 0.918 | 0.981 | 1.028 |

These are medians of six paired ratios. [The clocks](../../../../measurements/samples.md) (`summary.tsv`) include order splits. Reuse saves substantial teacher work. Training, evaluation and worker startup limit its effect on total time. The borrowed control often runs faster but needs extra machinery. The example uses the existing policy interface. Code layout and timing noise can also affect these small differences. This comparison establishes no general latency advantage.

## Limits

The final version C adds a guard against nonzero search noise. The timing table covers only A, B, and R. [Separate checks](backends.md) reproduced A's output in all three modes with C and rejected noisy reuse. On [HW4](../../../../measurements/hardware.md), A, B and C agreed within the backend for the teacher. Across CPU and CUDA the largest difference in the improved probabilities was below `1.22e-17` at state 13. The training inputs agreed after conversion to `f32`. This check did not time GPU training.

Computing labels up front works for this small fixed model with complete menus and many repeated observations. For changing models, masks, sampled teacher actions or random search perturbations, keep the report from the actual decision. Large state spaces can make a full table more expensive than collection.

## Review

From the repository root run `scripts/test/compute labels` with the offline archive available. It checks the recorded bytes and reconstructs the measured sources. For a new run see the [collection commands](protocol.md#reproduction).
