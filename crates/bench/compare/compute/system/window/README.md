# When Recovery Changed Inventory Training

**The timing study stopped after an Arm numerical failure.** The [protocol](protocol.md) requires every online model, target model, and interrupted training run to agree with ordinary CPU training. This registration is ineligible for timing conclusions on either processor. The [separate follow-up](../guarded/protocol.md) changes how the training code treats a projection table with only one distinct feature.

## What Failed

On the fourth seed in blind A, 126228760, the Arm process finished Eight, then reached Mix. The resumed two-update rule and Cursor produced [different digests](../../../../measurements/samples.md) (`mismatch.tsv`) for the loss trace and final state. Their greedy actions still agreed at all 13 stock levels for both the online and target models. The uninterrupted cursor agreed with the x86-64 run on both digests and both sets of actions.

Cursor updates directly from each batch, without a projection table. The [original test](mod.rs) compares each fit with Cursor after running all arms, with recovery last. All ten ordinary fits, including uninterrupted Pair, agreed. Only the eleventh fit, Pair with three restarts, differed. The saved digests cover all 384 losses and the final state. They do not identify a first differing update. The process exited with status 101. The 29 earlier Arm observations, including 16 from calibration and the completed Eight observation, agree with the corresponding x86-64 inputs, losses, states, and actions. We retained the failure and made no further attempt under this registration.

The [work ledger](../../../../measurements/samples.md) (`stopped.tsv`) counts only observations for which every arm agreed. All four x86-64 panels completed with 3,584 measured fits and 15.09 seconds in those fits. The panels took 39.80 seconds, including warmup. On Arm, calibration took 1.41 seconds including warmup. Its 64 measured fits took 0.42 seconds. The 143 completed blind fits on Arm took another 0.90 seconds. The 207 agreed Arm fits sum to 1.31 seconds. These Arm times are lower bounds on the work spent before stopping. The fourth child also completed all ten regular Mix fits and the interrupted fit before it checked their outputs. The failure discarded their timing records. The partial total also omits warmup, preparation, and checking. The incomplete panel has no wall clock record.

## Why One Row Matters

The CPU implementation can project all distinct features in a table once per update, then gather predictions in the original order. After an interruption, it rebuilds only the unfinished part of the table. [Reconstructing the inputs](../../../../measurements/samples.md) (`cuts.tsv`) identifies a change of shape at the first cut.

| Updates Completed | Batch | Updates Left in Span | Original Feature Count | Rebuilt Feature Count |
|---|---|---|---|---|
| 31 | 4 | 1 | 10 | 1 |
| 196 | 8 | 28 | 13 | 12 |
| 289 | 16 | 31 | 9 | 9 |

At 31 the only remaining input is stock zero. The second cut also changed the projection width, from 13 rows to 12. At the third cut the width stayed at nine, which alone tells us nothing about row order. The [restart check](index.rs) compared the saved state immediately before and after each restart. It passed each time. Rebuilding the projection table for the next update happened after that check.

A separate [arithmetic test](row.rs) uses the project's [matrix product](../../../../../burn/src/_matrix.rs) and the same locked dependency. With `e = 2^-23`, consider the dot product `1/16 + ((1+e)/16) * (e-1)`. Rounding the product to binary32 first cancels the entire sum. A fused multiply and add gives exactly `2^-50`.

| Processor | One Row | Two, Four, or Ten Identical Rows |
|---|---|---|
| Arm, [HW1](../../../../measurements/hardware.md) | 0 | `2^-50` |
| [HW4](../../../../measurements/hardware.md) | `2^-50` | `2^-50` |

The [recorded bits](../../../../measurements/samples.md) (`arithmetic.tsv`) show this pattern at inner and output dimensions 3 by 2, 13 by 127, and 13 by 128. These are outputs after applying ReLU. A zero there can hide a negative intermediate. We did not measure 9, 12, or 13 rows in this example. The standalone program used `rustc -O` with the original matrix dependency. This leaves compilation context and inlining different from a full training build. The arithmetic test ran on a different CPU than training on [HW8](../../../../measurements/hardware.md). In version 0.19.0 of `gemm`, transposition permits the single-row case to take a matrix-vector path. In the Arm implementation, scalar accumulation there and fused vector operations in the wider kernel can round differently. Even identical feature bits can therefore give different activations after regrouping. The original failed fit retained no per-operation trace. This example establishes a mechanism without locating the first differing arithmetic operation or even identifying the responsible cut. Other row counts may also change which kernel executes. A guard for a single row cannot guarantee agreement across all shapes. The [single-update follow-up](../single/README.md) isolates projection width on new inputs and checks the training update directly.

## Scope of Verification

Use the [reproduction guide](reproduce.md) for ordinary tests, a strict check of the retained evidence, and the standalone arithmetic test. The [failure verifier](failure.py) reports the numerical failure explicitly. The [original reviewer](review.py) continues to reject incomplete timing studies. The diagnostic code has a [separate source list](diagnosis.sha256) and leaves the original [registration](source.sha256) unchanged.
