# Reuse Successor Scores While the Target Network Is Frozen

A fixed replay exposes repeated successor observations. Keep the online network and all updates sequential. Share only the target projection between steps with the same target weights and the same live row count. On [HW5](../../../measurements/hardware.md) this reduced warm Double DQN fit time by 13.7% and 13.5% against the [Lt graph](../turing/README.md). **Experimental patch for frequent reuse.** Setup costs more, one HW4 confirmation missed the speed criterion and the benchmark repeats the same fit from the same initial state. No savings are established for an evolving replay, a one-off training job, or a different model.

## What Changed

[Concatenation](narrow.patch) changes the matrix dimensions. It met the numerical tolerances on both GPUs but changed ten of 22 fits on each. A [controlled intervention](rounding.md) reproduces this on HW4 even when each step still computes its own projection.

[Equal shapes](slots.patch) retain each original projection size. A group of steps with m live rows can share an m-row table if all its features together have at most m distinct bit patterns. A row in this table represents only its features. The warp still reads the original rewards, discounts, legal ranks, and independent online selector at their original positions. The actual target copy bounds the lifetime of the table. [Conditions](repair.md) and [tests](fixtures.rs) cover masking, signed zeros, short groups, terminal steps, and synchronization. This prototype reads features back to the host, constructs and uploads tables, and retains their inputs and maps. These costs enter setup and memory.

Across 22 development, 36 validation, and 216 confirmation pairs on **each** backend, the correction preserved every recorded loss, legal Q value, final online and target parameter, greedy action, and quality measure. The [independent reader](independent.py) also checks repeat stability of recorded losses and scores, signed zeros, and the assignment of the two worker builds in validation and confirmation. Each confirmation covered 442,080 paired words per backend. This is measured agreement under fixed build and hardware conditions. Identical dimensions alone cannot guarantee it on other backends.

### Timing Decision

Use the [original protocol](plan.md), [independent hardware registration](transfer.md), and [cost detail](cost.md). Numbers below are candidate time divided by control time. Within each seed use a geometric mean over three tasks and two Double DQN sizes. Each process supplies the 11th and 20th ranked warm times of 21 fits. Brackets give the second and eleventh seed ratios among twelve. Validation used four seeds and only point thresholds.

| Device and Panel | Median | P95 | Setup Plus First Fit | Process Wall Time |
|---|---|---|---|---|
| HW4 validation | 0.940 | 0.935 | 1.026 | 1.019 |
| HW4 A | 0.885 [0.832, 0.937] | 0.921 [0.793, 1.044] | 1.027 | 1.011 |
| HW4 B | 0.879 [0.854, **0.972**] | 0.946 [0.874, 1.024] | 1.022 | 1.005 |
| HW5 validation | 0.869 | 0.886 | 1.029 | 1.009 |
| HW5 A | 0.863 [0.860, 0.868] | 0.863 [0.845, 0.924] | 1.014 | 0.998 |
| HW5 B | 0.865 [0.863, 0.869] | 0.866 [0.862, 0.911] | 1.018 | 1.000 |

Both upper limits had to be below 0.95 and 1.05 respectively in each confirmation. HW4 B failed on the median. Both HW5 panels passed. The two-sided family miss bound across both hardware sessions is at most 208/4096 under independent seed units with a common population median per endpoint. Shared host conditions may correlate their clocks. All three tasks have been used repeatedly in development. Hardware and seeds changed. Task families did not.

### Work Saved

On the first HW4 development seed the [instrumented training graphs](count.py) had only kernel nodes. For Lake, Cliff, and Inventory, the 64-step baseline had 1,217 nodes and the correction had 1,169, 1,076, and 1,049. At 128 steps the corresponding counts were 2,433 versus 2,334, 2,151, and 2,097. The returns and sync-one controls were unchanged at 1,807 and 1,217. The short Cliff DQN graph also stayed at 662. The inference graph was counted separately. Node counts establish a mechanism, with no assumption that all kernels have equal cost.

In the [alternating diagnostic](interleave.md) with two long-lived processes on HW4 the pooled primary ratios were 0.882 and 0.848, with warm order ratios of 0.883 and 0.882. All outputs matched. This supports the mechanism under closer time pairing. Preserve the original independent-process failure. See [reproduction](reproduce.md) for commands and raw checksums.

The next useful test is to supply the compact features directly during batch preparation, then measure one graph capture serving distinct fits or fresh inputs with explicit invalidation. Reusing predictions across target changes or assuming a replay chosen in response to intermediate policies would invalidate the optimization.
