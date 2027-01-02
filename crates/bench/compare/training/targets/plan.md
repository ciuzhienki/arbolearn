# Share frozen successor predictions across updates

## Hypothesis

In a fully specified sequence of DQN updates, project the live successors of several steps through the same frozen network together. This can save device work in the graph on HW4 and HW5. The [baseline](../turing/README.md) already combines current rows and online selectors and reuses the selector after a target copy. Keep those optimizations. Only rows evaluated by the target network move across steps.

Let `k` be the completed update count at a target refresh. The input batches are known, so before step `k+1` we can form all the target scores for steps `k+1` through `k+sync`. The learner, current-state gradient, Double DQN selector, Huber loss and optimizer still advance in order. Each legal mask, terminal row and discount stays with its original batch. Use the actual target at entry, even for the first batch. No inference can cross a refresh. This identity requires a deterministic row-separable network, fixed preprocessing, unchanged target weights and no tracking of target gradients. New samples chosen from intermediate policies and per-step target mixing can break it. Floating point matmul can select a different reduction when the row count changes. A close action tie or near-zero hidden activation can amplify a tiny change.

### Development on HW4

Use the [frozen comparison sources](../turing/stage.py), Rust 1.101.0 in release with 16 codegen units and `profile-graph,resident,cube-adam,cube-root,cube-loss,cube-lt`. Use the accelerator environment of the [precision study](../turing/reproduce.md). Keep the physical GPU free of other work and reserve two host threads for the recording processes. Allow other CPU work and disclose it. Compare independent processes. The prior measured Lt worker is the primary control. The unmodified graph, CPU schedule, default learner, direct matrix products and four JAX modes are characterized in the preceding comparisons. Retain a same-source negative control with no cross-step sharing at sync one. Report warm, setup, first, setup plus first, whole process, allocator and resident memory separately.

Start with a single projection per interval and narrow its result. Allow one targeted implementation correction for memory, delay or numerical issues, including use of offsets in the root reduction, and one different organization based on the synchronized online forward. A programming error permits a repair and full rerun of the affected development checks. Cap development at two GPU hours and three build hours. Try the existing control seed 41 and known difficult Inventory input 76203. Check the two primary Double DQN shapes, an irregular shorter DQN fit, the returns negative control and sync one. Include a final partial interval. Inspect a memory trace or a kernel count where possible. Require an observed mechanism and retain numerical mismatches before deciding whether to advance.

### Independent inputs

Use Lake, Cliff and Inventory, rate 0.004, gamma 0.95, sync eight. The primary cases are Double DQN with 64 updates of 64 rows and hidden width 64 and with 128 updates of 63 rows and width 95. Include DQN with 35 updates of 17 rows and width 31 as a secondary task. Use the [seed mapping](../turing/screen.py) with four validation seeds then two disjoint panels of 12, in order. SHA-256 commitments in that order are

```text
b6421e4d02d4e0631c8fef14ee7daa18b0d79487a006d2f8dd92b498845980e1
42f18c69f6c52e7ad78a23599c7044c7b6934bb90d04e6440f75a700f6db7164
ba7d1831d060dbc5c286e71e0f4d3216f843791f2e6d3af0dfa8b12614cc1acf
```

Select one implementation on development by correctness first then pooled time ratio on the six primary cases. Use [the precision worker schedule](../turing/graphics.py) alternating order by seed index plus case index, 21 timed fits after first call, three warmups and at least 80 ms additional work. Capture all weights, losses, policy quality, predictions and memory. Use one new process per arm and input. Keep failed runs. Permit a documented operational repair on identical seeds. Cap each panel at 90 GPU minutes. No tuning on validation or confirmations.

For each seed take geometric means across the six primary cases of candidate/control for median and 20th ranked fit time per process. Use median seed ratios, limits 0.95 and 1.05. Require validation point estimates and then confirmation upper limits below these thresholds. Use ranks 2 and 11 of 12 for each panel. The two-sided family miss bound for four endpoints is 104/4096 for independent units. Host load can correlate them. Inspect every task median over 1.05, per-order ratios, individual losses above 10%, cold or memory regressions above 15% and time to recover setup. Report the DQN application separately.

Require identical replay inputs and headers describing the same training configuration. Classify exact f32 agreement by all stored loss, score and parameter values, including the sign of zero. Separately check every result against the existing strict comparison tolerances and report maximum gaps, greedy actions, mean and start returns even on a failed comparison. A decision change, unexplained numerical failure or validation timing failure blocks product use. Investigate the earliest divergent step. A failed correctness gate leaves unopened panels available for a new, separately registered investigation. A speed benefit with rounding differences is evidence for the architecture only. No change to default training, search, or the previous T4 recommendation follows automatically.
