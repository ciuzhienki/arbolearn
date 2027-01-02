# CliffWalking Repeat and Earlier Policies

After reviewing the [long run](../README.md), repeat every CliffWalking case on the same GPU with fresh processes. Keep both methods, all six seeds, all three workers, and every other setting. First repeat 1,024 updates. Then run 896 and 960 from the same initialization. Keep failures. Do not select a time or tune a method on these results.

Compare every f32 loss, final Q, and both final parameter digests at 1,024 with the first run. Check earlier loss prefixes within each worker before interpreting earlier policies as snapshots. Report how often the start reaches the goal, how many trials change that result across these three lengths, and how often the greedy actions change. Count each method and seed once for changes. Preserve the cases for inspection. No timings. A repeat measures reproducibility here, without identifying any operator that caused a difference.
