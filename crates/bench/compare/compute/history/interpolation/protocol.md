# Can Replay Choose an Average for Unseen States?

The [Burn comparison](../../stream/choice/protocol.md) evaluates candidates from transitions already consumed in training. Here we test the pooled estimate on states that no transition or selection probe has visited. We ask whether it beats tuned static averaging and whether a smaller empirical table can do as well.

## Predictions and Selection

Use the [original CPU learner](../protocol.md) with Huber on Dispatch and Reserve. Keep the data, optimizer, target period of 28, and nested budgets of 336 and 672 updates. Read nine models at `T/3 + jT/12` for `j = 0..8`. Take greedy actions on single-precision scores, breaking ties by lower action index.

At each update, retain the sampled reward and successor counts for each training state and action in a single running sum table. Use exactly the first `T` complete sweeps, with 90 transitions per sweep. When the episode ends omit any continuation. No extra draw, true probability, evaluation return, target network prediction, or held-out state enters selection.

Use all seven [fixed parameter averages](../records.py) in order. They are uniform, two exponential averages with incoming fractions 0.25 and 0.5, then averages of the last two, three, five, and seven checkpoints. Freeze the [development winner](../../../../measurements/samples.md) (`../selected.tsv`) at the last seven for Dispatch at 336 updates and exponential with incoming fraction 0.25 elsewhere.

For each candidate compute its exact return in the empirical table by backward induction over three stages. Average over all 30 training starts. Reusing the learner's own data can bias this estimate. Keep the development winner if it lies within `1e-10` of the best estimate. Otherwise choose the first candidate within that tolerance of the best. Deploy its parameters in one forward pass per new state.

## Feasibility and Stopping

Freeze this protocol and the [screen](screen.py) before opening the earlier records. Reuse only the first study's development and validation panels. Each contains 32 Huber fits per source. Verify uncompressed digests, reproduce all previous development decisions, and check the saved predictions. Reconstruct only training outcomes from the original replay seeds. The simulator uses the source law to produce samples. Only sample aggregates reach the selector. Calibration serves as a variation check without retuning.

Pair adjacent fits within task and panel, producing 32 clusters per task and budget. Use exact returns on the 30 training starts to count two kinds of variation.

- Count a cluster if selection changes return by more than 0.0005 in absolute value relative to the fixed rule on at least one fit and relative to uniform on at least one fit. These may be different fits.
- Count a cluster separately if exchanging chosen indices changes the mean return of its two fits by more than 0.0005 in absolute value.

Require both counts to reach six in **each** of the four cells. The counts may come from different clusters. Disregard the direction of change. If any count fails, stop the entire experiment before new training. The screen checks for practical variation on training states, including whether exchanging choices can matter. It cannot ensure variation on unseen states.

## Blind Comparison

Only after passing, freeze all code, the screen results, and the commitment to two independent 128-bit random roots. For each panel and task train 1,024 new fits. Derive separate initialization and replay streams in the domain `interpolation/root/panel/task/index/role` using the first eight bytes of SHA-256 in little-endian order. Reject collisions with each other or the three earlier history studies. Keep roots private and inspect only timing, status, and digests until both panels finish. This is an internal test without an independent custodian.

Use exact discounted return under the original task law on the 24 held-out interpolation states. They use the four odd multiples of 1/8, absent from training, probes, and control tuning. The earlier studies evaluated these contexts. Only the random seeds are newly blind. Measure updates, model calls, memory, selection time, optimal hits, regret, action order agreement, mean absolute gap error, and severe losses. Report the worst pairs. Compare selection at 336 updates against the fixed method at 672 descriptively.

Compare the selector against four alternatives on both tasks and budgets.

- Reuse the frozen fixed winner and the uniform average.
- Exchange chosen indices between adjacent fits in each panel. Use the receiving fit's parameters. This preserves choice frequencies.
- Use the same sample table and backward induction with maximization to obtain empirical optimal Q at the training contexts. At an unseen midpoint, average the two neighboring Q rows at the same stage and condition before taking the best action. The table uses known context order and requires two lookups. It needs no neural training. Report its distinct cost and representational assumptions. Use the exact optimal policy return on the test states to measure how much room for improvement remains after the table.

All neural policies share training, the same validation allowance, and one inference pass per state. Charge matched comparisons for all seven averages and 210 scoring rows per budget. Also report standalone costs, including the empirical table and the probes that fixed methods can omit.

## Inference and Decisions

Form paired differences within each fit. Set differences within `1e-10` of zero to zero. Pair consecutive fits within each panel, using the 1,024 two-fit cluster means per comparison. Apply Bonferroni adjustment across 16 comparisons. Spend 0.025 family error on two-sided normal intervals and 0.025 on exact one-sided binomial upper bounds over 32 directions. For robustness draw 131,072 percentile bootstrap samples of clusters with replacement, stratified by panel. Use common indices from Python's `Random(7416)` and the [packed sums](../shrink/stats.py) at resolution `2^-42`. Reusing budgets and policies induces dependence. Only marginal intervals enter decisions.

A severe loss is a decline of at least 0.025. Report severe counts for both individual fits and clusters containing at least one such loss. For the exchange control use the 1,024 independent clusters as risk units. The cluster rate bounds the individual rate and the risk gate permits only one severe cluster. The other controls use the 2,048 independent fits as risk units. A useful gain requires both mean interval lower endpoints above 0.0005, positive means on both panels, and a forward severe upper bound below 1%. Test useful losses symmetrically. Require both intervals inside ±0.0005 and both severe bounds under 1% for practical parity. Disclose gains that fail risk checks and unresolved comparisons. With cluster standard deviation 0.003, the approximate normal half width is 0.00030. More variable cells or a small effect near the margin may remain unresolved.

Claim a useful choice among neural policies only if the selector beats fixed, uniform, and exchanged choices by these criteria in every cell. Separately require useful gains against the table everywhere to recommend the added neural computation. These two tasks have complete training coverage over a small finite grid. Results alone cannot justify a general default.

## Protocol Revisions

Before the screen, independent reviews identified a selector that always chooses the same alternative as a counterexample to a simple variation check. We added the exchange check and required changes of practical magnitude. We also restricted the conservative cluster risk bound to the comparison where exchanging indices couples adjacent fits.
