# A Bound from a Subset of Successors

Apply the [one-sweep argument](../sweeps/bound.md) to the [library scorer](../../../../../../crates/mdp/src/solve/_rivals.rs) with the following changes. Assume ordinary binary64 round-to-nearest operations, fused multiply-add where used, and gradual underflow. Use the original validated probabilities and the machine coefficient obtained by multiplying the two discounts.

## Local Increment

For a nonterminal state choose any set of indices containing all successors of its legal actions. In this implementation choose their enclosing interval if its length is at most the number of legal actions and below the number of states. Otherwise use all states. The interval can include unreachable successors. This can only weaken the bound.

For successive continuations `V,W`, let `h` be the maximum of the rounded differences `W[j] − V[j]` in that set, rounded up another step. Include zero among the candidates whenever any branch discount differs from one. In real arithmetic every affine increment is at most `gamma * h`. A negative maximum is used only when every coefficient equals `gamma`. Averaging with probabilities normalized by their exact positive sum preserves the inequality. A shared cached maximum is valid only for the same interval and during the same update.

### Rounding

For one row take `R` at least the absolute value of every reward in that row, every old and new continuation, and the smallest positive normal. The implementation tracks a monotone global continuation radius and a separate fixed reward radius per row. A distant reward need not inflate the margin before it enters the value table. For each law the [score error proof](../sweeps/bound.md#error-in-one-score) uses only these quantities. In particular, switching between the equal-return, ordinary, and recovery paths across two sweeps still costs at most `22 b R`, with `b` the maximum of machine epsilon, length times epsilon, and the deviation from one of each rounded stochastic mass.

Use the next representable value above `32 b R`. Round the fused increment plus this margin and the subsequent ceiling addition upward by one step each. Inspection requires `b < 1/64` and radii at most `MAX/16`. This headroom covers every omitted score, including weighted prefixes and recovery. If a newly computed continuation exceeds the threshold, every finite ceiling is disabled before it can be used on that continuation. An infinite ceiling forces a full check. This preserves the error when even a losing score would be non-finite.

### Induction and Accounting

Start with nine accepted ordinary sweeps and a full scan of every row on the first screened check. Track the smallest interval of legal positions containing all ties for best. Store a ceiling on scores outside that interval. After propagation the ceiling dominates the next scores in those positions. Scan the interval in full. Only a strict win over the propagated ceiling permits skipping the rest. Otherwise reopen both sides, including an earlier action tied at signed zero. Save its score and index. The largest strictly smaller scanned score together with any skipped ceiling bounds all positions outside the new interval. This reestablishes the invariant independently on each row. The synchronous buffers, final residual check, and limit are unchanged.

Inspect the laws at most once. Every successful execution reaching inspection performs at least ten complete checks, so inspection adds at most one tenth of the dense outcome reads. On error, only the first nine scans are guaranteed. The bound is then one ninth. For example, in a single state give four deterministic loops rewards −247, −1, −2, and −3 times 2¹⁰¹⁶, and use unit discount. The first losing score overflows at the start of the tenth check. Inspection has read four outcomes in addition to 37 ordinary score reads. This bound excludes index reads, successor differences, bookkeeping, and allocation. It gives no bound on elapsed time. Insufficient capacity, at most three actions, or at most two alternatives per state on average leave the ordinary path intact.
