# Should the Root Halve Its Candidate Set?

## Competing Allocation Laws

Challenge the [root schedule](../../../../../../src/alloc/_halving.rs) directly. The current T rule follows [Mctx](https://github.com/google-deepmind/mctx/blob/main/mctx/_src/seq_halving.py). It divides a budget into roughly equal parts and halves the number of contenders after each part. A late correction cannot rescue a discarded action. The alternative specifies how many observations a surviving action should have when there are s contenders. It reuses the same ranking, prior, backup, and internal Tracking policy.

In [Successive Rejects](https://www.microsoft.com/en-us/research/wp-content/uploads/2017/01/COLT10_ABM.pdf#page=5), the cumulative sample count at a decision with s arms is approximately proportional to 1/s. A [recent working paper](https://arxiv.org/pdf/2610.22051#page=6) instead considers the event that all s − 1 competitors simultaneously look at least as good as the best. Its proposed schedule balances a worst-case error exponent by using weights proportional to s/(s − 1)². It gives the leading pair more time at the expense of earlier cuts.

Test that new schedule in the tree. It may help when the hardest distinction is between two good continuations. It may hurt when inaccurate early scores discard the best action. The reward distributions in a tree change as the search reaches new depths. Neither the independent-arm error bound nor a guarantee of lower regret transfers to this study.

## Integer Budgets

For K candidates with K ≥ 2, a budget B ≥ K, and s from K down to 2, define

~~~text
W        a(s) = s / (s − 1)²
M        a(s) = 1 / s
D        = 2 a(2) + sum over s = 3..K of a(s)
q(s)     = 1 + floor((B − K) a(s) / D)
spent    = 2 q(2) + sum over s = 3..K of q(s)
~~~

At each new quota, keep the highest-ranked s candidates and bring each to q(s) visits. With equal quotas there is no new evidence. A single cut has the same effect as successive cuts using that order. Split the remaining B − spent visits equally between the final two. Give any last unit to the higher score after the last complete pass. As in the library, recommend by completed visits and then score. The study uses no proof bounds, no pending requests at cuts, and no root noise. Its environments cannot revisit the root.

W uses the cumulative targets from Algorithm 1 of the working paper. We spend the remainder on the finalists instead of padding the horizon with ignored evidence. M uses the earlier reciprocal shape under the **same** rounding and remainder rules. This isolates the shape. The exact schedule in the original paper uses a different rounding rule. The registered implementation accepts at most 16 candidates. Test the integer arithmetic against exact fractions, verify all budget totals, and compare measured root peaks with their predicted counts. A single candidate uses the existing fallback.

## Decision and Cost

Use [five new commitments](../../../../measurements/samples.md) (`commitments.json`) and the [established paired design](../divisor/protocol.md#screening-criteria). Use all 13 methods on 32 control-selection instances per family and 128 new instances for screening. All instances have a common order of root actions across methods. Use Othello, Dots and Boxes, and weighted tardiness. Pair the same two prior rules, two continuation counts, and 64 or 256 visits. Keep all fixed controls, including both widths for the default and both alternatives. The other controls include UCT, PUCT, Regularized, the Gumbel transform, and no search. Reuse the same legal-action checks, severe-loss definitions, and independent solvers. Check for repeated tasks across stages. The study concerns new draws from familiar families.

The primary comparison is W16 versus T16. Use the [same rules for selection, scaling, work, and advancement](../divisor/protocol.md#screening-criteria). Divide each paired unit change by H, the independently measured T16 selection regret in that task. A positive change means reduced regret. Average equally across tasks. Use approximate paired Student intervals with family error 0.05 split across the three task estimates and their mean. For the pooled interval, one block joins three independent instances by index. Also report the standard error computed by adding independent task variances and a descriptive change using the evaluation panel's T16 regret as scale. Mark this last contrast undefined if a denominator vanishes. Report the contrast with M16 and the effects of tuning each cap. All secondary analyses are descriptive.

Compute per-task visit counts and legal action coverage, optimal hits, regret, severe gains and losses, lost optimal choices at higher budgets, model rows, simulated steps, and elapsed time. Include scheduling and ranking but exclude oracle labels from the decision clock. Report all timings and, separately, ratios omitting a pair when either call exceeds five milliseconds. Keep all pairs in the decision. Abort on a failed model invariant. A failed remote transfer may repeat the entire missing shard.

Open validation of 192 units per task only if W passes the registered quality or efficiency rule. Require the same route again before any recommendation study. Leave both confirmation keys sealed. M is a diagnostic under the same cost, risk, and effect thresholds. A strong diagnostic result can motivate a new hypothesis with different seeds. A failure by both methods ends this comparison.
