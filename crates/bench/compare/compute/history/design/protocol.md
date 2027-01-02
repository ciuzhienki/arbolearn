# Which Simulator Requests Pay Off?

## Question and Scope

A simulator accepts a training state and action and supplies one reward and the next state, or a terminal marker. Can a fixed design buy better first decisions with 25% fewer requests than independent uniform action draws? Also measure improvement at the same budget. Keep the original [LinearModel](../first/protocol.md#six-fixed-methods) as the sole readout. No validation, neural fitting, task-dependent selection, or change of defaults. We know the [earlier coverage diagnosis](../attribution/README.md).

Freeze this document and two fresh root commitments before sampling. Freeze code, tests, and audit before opening registered draws. Use all quotas before evaluating any policy against the true laws. No extra candidate, stopping on a favorable result, or drawing a replacement history. Stop on failed verification.

## Tasks and Pairing

Use the [First environments](../first/protocol.md#environment) at their source dynamics. Add Series, a new Throughput variant. Both of two independent gates must succeed. One simulator request returns the joint outcome with probability p² and the same two possible payments as Throughput. Simulate the joint event directly. The readout and request rules know neither the task nor its probabilities.

Each block A and B has a separate 64-character lowercase hexadecimal root with one trailing line feed. Use the [same unbiased integer draws](../lspi/collect.py) with prefix `design/1/{root}/{task}/{i}/`, excluding the line feed. Use lowercase task names recovery, throughput, buffer, and series. Each task contributes independent histories i from 0 through 79 in each block. Pair procedures within a history. Combine the four histories at the same block and index into a unit for equal-weight comparisons across tasks.

The layout stream chooses the fifth anchor with the same rule as First. State index j runs in ascending anchor, stage, and condition order. Each of the 30 states has three legal actions. For occurrence k starting at zero at state j and action a, take accepted word k from stream `draw/{j}/{a}` using the reduced denominator of p. Compare with the reduced numerator. Every procedure pays for every observation it uses, including those shared by coupling. Count distinct simulated outcomes separately. Retain the same prefixes across budgets. Evaluate at the same eight unseen coordinates and 16 stage-zero starts as First.

## Three Designs

Use 3 and 18 sweeps, where one sweep costs 30 requests. Use the independent reference at 4 and 24 sweeps as well. Thus the comparisons use 90 versus 120 and 540 versus 720 requests, plus equal budgets. Readouts receive cumulative sufficient statistics only.

- **I** visits all states each sweep and draws the action independently with replacement from `action/{j}`.
- **B** takes each action once at each state every three sweeps. Verify equality with a fresh random permutation per state and triple from `perm/{j}` using the original shuffle rule. Both stops complete whole triples. Each resulting count, reward sum in cents, and live successor count must agree exactly under occurrence coupling. The same deterministic batch fit then gives identical coefficients. With independent labels the designs agree in distribution. This equivalence requires order-independent fitting and complete triples.
- **D** buys all three actions at one chosen state per triple of requests. It changes the frequencies of states. Starting from two identity matrices per action, use only the six training features z of First. For each visit add zzᵀ to the reward Gram matrix R and, on stages zero and one only, the transition Gram matrix P. Before each triple choose the state maximizing

```text
(1 + zᵀ R⁻¹ z) × (1 + [live] zᵀ P⁻¹ z).
```

This is the multiplicative gain in the product of the two determinants for one action. Cubing it for all actions gives the same order. All action blocks remain equal. Resolve ties by lowest state index. Use exact integer comparisons with feature scale four. Precompute one nested schedule for each of the two layouts. This design measures geometric coverage. It knows neither observation noise nor the value of an action. Report setup time, candidate and matrix update counts, and the work to use a fresh layout separately.

## Fit and Verification

At each stop solve the same six unit-penalty ridge systems on cumulative sums as LinearModel. Include intercepts, use rewards in original units, and fit successor probabilities only on live rows. Use binary64 `Cholesky` factorization with residual checks. A unit shift and bounded features make the systems positive definite. Verify coefficients to 1e−8 with independent 44-digit elimination. Project probabilities to [0, 1] at deployment. Plan backward with discount 0.95 and take the lowest action within 1e−10 of the maximum. Check deployed scores to 1e−8 and greedy choices exactly. Independently check the observation streams, permutation identity, determinant schedule, and request counts. Verify true returns by backward induction and forward propagation to 1e−10.

## Measurements and Decision

Use 160 independent histories per task. For each method and budget report mean return, each block, the mean of its own lowest 16 returns, worst return, mean optimal regret, worst loss at any start, and high-regret frequency. As in First, G is optimal return minus uniform return. Define Z as return above uniform divided by G. High regret means losing at least G/2. Report an exact one-sided 95% binomial upper limit for context. Absolute risk governs serving separately. No outcome here authorizes serving.

In every cell compare B and D with I at the same and the larger budget. Also compare D with B at the same budget. For these 40 paired means report ordinary and Bonferroni-adjusted two-sided 95% Student t intervals with 159 degrees of freedom. Show wins, ties within 1e−10, losses, worst change, mean of the lowest 16 paired changes, differences in own tails, and counts of gains and losses of at least 0.025 in original units. Also report histories affected at either and both stops.

At each budget test the equal-budget and 25% saving claims separately for B and D. Require a mean gain in Z above 0.02 against the corresponding I, averaged equally over tasks within each paired unit. Require a positive one-sided paired Student t lower limit at tail 0.05 / 8 and both block means positive. In each task allow a deficit at most 0.02 in mean Z and 0.05 in own lower tenth of Z. Allow at most four more high-regret histories. D must additionally clear the same checks against B with the mean threshold set to 0.01. Require all checks for each claim. The eight possible claims each need all their constituent conditions. The t approximation can be inaccurate for skewed differences. The per-task safeguards are observed checks. Distinguish evidence of saving requests from improvement at equal cost, isolated favorable cells, and insufficient precision.
