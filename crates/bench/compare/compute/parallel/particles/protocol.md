# Can a Protected Parent Draw Preserve a Rare Warning?

Fix this screen before computing the outcome laws. It isolates a parent choice midway through a batch. There is no tree update, learned evaluator, or sampled test set. The [earlier contract test](../../transfer/particles/protocol.md) studied independent parent draws and normalized scores. Here the slots can be dependent, the payoff can be negative, and a linear score targets each action separately.

## Two Transitions

A planner starts `N = 8` or `16` paths with `n = N/2` independent prefixes per root action. The first transition takes A or B and reveals the state. A reaches a single state. Under B, a warning occurs with probability `p = 1/8`. The simulator accepts a forced state, so a proposal can reproduce a warning more often. The second transition pays the reward.

- A pays either `−1/4` or `1/4` with equal probability.
- B pays `1` unless a warning leads to a loss of `−15`. The chance of that loss given a warning is `h`. Fix four worlds with `h = 1/8, 3/8, 5/8, 7/8`. Only simulation and scoring use `h`.
- The true means are `0` and `1 − 2h`. A fresh deployment after planning follows the true law. The first two worlds favor B despite its low prior. A good mean and a small probability of severe loss are distinct objectives.

Every method takes `2N` simulator transitions. Charge each child an independent settlement, including deterministic payouts. Repeated prefixes share ancestry only. Reusing one stochastic settlement across clones changes the experiment. Count selection offsets separately. A proposal needs `n` binary draws unless fixed. The value signal is a three-entry table, with at most one lookup per prefix. No neural calls, throughput projection, or timing comparison.

## Selection and Estimation

For a prefix i from action a, use prior `π = (7/8, 1/8)` and state mass `uᵢ = πₐ p(state | a) / (n q(state | a))`. Usually the proposal q draws warnings with probability `1/2`. A has unit probability under either law. A positive value signal g is `1` for A, `2` for ordinary B, and `1/2` for a warning. It favors apparently good paths. Set `bᵢ = uᵢ gᵢ` and normalize b within each draw pool. Prior and signal allocate work. Neither changes a deployed payoff.

Order labeled parents by A, ordinary B, then warnings, preserving input order within a state. For a pool of m slots, pick the parent whose normalized cumulative interval contains `(j + U)/m` for `j = 0,…,m−1`. Intervals include the left endpoint and exclude the right. Systematic draws share one uniform offset in `[0,1)` per pool. Stratified draws use independent offsets per slot. Separate pools always use independent offsets. Charge the offsets even when a pool has a single label. Skip empty state classes. Each occupied class has positive mass and every action starts occupied. A positive target state with zero proposal mass invalidates correction.

Write `cᵢ` for the expected number of children of label i given all prefixes. Sum `m bᵢ / Σ b` over pools containing i, even if slots are dependent. With one protected slot per action and `N−2` global slots the result is `bᵢ / Σₐ b + (N−2)bᵢ / Σ b`, where the first sum covers the action. Require positive c for each present label. Without selection `cᵢ = 1`.

Each child of i contributes its own payout times `uᵢ / (πₐ cᵢ)` to the score of a. Conditional expectation cancels c, and averaging over prefixes cancels the proposal. Thus the linear score is unbiased for the action mean even with a trigger based only on prefixes. A missing action scores zero by the empty sum. Pick the larger score, favoring A on ties. This rule can pick an extinct B when A scores below zero. Unbiased scores need not yield a good choice.

## Fixed Comparisons

- Direct keeps every parent once and draws from the true law. Keep does the same under the usual proposal. Fixed forces exactly half of the B prefixes into each state and uses the usual proposal mass. Fixed integrates the two B states with their true probabilities.
- Pool uses N global slots. Local uses n slots per action. **Guard** uses one slot per action and the rest globally. Route reserves one per occupied state and assigns all remaining slots globally. These four use systematic draws.
- Change one part of Guard at a time. `Strat` uses stratified draws. Trigger runs Guard only if `4(Σ b)² < 3N Σ b²`, otherwise keeping every parent once. Policy sets g to one. Interleave alternates A and sorted B in the original list.
- Raw and Ratio use the same children as Guard. Raw averages payouts per action without weights. Ratio divides each linear score by its realized sum of child weights. These two approximate readouts can introduce bias.

## Exact Decision

Integrate the binomial warning count, offset intervals, and independent binomial payouts with rational arithmetic. Multiple children split a parent. A zero count prunes it. Combine identical states only by adding counts and preserving independent payouts and per-child weights. Check labeled cases separately. A hard cutoff that sets c to zero for a present parent falls outside this calculation.

Report return, regret, B selection, severe loss, and severe loss without any simulated loss. Include simulated loss, absent warning, lost warning despite initial presence, action extinction, and selection after extinction. Record score bias and mean squared error, distinct surviving labels and states, parent selection frequency, and offset count. Report effective sample size `(Σ w)² / Σ w²` divided by N before and after selection using b and the corrected child masses `uᵢ / cᵢ`, including for the two readout diagnostics. This weight statistic counts slots and does not measure independence.

At each width select the highest equal-world mean among Direct, Keep, and Fixed, breaking ties in that order. Advance Guard only if both widths gain at least `0.01` in mean, each world loses at most `0.02` in return, and each increase in deployed severe loss is at most `0.005` against that width's control. Use exact comparisons. Report headroom to an oracle choosing the better action in each world. The other methods diagnose mechanisms only. No population inference or parameter search.
