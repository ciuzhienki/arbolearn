# Do Equivalent Rewards Give the Same Particle Search?

## Scope and Falsifiers

Use finite algebra and exact enumeration. This is a designed example about reward representation, ancestry, and cost. No fitting, empirical ranking, parameter selection, random seed pool, or inference about unseen tasks enters this check.

For a fixed model, policy, and potential `Φ` with a consistent boundary, change each edge reward to `r + d Φ(next) − Φ(current)` and subtract the potential from each value prediction. Here `d` is the full edge discount. Use the same prediction errors in each representation. Keep the prior, action menu, proposals, tie rule, and random numbers fixed.

Check the following claims.

1. [Particle Monte Carlo tree search](../paths/README.md) preserves every draw, effective sample size, and decision in exact arithmetic. Include the completed values of unvisited actions, corrections on the last expanded edges, duplicate histories, and previously known terminals.
2. The [two-level search](../twice/README.md) with normalized probability ratios has the same invariance. We expect the unnormalized increment `β q` to fail, where `q = r + d V(next)`. Using `β (q − V(current))` should restore invariance without extra model calls. It can still favor the wrong ancestors under value error.
3. A missing boundary adjustment can invalidate the first claim on even one truncated path. Distinguish a true end from a limit with a bootstrap and include paths of unequal lengths and variable discounts.

Any exact discrepancy rejects the corresponding identity under test. One exact decision change suffices to disprove universal invariance. The finite implementation checks require action and genealogy agreement on the specified pairs and absolute errors below `1e-10` for the checked values after translation. They do not establish general floating-point invariance.

## A Two-Round Witness

Use `U = log(2)/10` as the reward unit. Keep the original inverse temperatures of 10 for path weights and 100 for policy improvement. These make the pivotal factors powers of two. Use four equiprobable actions in order, with fixed zero initial noise.

- Safe pays `0.7 U` immediately.
- Route pays zero and enters a state with a uniform choice of A and B.
- Two further actions pay `−U` and `−2 U` immediately.

Every action has five more steps. After any choice at the first inner step only one action is legal. Pay `6 U` on the fifth inner step of A and zero on every other inner step. All discounts equal one through the fourth inner step. The final transition has discount zero. The absorbing predictor returns zero and a single action. Score the root under optimal continuation, so Route earns `6 U`. Ties go to the first index.

Use all nine combinations of `f, e ∈ {−2, 0, 2}`. Along A only, set the potential after inner step one to `f U`, zero elsewhere. Before changing representation give the critic errors `e U` and `−e U` after inner steps three and four. All other predictions are zero. The opposite errors cancel in the running mean through step four. The sign of e is fixed across the decision. Also average the two nonzero signs equally to check sensitivity to zero-mean errors.

## Allocation and Controls

Run Algorithms 2 and 3 of [Oren et al.](https://proceedings.mlr.press/v306/oren26a.html) with four candidates, eight particles, and depth ten. In each of two rounds draw a fresh root transition per active action. Allocate two particles per action in round one, keep the top two actions, and allocate four per survivor. Within each inner search update the return for each identifier before selection. After step four draw parents independently with replacement in proportion to cumulative weights, copy histories, and reset those weights. Complete the fifth step. Keep the last running mean of an extinct identifier. Average identifiers equally within each initial action. Compute soft policy values and accumulate by the particle counts from both rounds. Use all four initial actions for the final policy. Fixed noise tests one specified allocation mechanism.

Compare raw, centered, and normalized increments. Run without parent draws as a control. Also compute a direct control on the same allocation by averaging completed returns per particle within each round and combining the rounds by particle count. All controls retain Safe and Route in both rounds. Each spends six root transitions, 80 mutations, and one prediction plus one per transition. Charge even the predictions ignored by the direct control. The normalized implementation additionally evaluates the other action at each initial Route mutation, costing six transitions and six predictions. Each search with selection draws 16 parents. Count absorbing predictions and all deterministic copies.

## Checks and Outcomes

Group particles by the number of initial A proposals and surviving distinct identifiers. The nominal weights without parent draws have no bearing on the decisions, so use the unnormalized form there. Sum exact multinomial probabilities. Verify by independently enumerating ordered labels and parent assignments. Check representatives against the unchanged CPU references. Report root hit probability, regret in units U, the chance of seeing A but losing every A lineage across both rounds, the expected fraction of surviving Route identifiers, and the effective size fraction immediately before parent selection. For these two fractions sum over the two Route batches and divide by six. Count an identifier as alive if it reaches the final estimate. In the direct control use all six draws with unit weights. Separate menu omission from subsequent extinction and a wrong decision with survivors. Compare only within the specified task and cost. An identity can support a regression check. A policy recommendation would need independent tasks, stronger controls, and measured costs.
