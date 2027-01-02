# When Does Planning Need a Tree?

Two planners can play the same move and teach different policies. The [Bellman examples](../equivalence.md) compare individual calculations. To compare whole decisions, hold the budget fixed at the same observation. Specify which outputs should agree, such as values, action probabilities, training examples, or model queries.

## Follow One Decision

Let `I` denote the information available to the actor. Let `H` record predictions, samples, weights, counts, and remaining budget. The following operations can interleave, repeat, or disappear.

1. **Generate candidates.** Enumerate legal moves or draw action slots, sequences, or contingent plans from a proposal `g` given `I` and `H`. A sequence fixes future moves in advance. A contingent plan can react to later observations. [`Proposal::draw`](../../../src/rl/planning/proposals.rs) fills a slot. Several slots can represent the same physical action.
2. **Predict outcomes.** Given a simulated state and action, obtain a reward, effective discount, next state, and observation from a model. Integrate chance outcomes or sample them. A critic can supply a continuation value at a cutoff. Distinguish randomness in proposals, hidden worlds, transitions, predictions, and execution. Sharing a scenario across actions can change the joint law of their estimates.
3. **Update sampling.** Use new evidence to change which prefix to revisit, resample weighted paths, or fit a new `g`. A [frozen proposal](../continuous.md#separate-drawing-visiting-and-teaching) can supply new slots as visits accumulate. For draws from `g`, `Candidates` accepts log weights `log(p/g)` for a target prior `p`. This correction requires proposal support wherever the target has mass. It cannot recover a missing action from a finite sample.
4. **Improve a policy.** Map available scores, counts, and any prior to probabilities `π` at a decision. [`Rule::Visits`](../../../src/root.rs) normalizes completed visits. A regularized optimizer can use the actor's scores. Either policy can guide later sampling or serve only as a final estimate.
5. **Propagate values.** In a Bellman backup an edge returns `r + d V` in fixed player coordinates. Combine outcomes with chance probabilities and actions with the chosen policy, or accumulate sampled returns. [`TreeRule`](../../../src/root/_tree/interior.rs) revalues existing interior decisions without allocating visits. On partial chance coverage, `ChanceBackup::Observed` conditions on covered outcomes. `Predicted` adds their changes at original probabilities to the afterstate prediction. This restores the full expectation if that prediction was the initial expectation and missing outcomes retain their initial values.
6. **Act.** [`Play`](../../../src/rl/planning.rs) can execute a recommendation, sample the teaching policy, or take its first most probable slot. For slot probabilities `(0.3, 0.3, 0.4)` on `(a, a, b)`, the mode selects `b`. Sampling plays `a` with probability `0.6`.
7. **Teach.** [`TrainingTargets`](../root.md#training-targets) carries slot probabilities and an optional value. Keep the behavior probability of the executed action separately. Fitting a student with `KL(teacher || student)` can change proposals for later decisions.

## Which Objective Does the Policy Solve?

On eligible slots with positive prior, normalize `p` and let `Q` denote the actor's scores. For `β > 0`, maximize `Eπ[Q] − D/β`. Without a cap, [`PriorUpdate::new`](../../../src/root/_prior/limit.rs) uses `D = KL(π || p)` and gives `π ∝ p exp(βQ)`. With `reverse_kl`, `D = KL(p || π)` and `πᵢ = pᵢ / (z + β(max Q − Qᵢ))`, where `max Q` is over this positive support and `z > 0` normalizes the policy. Both exclude zero prior weights. At `β = 0` both return the conditional prior. If a root mask removes all positive priors, search assigns uniform weights to survivors. `root::prior_targets` requires positive mass.

[`TreeReadout::regularized`](../../../src/root/_tree.rs) applies the update below and at the root. Each expanded decision needs a visited slot with positive prior. Use `TreeReadout::prior` for a separate interior rule. `PriorValue::Expected` returns the mean payoff vector. `Soft` charges the actor `D/β` for scalar or general-sum returns, with zero charge at `β = 0`. `Transfer` also credits the opponent in a two-player game. This choice can change an ancestor's policy. [Regularized allocation](water-filling.md#regularized-policy) rescales scores and varies `β` with visits.

### Weighting Paths Can Reverse the Choice

Draw `a` from `p` and a return `G` under a fixed continuation. Weighting complete paths by `exp(βG)` gives root mass proportional to `p(a) E[exp(βG) | a]`. Applying `PriorUpdate::new` to expected returns gives mass proportional to `p(a) exp(β E[G | a])`. These policies agree exactly when the ratio of the two factors is constant on positive support, assuming finite expectations. Deterministic returns suffice. With equal priors and `β = 2`, compare a sure `0.6` with a fair draw of zero or one. Expected scores favor certainty. Path weights favor the gamble because `(1 + exp(2))/2 > exp(1.2)`.

## What Must Survive without an Explicit Tree?

| Computation | Information Needed to Reproduce It |
|---|---|
| Exact enumeration | A recursion stack and partial sums suffice for a depth-first expectation. |
| [Finite-horizon dynamic programming](../equivalence.md#keep-track-of-time-remaining) | Merge histories only when the state and remaining time determine the same continuation problem, including legality and information. |
| [Adaptive tree search](../allocation.md#packet-semantics) | Preserve or reconstruct the prefix statistics, pending work, and observation order that guide the next visit. |
| [Recursive posterior policies](recursive-search.md) | Given fixed branches, combine children before improving each parent. Preserve the prior, missing-branch rule, and child values. |
| Particle planning | Keep the path weights and enough ancestry for the requested marginals. A root action can lose [all its descendants](twice-search.md). |
| [Tensor evaluation](../device.md#reuse-a-searched-tree) | Indexed parents, masks, and reductions can encode the same dependencies. Batching across an adaptive update can change the next query. |
| [Learned replacement](parallel-alternatives.md#learn-the-search-or-its-answer) | A direct predictor can skip online expansion. Its inputs must distinguish cases requiring different conditional outputs. |

If two histories collapse to the same stored summary but require different distributions for the next query, any rule using only that summary fails on at least one. Retaining an explicit tree is one way to preserve the distinction.

### A Counterexample with Chance

Choose between a sure `3/4` and a game that pays one for guessing a fair bit and zero otherwise. If the bit is revealed before the guess, a contingent plan earns one. Every fixed guess earns `1/2` in expectation. If the bit stays hidden, maximizing separately in each simulated world incorrectly selects the game because `E[max] = 1` but `max E = 1/2` for the guesses. A feasible policy must use the same guess distribution throughout the [information set](../sampled.md#what-a-game-supplies). For simultaneous moves each actor must also respect what they can observe about the others. For payoff vectors `(1, 0)` and `(1, 2)` with the first player acting, `Rule::Argmax` gives the second player zero and `Rule::GREEDY` gives one by splitting the tie. Local maximization alone gives no equilibrium guarantee.

## How Strong Is the Comparison?

- **Exact equivalence.** Match initial summaries. After each shared history, match the joint law of the next event and updated summary, including stopping and output. Induction over a finite budget gives the same output law. Matching individual runs also requires coupling the draws and matching tie decisions. Bitwise replay needs compatible arithmetic.
- **Asymptotic consistency.** Fix `K` actions and a continuation policy. For each action, average `n` independent returns in `[0, 1]` with the correct mean. Each mean has variance at most `1/(4n)`. The expected square of the largest absolute error is bounded by the sum of these variances, at most `K/(4n)`. Thus the estimates converge uniformly in probability. A unique best action with a positive gap wins a greedy comparison with probability tending to one. This argument excludes changing continuations and correlated samples from common ancestors for an action.
- **Approximate equivalence.** For candidates `C` let `κ = max Q − max_C Q`, where `max Q` ranges over all legal actions. Suppose every candidate estimate is accurate within `ε` and the executed distribution `μ` on `C` satisfies `max_C Q̂ − Eμ[Q̂] ≤ δ`. Then `max Q − Eμ[Q] ≤ κ + 2ε + δ`. Replacing the candidate maximum and the executed mean by their estimates costs at most `ε` each. If `Q` is `L`-Lipschitz and every legal action lies within distance `r` of `C` in the same metric, `κ ≤ Lr`. This bounds decision loss only.
- **Empirical substitution.** Compare held-out decisions at matched costs with paired trials, uncertainty intervals, and an acceptable loss set in advance. An upper confidence bound on excess loss below that limit supports substitution on that workload. Test policy and value labels separately if training uses them.
