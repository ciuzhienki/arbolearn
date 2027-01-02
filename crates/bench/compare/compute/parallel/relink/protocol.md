# Can a Shared Suffix Improve the First Decision?

This is an exact mechanism screen for one frozen particle search batch. It has no random panel, training run, device comparison, or selection of a library default. State marginal importance sampling and empirical models are known methods. Check their precise relationship here before attributing an improvement to a new algorithm.

## Claim and Boundaries

Force each root action a fixed positive number of times. Draw independent complete trajectories. After the root, condition decisions on a public key that determines the law of the next public key and reward for each action. Freeze the target policy π and proposal q on these keys. Require coverage of π. Test the following claims.

1. Averaging the vector of incoming root weights across visits to the same time and key gives the same root estimates as a backward pass on an empirical table weighted by π/q. Ordinary action-conditioned empirical transitions can differ.
2. This averaging is equivalent to averaging over every compatible permutation of outgoing records. Relative to absolute importance sampling it preserves means and reduces or preserves the variance of every fixed linear contrast between root values.
3. The claim can fail with a missing public cue, a proposal depending on omitted history, erased incoming factors, or dependent random streams. A smaller error in the raw training signal need not improve the greedy decision.

Verify the identities with exact fractions, explicit permutations, ordered short histories, and counterexamples. Also derive the width dependence in a chain where all paths meet. Include a shared-input example with correct individual trajectory laws. Do not pool hidden states or latent parameters online.

## A Frozen Search Policy over 32 Random Steps

A request has a binary hidden type Z, fresh on each trajectory. The agent must choose initial mode zero or one before seeing the cue Y. The cue reports Z correctly with probability a. Each subsequent step chooses a proposed mode. If it proposes i, set the current mode X to i with probability `lᵢ`. Otherwise retain X. Pay one at the end for matching Z and zero otherwise. Fresh draws on all steps are independent given their inputs. The public key is time, Y, and X. The simulator hides Z and all probabilities governing the environment.

Take equal root prior and no root noise. Use a complete frozen policy table in place of a frontier expansion. Following the cue has score one and the other action scores zero. Tilting a uniform prior by the exponential of score times `log(3)` gives target follow probability 3/4. Give every rule the same table. Follow Y with proposal probability q equal to 1/2, 5/8, or 3/4. The last executes the target directly. The primary candidate uses 1/2 and state averaging, a test of reusing broad proposals.

Use all combinations of

- type probability `P(Z=1)` of 3/8 or 5/8,
- accuracy a of 3/4, 1/2, or 1/4,
- mode update probabilities `64 × (l₀, l₁)` of (1, 8), (4, 4), or (8, 1).

One independent trajectory starts at each forced root mode. Each decision costs two root transitions revealing cues and 64 more transitions with 64 proposal draws and 64 target lookups. Every step costs a call even if the requested mode already matches. No learned prediction is available. This narrow batch makes it possible to compute the exact law across all 32 steps and isolate the first meeting. It does not estimate wide search performance.

## Comparisons on Each Batch

- Path sums absolute returns with the original likelihood products.
- Pool averages incoming masses by time and public key before applying π/q.
- Table takes empirical outcome means by time, key, and action. Weight actions by π and give an unobserved action zero contribution.
- Single divides each Path value by that root's final mass.
- Present renormalizes the Table policy among observed actions. Check whether it agrees in root difference with dividing each Pool value by that root's final mass at this width.

Report all five at each q. A separate sensitivity gives both root modes the same type, cue, proposed actions, and transition uniforms under direct execution. This requires extra access to randomness. Keep it outside the equal-access ranking.

## Outcomes and Decision

The target Δ is the true difference in success probability, mode one minus mode zero, under the fixed continuation. The raw training label estimates Δ. Measure signed bias and mean squared error without clipping. For deployment, take the larger estimated value, choosing each mode half the time at equality. Score this choice on an independent request following π, reporting probability of mode one, ties, success, and regret from the better root. The exact calculation may use the environment law. The planner cannot.

Compute the first two moments of the label and both decision probabilities by exact recursion. Compare with ordered enumeration for short horizons. Resolve any disagreement before reporting. Use exact comparisons and decimal rounding only for display. For each accuracy weight the six other cells equally. Include a retrospective strongest **fixed** rule and proposal for each metric. No method changes with type probability or update rates inside that comparison.

The mechanism passes if Pool preserves the absolute mean, never raises mean squared error against Path at the same q, and lowers it in some informative cases. Consider a wider study of the primary candidate only if, at accuracy 3/4, it cuts mean squared error by at least 20% and mean regret by at least 5% against the strongest other fixed choice for each metric, including direct Pool. Require positive baseline errors. Report any reversal on the two other channels. These thresholds guide further work on this candidate alone. No sampling or new hardware work follows automatically.
