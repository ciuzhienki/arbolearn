# The Next Exact Leaf

## Question

Consider a known acyclic graph with fixed chance weights, rewards, signed discounts, and hard choices by either player. Each root must commit to a single action. The graph describes continuation values with full information after commitment. A paid query reveals one fixed leaf everywhere it occurs. No question changes the graph. Can the planner bound the reduction in decision loss before it pays?

This is an analytical mechanism check using constructed examples. There are no fitted parameters, sampled instances, or blind panels. The examples motivate the claims and test their limits. The search default stays fixed.

## Contracts

Unresolved leaf coordinates range independently over a box. This is a statement about feasible assignments. A separate law is necessary to speak about expected performance. For each root and action bound its loss against the best action in the same assignment. Choose the action with the smallest worst loss, keeping the first tie. Sum these local certificates across roots in common units. Stop when all vanish. No requirement to prove individual action values or to preserve a particular tie in a fully solved game.

Report three reductions from one additional leaf. Minimize over its possible answers for the guarantee, average under a declared uniform law for the mean, and maximize for the best possible reduction. Keep chance probabilities inside the graph separate from the law of the answers. Charge one unit per distinct revealed leaf regardless of depth. State the additional planning work before claiming any advantage.

## Checks and Limits

1. For two actions, test whether a single reverse pass after interval propagation can prove an affine difference even when the actions share a continuation whose best reply is unknown. Compare with direct interval stopping and the exact graph oracle. Derive a budget guarantee for the applicable class. Include one remaining query, an irrelevant shared leaf, competing roots, and a case that favors deeper work.
2. For arbitrary hard choices, compute the exact response to one query by enumerating regions with fixed replies. Check interior breakpoints, signed discounts, a shared answer across roots, and a case requiring multiple answers for any gain. Include a failing control that treats the copies separately.
3. Continue the mechanism only if a strict saving in distinct queries survives a comparison with immediate decisions and separate action bounds. A failure of greedy allocation on the full class rules out recommending it there. A proof on a restricted class must specify what is known before choosing. Neither a certificate nor a count of probes establishes faster execution.

Budget one exact rational calculation with independent checks and one correction for an arithmetic or implementation defect. Do not infer frequency or deployability from these examples.
