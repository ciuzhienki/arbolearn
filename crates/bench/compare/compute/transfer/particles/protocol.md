# Does Drawing New Particle Parents Improve the First Choice?

Before enumeration, fix the tasks, comparisons, and screen below. This is a mathematical stress test. There are no sampled panels or claims about performance on a population of tasks.

## Mechanism

[Oren and colleagues](https://proceedings.mlr.press/v306/oren26a.html) use values to limit the damage from losing particle ancestors. We isolate the weight correction, normalization by initial branch, running average, and multinomial selection in [Algorithm 2](https://raw.githubusercontent.com/mlresearch/v306/main/assets/oren26a/oren26a.pdf#page=18). Use unity discount, multinomial selection every two steps, and a greedy first choice with a fair coin on ties. Fix the first action counts and group equal initial actions under one identifier. These two changes make coverage identical before selection. Supply a public continuation policy to be evaluated. There is no learned policy improvement or outer halving loop.

## Three Stages

1. Pick a Standard or Express contract. Both start with zero reward.
2. Standard has one next move. Express has two routes H and L. The deployed controller picks H with probability 3/4. The simulator accepts either route. None pays immediately.
3. Settle the contract. Standard pays four or six equally often. Express pays eight on success and zero on failure. Success probabilities for H and L are (1, 0) on Routing, (7/8, 3/8) on Weather, and (5/8, 1/8) on Strain.

Routing and Weather have the same distribution under the deployed controller. Different conditional laws put randomness at different depths. Strain reverses the preferred first choice. All three share the public action probabilities and pay scale. Only simulation and offline scoring use the true outcome law. Deployment starts afresh and uses the stated controller. No method may choose a new continuation in response to planning samples.

Begin with n particles per contract for n in 2, 4, and 8. The two early values equal a common estimate h of four. The third value is the mean payment among descendants of the contract. Use a weighted mean if weights remain. If a contract has no descendants, its last value estimate stays unchanged. The final score averages the available depths, giving (2h + payment estimate)/3 for surviving contracts and h otherwise. The equivalent terminal estimate on the original payment scale is three times this score minus 2h. Report bias on this scale.

## Equal Simulator Work

Each policy gets 2n simulated paths of three steps, including one new settlement draw per final particle. Clones copy the state before drawing a settlement. All comparisons use the same menu, priors, and first decision rule.

- Global proposes Express routes uniformly. At the second step use target divided by proposal probability. For H, L, and Standard the weights are 3/2, 1/2, and 1. Draw 2n parents independently in proportion to weight, with replacement across the whole population. Reset weights to one.
- Local uses the same correction and draws n parents separately per contract. This keeps both root identifiers alive. It is a control for loss of coverage.
- Keep uses the same proposals without drawing new parents. Normalize weights within each contract at settlement.
- Direct samples the target policy from the start and uses ordinary means.
- Stratified allocates the closest integer to 3n/4 Express trials to H, leaving at least one per route. Combine the two route means with the target weights. The Standard count stays n.

Count the additional categorical parent draws separately. All methods deploy with one fresh three step path. We do not measure runtime or give the additional draws a speed credit.

## Decision

Compute exact expected full returns, probabilities of a zero payment, terminal estimate bias, and the probability that either initial action loses every descendant. Compare Global and Local separately to the strongest single fixed control among Keep, Direct, and Stratified by equal mean over the three tasks at each budget. Break control ties in the order listed. Consider a larger trial only if the same candidate gains at least .01 on that mean at **two** budgets, with no single task loss greater than .02 or increase in failure probability greater than .01 at either qualifying budget. These are illustrative practical thresholds. Less than .01 of headroom above the best control rules out a gain of that size. Report this headroom separately.

As diagnostics add ten or subtract ten from every settlement. Compare holding h fixed with moving it by the same amount. Require exact invariance in the latter case. A zero payment event always refers to the original Express failure. Finally compare to terminal means without missing branches and check a small case directly by enumerating labeled parents.
