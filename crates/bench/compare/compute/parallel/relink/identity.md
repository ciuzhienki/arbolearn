# What Averaging Incoming Weights Computes

Consider independent complete trajectories. Force each root action a fixed positive number of times, with nₐ paths for action a. After that, draw actions under q and evaluate a fixed policy π. Both policies use the same public key at a given time. Whenever π assigns positive probability, q must also. The conditional law of public reward, discount, and next key given the entire visible prefix and action must depend only on the time, key, and action. Include any controller memory needed for this property.

## Two Directions through the Same Records

Give path i from root a an incoming vector with entry `dᵢ/nₐ` for a and zeros elsewhere, where dᵢ is its initial discount. Add any initial reward to the estimate for action a with coefficient `1/nₐ`. Write `wᵢ = π(action | key)/q(action | key)` at the current step. **Path** uses the vector c on that path to add `c wᵢ rᵢ` to the estimates and carries `c wᵢ dᵢ` to the next step. Change of action probabilities gives the usual unbiased estimate for each root, with each reward weighted through its own step.

**Pool** first replaces every incoming vector in a group by the group's mean. For the n records at this time and key, let vᵢ denote the value at the next key of record i, zero after the final step. The corresponding backward operation is

```text
V = (1/n) Σᵢ wᵢ (rᵢ + dᵢ vᵢ).
```

Indeed the sum of incoming vectors multiplies this scalar. Distribute the sum over the records, then propagate the discounted terms. Applying this identity at each layer proves equality with the [forward pass](relink.py) for every fixed batch, including records carrying different prefix weights. The identity alone says nothing about the correctness of grouping.

For unit discounts the empirical entry from x to y is the sum of wᵢ on x-to-y records divided by the number at x. This implements the **unnormalized** state recursion of [the original marginalized estimator, Equation E.1](https://arxiv.org/pdf/1906.03393#page=36) with a separate start distribution per root and the weighted state reward of [State-MIS](https://arxiv.org/pdf/2001.10742#page=8). Row sums need not be one. The experimental normalization in Algorithm 1, step 6 of the first paper changes the calculation. Pool adds no transition samples to that model-based evaluation.

**Table** first takes an empirical conditional mean for each observed action, multiplies by π, and sums. This is the [tabular model estimator](https://arxiv.org/pdf/2001.10742#page=9) with zero for unobserved actions. For each observed action b with count nᵦ, it uses `n π(b)/nᵦ` instead of wᵢ. Matching the empirical action frequencies to q makes both operations equal. With uniform q, target mass 3/4 on the paying action, and two paying records among three, Pool gives one and Table gives 3/4. Both actions appeared. **Present** divides Table by the total target mass of the observed actions.

## A Finite Variance Comparison

Condition on the initial records, then on the unordered collection of outgoing records at each time and key. Include next keys, rewards, and discounts. Give otherwise identical records independent random tags to distinguish copies. A matching pairs every incoming visit with exactly one outgoing record and uses every record once. The layered graph has no cycles. Each local assignment can be chosen independently because the counts of arrivals at the next keys are already determined.

Every matching has the same likelihood. The product contains exactly the same behavior probabilities and transition factors. The sufficiency and independence assumptions allow this factorization after integrating out hidden states. Thus each matching is uniform. Conditional on earlier assignments, every outgoing record receives the average incoming vector in expectation. Linearity then gives

```text
Pool = E[Path | initial records and public layer tables].
```

For any fixed vector u, total variance removes exactly the expected conditional variance of `u · Path` from its variance. The means agree and so do the biases. This proves a weak improvement in mean squared error for every fixed linear root contrast with finite second moment. When root labels are linked, comparing individual error bars can miss covariance in a difference.

This is a Rao-Blackwell argument on a **whole batch**. [Earlier work on optimal unbiased value estimation](https://arxiv.org/abs/0908.3458) analyzes sufficient statistics and empirical value estimation on acyclic Markov reward processes. Here the likelihood factors also include sampled actions and we retain several root values. We claim no minimum variance property. [Results on conditional importance sampling](https://proceedings.mlr.press/v119/liu20a.html) show why reducing variance separately at different times need not improve a sum. Our comparison conditions the entire original estimate on one collection. It does not cover substituting known population marginal ratios, dividing by random final mass, or maximizing over policies fitted on the same records.

## A Chain at Any Even Width

Give half of N paths to each root. Use initial discounts 1/2 and one. All paths subsequently meet at one public key per layer, with a constant final payoff one. At every step the likelihood factor independently equals 1/2 or 3/2 with equal probability. Each path product has second moment `(5/4)ᴴ`. Pool carries a product of H independent layer means, each with second moment `1 + 1/(4N)`. The true gap is 1/2. Its variances are

```text
Path    5/(2N) × [(5/4)ᴴ − 1]
Pool    1/4 × [(1 + 1/(4N))ᴴ − 1].
```

With no meetings, averaging leaves Path unchanged. Even complete mixing retains exponential growth at fixed N in this example. A normalized estimate recovers the constant payoff exactly. See the [failure cases](limits.md) before applying the argument to search.
