# Which Action Deserves Another Rollout?

## Scope

Freeze this mechanism check before computing the comparison tables. Test a finite menu with a fixed positive prior, a fixed reverse KL penalty, no prediction vote, and independent chance draws. Every method receives the same menu. Each visit buys one fresh Bernoulli return from the chosen action. Only the evaluator and the explicitly privileged references know the means. This study has no training, random seeds, inference about a population, or timing claim.

The [interval calculation](../envelope/README.md#from-a-tree-to-score-intervals) already gives the derivative of the raw policy value. The [replication](../replicas/README.md) and [conditional sampling](../conditional/README.md) studies consider different choices of which candidates or descendants to replicate. Here the same actions stay available throughout. The continuation values are unknown. The target is the result of [policy improvement](../factor/semantics.md) on their true means.

## Rule

Normalize the positive prior p. At scores Q and penalty λ solve for z above every Q so that the probabilities sum to one.

```text
πᵢ = λ pᵢ / (z − Qᵢ)             V = Σ πᵢ Qᵢ = z − λ
μᵢ = (πᵢ² / pᵢ) / Σⱼ (πⱼ² / pⱼ)
```

For any finite number of actions, μ is the gradient of V with λ and p held fixed. At fixed counts and fixed scores, independent sample means with per-draw variances σᵢ² give the linearized value variance Σ μᵢ² σᵢ² / nᵢ. With a common variance bound the reduction from one more sample is proportional to

```text
μᵢ² / [nᵢ(nᵢ + 1)].
```

Give each action one initial visit. Choose the largest reduction, substituting the current empirical means for Q after each result. Call this rule **Slope**. With fixed coefficients, selecting the largest marginal at every step minimizes the separable surrogate over positive integer counts because the successive gains of each action decrease. This argument gives no finite-sample optimality for changing coefficients or for the nonlinear value. Estimating the policy itself has a different derivative.

## Comparisons

All ordinary methods pay the initial visits, include those returns in their final means, and apply exactly the same final reverse KL improvement. There is no initial free pilot. The remaining visits follow one of the rules below.

- **Mass** uses the same marginal formula with π in place of μ.
- **Posterior** takes the largest visit deficit against π.
- **Tracking** uses the [standardized deficit rule](../../../../../../docs/design/allocation.md#target-trackers) with target proportional to p times exp(Q √max(n) / s). Measure each evaluation difference from the midpoint 1/2. On binary returns this gives s = √(1/8) by the root mean square convention.
- **Regularized** takes the deficit against the [regularized target](../../../../../../docs/design/details/water-filling.md#regularized-policy) on scores scaled to unit range with penalty √N / (N + 2), where N = 1 + Σn. Equal scores give the prior.
- **Even** splits the budget equally. **Tuned** uses the best positive fixed split for development value error at that budget, penalty, and prior.

Deficit means target times (1 + Σn) less completed visits. Tracking and Regularized transfer local formulas into a two-action simulation problem. The experiment does not reproduce tree expansion, transpositions, changing support, or the library's root schedule.

## Cases and Selection

Use two actions. Budgets are 4, 8, 16, and 32 total draws. The first prior is 1/8, 1/2, or 7/8. Use λ equal to 1/8 or 1/2 in the original reward units. For development average over both orders of each mean pair (2,14), (5,11), (3,7), and (9,13), in sixteenths. Search every split from one through budget minus one for the first count. On equal mean errors prefer the split closest to the prior and then the smaller first count. The other ordinary methods have no fitted parameter.

For evaluation cross all settings with these five pairs in sixteenths.

| Case | First | Second | Purpose |
| --- | ---: | ---: | --- |
| Wide | 4 | 12 | Equal variances |
| Close | 7 | 9 | Equal variances, small decision gap |
| Low | 1 | 9 | Same gap as Wide, higher variance on the better action |
| High | 7 | 15 | Same gap as Wide, lower variance on the better action |
| Tie | 8 | 8 | Zero decision gap |

At every tie use the first physical slot. Average each comparison over both physical orders with all inputs and fixed counts permuted together. Compare target fractions for binary allocation, using the threshold √a / (√a + √b) for a marginal with a = n₁(n₁ + 1) and b = n₂(n₂ + 1). Treat absolute differences within 2⁻⁴⁴ as numerical ties. Use integer cross products for empirical greedy ties.

## Evidence and Limits

Enumerate all histories by merging equal states of the two visit and success counts. Accumulate integer path mass with denominator 16 raised to the draw count. Require total mass one. Evaluate real functions in binary64 and cross-check small instances with high precision and a direct history expansion. For each setting report expected squared value error against V, bias, squared error of the full two-entry policy, expected return from deploying the estimated policy under the true means, and the regret and optimal hit rate of choosing the largest empirical score. A policy's true return can exceed the target policy's return.

Separate two effects. First replace the outcomes used for estimation with independent draws at the same final counts. Compute this diagnostic by mixing the exact fixed-split losses with the adaptive count distribution. Its difference from the observed loss isolates reuse of the outcomes that selected the counts. A real redraw would require another budget. Second freeze μ at the true means and compare optimal integer splits under the common variance bound and under the correct σᵢ. Evaluate both the linearized variance and the actual nonlinear value error. Include the best fixed split for the true means and the minimum expected value error from a backward calculation with known means, the same initial visits, and the same compulsory final estimate. This minimum bounds only that estimator class.

Judge each budget and penalty on the unweighted mean value error over the 15 evaluation cells. A local signal requires Slope to beat every ordinary comparison on that mean by more than 10⁻¹². Report losses against Tuned, including the worst change in greedy regret and value error. A general claim would also require no worsening of mean greedy regret and a signal in all eight groups. A failed condition preserves the narrower evidence. Keep separate outcomes for both tasks of estimation and choice.

Finally check a known adverse three-action case with four visits, p = (1/4, 1/2, 1/4), means (1/2, 1, 0), and λ = 1/2. Average all six orders. Enumerate the extra visit, comparing Slope to an even allocation with its extra visit on the first slot. This example motivated the check and carries no validation weight.
