# When Does Matching Pay for a Noisy Continuation?

## Exact Checks to Run

Freeze these questions and hand examples before coding. Use the [two fixed action quotas](proof.md) with independent samples. Focus on one **linear contrast** of two returns that share the same conditional law at each recorded outcome. The law can vary with the outcome. Choose the second action on ties. Use rational arithmetic. No fitting, measured data, or throughput comparison enters these examples.

1. Check the lower bound for noise over symmetric linear estimates that are unbiased for every bounded function. With constant conditional variance, try to break the order Balance, All, Pair, and twice Balance. Include identical laws, disjoint supports, and overlapping supports. Check the upper limit as the two laws approach equality. Concentrate the noise on a shared outcome to challenge the last bound under unequal variances.
2. Separate variation of the conditional mean from remaining noise. Test whether an appropriate fixed center can always make Balance competitive with matching in total variance. Derive the effect of an unknown center. Include a sample covariance corrected for fixed counts, with and without access to the population moment. Check whether a known action cost can simply enter the observed returns.
3. For a possible benefit, use two draws per action. Each action emits zero half the time. Otherwise A emits +1 and B emits −1. The return is one plus this observation plus independent noise of either sign with magnitude 1/25 and equal probabilities. Charge A 47/100. These numbers put one informative draw close to the decision threshold. Check the hand prediction that All can beat Pair, Direct, and covariance but lose to Balance with the correct center. Include zero as a wrong center and the row normalization from the earlier example. Check whether stratification can remove the benefit. Separate what the planner can observe from an oracle mean.
4. Check identities with a distinct asymmetric case and an incorrect use of the same observations to normalize a value. Use small exact examples to test claims, including negative ones. Stop after deriving boundaries and a proposal that could fail on a new problem. The examples are constructed for this question and give no estimate of performance across problems.

## Decision

**Use the cheapest credible center first.** With an appropriate known constant, the balance estimate has at most the total variance of any of the three assignment estimates, even with varying noise. A poor constant can reverse the result. In our favorable example the full matching calculation even has a linear time equivalent. The case for the general count recursion would need a decision improvement with uncertain centers and partially overlapping densities.

## A Fixed Count per Action

Write A and B for the two sampling laws. Shuffle m independent records from each action uniformly. Keep the source signs L equal to +1 for A and −1 for B wherever an estimator uses them. Define

```text
N = 2m,     M = (A+B)/2,     δ = (A−B)/(A+B),     r = E_M[δ²].
```

Use densities relative to a common measure on their union. Thus `E_M δ = 0`, `E_A δ = r`, and `E_B δ = −r`. The outcome z gives a common conditional law for the remaining return Y. Let `Y = f(z)+ε`, with conditional noise mean zero and variance `v(z)`. Draw those errors independently given the design, which comprises all outcomes, source labels, and any independent marks or pairing. All variables below have finite second moments where used. The target and the balance estimator with a fixed center c are

```text
Δ = E_A Y − E_B Y = 2 E_M[δ f],
B(c) = (1/m) Σᵢ δᵢ(Yᵢ−c).
```

This is a comparison of fixed continuations before nonlinear policy improvement. Known action costs enter below. Keep the same conditional return law under both sources. A sufficient public state may include time and controller memory. In a partially observed problem this may require the full belief.

## The Noise Floor

Consider a linear estimate `H = b + Σᵢ cᵢYᵢ`. Its intercept and coefficients depend only on the design and follow the records under every permutation. Use the same rule for all bounded f and require the correct expectation for every such f. Taking f zero gives `E b = 0`. Symmetry then gives

```text
N E_M[f(z) E[cᵢ | zᵢ=z]] = 2 E_M[δ f].
```

Testing all indicators proves `E[cᵢ | zᵢ] = δᵢ/m` almost everywhere. Without symmetry this argument constrains the average over slots. A baseline trained separately can be held fixed through this calculation. An oracle that changes the coefficients with f would need a different argument.

The law of total variance splits the error into the variance of `b + Σᵢ cᵢ f(zᵢ)` over designs and the noise contribution J. By conditional independence and the coefficient identity,

```text
J(H) = E Σᵢ v(zᵢ)cᵢ²
     = (2/m) E_M[v δ²] + E Σᵢ v(zᵢ)(cᵢ−δᵢ/m)².
```

Balance attains the first term. Its fixed center does not affect J. For Direct the coefficient is `Lᵢ/m`. For Pair and All it is the conditional expectation of that coefficient after forgetting source assignments within a pair or within the whole group. The design still reveals v. Successive conditioning gives `J(Balance) ≤ J(All) ≤ J(Pair) ≤ J(Direct)`. Treating the residuals as independent matters. For instance, a common additive shock cancels in a contrast with coefficients summing to zero even where Balance has a random nonzero sum.

### A Tight Factor of Two

Let `v = σ²`. For a randomly ordered pair the joint law relative to two independent M draws is `1−ab` where a and b are their respective values of δ. The conditional mean of the first source sign is `(a−b)/(1−ab)` and the second has the opposite sign. Thus

```text
J(Pair) = (2σ²/m) E[(a−b)²/(1−ab)]
        = (2σ²/m) {2r − E[(ab)²(2−a²−b²)/(1−ab)]}
        ≤ 2 J(Balance).
```

Both expectations use independent M draws. For `ab < 1` expand the first integrand as `a²+b² + ab(a²+b²−2)` minus the displayed remainder. The expectation of the middle term vanishes by independence and zero means. At `ab = 1` the pair law has zero mass, but the independent product law can have positive mass. Use the continuous limits zero for the first integrand and **two** for the remainder. Indeed `(1−ab)²−(a−b)² = (1−a²)(1−b²) ≥ 0` and `2−a²−b² = 2(1−ab)−(a−b)²`.

For symmetric δ equal to ±d, `0 < d ≤ 1`, the ratio is `2/(1+d²)`. It approaches two as d decreases to zero. At d = 0 both contributions vanish. For disjoint supports r = 1 and matching preserves the observed sources.

**Varying noise.** Suppose each action emits zero half the time. Otherwise A emits +1 and B emits −1. Here δ equals the observation. Put unit variance only at zero and take m = 1. Balance ignores noise at zero. Pair and All have noise contribution 1/2 because exactly one record is zero with probability 1/2 and the other identifies both sources. There is no finite factor bound. Adding a small positive variance to the other two outcomes gives the same divergence in the limit.

## What Can Replace an Unknown Center?

Suppose the estimate must be unchanged by adding a constant to every return in a batch. This requires `Σ cᵢ = 0`. Given `zᵢ` the expected source sign is `δᵢ`. The remaining signs sum to the negative of the actual sign. Each other outcome has mean contrast r times its own sign. Thus `E[δ̄ | zᵢ] = (1−r)δᵢ/N`, where the bar is the sample mean. This gives a corrected covariance estimate

```text
S = 2 Σᵢ (δᵢ−δ̄)Yᵢ,      T = S/(N−1+r).
```

Its coefficients t sum to zero and satisfy the required conditional means. For any competing c in this class, `E Σᵢ tᵢ(cᵢ−tᵢ) = 0`. The δ term vanishes by conditioning on each outcome and the mean term vanishes by the zero sums. Thus T minimizes J for constant variance in this class. Since `E Σᵢ (δᵢ−δ̄)² = r(N−1+r)`,

```text
J(T) = (2σ²/m) r N/(N−1+r).
```

The fixed counts explain the extra r in the denominator. For an equal cost greedy comparison only the sign of S matters. Accumulating δ, Y, and their product needs linear time and constant scalar storage. When the distributions coincide S is zero. When they are disjoint T equals Direct.

### Fixed Action Costs

Let C be the known cost of A minus that of B. When r is available, subtract C after estimating Δ. Equivalently, one can subtract `C h(z)` from each return if `E_A h − E_B h = 1`. For `r > 0`, `h = δ/(2r)` works, though this transformation can change the design variance. At r = 0 the cost alone decides the comparison.

When r is unavailable, set `s = Σᵢ δᵢ²/N`. The statistic `S−C(N−1+s)` has expectation `(N−1+r)(Δ−C)` since `E s = r`. Its sign gives a feasible choice without acquiring more outcomes. This identity is about the mean of a signed score. The ratio `S/(N−1+s)` can be biased. We call this rule Sample. It needs only one additional sum of squares.

**Charging the observed source can reverse the answer.** Subtracting C on the samples drawn by A before computing T changes the mean by `−C N r/(N−1+r)` because the source signs sum to zero and `E[δᵢ Lᵢ] = r`. It breaks the common conditional law. With N = 4, r = 1/2, Δ = 1, and C = 6/5 the net value should be −1/5. That substitution gives +11/35 in expectation. A separate charge in each action's own return after probabilistic assignment does preserve the cost because each row has known mass m.

## Total Variance with a Known Center

The noise lower bound leaves open the variance due to f. In fact a suitable center makes Balance competitive in **total** variance. Let D denote Direct, H any of Direct, Pair, or All, and `U = Σᵢ g(zᵢ,Yᵢ)` any common square integrable sum. Since the conditional law of Y is the same under either source, revealing Y does not change the assignment probabilities once z is known. U survives every erasure, so `Cov(H,U) = Cov(D,U)`.

Write E for the joint law of z under M and Y given z in the next calculation. Returning to the independent samples before their shuffle gives

```text
Cov(D,U)      = Cov_A(Y,g) − Cov_B(Y,g)
              = 2 {E[δYg] − E[δY] E[g] − E[Y] E[δg]},
Cov(B(c),U)   = Cov_A(δ(Y−c),g) + Cov_B(δ(Y−c),g)
              = 2 {E[δYg] − E[δY] E[g] − (c+E[δ²(Y−c)]) E[δg]},
Cov(H−B(c),U) = 2 {(1−r)c − E[(1−δ²)Y]} E[δg].
```

For `0 < r < 1` define two constants

```text
c₁ = E[(1−δ²)Y] / (1−r),     c₂ = E[δ²Y] / r.
```

Choose c₁ in the covariance identity. The residual is orthogonal to every common sum, including `B(c₁)`. Since both estimators have mean Δ,

```text
Var H = Var B(c₁) + E[(H−B(c₁))²].
```

A second calculation finds the best center for Balance itself. The two strata are independent, so sum their variances and divide by m to obtain

```text
Var B(c) = (2/m) {E[δ²(Y−c)²] − (E[δY])² − (E[δ²(Y−c)])²}
         = Var B(c₂) + (2/m) r(1−r)(c−c₂)².
```

The first center gives the projection and the second minimizes variance. They can differ. For `A = (2,1,1)/4`, `B = (1,4,1)/6`, and `f = (1,0,3)` they are 187/179 and 143/246. At r = 0 or 1 the choice of center has no effect.

**Boundary for an estimated center.** If c comes from independent data, replace the squared distance in the variance formula by its expectation. Thus H has lower variance precisely when

```text
E[(c−c₂)²] > (c₁−c₂)² + m E[(H−B(c₁))²] / [2r(1−r)].
```

The two centers require population information. They are benchmarks for this calculation. Estimating either from the same records can introduce bias. All and Pair retain exact invariance to an arbitrary common offset without knowing the conditional mean. None of these variance statements implies a comparison of greedy choices.

## A Benefit and a Cheaper Equivalent

Use the three outcomes `(+1,0,−1)` from the contract with m = 2. Let `Y = h + z + ε` with a common offset h and constant noise variance `σ²`. Then `δ = z`, `r = 1/2`, `Δ = 1`, and `c₁ = c₂ = h`. Let u and v count the informative nonzero outcomes of A and B. Write k for their sum and d for their difference.

The informative records identify their own source. The other `4−k` records are equally likely to occupy the remaining slots. Their source signs must sum to −d. Consequently All is **exactly Balance centered on the sample mean of the zero records**. If there are no such records, d = 0 and any center works. Three sums and counts suffice for this particular law without evaluating the quadratic count recursion. The same identity holds at any m for `δ ∈ {−1,0,1}`, even with different returns within each group.

More generally define Overlap by estimating c₁ with `Σ(1−δᵢ²)Yᵢ / Σ(1−δᵢ²)` when the denominator is positive, and zero otherwise. This gives the same calculation in the example. For constant `|δ|` strictly between zero and one it centers on the batch mean, giving `S/N` with bias `−(1−r)Δ/N`. Treating a center from these same draws as independent can break the guarantee.

### Variance Terms

| Difference Estimate | Design Variance | Noise Contribution |
|---|---:|---:|
| Direct | 1/4 | σ² |
| Pair | 1/4 | 3σ²/4 |
| All or Overlap | 1/4 | 31σ²/48 |
| Balance at c | (1+(h−c)²)/4 | σ²/2 |
| Corrected covariance T | 5/14 | 4σ²/7 |

Direct, Pair, and All have conditional mean k/2. Each informative record contributes a squared coefficient of 1/4 to All. When k < 4 the other records contribute `d²/[4(4−k)]` together. Given k, the k informative positions form a uniform subset of four, so `E[d² | k] = k(4−k)/3`. Averaging gives `E[k]/4 + E[k 1{k<4}]/12 = 31/48`. Each pair uses both returns if either is informative, with probability 3/4. Balance at h again has conditional mean k/2. Use the center formula for the other constants. The conditional mean of T is `(4/7)(k−d²/4)`. For k from zero to four the values of seven times this mean are 0, 3, either 4 or 8, 11, and 16. Their multiplicities are 1, 4, 2, 4, 4, and 1 among the sixteen outcome patterns.

For `0 < σ² < 36/25` and `(h−c)² > 7σ²/12`, All beats Direct, Pair, Balance at c, and T in total variance. It ties the cheaper Overlap exactly. When the signal is small compared with the residual noise, T can win. At a correct center Balance wins whenever the noise variance is positive.

### Decisions at the Fixed Cost

Take the promised h = 1 and two possible errors ±1/25 independently per record. The exact probability of choosing A, which is better by 53/100 after cost, has denominator 64. Every method uses four records. Expected regret is the error probability times 53/100.

| Method | Correct Choices out of 64 |
|---|---:|
| Direct | 55 |
| Pair | 56 |
| All | 59 |
| Overlap | 59 |
| Balance at zero | 48 |
| Balance at the oracle center | 60 |
| Row normalization | 44 |
| Covariance T | 44 |
| Sample | 51 |

With k = 1 the conditional mean of All is 1/2. One informative observation has weight of magnitude 1/2 and the other three have magnitude 1/6. Only one of sixteen sign patterns loses at cost 47/100. With k = 0 the estimate vanishes, and with k ≥ 2 every sign pattern wins. Sample compares the sign with the estimated cost multiplier. Its associated ratio has bias −391/10920 in this problem. Row divides each balance row by its own total before subtraction, as in the [original controls](proof.md#decision-reversals-at-one-step).

**Stratification can remove the benefit.** If the simulator allows one draw from each outcome per action at the same cost, Direct has a difference of at least `1−2/25` for every sign pattern. The chance of the correct choice becomes one. This changes the sampling design and requires access to the strata. No superiority over that control follows here.

## What to Test Next

**Hypothesis.** With a costly delayed return, a poorly known common offset, and partly overlapping continuous outcomes, conditioning on counts can reduce decision regret at small independent quotas. There must be residual information about the source after observing an outcome, and the variation of the conditional mean must matter. Nearly pure noise favors Balance or covariance. The three outcomes above already permit a cheaper exact implementation.

A useful development case would compare two fixed interventions with uncertain physical displacement. Use continuous overlapping distributions whose contrast magnitude varies, a fixed long continuation with a nonlinear terminal cost, and independent observations of a rare penalty. Score both densities under the sampler used in planning. Exclude the scoring environment from the planner. Hold out offsets, dynamics, and shapes of terminal cost. The offset must stay hidden from the planner unless a charged predictor estimates it. Keep the model and the true dynamics separate when assessing execution loss.

Use Direct, Pair, All, corrected covariance where r is available, Sample, Row, Overlap, and Balance with zero and with a separately predicted center. Include a calibrated center from paid independent draws. Compare common random numbers and stratification as separate designs wherever the simulator permits them. Charge every model evaluation, score, calibration sample, and reduction. Measure regret on fresh outcomes, rare severe losses, and elapsed time. Stop if a cheaper method matches the decisions or if a gain needs access to an unknown population quantity. A precise variance inequality alone would not justify adding a search rule.

## Reproduction and Related Work

Run `python3 -BS crates/bench/compare/compute/parallel/matching/test_noise.py` with Python 3.11 or later. The [finite calculation](noise.py) directly lists possible source subsets. The [tests](test_noise.py) compare every basis coefficient on the asymmetric example with the earlier count recursion and pair formula. They also check the two noise bounds, the two centers, the fixed cost, and the exact sign counts. No archived data are needed.

[He and Owen](https://arxiv.org/abs/1411.3954) analyze stratified mixture sampling with control variates. Work on policy gradients includes both [optimal baselines](https://www.jmlr.org/papers/v5/greensmith04a.html) and [covariance and centering under importance sampling](https://arxiv.org/abs/2610.22263). Here the target is a difference of two fixed laws with an exact quota from each. We use that design to derive the covariance correction, the variance boundaries, and the comparison to [conditioning on assignments](proof.md). The reasoning does not require learning a policy gradient.
