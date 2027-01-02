# When Can More Labels Pay for Fewer Descendants?

## A Value as a Mixture

Opening a label costs a units. Each independent sign at that label costs one. Let μ be the unknown mean of the signs given the label. All labels come independently from one fixed law. The sign stream for each new label is independent of the other streams conditional on the labels. The target integrates over the labels after improving the choice between zero and the mean payoff μ.

Use equal priors, reverse KL penalty t > 0, and no prediction vote. The [binary policy calculation](../conditional/bounds.md) gives the raw payoff f. Write

```text
F = E_label f(μ),          f(μ) = (μ + √(t²+μ²) − t)/2
c = √(1+t²),              d = c−t = 1/(c+t)
ρ = 1/c²,                 z = 1−μ²
a₁ = 1/(2c),              a_(j+1) = aⱼ ρ(2j−1)/(2j+2)
pⱼ = aⱼ/d.
```

The binomial expansion `√(t²+μ²) = c − Σ aⱼ zʲ` gives `Σ aⱼ = d` at μ = 0. The positive p sum to one. To estimate term j, take a fresh label and 2j signs. Let Wⱼ be the average product of `1−YᵢYₖ` across j disjoint pairs, averaging over all pairings. For exactly 2j observations the count S of positive signs suffices.

```text
Wⱼ = 4ʲ / binomial(2j,j)  if S = j, otherwise 0
Zⱼ = [mean(signs) + d(1−Wⱼ)] / 2
F  = Σ pⱼ E Zⱼ.
```

Indeed each pair must contain opposite signs to contribute. There are `2ʲ` such sign placements among `binomial(2j,j)` placements and each contributes `2ʲ`. Independence before averaging gives `E[Wⱼ | μ] = zʲ`. The peak Wⱼ is a product of factors `2i/(2i−1) ≤ (i+1)/i` for i from 1 to j, hence at most j+1. The range of Zⱼ has length at most `Rⱼ = 1 + d(j+1)/2`.

## Expected Cost

One unbiased procedure draws J with law p before opening the label and reports Z_J. To draw J, start a walk at one, move down with probability `p₁ = (1+t/c)/2`, and otherwise move up. Stop upon reaching zero and count the downward steps. The negative drift ensures termination almost surely. To end on downward step j, the preceding path relative to one must be a nonnegative bridge of length 2j−2. Its count is Catalan number j−1 by reflection. The resulting mass `Catalan(j−1) p₁ʲ (1−p₁)^(j−1)` has the required first term and ratio, since `p₁(1−p₁) = ρ/4`.

The probability generating function is `P(x) = c(1−√(1−ρx))/d`. Its derivatives at one give

```text
E J   = 1/(2dt)
E J²  = E J + 1/(4dt³)
E J³  = E J + 3/(4dt³) + 3/(8dt⁵).
```

The expected bill is `a + 1/(dt)` and the second moment of the payoff is at most `E[(1+dJ)²]/4`. The walk needs an independent source of randomness with the specified probability. No finite cap is guaranteed. The [tests](test_stratified.py) enumerate short walks, and the fixed budget comparison uses a separate construction.

## Hard Cap

For budget `B ≥ 2(a+2)`, let K be the [prescribed cutoff](protocol.md). Reserve one label for each j from 1 to K at cost `cⱼ = a+2j`. The remaining budget `L = B − K(a+K+1)` is at least B/2. Put the omitted probability on the first group. In symbols,

```text
T_K = Σ_{j>K} aⱼ
w₁ = p₁ + T_K/d,      wⱼ = pⱼ    for 2 ≤ j ≤ K
B_K = min(d³/4, T_K) / 4
mⱼ = 1 + floor(L wⱼ / cⱼ).
```

Spend any remaining whole first group costs on group one. This cannot exceed B because the floors alone cost at most L. Split uses fresh labels in every group. It adds B_K once to the weighted sum of the group means with weights w. The expectation given a common label law is the same as in the [fixed width calculation](../conditional/bounds.md). In particular the signed bias is

```text
B_K − E_label [Σ_{j>K} aⱼ (z − zʲ)] / 2.
```

The sum lies between zero and `min(d³/4, T_K)` by the secant bound. Thus the absolute bias is at most B_K. It can equal B_K. This schedule preserves the earlier offset, which is deliberately conservative for K ≥ 2. Each group consumes only the sign count in its own label. No individual label has to supply every degree.

Independent groups and `mⱼ ≥ L wⱼ/cⱼ` give

```text
Var Split = Σ wⱼ² Var(Zⱼ)/mⱼ
          ≤ Σ wⱼ² Rⱼ² / (4mⱼ)
          ≤ Σ wⱼ cⱼ Rⱼ² / (2B)
          ≤ E_p [(a+2J) R_J²] / (2B).
```

The last step moves probability from larger increasing costs and ranges to the first term. Write `aⱼ = c bⱼ ρʲ` where b are the positive coefficients of `1−√(1−x)` and sum to one. Then `T_K ≤ c ρ^(K+1) = ρ^K/c`. Whenever `(1+t²)^(2K) ≥ B/(a+2)`,

```text
MSE Split ≤ C(a,t) / B
C(a,t) = E_p [(a+2J) (1+d(J+1)/2)²] / 2 + (a+2)/(16c²).
```

This is explicit via the three moments above. For fixed t > 0 and fixed a the required K grows as log B, while the affordable K grows as √B. The displayed condition therefore holds eventually. Before then use the variance bound plus `B_K²`. The constant can be large and diverges as t approaches zero. A penalty that varies with the budget needs a separate analysis. A second reverse KL update at fixed root penalty t multiplies the mean squared error bound by at most `1/(16t²)` for the entry probability. A greedy choice at a fixed nonzero gap g has expected regret at most the mean squared error divided by |g|. This gives no uniform bound of that order near a tie.

## A Necessary Condition for Beating Equal

Equal uses 2K signs at each of `m = floor(B/(a+2K))` independent labels. For each j at a label it averages Zⱼ over all size 2j subsets. This gives the same Wⱼ as averaging over ordered disjoint pairs in the full sample. Its mean sign term is the full sample mean. Thus its weighted sum including B_K is exactly the earlier paired estimator. Write V for the variance of this single label statistic.

Let `H = Σ mⱼ` be the number of labels used by Split. Imagine H fully sampled labels. Randomly assign them without replacement to the groups of sizes mⱼ. At each label choose a uniformly random subset of the requested size. Each subset has the law of fresh signs at that label. This produces the Split distribution. Conditional on all the complete observations, a label enters group j with probability mⱼ/H. Its coefficient in the group average is wⱼ/mⱼ. Averaging over the subset and group assignments gives exactly Equal at H labels.

By total variance, `A = H Var Split ≥ V`. Thus **Split can only win by opening more labels**. With V positive it wins on mean squared error exactly when `H/m > A/V`, because biases match. With V zero there is no variance left to improve. The cost of the imagined full sample need not fit the budget. When H = m it does fit, so the result gives a comparison without knowing any sign probabilities. A higher label count alone is insufficient.

A failure holds at every finite cap on Separate. Here μ is equally likely to be +1 or −1, so all the W terms vanish. One sign identifies the entire conditional return. Using one sign at each of `floor(B/(a+1))` labels gives zero bias and variance `1/(4 floor(B/(a+1)))`. Split has strictly positive bias B_K and variance `Σ wⱼ²/(4mⱼ) ≥ 1/(4H)` by Cauchy--Schwarz. Since H cannot exceed the one-sign count, Split loses strictly.

## The Multilevel Control

[Multilevel Monte Carlo for nested expectations](https://people.maths.ox.ac.uk/~gilesm/files/SLOAN80-056.pdf#page=7) uses a fine estimate and two coupled coarse estimates. Halves uses widths in powers of two. The first level is f of one sign. At a later width n, split the signs into halves of size m = n/2 with means U and V. The difference

```text
D_n = f((U+V)/2) − (f(U)+f(V))/2
```

has mean equal to the change from width m to width n. The level means telescope. The code averages over partitions conditional on the full positive count. This preserves expectation and can only lower variance. The residual bias at the final width n is between zero and `min(d/2, 1/(4tn))`. Convexity gives the lower end. For the upper end use `0 ≤ f(x)−x/2 ≤ d/2` on [−1,1], or use `f″(x) ≤ 1/(2t)` and variance at most 1/n for the conditional sign mean.

The first level has range length one. Later differences lie in [−d/2, 0], so their variance is at most d²/16. Also `|D_n| ≤ (U−V)²/(16t)` by the second derivative bound. Given the label, U−V is a mean of m independent centered paired differences, each with second moment at most two and fourth moment at most eight. Hence

```text
E (U−V)⁴ ≤ [8m + 12m(m−1)] / m⁴ ≤ 48/n².
Var D_n ≤ E D_n² ≤ 3/(16t²n²).
```

The [allocator](allocation.py) minimizes the sum of squared bias bound and variance bounds divided by sample counts. For each prefix and cap, try each positive final count and combine with the best shorter prefix at the remaining cap. This solves the integer problem up to the tie tolerance. It optimizes a bound. A different level allocation could yield lower actual risk.

## Scope and Limits

- **Heterogeneous labels.** The bounds need no particular law on μ. An arbitrary bounded observation in [−1,1] can produce a sign with the same conditional mean by taking +1 with probability half of one plus the observation. This adds an independent draw per observation and can add variance. Shared already realized outcomes violate the product identity.
- **Different penalties per label.** As an analytic extension, suppose the penalty is visible after opening a label and has a known lower bound t₀ > 0. Allocate using t₀. In each group take the sample mean of the label's own `wⱼ(t) [Zⱼ(t)+B_K(t)]` and sum the group means. Use the same K for all labels. The per-label bias calculation still applies. Since `p₁(t) ≤ 1`, `p₁(t₀) ≥ 1/2`, and the later ratios decrease with t, `wⱼ(t) ≤ 2pⱼ(t₀)` for every j. The absolute value of the bracket is at most `(1+j)/2 + 1/16`. In the variance proof replace Rⱼ² by `16[(1+j)/2 + 1/16]²` and use t₀ for the distribution of J. The same order follows. Without a common lower bound this proof gives no uniform constant.
- **Limits.** The model has two actions and an observable label with a simulator that supports fresh conditional calls. A controller that must choose before seeing the label has a different objective. So do unequal priors and a nonlinear backup beyond this one improvement followed by an outer expectation. No procedure here estimates all child policies, solves general tree allocation, or guarantees faster hardware execution.
