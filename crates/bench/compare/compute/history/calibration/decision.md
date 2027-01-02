# What the History Can Reveal

## Four Likelihoods Are Enough

Use the binary experiment in the [protocol](protocol.md). Let δ = 1/4 and βₜ = s f(t)/2. An independently randomized log gives U = AY, V = XY, W = AX = UV. For u and v in {−1, +1},

```text
P(U=u,V=v | θ,s,t) = (1 + θδu + βₜv)/4.
```

Indeed, given X and A the probability of U = u is `(1 + u(θδ + βₜW))/2`. Averaging over the two assignments of X and A with the same W gives the displayed result. Conditional on U and V those two assignments are equally likely, independently of the hidden signs. Thus the reduction retains all information. Different rows are independent **given the two signs**.

For the four combinations of signs maintain likelihoods starting at one and multiply each by `4 + θu + 2s f(t)v`. The common denominator is 16 per row. Each new path has four branches. [The calculator](calibration.py) adds path masses with integer arithmetic. Signs of estimates and exact ties use rational arithmetic.

## Best Predictable Baseline Under This Prior

Before action t the posterior mean of s is the likelihood-weighted average of its two possible values. Call this mean mₜ. X carries no further information about s. Hence the best prediction of Y from past information and X is `X f(t) mₜ/2`. Predict uses that baseline. It minimizes each conditional expected squared contrast, since `A² = 1`. For every hidden pair, each contrast still has conditional mean θδ. Cross terms between innovations at different times vanish. The expected squared error of the mean over the prior is

```text
[N (1 − δ²) − sum_t E[(f(t) mₜ/2)²]] / N².
```

This proves optimality for mean squared error among predictable action-independent baselines in the same uniformly sampled contrast, with one equal contribution per outcome. The claim allows the estimator to know the law and schedule. It does not optimize decision accuracy.

For comparison, a known coefficient kₜ multiplying X gives conditional variance

```text
1 − δ² − βₜ² + (βₜ − kₜ)².
```

The controls Zero and Raw take k = 0 and 1 respectively. For Ridge, `kₜ = sum_{j<t} Vⱼ / t`. Its expected last term at fixed hidden signs is

```text
(βₜ − sum_{j<t} βⱼ / t)² + sum_{j<t} (1 − βⱼ²) / t².
```

The first term exposes the cost of obsolete observations. At a common nonzero β the sum of both terms is `[β² + (t−1)(1−β²)]/t²`. Against no baseline, this gives a strict variance improvement on the overall estimate precisely when the sum of these terms is less than Nβ². [The table check](screen.py) verifies these variances against the complete enumeration. An oracle that knows the schedule can use `f(t)V` in place of V on any of the four nonzero schedules. This substitution reduces their laws to Stable, explaining why Predict and Exact each give identical performance on all four.

## Best Unbiased Estimate Using the Whole Log

Let H be the complete independent log. Use the posterior mean `m = E[θ | H]` and let `M = E[m²]` for the specified uniform prior on the hidden pair. M is positive because the first U already has a nonzero correlation with θ. Define

```text
T = δ m / M.
```

Negating all U values exchanges the two θ signs while leaving s unchanged. It negates m. Negating all V values exchanges the two s signs and preserves m. Hence `E[m | θ,s] = aθ` for one constant a. Taking the expectation after multiplying by θ gives `a = E[mθ] = E[m²] = M`. Thus T is unbiased for θδ under every hidden pair.

For any estimate Z unbiased under each pair, including estimates with independent auxiliary randomness, `E[Zm] = E[Zθ] = δ`. The Cauchy inequality gives `E[Z²] ≥ δ²/M`. T attains equality, so its mean squared error is `δ²(1/M − 1)`. Its risk is the same under every pair by symmetry. This proves minimum average risk and minimum worst-case risk among those unbiased estimators. It does not prove minimum risk separately under every individual pair.

The sign of T is a Bayes decision for θ. A fair tie gives equal errors under all four pairs, so it also minimizes worst-case decision error. The identities use a known δ, prior, schedule, cost, and observation law. Computing M by enumeration is a separate cost. The decision needs only the sign of the posterior mean. The normalization and guarantee of zero bias rely on that specific gap and family. The exact bound applies to the independent log. A method that learns s for free or changes the collection design has different information.

## Fixed Coefficients and Reusing Future Observations

A fixed coefficient λ gives total `sum U − λ sum W`. Its sign can change only at `λ = (sum U)/(sum W)` when the denominator is nonzero. The two sums can independently take each value from −N to N in steps of two. The finite search in the protocol therefore covers all possible decisions of this rule, including ties. It chooses by expected return. Other coefficients that make exactly the same decisions can have different variances. Fixed averages over s. Informed sees s, so negating s and W makes the same calculation apply with the opposite coefficient.

Leave uses the average of all other V observations as the coefficient of X for each row. Future observations are independent of that row conditional on the hidden signs in this experiment. In general they can depend on that row through policy updates. For N ≥ 2 the estimated gap here is

```text
[N sum U − (sum W)(sum V)] / [N(N − 1)].
```

Only three sums and a count are needed. It is an aggregate estimate at the end of the log. Using it as a predictable per-row gradient would be unsafe.

## When the Collector Can Choose Actions

Pair and Four assign W using an independent random sign for each block and the fixed pattern in the [protocol](protocol.md). Action A = WX. Conditional on the assignment, U has mean θδ + βₜW. Over the signs of the blocks the estimate `sum U / N` is unbiased for θδ. With a pattern P repeated in blocks, its variance is

```text
[sum_t (1 − δ² − βₜ²) + sum_blocks (sum_{t in block} βₜ Pₜ)²] / N².
```

The second term is zero when the assignment cancels the shift in every block. Pair achieves that on Stable and Switch. Four also does so on Alternate, but amplifies a shift aligned with its own pattern. The block design loses conditional support after the first row of a block. It supplies an estimate across assignments. It cannot simply replace independent exploration in a per-state policy gradient.

## A Worst-Case Limit Even With Informative Features

Allow any fixed unknown schedule of N signs in {−1, +1}. Keep the coupling to X at magnitude 1/2 on **every** round. The collector may choose A using X, all previous feedback and private randomness, paying one index for each observation. It sees no extra information about the schedule. A fair tie and majority of U under independent uniform assignment attain the exact minimax accuracy

```text
P[B > N/2] + P[B = N/2]/2,    B ~ Binomial(N, 5/8).
```

The displayed joint law of U and V gives independent correct votes with probability 5/8 at every fixed schedule. For an upper bound put a uniform prior on θ and draw each schedule sign independently and fairly. Integrating over the fresh sign removes the shift even conditional on any allowed action choice. The whole history can now be generated from N independent votes with correctness probability 5/8 together with the collector's private randomness and independent X values. The likelihood ratio under this prior makes majority optimal. Worst-case performance cannot exceed this prior average.

This is the voting argument used in [Tilt](../tilt/minimax.md), now with a nonzero but arbitrarily changing feature effect. The limit applies to the enlarged schedule class. It does not bound what a method knowing a stable relation can achieve on Stable.
