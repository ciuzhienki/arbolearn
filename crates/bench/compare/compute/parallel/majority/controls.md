# Controls for the Same Root Law

Use the notation of the [proof](proof.md). All exact controls must reproduce the same probability, including the chance of taking a suboptimal action under that distribution. An exact draw by itself cannot improve its expected return.

## Direct Comparisons

These comparisons are analytic.

- A full solve reads M distinct rows and returns exact scores and probabilities. A stronger fixed control uses the same activation p as majority. On a miss it returns a fair bit. On a hit solve the table and use conditional signed mean h(x)/p. This is legal since |h(x)| ≤ p. It costs p M rows, equal to majority for a one-row child. If only a teacher is needed, its scalar mean squared error is `(1−p)h(x)²/(4p)`.
- A fixed positive sign count has a polynomial response. For example, applying the exact posterior formula to one observed sign has mean p x. At t = 3/4 and x = 1/2 that gives 1/6 in place of h(x) = 3/(8+sqrt(73)). It costs one child evaluation. Any bounded random count has the same polynomial obstruction. Dense deterministic rows can escape the obstruction because they reveal scores exactly.
- In a direct binary contest at the root, use a fair leaf with probability 1/(1+t). Otherwise compare two recursively generated candidates with a fresh signed comparison, ignoring the sign for equal labels. If the first is A and the second B, prefer the first on a positive sign. Reverse the rule for the opposite order. For input signed mean h, the contest has mean `h+x(1−h²)/2`. The mixed recursion yields the required equation. Reserving one sign to every internal node costs `t/(1−t)` signs on average at t < 1. This particular reservation is conservative. At t = 1 the full tree has infinite mean, and above one it can survive. The adaptive binary method in `parallel/reciprocal` instead exploits information across layers.
- For 0 < t < 1 expand h into odd powers. With probability `Catalan(j)(t/2)^(2j+1)` take 2j+1 signs and return their product times the alternating sign `(−1)^j`. Otherwise use a fair bit. The Catalan generating function gives h. Its absolute sum is `t/(1+sqrt(1−t²))`. The expected sign count is `t/[sqrt(1−t²)(1+sqrt(1−t²))]`. At t = 1 this has infinite mean. Above one absolute convergence fails at the endpoints.

For t = 1/2 the full root contest uses one sign on average and the odd product uses 0.309401. Majority uses 0.293989 and the minimum call probability 0.236068. These are costs of explicit implementations. The proof bounds any plan making only independent sign requests.

A prior sampler and bounded positive multipliers already permit width-independent rejection for a forward KL posterior. Its normalized exponential target differs. For reverse KL, the existing contest in `parallel/drawset/reverse.md` already gives a scored draw at one wide node with a width-independent mean when the penalty exceeds the score range. This package uses that result for a child and studies a new choice of root computation.

## Why the General Correction Was Deferred

The original alternative was a randomized deletion correction. The following bound screens it analytically on the same two-layer case with t = 1/2. It counts prior tickets before merging duplicates. It gives a sufficient cost, without a lower bound on every possible correction.

Let F(P) be a probability vector on a finite output set, evaluated at a distribution P on a finite input set. Assume continuity, every component at least δ > 0, and four continuous derivatives with directional bounds `L_j` for directions that are differences of probability distributions. Include boundary points and all segments below. The empirical law P at n independent tickets has centered deletion directions `T_i = P−point(i)`. Write fₙ for F(P) and angle brackets for uniform deletion, always without replacement.

```text
H_n = n f_n − (n−1) <f_(n−1)>
I_n = H_n − <H_(n−1)>
    = n f_n − 2(n−1) <f_(n−1)> + (n−2) <f_(n−2)>.
```

In the two reduced terms the displacements from P are `T_i/(n−1)` and `(T_i+T_j)/(n−2)`. Both have mean zero. For the second and third derivative forms on these directions, averaging over distinct i,j gives

```text
<(T_i+T_j)^2> = 2(n−2)/(n−1) <T_i²>
<(T_i+T_j)^3> = 2(n−4)/(n−1) <T_i³>.
```

These identities follow by expanding each power and using `sum_i T_i = 0`. In I the quadratic terms cancel, and the cubic coefficient on the mean third derivative divided by 6 is `−2n/[(n−1)²(n−2)²]`. The two fourth-order remainders contribute at most `(2+16)L_4/[24(n−2)³]`. Thus for each component,

```text
|H_N−f_N| <= L_2/[2(N−1)]
|I_n| <= C/(n−2)^3,    C = L_3/3 + 3L_4/4.
```

Use N ≥ 3. Draw n > N in advance with probability `b_n = 2(N−1)(N−2)/[(n−1)(n−2)(n−3)]`. These probabilities telescope and E n = 2N−1. Return H on the first N tickets plus `I_n/b_n` on all n. Full deletion averages suffice. A cheaper version samples one deletion for H and one ordered pair for I. For H remove the linear Taylor term from the sampled reduced value. For I use only the sampled fourth-order remainders plus the displayed cubic coefficient times the third derivative along the first direction divided by 6. This preserves the conditional expectations and both bounds on each realization. Directly sampling the uncorrected deletion terms would lack those bounds.

All derivative terms sum to zero across outputs. The result has mass one and is nonnegative whenever

```text
L_2/[2(N−1)] + C/[2(N−1)(N−2)] <= delta.
```

The second bound ensures that the expectation of `|I_n|/b_n` is finite, so the expectations telescope to the limit of the expected H. Bounded convergence for the empirical plug-in value and the first bound give F at the population law. The method has a finite mean with no deterministic query cap.

### Cost on the Two-Layer Case

For the child let `u = 4/(4+R−Q)`, with R the raw posterior value. Here E averages over the prior and `E u = 1`, so `E u² >= 1`. For each fixed R, varying Q in [0,1] puts u in `[4/(4+R), 4/(3+R)]`, of width at most 1/3. A perturbation by s times a difference of distributions changes R by a series bounded in absolute coefficients through degree four by the following U. Expand the reciprocal in the perturbation of R and isolate its linear term. Use `E u^(j+1) / E u² <= (4/3)^(j−1)` and the range bound `(4/3)^(j+1)−1` on the difference of moments, largest at R = 0.

```text
U = 4s/3 + sum_{j=2}^4 U^j / 3^(j−1)
         + s sum_{j=1}^3 [(4/3)^(j+1)−1] U^j / 4^(j−1)
  = 4s/3 + 44s²/27 + 872s³/243 + 21340s⁴/2187    through degree four.
```

The root probability as a function of `z = R−1/2` is `1/2+z/[2(1+sqrt(1+z²))]`. On each complex circle of radius 1/2 centered at a possible z, the real part of 1+z² is positive and the centered probability has modulus at most 1/2. The Cauchy coefficient bound gives the upper series `U+2U²+4U³+8U⁴` after subtracting the constant term. Multiplying coefficients by factorials permits `L_2 = 280/27`, `L_3 = 10576/81` and `L_4 = 1649120/729`. Both output probabilities exceed 3/8. The first integer satisfying the sufficient bound at δ = 3/8 is N = 58. The resulting mean is 115 tickets, far above the 0.391985 leaves of majority followed by the contest. No experiment with this deletion schedule is warranted here.

## Earlier Methods

[Unbiased Monte Carlo for Optimization and Functions of Expectations, Section 2](https://web.stanford.edu/~jblanche/papers/wsc15B_G_5_Revised.pdf#page=3) randomizes a multilevel correction for functions of expectations. Under regularity and moment assumptions the construction targets finite variance and finite expected work. A plain coupled difference of the fine estimate and the average of two coarse halves can have either sign. At any level, two halves consisting entirely of opposite input signs need not be close. Dividing that difference by the level probability can violate probability bounds even if the variance is finite.

[The nonlinear Monte Carlo identity in Equation 2](https://arxiv.org/pdf/1610.02684#page=6) uses independent products to estimate powers of conditional expectations. [An asymptotically optimal Bernoulli factory, Algorithm 1 and Theorem 3](https://arxiv.org/pdf/1612.08923) treats certain nonnegative series and a derivative lower bound for fast Bernoulli factories. The majority construction uses positive mixing over binomial tail functions. Its lower bounds exploit a sample count fixed before the observations.
