# An Exact Root Draw from a Random Majority

Use equal prior mass on two root actions. For scores Q and penalty λ > 0 maximize the posterior mean minus λ times the divergence from the prior to the posterior, `KL(prior || posterior)`. Write the gap as `Q_A − Q_B = λ t x`, with public scale t ≥ 0 and unknown x in [−1,1]. Suppose one call to the sign oracle returns ±1 with expectation x. Require independent calls and an output sign with the exact posterior probabilities at **every** x.

The first-order condition gives the required signed mean h.

```text
2h = t x (1−h²)
h(x) = t x / (1+sqrt(1+t²x²))
Pr(A) = (1+h(x))/2
```

At x = 0 this is a fair draw. When t = 0 a public fair bit suffices. Below take t > 0. This setup uses a fixed policy improvement rule. It does not model a penalty that changes with the realized number of samples.

## Select the Width First

Put `a = sqrt(1+t²)` and `p = t/(1+a) = (a−1)/t`.

1. With probability 1−p use a fair bit and request nothing.
2. Otherwise take U uniform on [1,a]. Let J count failures before the first success in independent trials with success probability 1/U².
3. Request N = 2J+1 signs together. Return their majority.

Let `M_n(x)` be the expected majority sign for n odd. Differentiating the binomial tail cancels adjacent terms. With `n = 2j+1` this leaves

```text
M'_n(x) = d_j (1−x²)^j
d_j = (2j+1) choose(2j,j) / 4^j.
```

The unconditional probability of width 2j+1 is

```text
w_j = (1/t) integral_[1,a] u^(−2) (1−u^(−2))^j du.
```

The derivative of the signed mixture equals

```text
sum_j w_j M'_{2j+1}(x)
 = (1/t) integral_[1,a] u^(−2)
     [1−(1−u^(−2))(1−x²)]^(−3/2) du
 = (1/(2t)) integral_[0,t²] (1+s x²)^(−3/2) ds
 = h'(x).
```

The binomial series for power −3/2 has coefficients `d_j`. Substitute s = u²−1. Nonnegative terms allow interchanging the sum and integral. With `r = t²/(1+t²) < 1`, each weighted derivative is bounded by `w_j d_j <= p (2j+1) r^j`, giving uniform convergence. Both means vanish at zero, which proves equality. The identity covers endpoints x = ±1.

### Exact Choices with Fair Bits

[The sampler](majority.py) uses a single public uniform V. Activate if `2V+tV² < t`. This is exactly V < p. Conditional on activation U = 1+tV is uniform on [1,a]. Every success compares a fresh uniform W via `W(1+tV)² < 1`. Refine the same V across all trials. Fresh independent V values inside the loop would change the width law. A rational t allows dyadic interval comparisons with integer operations. Each boundary has probability zero. This proves almost sure termination under independent fair bits, with no fixed bound on bits. The tests use deterministic streams to check particular branches.

The workload follows by integrating a geometric mean.

```text
Pr(N > 0) = p
Pr(N >= 2j+1) <= p r^j
m = E N = p (2a²+2a−1)/3 = (2t a−p)/3.
```

For small t the mean is asymptotic to t/2. For large t it grows as 2t²/3. A deterministic cap on fresh signs makes every output probability polynomial in x by conditioning on the sign string. The equation for h precludes any polynomial solution for positive t, by comparing degrees.

## Which Costs Are Sharp?

Every competing scheme here chooses N independently of the sign values. It may randomize the output arbitrarily. It has no other observation of x. Write q for its chance of using a positive N and b for its mean N. At x = 1 and −1 the required probabilities of A differ by p. The no-call branch is identical, hence q ≥ p. The majority scheme attains this lower bound.

Assume b finite. At x = 0 the derivative of the conditional output mean at width n is the expectation of the output sign times the sum of the n fair signs. Its magnitude is bounded by the mean absolute sum `g_n`, attained by majority. The derivative commutes with the mixture at zero since a coupling of n signs at two parameters bounds the change by n times the parameter gap. Consequently

```text
t/2 <= E g_N
g_0 = 0
g_{2j+1} = g_{2j+2} = (2j+1) choose(2j,j) / 4^j.
```

The equality for the next even width follows by adding one fair sign to a nonzero odd sum. Every odd step strictly increases g. A competing N stochastically smaller than the majority width, with any strict decrease of a tail probability, would have strictly smaller `E g_N`. Indeed a strict drop at an even threshold implies one at the following odd threshold because the reference puts no mass on positive even widths. This is impossible. The conclusion does not order two laws with crossing tails.

### A Uniform Factor

For n ≥ 1 the bounds below follow from the displayed expression for g.

```text
g_n <= n
g_n <= (n+3)/4
g_n <= sqrt(2(n+1)/pi)
```

For odd n the increment to n+2 is `g_n/(n+1)`. It starts at 1/2 and decreases. For the last inequality the ratio `g_n/sqrt(n+1)` on odd n increases to sqrt(2/π) by the central binomial coefficient asymptotic. The next even width inherits both inequalities. Thus by Cauchy--Schwarz on active calls,

```text
b >= max(q, t/2, 2t−3q, pi t²/(8q)−q).
```

When q = p, `m/b <= 16/(3π) < 1.698`. To see this, compare the last bound with m using t/p = a+1. It suffices that 2a+3 ≥ 16/π. For smaller a, use a < 1.05 and b ≥ p.

Without fixing q the ratio stays below 2.776. On (0,2] divide m by t/2. This ratio increases up to `m(2) < 2.776`. On [2,3] divide by 2t−3. The product t a is convex and p is concave. Thus `m(t)−C(2t−3)` is convex for any constant C. Taking C to be the larger endpoint ratio shows it bounds the ratio throughout the interval. For t ≥ 3 divide `m < (2t²+1)/3` by `πt²/8−1`. This ratio decreases and starts below 2.5. These bounds concern independent sign requests. They do not apply directly to distinct rows of an addressable score table.

### A Strict Counterexample to Minimum Mean

A fixed perturbation preserves the target at every x and keeps the minimum positive-call probability while reducing mean requests. Take t = 3/4 so a = 5/4. Put `v = (1−x²)/4`. At width nine let D be the probability of eight positive signs minus that of one positive sign. Direct binomial expansion gives

```text
D = 9 x v (1−5v+6v²−v³)
M_{2j+1}−M_{2j−1} = choose(2j,j) x v^j.
```

Express 2D in the adjacent differences with coefficients `18 c_j / choose(2j,j)` for j = 1 through 4 and c = (1,−5,6,−1). Add epsilon times those differences to the mixture. The changes in the masses of widths 1, 3, 5, 7, and 9 are epsilon times `(−9,24,−102/5,198/35,−9/35)`, with total change zero. On an unconditional mass epsilon within width nine reverse the majority decision at exactly one or eight positive signs. The output change −2 epsilon D cancels the added polynomial.

[The calculation](certificate.py) uses epsilon = 2728/10921875. All masses remain positive with enough mass at width nine. Mean N falls by `12 epsilon / 7 = 10912/25484375`. The [tests](test_majority.py) verify every coefficient after elevating the lower widths to nine by a uniform subset. This is a witness against exact mean optimality. Its small gain gives no reason to change the simple rule.
