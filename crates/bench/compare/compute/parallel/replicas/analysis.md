# How to Divide a Batch

A fixed proposal sampler supplies n independent actions. Call the same continuation policy m independent times at each, paying `B=nm` returns. A search step, an episode, and a network prediction can have different costs. We count proposal and return calls. Nothing here schedules a GPU.

Let the mean of the bounded return R at a be q(a), the proposal be p, and the positive rate be L. Write `W=exp(L mean(R_1,...,R_m))`. Each packet places mass proportional to W on its candidates. Test the packet against a fixed function f taking values in [0, 1].

```text
target     pi(da)    proportional to p(da) exp(L q(a))
population pi_m(da)  proportional to p(da) E[W | a]
packet     X         = sum_i W_i f(a_i) / sum_i W_i
```

With m fixed, the law of large numbers gives a limit of `mu = pi_m(f)` as n grows. Increasing m changes that limit. Call `tau = pi(f)`.

## Two Sources of Error

**Noise in each candidate.** By conditional independence the weight in the population law is `E[exp(L R/m) | a]^m`. Jensen's inequality bounds it below by the ideal weight. The second derivative of the log moment generating function is a variance under exponential weighting, at most 1/4 on [0, 1]. Integrating twice bounds the weight ratio r by `1 <= r <= H = exp(L^2/(8m))`.

Under pi let `c=E[r]`. Total variation between the population and target laws is `E[(r-c)_+]/c`. Bound the positive part by its chord between 1 and H. This gives `(H-c)(c-1)/(c(H-1))`, maximized at `c=sqrt(H)`. Thus the absolute shift for any such f is at most `tanh(L^2/(32m))`.

**Normalization of a finite sample.** Put `w=W/E[W]`, `C=E[w^2]`, and `V=E[w^2 (f-mu)^2]`. For sample averages U of `w(f-mu)` and D of `w-1`, both have mean zero and

```text
X - mu = U - D (X - mu)
root mean square of X - mu <= A = (sqrt(V) + sqrt(C-1)) / sqrt(n)
|E[X] - mu| <= A sqrt((C-1)/n).
```

The first bound uses the triangle inequality in mean square and `|X-mu| <= 1`. Taking expectations in the identity and applying Cauchy-Schwarz gives the second. Use the sum of the appropriate bounds for error against tau. Both can be loose. The ratio C measures weight variability. It does not measure how many distinct labels were visited.

Since `V <= C <= exp(L)`, at fixed L the mean bias is bounded in order by `1/m + 1/n`. The packet root mean square error is bounded in order by `1/m + 1/sqrt(n)`. Balancing these terms suggests m near the square root and cube root of B respectively. These are asymptotic upper bounds. Their constants depend on L. The two signed shifts can cancel, so finite gains need not persist as either count increases.

## What Converges

For n and m growing together at fixed L, each fixed bounded test function converges in mean square, by rescaling its range. The bounds on absolute bias hold uniformly over indicators. Thus the law obtained by averaging packets converges in total variation. On a finite menu apply the packet bound to each indicator and sum. Packet total variation then tends to zero in mean. A repeated label here keeps its separate weight for each proposal before summing masses.

On [0, 1], a countable dense family of continuous functions determines weak convergence. Take a dense sequence in the continuous functions with values in [0, 1]. Sum the absolute differences of its integrals with weights `2^(-i)` for indices i starting at one. Each finite partial sum converges in probability. The remaining tail is uniformly small. This gives weak convergence in probability. Every realized finite packet from a proposal without atoms still has total variation **one** from the continuous target. Its own finite support has full packet mass and zero target mass. That test set depends on the packet.

## Two Return Laws

For Slope, integrate the binomial likelihood of k successes over the uniform coordinate x. The unconditional count is uniform from 0 to m. Given k, x has a beta law with parameters k+1 and m-k+1. Its first two moments are `(k+1)/(m+2)` and `(k+1)(k+2)/((m+2)(m+3))`. The conditional chance of the upper half is the probability that a fair binomial count with m+1 trials is at most k. The ideal coordinate is `1/(1-exp(-L)) - 1/L`. Since the weights depend only on counts, the packet mean coordinate cannot exceed `(m+1)/(m+2)`. It also cannot exceed the expected largest candidate coordinate `n/(n+1)`.

For Noise, the upper half always gives 1/2. The lower half gives Bernoulli returns of mean 3/8. Use the upper half indicator as f.

```text
tau = 1 / (1 + exp(-L/8))
mu  = 1 / (1 + ((5 + 3 exp(L/m))/8)^m exp(-L/2)).
```

Writing `z=exp(L/(2m))`, the population favors the worse half when `3z^2 - 8z + 5 > 0`. Since z exceeds one, this is equivalent to `L/m > 2 log(5/3)`. At equality both halves have the same population mass. The finite sample can give a different preference.

**Why both counts matter.** With bounded n the probability of missing the upper half stays positive. On Noise, even a continuous test function supported strictly inside that half then has a fixed chance of missing all its target mass. With bounded m and growing n, choose a subsequence with constant m. Strict convexity of the exponential gives the lower half more population weight than its ideal share. Thus no such sequence can be consistent on both laws at a fixed positive rate.

**Variable replication.** Suppose that each label gets an independent positive random count M, independent of its identity and returns, with integer mean m. For a fixed action put `g(t)=log E[exp(t R) | a]`. The conditional log weight after averaging over returns is `h(s)=s g(L/s)` at count s. Then `h''(s)=L^2 g''(L/s)/s^3 >= 0`. By convexity, averaging `exp(h(M))` costs at least as much in weight inflation as using m. On Noise this only inflates the lower half, pushing the population further from its target. This gives no general ordering of finite packets or of two noisy halves. A Poisson count also needs a rule for zero draws and only matches the budget on average. We found no reason here to add that control.

## One-Dimensional Calculation

The [implementation](integral.py) uses a sum over the count of a single candidate. Let a and b denote the first and second moments of f conditional on its type. For an upper half indicator b equals a. At real argument s set

```text
v = exp(s) W/n
G = E[exp(-v)]
J = E[v exp(-v) a]
K = E[v^2 exp(-v) b].
```

Integrate the following over all s for the first and second moments of X.

```text
n G^(n-1) J
n G^(n-1) K + n(n-1) G^(n-2) J^2
```

For the derivation, condition on a full packet and put `D = sum_i W_i/n`. For j equal to 1 or 2 the kernel `g_j(y)=exp(j y - exp(y))` integrates to one. Integrate `X^j g_j(s + log D)`. The denominator cancels. Independence separates each diagonal and cross term into the expectations above. When n is one the weight cancels directly. With M mesh points the computational work per cell is proportional to `M(m+1)` apart from building the count law.

**Numerical bound.** Use spacing h of 1/4 from `-40-L` to 4 inclusive. The shift `log D` lies in [0, L]. By monotonicity on each tail, omitted grid contributions are bounded by the integrals through -40 and beyond 4. Their sum is at most `exp(-40)+(1+exp(4)) exp(-exp(4))`.

For the infinite grid, sum translates of the kernel at multiples of h. Multiply by h. Its constant Fourier coefficient is one. For mode k other than zero, shift the integral by an imaginary distance 1.4 in the decaying direction. The integrand is entire and both vertical ends vanish. The integral of the shifted kernel's modulus is `cos(1.4)^(-j)` by substitution. The frequency factor contributes `exp(-2 pi |k| 1.4/h)`. Summing this geometric bound gives at most `2 cos(1.4)^(-j)/expm1(2 pi 1.4/h)`. Together with the tails the absolute error is below 5 × 10⁻¹⁴ per moment in exact arithmetic, since the multiplier X to power j is at most one.

The grid bound excludes floating-point error. Some extreme binomial probabilities round to zero. [Independent checks](test_replicas.py) integrate small polynomial likelihoods directly and enumerate ordered packets. The full check halves the mesh spacing. These checks allow absolute differences of 10⁻¹⁰ for moments. They provide no interval certificate for derived ratios or rounded counts.
