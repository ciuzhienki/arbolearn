# Certifying a Deployed Policy in Two Parallel Rounds

Use a fixed finite chain with two states, two actions, and unit discount. Each row has action-one prior a in (0, 1), positive price λ, rewards r, and probabilities q of reaching state one. Fix a deployment probability x in [0, 1] at every time and state. Require the actual conditional sampling law, including any rounding at deployment. The terminal payoffs agree.

Three values matter. J executes x. V recursively propagates the raw reward R of the posterior maximizing expected score less λ times the reverse KL divergence from the prior. W maximizes raw reward without regularization. The supplied policy can outperform V and still lose to W. The checker computes J exactly in rational arithmetic and encloses V and W at every state. A claimed output U can be compared directly with the V intervals.

## First Round

Write P for the full transition rows, so `Q(Y) = r + P Y′` where the prime means the next layer. Define

```text
β = a(1−a)                 D = β + (x−a)²
μ = (1−a)x² / D            Ω = λ(x−a)² / D
J = (1−x)Q₀(J) + xQ₁(J)
Z = (1−μ)Q₀(Z) + μQ₁(Z) − Ω.
```

Both are stochastic affine recursions with the given terminal. Compute their suffixes independently. If the next values are (c, c+d), each output is an intercept plus c plus its transition probability times d. The multiplier for the difference of state values is the **signed** difference of those probabilities. A state swap has multiplier −1.

Z uses the supporting distribution from the raw variational identity. It remains defined at x equal to zero or one. The next calculation proves it is a lower bound and encloses its local error without solving another posterior.

## Local Error Without a Square Root

Set Q = Q(Z), g = Q₁−Q₀, and T = Q₀ + μg − Ω = Z. The larger eigenvalue of the following symmetric matrix is R(Q). This follows directly from its characteristic polynomial or the binary posterior equation `g y(1−y) = λ(y−a)` and `R = Q₀ + yg`.

```text
M = [ Q₀−λa     λ√β       ]
    [ λ√β       Q₁−λ(1−a) ]
```

Use the unit vector `v = (√a × (1−x), √(1−a) × x) / √D` and its quarter turn. In that basis the diagonal entries are T and T−A, and the off-diagonal entry is √β C, where

```text
A = (2μ−1)g + λ − 2Ω
C = [x(1−x)g − λ(x−a)] / D.
```

The larger eigenvalue is T plus `b = h + t`, where `h = max(0,−A)` and `t(t+|A|) = βC²` with t nonnegative. If C vanishes then t is zero. Otherwise take

```text
u = min(|C|/2, max(Q₀,Q₁) − T − h)
f(z) = βC² / (|A|+z)
l = f(u)            u = min(u, f(l))            l = f(u).
```

The initial upper bound uses β ≤ 1/4 and R ≤ max Q. The decreasing function f fixes t, so the updates enclose b in [h+l, h+u]. At a fixed positive prior and price, close to an exact posterior, A stays positive and the upper bound is quadratic in C. No uniform small-error claim holds as the prior or price degenerates.

## Second Round

For E = V−Z, write `E = b + B E′`. Each row of B is a mixture of the two transition laws. Indeed the change in R lies between the minimum and maximum score changes, by monotonicity and preservation of common shifts. Independently W−J obeys the same form with immediate error `max Q(J) − J` and its own mixture. Both terminal errors are zero.

Represent a state in a time block by an interval for accumulated reward and an interval for the probability of ending in state one. Initially use the local error interval and [min q, max q]. Compose an early and late block. For each early row let p range over its probability interval. For either late column of intervals (reward or probability), blend the state-zero and state-one entries as

```text
lo = min at the two endpoints p of (1−p)lo₀ + p lo₁
hi = max at the two endpoints p of (1−p)hi₀ + p hi₁.
```

Add the early reward interval only to the reward column. This encloses every composition by convexity of the mixture and linearity in p. It preserves probabilities in [0, 1]. Induction on any fixed tree proves containment. Reward bounds stay within the sums of the layer minima and maxima of the supplied endpoints. The interval summaries can lose correlations, so grouping can affect tightness.

Add Z to the first reward interval and subtract J to enclose V−J. Use the V endpoints to enclose `r₁−r₀+(q₁−q₀)(V′₁−V′₀)` with either sign of the coefficient. A positive lower endpoint proves action one, and an upper endpoint at or below zero proves action zero with first-action tie breaking. To certify probability error at most ε, compare the increasing inverse `λ(y−a)/(y(1−y))` at x−ε and x+ε against the lower and upper gap endpoints respectively. Outside the open unit interval the corresponding test is automatic.

## Limits and Checks

The exact transfer maps compose associatively. The interval composition is an enclosure of that operation. The [reference](scan.py) fixes the tree. For H layers, block length L, and M blocks, each scan uses `H−M` local merges, `2(M−1)` tree merges, and H local suffix merges. Its dependency depth is at most `2L−1 + 2 ceil(log₂ M)` merges. Two independent scans per round cover all three targets. Storing all suffixes costs linear space. Rational bit costs can grow rapidly. Real hardware would need outward rounding and its own cost test.

Run `python3 -BS test_scan.py` from this directory. The [examples](test_scan.py) include three failure modes.

- Independent intervals for p and 1−p, each [1/4, 3/4], can magnify a common terminal error by 3/2 per step. The shared p preserves it.
- Layer A can select either state. Layers B and C each pay (0, 1) in hard control error and B swaps states. Grouping B with C first gives [1, 1]. Grouping A with B first gives [0, 2].
- Exact posterior execution gives V = J = 27/32 in one example. Its greedy gap is −1/8. The hard optimum earns one and its gap is +1/8.
