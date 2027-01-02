# A Mesh for Composing Two-State Bellman Maps

**A balanced tree can control every state difference over an arbitrarily long horizon.** The price is extra storage and extra policy solves. The same error estimate can fail for absolute values. These are results for a known finite model with fixed transitions, action sets, positive priors, and penalties. A search that selects its next observation adaptively has a different dependency structure.

## Construction

For a terminal difference x, store the values of both states given terminal values (0,x). Sample the pair on a common grid. Compose a pair of adjacent time blocks at each knot of a new grid and interpolate between knots. The two coordinates stay convex. Their difference may change direction. Use the resulting tables on the downward pass of a balanced tree to estimate the next difference at every time.

The [proof](proof.md) gives the error for the [fixed schedule](protocol.md). Let C bound the curvature as specified there. Let h be the largest spacing in the initial grids, with `Ch ≤ 1`. At height j above the leaves use spacing at most `h / 2^floor(j/2)`. Then every estimated difference has absolute error at most

```text
r = 2Ch²/3.
```

For example, the guarantee applies when all actions have positive probabilities of both successors and the menus vary with time. No common transition pair, ordering of actions, or strict contraction is required. It is an exact arithmetic statement. Bounded errors at the leaves can [accumulate linearly with H](proof.md#rounding-can-accumulate-across-leaves).

## Which Outputs Are Accurate?

Read the original score rows once at the estimated next differences.

- For two actions with probabilities P and Q of reaching state one the gap error is at most `|P−Q| r`. A computed winner is certified if its advantage over every competitor exceeds the corresponding bound. Structural ties with identical rewards and transitions remain ties.
- For a row with at least two actions let a and b be the two smallest prior masses and Δ the range of the transition probabilities of state one. The [posterior error in total variation](../curvature/policy.md) is at most `ρ = min(1, rΔ / [λ(∛a + ∛b)³])`. Thus for any action or set of actions with estimated probability u the true posterior probability lies in `[max(0,u−ρ), min(1,u+ρ)]`. One action gives zero error.
- To recover absolute values, sum the state zero increments over time from the terminal. Each increment has error at most r by its derivative bound. Using either current state row at the final readout gives an error bound `(H−t)r`. One can instead evaluate the [affine supports](../curvature/proof.md) at the guessed inputs. The error of a local support at the true input is at most `Cr²/8` since each coordinate has second derivative at most C/4. The nonnegative linear continuation weights sum to one, giving a lower estimate with error at most `(H−t)Cr²/8`. This option requires evaluating the slopes and an affine scan.

## Three Obstructions

The three examples were fixed before running the [rational tests](test_mesh.py).

**Absolute values.** Take B = 1/8 and λ = 1023/1024. Use zero rewards, equal priors and transition probabilities (1/2,1/2) in state zero and (1/4,3/4) in state one. The two coordinates are

```text
F₀(x) = x/2,       F₁(x) = x/2 + A(x),
A(x) = (√(λ² + x²/4) − λ)/2.
```

The interval [−B,B] is invariant since `0 ≤ A(x) ≤ |x|/4`. With terminal difference zero all exact values vanish. At either endpoint A equals c = 1/1024. A single cell therefore gives the constant difference c. Every composition and every subsequent sampling retains this constant. All estimated differences before the terminal are c, yet summing the original state zero increments gives root error `(H−1)/2048`. Both spacing schedules gave these exact results for all five horizons in the protocol. This example uses a fixed valid interval. Exploiting the known zero terminal with the tighter radius construction would collapse the grid to a singleton and avoid the error.

A further analytic consequence concerns the affine supports. At every step except the last, they touch the two rows at c. Put `S = √(λ²+c²/4)`, `α = c/(8S)`, and `η = (λ−λ²/S)/2 > 0`. The tangent to A is `−η+αx`. With H ≥ 2 the difference d from solving these affine equations satisfies `d_(H−1) = 0` and `d_t = −η + α d_(t+1) ≤ −η` before that. State zero still passes half the next difference as its increment. Its absolute root error is at least `(H−2)η/2`. A single support evaluation therefore also permits linear growth with H. There is no conflict with the [Newton bound](../curvature/proof.md). Any starting vector V with these differences and `V ≤ T(V)` must have state zero value at most −c at the last decision. At every earlier decision the constraint in state one lowers this upper bound by `c/2−A(c) ≥ c/4`. Its initial maximum error therefore grows at least linearly with H.

The first test run used the loose general constant `4/λ`, which gave `Ch = 1024/1023` and failed the spacing check. The equal prior identity in the [proof](proof.md) permits `2/λ`, giving `Ch = 512/1023`. The grid, model, and acceptance condition are unchanged.

**Grouping.** Add the central knot zero. Write star for composition followed by sampling on this same grid. Let `L(x) = x/2 − 1/32` and `M(x) = 1/16`. Both arise from strictly positive transition probabilities, with identical actions in each state. Since `L(M(0)) = 0`, the result of `A star (L star M)` at zero is zero. For the other grouping, L takes the values −B/4 and B/4 at zero and B. The interpolated A at either is c/4. Thus `(A star L) star M` returns 1/4096. A scan implementation must fix its grouping. An interface that assumes exact associativity would be unsafe.

**Boundary.** The true map `x/2` takes inputs 2B and 4B to B and 2B. Clipping both inputs to B gives two copies of B/2. This creates the appearance of zero sensitivity. The reference rejects an input outside the domain. The [scan](mesh.py) checks only the sampled outputs of each leaf against the declared range. For example, sample A on one cell [−B,B] and declare its output interval to be [c,c]. Both endpoints pass, yet the true value at zero is zero. The caller must prove the entire range and verify `Ch ≤ 1` for the quadratic bound. The code takes no curvature constant.

## Cost of the Uniform Grids

Let H = 2ᵏ, k ≥ 1, and W be the largest input interval width. Set `n = max(1, ceil(W/h))`. The [reference](mesh.py) uses at most `n 2^floor(j/2)` cells per block of height j. The tree has `H/2ʲ` such blocks at each height from zero through k−1. Thus the total number of stored pairs is less than

```text
H Σ_{j≥0} [n 2^floor(j/2) + 1] / 2^j = H(3n + 2).
```

Fixed spacing takes fewer than `2H(n+1)` pairs but gives the weaker bound `kCh²/4`. The largest individual table under refinement can have order `n√H` entries. These counts treat arithmetic and access to a uniform grid cell as constant cost. Exact rational operands can grow.

1. **Ranges.** The radius construction uses H paired solves at zero, the minimum and maximum transition probabilities per state, and one affine scan. Known proved ranges can avoid this step. Even strictly positive probabilities can require wide ranges. With one action in each state, use probabilities `1/(2H)` and `1−1/(2H)`, a reward difference of one, and zero terminal radius. The construction gives `B_t = H[1−(1−1/H)^(H−t)]`. At fixed h the table schedule then costs order H² cells. An affine scan solves that case exactly in linear work.
2. **Tables.** At most `H(n+1)` paired row solves initialize the leaves. Each internal knot uses two table evaluations and two additions. The downward pass and root use H table evaluations. The table scan has k−1 composition stages, k downward stages, and one root application. All knots at a stage can be processed in parallel.
3. **Readout.** Another H paired solves recover policies and local increments. An optional sum or affine scan recovers absolute values. Each extra scan adds at most `2k` stages. A paired solve includes both action menus and can require a scalar root solve for each. These dependency counts omit hardware costs.

There is a price even for a single curved block. On [−B,B] the second derivative of A is at least `m = λ²/[8(λ²+B²/4)^(3/2)] > 0`. With n linear pieces one piece has length at least `2B/n`. On an interval of length l the endpoint average exceeds the midpoint value by at least `ml²/8`. A line has zero such gap. Its worst error must be at least `ml²/16`. Thus even free choice of knots can require order `1/√r` pieces for a uniform error r. This lower bound concerns a reusable piecewise linear table. It says nothing about algorithms that need only one input.

For one exact block a nonuniform grid can improve the dependence on C. Start with N equal cells. For each coordinate also cut where its increasing derivative crosses successive multiples of 1/N. This gives at most 3N cells. Each cell has length at most W/N and derivative variation at most 1/N per coordinate. The chord error is at most one quarter of their product, by subtracting the two secant slopes on either side of the query. Both coordinates err upward, so the difference error at the same input is at most `W/(4N²)`. Locating the cuts costs extra. This estimate does not establish the shifted input guarantee needed for repeated composition.

## Work at Equal Difference Accuracy

Let C = 8 and require error at most `10⁻⁵` in every state difference. If every input interval has width one, the sufficient uniform spacing under refinement gives at least 731 cells per leaf, hence 732H paired solves for initialization alone. Serial induction uses H.

For [Newton](../curvature/proof.md) assume a supplied starting vector with exact terminal values, `V ≤ T(V)`, and maximum value error m at most one. Eleven updates suffice. Both coordinate errors remain in [0,m], so m also bounds the difference error. To verify the count, start with u = 8 bounding 8m. The map `u ↦ u−1+exp(−u)` is increasing. Upper bound the exponential by `1/(1+u+u²/2+u³/6+u⁴/24)` and round each new u upward to the next multiple of `10⁻⁶`. The [rational check](test_mesh.py) gives `u = 26 × 10⁻⁶` after eleven steps and hence `m ≤ 3.25 × 10⁻⁶`.

This comparison assumes the intervals and starting guarantee are available. It counts 11H paired solves and eleven affine scans for Newton. Larger initial errors can require more updates. Neither method is charged for reading policies or estimating its starting conditions in this comparison. The counts concern sufficient work bounds at equal difference accuracy. The mesh may shorten the dependency chain or serve many terminal queries. No timing result or default change follows.

## Context and Reproduction

[Parallel dynamic programming, Theorem 2](https://arxiv.org/pdf/2104.03186#page=4) combines exact conditional costs over adjacent time intervals. [Gonzalez and colleagues, Table 1](https://arxiv.org/pdf/2509.21716#page=4) compare iterative methods for nonlinear recurrences. [Local flow maps](https://www.kennethmoreland.com/documents/local-flow-maps-2021.pdf#page=4) give a precedent for composing sampled maps and studying interpolation error. [Rote](https://page.mi.fu-berlin.de/rote/Papers/pdf/The+convergence+rate+of+the+Sandwich+algorithm+for+approximating+convex+functions.pdf#page=2) analyzes the classical quadratic approximation rate for convex curves. The question here is how the particular curvature of the raw Bellman map affects repeated sampling in a fixed tree.

Use Python 3.11 or newer from the repository root. The tests also check a mixed sequence with signed slopes against direct rational induction, convexity of the stored coordinates, and their upper bounds. Later checks cover the false range, accumulated perturbations, and the work bounds above. The code accepts exact row functions for these examples. It does not implement a general floating point policy solver.

```sh
python3 -BS crates/bench/compare/compute/parallel/mesh/test_mesh.py
```

The protocol SHA-256 is `d1c9dd2b03bbea26c19e61ba2384644eb38b0d861a5a6be8da5a3a3a113c50a7`.
