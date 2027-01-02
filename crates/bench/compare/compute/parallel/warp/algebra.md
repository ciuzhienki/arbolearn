# Computing the Interior Value

[Variant A](algebra.rs) changes how [S](stage.rs) computes the value of a decision below the root. The two use the same tree, child order, and root routine. Only children with positive credits contribute. A leaf keeps its prediction. Each expanded node with T child credits returns `(prediction + T × mean)/(T + 1)` before adding its incoming reward. Immediate child values already include their rewards. The actor controls the probabilities and the stored returns use player zero's units.

## One or Two Children

A single child supplies the mean directly, regardless of its credit count. For two children, order scores in the actor's units. Let D be the nonnegative gap, a and b the integer prior weights on the better and worse actions, `W = a + b`, and `λ = C/√T`. The [posterior condition](../../../../../../docs/design/details/recursive-search.md#which-policy-supplies-the-value) for the worse action's probability t is `D = (λ/W)(b/t − a/(1−t))`. Hence

```text
W D t² − W (D + λ) t + b λ = 0
x = W (λ − D)
H = √(x² + 4 a W λ D)
t = 2 b λ / (W (λ + D) + H)
```

This form avoids subtracting almost equal terms and covers `D = 0`. Compute the better action's probability independently as `2 a λ / (x + H)` for nonnegative x and `(H − x)/(2 W D)` otherwise. Report the absolute error in their sum. Interpolate from the more probable endpoint using the smaller probability. The products assume the bounded scores, weights, and C of this benchmark. The [library solver](../../../../../../src/root/_prior/reverse.rs) also handles extreme scales.

## Three or More Children

Let `wᵢ` be the prior weights normalized over the sampled children, `gᵢ = (best − Qᵢ)/λ`, `Pᵢ = wᵢ/(d + gᵢ)`, and `M = sum Pᵢ`. Multiplying by the denominator gives the following identities for every positive d in exact arithmetic.

```text
sum Pᵢ Qᵢ = (best + λd) M − λ
mean(d) = best + λ(d − 1/M)
```

At unit mass this reduces to `best − λ(1 − d)`. The derivative of `1/M` is at least one by the weighted mean square inequality. Thus `mean(d)` decreases or stays constant as d increases, while `best − λ(1 − d)` increases. They agree at the exact root, so either estimate errs by at most `λ |1 − 1/M|` before rounding.

**A small residual can be misleading.** Take weights `(6,1,1)`, scores `(0,0,−1e−12)`, eight child credits, and `C = 1e6`. The expected score is about `−1.25e−13`. At the stopping threshold, binary64 arithmetic can give `d = 0.9999999999999964` and `M − 1 ≈ 3.55e−15`. Assuming unit mass gives about `−1.26e−9`, outside the score range. Even `d − 1/M` rounds to zero here.

A therefore accumulates the weighted scores alongside mass and slope at each Newton probe. It divides by the mass of the **same probe**, including after 48 updates, and reports the residual. This removes a separate pass over the children at the price of an extra multiply and add per child per probe. Neither method can restore score differences already lost when adding rewards.

## Bounding the Iterations

Divide the weights by their total. For gaps g in penalty units define `M(d) = Σ w/(d+g)` and `D(d) = Σ w/(d+g)²`. Call the point of unit mass r. The total weight of the winning actions is a lower bound on r, which is at most one. This gives the initial d. For any positive d below r,

```text
(M(d) − 1) / D(d) = (r − d) × average[(d + g)/(r + g)]
```

The average weights are proportional to `w/(d+g)²`. Each factor lies in `[d/r,1]`. Newton updates stay below or at the root and at most square the relative distance to it. With at most 32 positive integer weights in `[1,32767]`, the initial ratio `d/r` is at least `1/(32 × 32767)`. After 26 exact updates the relative distance is below `exp(−64)`.

Also `D(d) ≤ M(d)/d`, so the step is at least `d × (1 − 1/M(d))`. In exact arithmetic a relative mass excess above `2e-14` requires a step much larger than a binary64 spacing at d. Rounding the sums can move the stopping point. The kernel retains the limit of 48 steps and checks the final residual independently.

## CPU Checks

Run from this directory with Rust and no device dependencies.

```sh
work=$(mktemp -d)
rustc --edition 2024 -O --test -o "$work/unit" - <<'RS'
mod algebra;
mod stage;
RS
"$work/unit" --test-threads=1
```

The tests cover both players, nonadjacent children, score ties, the small residual example, and agreement with S on selected wider decisions. Their scope is local arithmetic. End-to-end timing and decisions require a separate comparison.
