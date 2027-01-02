# What Happens at Zero Prior Mass?

[The main calculation](policy.md) assumes every competing action has positive prior mass. Removing zero-mass actions in advance gives that case on a smaller support. Keeping such actions in the feasible simplex is a different decision problem.

## One Extra Competitor

Suppose just one competing action has prior zero. Use `0 log(0/x) = 0` for its contribution to the reverse KL. On the other actions the objective has a unique optimum for this enlarged problem. The logarithmic terms give strict concavity on their masses, and normalization fixes the last mass too.

Solve on the positive support with normalizer z. If the extra score y is at most z, its mass is zero. Otherwise use y as the new normalizer. The old actions receive `λpᵢ/(y−qᵢ)` and the new one receives the remaining mass. These probabilities satisfy the first order equations with the lower bound of zero on the extra action. The raw value is `max(z,y)−λ`. A corner is possible at y = z, so the smooth curvature proof does not extend across this point.

There is still a finite probability bound. Approach this prior by giving the extra competitor mass ε and multiplying all other masses by `1−ε`. For fixed finite scores the normalizers converge to `max(z,y)`. Indeed the limit cannot be below y or below z. Above both the limiting sum of masses would be less than one. All positive-support masses therefore converge by their formula, and the remaining mass follows by subtraction.

Let b be the smallest strictly positive mass. The finite threshold in [the two-mass comparison](policy.md#the-best-linear-constant) is at least `λ b(1−ε) δ/(1−δ)` for sufficiently small ε. Drop the smaller mass term and use `(1−x)(1−x−δ) ≤ 1−δ`. Pass to the limit on any pair of rows. With score perturbation span r this gives

```text
TV ≤ r/(λb + r) ≤ r/(λb).
```

Both bounds are sharp in the corresponding sense. At a tie y = z raise y by r. Concentrate the positive-support optimum on an action of prior mass b by lowering the other scores. Its initial denominator tends to λb. Its new mass tends to `λb/(λb+r)`. All other positive-support masses vanish. For two actions b = 1 and equality in the finite bound holds exactly.

## Two or More

With two competing zero masses, give both very high scores. A tiny perturbation can put nearly all probability on whichever one is slightly higher. No tie rule prevents this example because the winners on the two sides are strict. There is no uniform finite linear constant for the policy. The raw value can still be continuous and monotone.

These statements clarify the fixed feasible set. They do not describe adding or removing actions during search, or certify any implementation that rounds a positive prior down to zero.
