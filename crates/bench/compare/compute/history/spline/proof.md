# Decision Risk and a Certificate Against Parameter Averages

## Observable and Objective

The observed capacity samples and the checkpoint networks contain the same multiset of hinge locations in this construction. The load x and the alternative price z are public at deployment. The optimal terminal decision compares z with the true expected local cost 1/4 + q(x)/2. The tested policy uses 1/4 + g(x)/2. For a uniform price independent of the load, integrating the loss over prices between those thresholds gives (q(x) − g(x))² / 8. Integrating over uniform load gives

```text
R(g) = ||g − q||² / 8.
```

The norm is in the space of square-integrable functions on [0, 1] under the uniform probability law. The identity assumes both cost thresholds are in [0, 1]. The projection below satisfies this, and all the direct positive hinge averages are already in [0, 1] before scaling.

The individual contract uses q(x) = E[(x − C)₊]. The pooled contract uses q(x) = (x − E[C])₊. A local capacity drawn after the decision gives the first law. A supply equal to long-run mean capacity gives the second. The capacity records alone cannot decide which contract supplies the payoff. For example, C = 1/4 or 3/4 equally often and x = 1/2 yield scores 1/8 and 0, so prices strictly between 1/4 and 5/16 yield opposite choices.

## A Streaming Projection

Let h = 1/H. Use the space of continuous linear splines on H equal cells. Its nodal basis consists of hats φᵢ. Let I and P denote interpolation on these knots and orthogonal projection in the L² norm under uniform load, respectively. For any linear output of a single hidden ReLU layer along the scalar input, decompose each term v max(ax + b, 0) into an affine piece plus positive-oriented hinges with signed coefficients. For a negative direction use max(z, 0) = z + max(−z, 0).

Consider one term w (x − c)₊ with c = (i + r)h and 0 ≤ r < 1. At each knot record the change in the first difference of the interpolated nodal values. Only positions i and i + 1 change. Add w × h × (1 − r) and w × h × r, ignoring changes beyond the last interval. Two prefix sums reconstruct the nodal values apart from the saved intercept. Outside the single cell containing c, the interpolation error is zero. Inside it the function minus its linear interpolation is a signed triangle with area −wh² r(1 − r)/2 and local centroid (1 + r)/3 in cell coordinates.

The normal equations for P minus I have matrix (6/h) times the Gram matrix of the hats. Its diagonal has two at the ends and four elsewhere. Both adjacent diagonals contain ones. For each hinge the only corrections to the right side are

```text
index i        −wh r(1 − r)(2 − r)
index i + 1    −wh r(1 − r)(1 + r).
```

These are the hat integrals of the signed triangle multiplied by 6/h. The [implementation](spline.py) accumulates them and solves once at a requested stop. All steps are linear in the checkpoint function, so they commute with any fixed weighted mean. For an unannounced uniform stop, accumulate sums and divide by the number of contributing checkpoints on output. With signed output coefficients a permutation, a positive reciprocal rescaling of adjacent layers, or a different decomposition of the same function changes no exact integral.

For this fixture all hinge weights are nonnegative and total one. The right side is bounded by h/2 in absolute value. In the row of a largest absolute solution component, diagonal minus the sum of the other absolute entries is at least one. The largest component is at most h/2. Thus the projected score stays in [−h/2, 1 + h/2]. The price thresholds above remain admissible.

Given nodal values y₀ through y_H, let slopes sᵢ = H(yᵢ₊₁ − yᵢ), and set s₋₁ = 0. The network

```text
y₀ + sum over i = 0, ..., H − 1 of (sᵢ − sᵢ₋₁) (x − i/H)₊
```

has exactly H hidden units. ReLU(x) supplies the linear part on [0, 1]. No new activation or hidden skip connection is necessary.

## Permanent Bias and Sampling Variance

Let f denote one capacity hinge, μ = E[f], and T the number of disjoint batches of H independent hinges. The full empirical score averages N = HT terms. Under the individual contract define

```text
B = ||Pμ − μ||² / 8
V = (E||Pf||² − ||Pμ||²) / (8H)
U = (E||f||² − ||μ||²) / (8H).
```

Linearity and independence yield expected regrets B + V/T for Project and U/T for All. The discarded fluctuations have nonnegative variance, so V ≤ U. For B > 0 Project improves on All exactly when T < (U − V) / B. A permanent approximation error can be paid for by noise reduction only at short histories. When B = 0, projection weakly improves on All. If every hinge already lies in the basis, Grid and All are identical to Project. Under the pooled contract the average of individual hinges has the wrong population target in general. Its bias cannot be attributed to optimization.

## A Lower Bound for Every Fixed Convex Schedule

Restrict the parameter control to the specified checkpoint networks. Each hidden unit has input weight one, bias −C, and output weight 1/H. The control can reorder channels in any batch, including by inspecting the whole history. It then takes any deterministic convex combination with the same time weights wₜ at every channel. This includes tuned suffixes, single checkpoints, and many fixed exponential averages. It excludes different losses, per-unit weighting, model-dependent time weights, and arbitrary rescaling. The control has H hinges at averaged capacities mⱼ. Write u = sum wₜ² in [1/T, 1].

For fixed observations, aligning all sorted lists maximizes the sum of mⱼ². Expand the squares. Every cross product between two batches has a nonnegative time coefficient. The rearrangement inequality maximizes each dot product by pairing sorted rows, and the same sorted alignment attains all pair maxima at once. Write C₍ⱼ₎ for order statistic j of H draws. Independence across batches gives

```text
E[sum mⱼ² / H] ≤ E[C²] − (1 − u) sum Var(C₍ⱼ₎) / H.
```

The integral of one hinge is (1 − C)²/2. Averaging does not change the expected mean capacity. Hence the integral of μ minus the expected control score is at least b(1 − u), where b = sum Var(C₍ⱼ₎) / (2H). Below the smallest capacity l both scores vanish. Above the largest capacity r their expected difference is zero. On the middle interval the integrated squared bias is at least b² (1 − u)² / (r − l) by Cauchy-Schwarz. On the disjoint upper interval the error is exactly the error of the weighted mean capacity. Its integrated variance is (1 − r) Var(C) u / H. Dropping all remaining variance gives the bound

```text
A = b² / (r − l),  D = (1 − r) Var(C) / H
R ≥ min over 1/T ≤ u ≤ 1 of [A(1 − u)² + D u] / 8.
```

For a point mass use the trivial zero bound. This proof does not use permutations that preserve any particular checkpoint path.

## Secondary Exact Arithmetic

[The certificate](certificate.py) independently computes the projection using rational Gaussian elimination in the dense hinge basis. It computes the moments of order statistics from binomial cumulative probabilities. It verifies the primary real-valued entries within 1e−11. For these cases D ≥ 2A, so the lower bound attains its minimum at u = 1/T. Consequently the sufficient condition for Project to beat every control in this class is

```text
(A − 8B) T² + (D − 2A − 8V) T + A > 0.
```

The [limit table](../../../../measurements/samples.md) (`limits.tsv`) gives exact fractions. The reported lower threshold is the first integer after which the certificate stays positive. No additional training observations or new random panels are used. This secondary calculation does not amend the [original gate](protocol.md). There may be a benefit earlier than this sufficient threshold.
