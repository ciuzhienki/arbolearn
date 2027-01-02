# Bounds for a Stream of Parameter Vectors

## An Error Certificate for Every Query

At stop T stack the older parameter vectors as rows of X. Treat the current vector x(T) separately. Let w contain the requested weights on the old rows, with the normalization of the complete average already included. Let P be the orthogonal projection on the first m polynomial columns in time, restricted to the old rows. If T < m, use the available rank. Store the m vector inner products and the scalar squared residual E = ‖(I − P)X‖², summing over every entry.

Use the exact contribution of the current model plus wᵀPX. With r = (I − P)w the error from the old rows is rᵀ(I − P)X. Its Euclidean norm is at most **‖r‖√E** by Cauchy-Schwarz. This holds at every stop and for every request simultaneously, even if either depends on the data.

This is the smallest possible worst-case radius from those summaries on unrestricted real paths. If r and E are nonzero, add either sign of √E times the outer product of r/‖r‖ and a unit parameter vector to PX. The two histories have the same moments, residual energy, and current model. Their requested outputs lie at opposite ends of a diameter of the error ball. If r or E vanishes, reconstruction is exact. Additional restrictions such as bounded step sizes can make the radius conservative.

Suppose every legal score is L-Lipschitz in the parameters throughout the ball. A strict reconstructed top gap greater than 2L‖r‖√E certifies the same winner. A linear head at fixed features admits a bound from the feature norm. A changing encoder needs its own bound. To certify a whole policy, check each required state. Agreement with the requested average alone says nothing about its optimality. The [opposite-action example](test_moments.py) uses scores θ and −θ, first on the two extreme paths and then after shifting both paths by one.

## Updating the Summary

For n old rows define z = 2i − n + 1 at time i. The three mutually orthogonal columns on integer indices 0 through n−1 are 1, z, and 3z² − n² + 1. Their squared norms are n, n(n² − 1)/3, and 4n(n² − 1)(n² − 4)/5. Omit columns of zero norm. Denote an inner product of column p with the history by Cₚ and its squared column norm by hₚ. The projection of a query only needs its inner product with each column, multiplied by Cₚ/hₚ.

On appending row x at index n the old z values decrease by one. In descending order update the three vector sums using their old values.

```text
C2' = C2 − 6 C1 + 2(n − 1)(n x − C0)
C1' = C1 − C0 + n x
C0' = C0 + x
```

For two moments omit C2. Before this update, evaluate the current polynomial fit at the new index n. Write y for that prediction and l for the sum over columns of p(n)²/hₚ using the old basis. With n ≥ m the residual energy increases by ‖x − y‖²/(1 + l). To see this, let aₚ be changes to the fitted coefficient vectors. The additional least squares cost is

```text
sum_p h_p ||a_p||² + ||x − y − sum_p p(n) a_p||².
```

The minimizer is aₚ = p(n)(x − y)/(hₚ(1 + l)). Substitution gives the stated increment. With fewer old rows each new row still fits exactly. The [reference](moments.py) computes one coordinate at a time. Adding the residual increments across coordinates uses just one scalar. The [tests](test_moments.py) compare against independent regression on monomials.

Retire the outgoing vector on a successful optimizer transition. On interruption save the moments, the residual, and the count together with the current model and normal training checkpoint. A read must leave the clock unchanged. The reference enumerates query weights for audit. A deployment can use nine dates or sums of integer powers on a dense interval. Projection can produce signed weights. Floating-point cancellation, overflow of unscaled moments, optimizer rollback, and rounding in the final predictor all require separate checks. A numerical certificate needs outward error bounds before any decision can rely on it.

## Worst Case at Disjoint Stops

Consider each interval separately. At update 251 or 503 set the current vector and all future inputs to zero. For early times take every third stop from 252 through 273. For late times take every third stop from 504 through 546. The [date check](test_moments.py) verifies that the first eight dates of each request precede the cutoff. Their sets are disjoint across the eight or fifteen stops.

For each set choose an arbitrary vector uⱼ with coordinates in [−1, 1]. Use it on every date in that set and zero elsewhere. U9 returns 8uⱼ/9 at the corresponding stop. Any fixed linear encoding into fewer vectors than sets has a nonzero null vector on these histories, even if it mixes parameter coordinates. Scale that vector to maximum absolute coordinate one. The two signs yield identical summaries. Extra diagnostics unchanged by global sign reversal, such as energy and path length, cannot distinguish them. Holding all future inputs fixed also leaves the decoder with identical information.

For at least one requested time and coordinate, any deterministic decoder therefore incurs absolute error at least 8/9 on one sign. Returning x(T)/9 always attains at most that error for bounded inputs. This proves a sharp worst-case result for U9. It concerns reconstruction, with no requirement that the estimate itself be a convex average. The same proof gives 4/5, 6/7, and 3/4 for S5, S7, and E4. Imposing a maximum coordinate change δ still gives a lower bound scaled by min(1, δ/2) by scaling both paths.

For general deterministic encodings with three 227-entry vectors of 32 bits and 128 other bits, the capacity is 21,920 bits. Take 2ᵇ + 1 equally spaced values in [−1, 1] for each independent coordinate. With b = 13 early or 7 late, the number of assignments exceeds capacity. Two must collide. The true answers differ in some coordinate by at least (8/9) × 2/2ᵇ, giving worst-case error at least 1/9,216 or 1/144. The next check improves both numbers.

## Supplementary Full Rank Check

Place one row per possible stopping time in W, using the unnormalized target coefficients at dates strictly before 251 or 503. [Exact elimination](rank.py) gives the following ranks.

| Interval | Pending Rows | U9 | S5 | S7 | E4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Early | 84 | 84 | 75 | 84 | 84 |
| Late | 168 | 168 | 151 | 168 | 168 |

For any one of the full-rank targets separately, varying the old path with all later inputs fixed can vary every requested output independently. Exact recovery therefore needs at least one vector of linear information per row. A separate running accumulator per possible deadline attains that bound. This is an individual result for each interval. It does not add ranks across overlapping training histories.

For U9, a second elimination using row additions modulo two finds a square minor of full order with odd determinant. Use only those old dates to carry information. The minor is invertible over the reals. Different assignments yield different lists of true answers, even with all other inputs zero. The following choices use exactly representable inputs and give more assignments than the 21,920-bit capacity.

| Interval | Variable Entries | Values per Entry | Smallest Possible Nonzero Output Difference | Worst Error at Least |
| --- | ---: | --- | ---: | ---: |
| Early | 84 × 227 | −1, 0, 1 | 1/9 | 1/18 |
| Late | 168 × 227 | −1, 1 | 2/9 | 1/9 |

The decoder only has to answer one query per run. Because the deadline is unannounced, two assignments colliding at the cutoff cannot be distinguished on any continuation with identical inputs. Choose a deadline where their required answers differ. This argument allows arbitrary deterministic state transitions within the bit budget. It targets exact mathematical averages. It makes no claim that Adam in the original tasks visits the constructed paths.

## Average Error at a Random Stop

Give a linear decoder every input from the cutoff onward for free. It can use m linear measurements of the old scalar path. At all possible times the old coefficient vectors it reconstructs must lie in a common subspace of dimension at most m. Thus the total missed squared norm is at least the trace of G = WWᵀ minus m times its largest eigenvalue. Each unit basis vector of the common subspace can capture at most that eigenvalue in summed squared projection. The same argument for d independent coordinates repeats every eigenvalue d times and allows m × d measurements.

G has nonnegative entries. Starting with ones, multiply by G eight times to obtain v. Here every row has positive diagonal, so v stays positive. The largest ratio (Gv)ᵢ/vᵢ bounds the largest eigenvalue above because these are the row sums of a similar matrix obtained by diagonal scaling. The [enumerator](clocks.py) uses integer products and rational ratios. Clip the resulting lower bound at zero and divide by the number of deadlines times the full squared norm of one unnormalized weight row. This norm is constant within each of the four sparse requests. The bound applies to fixed linear summaries with linear readouts. Nonlinear selection with extra information falls outside this argument.
