# Checks for finite ordered corrections

Freeze the [risk proof](ordered.md) and [algorithm](linear.md) before
evaluation. The theory is for all real feasible scores, common uniforms,
independent proposal lists and fixed dyadic intervals. The engineering
claim to test first is whether its different ordered rule can actually
use linear work per occupied interval on existing requests.

1. Apply direct ordered weights to every assignment in the previous
   [grid](plan.md). Require exact posterior mean and zero sum, exact
   zero on all proportional scores, agreement of integrated
   coefficients with a separate matrix-vector implementation on
   each retained record, ordered balance and the quadratic pointwise
   tolerance. Compare conditional risk with the original complete
   kernel and report both wins and losses. This is a deterministic
   mechanism test. Do not expect dominance.
2. On the [feature grid](../features.py) check the two-list variance
   inequality for labels and features by exact rational enumeration.
   Bound logarithms or use the rational lower surrogate from the
   proof. Include the scalar sign partitions and non-collinear maps.
   Separately try all combinations of boundary ratios just below, at
   and just above every representable power of two. Check same-bucket
   pairs in both orientations, including exactly equal ratios.
3. Try to break the reasoning by (a) dropping the residual and
   (b) using the symmetric rule on records with at most two slots and
   the ordered rule on larger ones. Use exact fractions on the same
   grid. Retain a minimal counterexample to each if found. Failure to
   find a counterexample supplies no proof.
4. Build an isolated Rust worker using the actual production request
   representation. Require absolute error and mass drift at most
   1e−12 on all stored grid cases, and relative error at most 1e−10
   on the nonzero near-ties specified in the earlier plan. Verify that
   proportional scores give exactly zero. Use no hidden randomness,
   extra evaluations or dense menu fields. Include both host
   architectures where possible. Compare outputs including bitwise
   checks on the complete grid. Keep cases with differing last bits.

Allow three CPU hours total for derivation checks, implementation,
numerical diagnosis and corrections. Retest the entire affected grid
after fixes. The checks cannot confer production status. Freeze the
cost comparison and the separate fitting experiment after correctness.
