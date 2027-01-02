# Keep the remainder in the divergence bound

The [first coefficient check](six.md) failed after 30.12 s on HW4. Among the failures, the square at zero had 2,495 negative coefficients. More decisively the [direct calculation](certificate/direct.py) at `(1,226,342,490,693,1000)` and r=1 gives a negative sum over the 720 permutations, below −1.21×10¹² before clearing denominators. This is a failure of the proposed pointwise condition. It is not a menu violating the expected risk bound. The independent indices can coincide, even when the six scores in this example are distinct.

## Stronger analytic bound

Write `z=L−1`, `b=1+z/3`, `a=1+xz`. The identity

```text
1/a = 1/b − (x−1/3)z/b² + (x−1/3)² z²/(a b²)
```

recovers the exact remainder after multiplying by `z²(1−x)` and integrating from zero to one. At fixed x we have `E_u a=1`. Apply Cauchy to the last term and use `∫ (1−x)(x−1/3)² dx = 1/36`. With `B=E_(u×π) W²` this strengthens the first lower bound in the proof by at least

```text
(E_u [(L−1)²/(L+2)])²/4 ≥ (E_u [(L−1)²/(L+1)])²/16 ≥ B²/16.
```

The last step is the [squared distance inequality](../../sharp.md#slack-in-the-distance-bound). Consequently **add** `27 B²/8` to the sufficient condition. Inside the sum over six positions add `27 t_b t_d h_e h_f W_ab² W_cd² / 8`. The extra term exceeds 7.39×10¹² on the failure above.

### Acceptance rule for the repair

Freeze this second algebraic condition before checking its expansion. Keep all 15 cases. A failure of naive coefficient signs can be repaired by proving nonnegativity of the **same** polynomial using sums of squares, splitting the nonnegative orthant or multiplying by a strictly positive factor. Every transformation must be checked exactly, including boundaries. Stop if the strengthened pointwise condition itself fails. Compare independently with direct substitutions and audit the reduction. This is proof work. There is no timing or training decision in this stage.
