# A Bound on the Unsigned Mass

Let (i,j) and (k,l) be two independent draws from the [joint rejection law](../../features.md#the-joint-law-available-from-tickets) on any finite menu with a positive prior and fixed positive student and teacher scores m and x. Put `u ∝ p m`, `π ∝ p x`, `t=x/m` and `W_ab=|t_a−t_b|/(t_a+t_b)`. In real arithmetic,

```text
E [(W_il + W_kj)² / 4] ≤ KL(π ‖ u).
```

This controls a mass **before** cancellation of opposite contributions. In particular, two draws can pay for a [single pair of signed coordinates](endpoints.md). The [previous vector argument](../../sharp.md) used cancellation and by itself does not imply this result.

## Computer-Assisted Proof

Follow the [six-index reduction](six.md) **with the [additional positive term](repair.md)**. All expectations use u as the base law after expanding the independent variables. At fixed x in the integral, `E_u[1+x(L−1)]=1`. Apply the Cauchy inequality across labels before integrating. The bound on the remainder holds in expectation. The only statement left is a nonnegativity assertion on a sum over permutations of six positions.

Every score tuple can be sorted, since the sum is symmetric. Each pair denominator is positive. The absolute differences in W now have known sign. Let the six variables be the smallest score g₀ and the five consecutive gaps g₁ through g₅. The [Rust expansion](certificate/terms.rs) uses integer coefficients after multiplying by eight. It includes each order of the two factors containing r, so a square is twice the original square. At the last ray, the three array increments for a threshold increase of the maximum score are exactly those given in the reduction. When knots coincide one may choose either adjacent interval. If all scores coincide W vanishes.

For each case, [clear](certificate/poly.rs) the 15 squared denominators by multiplying the term with exponent k on edge (a,b), a < b, by `(t_b−t_a)^k (t_b+t_a)^(2−k)` in place of that edge. This gives a homogeneous polynomial Q of degree 34. Write

```text
Q = Σ_j g₀^j Q_j(g₁,…,g₅).
```

For each j, [check the coefficients](certificate/main.rs) of `Q_j (g₁+…+g₅)^n` starting at n=0. Stop once all are nonnegative. The sum of the gaps is positive unless all scores are identical. Division by the positive factor then proves nonnegativity of `Q_j`. If the check reaches its limit with a negative coefficient it fails. This procedure handles zero gaps exactly. It uses no floating point bounds.

### Complete Verification

Each row reports the number of **initially** negative coefficients and the largest n required across j. Of 8,636,355 integer positions, 1,686 initially had negative signs. All passed after elevation. By the nonnegative interpolation weights this covers every positive threshold, including r=1. Averaging over iid positions and dividing by the positive normalization proves the stated inequality for any finite number of labels.

| Left Knot | Square Negatives | Max `n` | With Next Knot | Max `n` |
|---|---:|---:|---:|---:|
| 0 | 21 | 2 | 18 | 2 |
| 1 | 136 | 8 | 171 | 10 |
| 2 | 249 | 17 | 246 | 16 |
| 3 | 241 | 16 | 199 | 12 |
| 4 | 175 | 12 | 111 | 6 |
| 5 | 89 | 6 | 4 | 1 |
| 6 | 2 | 1 | 9 | 2 |
| Ray | 15 | 2 | --- | --- |

The [independent calculation](certificate/independent.py) starts in the original score variables. It evaluates the quadratic at the knots and doubled midpoints, using values at one, two and three times the maximum for the ray. It clears denominators in a different order and translates to gaps by the binomial theorem. Every degree-34 coefficient agreed with the checked i128 program, including zeros. The Python calculation repeated the sign tests using integers of arbitrary precision.

Run from the repository root. The first check took 31 s and 167 MiB peak RSS on HW4. The cross-check took 188 s and 240 MiB, including the Rust subprocesses. For a separate Python verification omit `--rust`.

```sh
d=crates/bench/compare/compute/parallel/feedback/batch/coupled/certificate
mkdir -p archives/lab
work=$(mktemp -d archives/lab/coupled.XXXXXXXX)
rustc --edition=2024 -O -Dwarnings -C overflow-checks=yes "$d/main.rs" -o "$work/certificate"
"$work/certificate"
python3 -BS "$d/direct.py"
python3 -BS "$d/independent.py" --rust "$work/certificate"
```
