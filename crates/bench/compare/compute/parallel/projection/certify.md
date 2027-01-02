# Certifying the Forward Gain of an Integer Fill

The [projection theorem](theory/proof.md) gives a real multiplier `c` that maximizes the worst reduction in cross-entropy. The [Rust proposal](certify.rs) suggests a nearby integer `k` and certifies the weights defined by that integer. It makes no optimality claim for the rounded choice.

## Contract

Call `proposal(total, paid, m, low, high)` on a fixed legal menu. The positive integer prior counts `p_i` sum to `P = total ≤ u64::MAX`. Supply one count and one multiplier per distinct paid label, in the same order. All multipliers belong to `[L,H]` with `0 < L = low < high = H`. The caller must check label identity and the menu total. Define

```text
B = ∑_S p_i       U = P − B       A = ∑_S p_i m_i.
```

Given `Some((k, gain))`, use exact weights `p_i m_i` on the paid set `S` and `p_i k` elsewhere. Normalize by their exact total `A + Uk`. The reduction from the prior is at least `gain > 0` in natural units for every allowed completion. This includes any subset of those completions on the same menu.

`None` covers invalid inputs, empty or complete paid sets, constant observations, and insufficient evidence. Reject malformed inputs separately. On valid inputs the caller can fall back to the [reverse projection](theory/proof.md#reverse-divergence) at the exact arithmetic mean `A/B`, or keep the prior if nothing is known. That mean may be fractional. Clearing its denominator can require more than 128 bits.

## Choosing the Candidate

For `T = max_S m_i`, compute the weighted mean `h` of `log1p((T − m_i)/m_i)` with weights `p_i m_i`. Subtract in integers before converting the difference. The ideal center is `T exp(−h)`. Below `h = 0.5` round the deficit `−T expm1(−h)` and subtract it from `T` in integers. Otherwise round the center directly. Clamp to the observed range. This avoids collapsing nearby large multipliers during subtraction. The choice may vary with the math library. No logarithm or exponential enters the certificate.

## Two Endpoint Tests

For any completion, put `Z = ∑ p_i m_i`, `X = Pk`, and `D = Bk − A`. The teacher has probabilities `p_i m_i/Z`. Its exact cross-entropy gain is

```text
G(Z) = log(X/(X − D)) + ∑_S p_i m_i log(m_i/k)/Z.
```

The first term is at least `D/X` since `−log(1 − t) ≥ t` for `t < 1`. For each observed multiplier put `d = m − k`. The integral remainder for `m log(m/k)` gives

```text
m log(m/k) − d = d² ∫₀¹ (1 − t)/(k + td) dt ≥ 3d²/[2(2k + m)].
```

Indeed the density `2(1 − t)` on `[0,1]` has mean `1/3`. Apply Jensen's inequality to the reciprocal of the positive denominator. Sum the remainders with their prior counts. The linear terms sum to `−D`, giving

```text
R = ∑_S 3p_i (m_i − k)²/[2(2k + m_i)]
G(Z) ≥ D/X + (R − D)/Z = [R + D(Z − X)/X]/Z.
```

This lower bound is affine in `1/Z`. Test both `A + UL` and `A + UH` and take the smaller bound.

## Rounding and Cost

The code checks the sum of paid counts before accumulating products. Every total of weights is at most `PH` and fits in `u128`. Form the magnitudes of `D` and `Z − X` by exact integer subtraction. For each remainder, form `p_i |d|` and `3|d|` separately. Multiply these factors only after conversion to binary64.

Assume ordinary IEEE binary64 arithmetic with rounding to nearest and the indicated order of operations. Move each converted positive integer and each rounded operation outward by one representable value. Lower numerators and raise positive denominators for positive terms. For a negative correction, raise its magnitude using upper factors and a lower denominator, then negate. Skip exact zero products. Round additions downward. Division by an upper bound on `Z` gives a lower bound whenever the numerator is positive. A nonpositive numerator cannot pass. Require a finite positive result at both endpoints.

The evaluator takes linear work in the number of paid labels and constant extra space. Its guarantee concerns exact normalized weights. It does not cover floating-point sampling, a subsequent network fit, or the quality of a selected action.

## Why the Checks Matter

- **Integer rounding.** Take four equal prior counts, paid multipliers `(1,2)`, and bounds `[1,2]`. Rounding `c = 2^(2/3)` gives `k = 2`. With both unknown multipliers at one, the gain is `log(8/7) − log(2)/5 < 0` because `8^5 < 2 × 7^5`.
- **A changed menu.** With three equal counts and paid multipliers `(1,4)`, the proposal accepts `k = 3` for `[1,4]`. Remove the second label and let the last multiplier be one. The true teacher is uniform. Reusing `k` gives weights `(1,3)` and gain `log(√3/2) < 0`. Recompute after a mask change.
- **Floating-point scores.** Take `p = (1,2,1)` and `m = (N,N + 1024,1)` with `N = 2^63`. Pay for the first two labels. Adding the real center's approximate corrections `(−7.40 × 10⁻¹⁷,3.70 × 10⁻¹⁷,0)` to `(0,log 2,0)` can erase the second change. A binary64 softmax can return `(1/4 − 2^−55,1/2,1/4)`. Even after exact normalization this lowers the first probability alone relative to the others, though the teacher gives it more than `1/4`. The gain is negative.
- **Adjacent integers.** Even with full information, take equal counts and `m = (H − 1,H)` for `H = 2^64 − 1`. The target imbalance is `θ = 1/(2H − 1)`. For unequal positive binary64 weights `a,b` the imbalance `z = (b − a)/(b + a)` has `|z| ≥ 2^−54` because the gap is at least `2^−53` times the larger weight. The gain from uniform starts at zero and has derivative `(θ − z)/(1 − z²)`. Thus the gain is negative for `z < 0`. For `z > 0` the derivative is at most `(θ − z)/(1 − θ²)` on both sides of `θ`. Integration gives gain at most `(θz − z²/2)/(1 − θ²) < 0`. Only an unchanged distribution avoids a loss in this representation.

## Reproduction

Run from the repository root with Rust 2024 and Python 3.11 or newer. The [independent check](certify_check.py) builds a temporary worker with `rustc`. It compares each accepted bound with an exact rational calculation and direct gains at 128 decimal digits. It enumerates small integer completions and checks extreme endpoints. No archived data or external packages are needed.

```sh
d=crates/bench/compare/compute/parallel/projection
w=$(mktemp -d)
rustc --edition=2024 --test -Dwarnings "$d/certify.rs" -o "$w/check"
"$w/check" --test-threads=1
python3 -BS "$d/certify_check.py"
```
