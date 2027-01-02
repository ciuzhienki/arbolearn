# A Shifted Binary Gap with Unequal Priors

This extends the [binary majority construction](../proof.md). Keep two actions. The public prior mass of A is `0 < p < 1`. For a fixed positive penalty λ let the signed gap satisfy `d = (Q_A − Q_B)/λ = d₀ + r x`. The center and radius `r ≥ 0` are public. We can request independent signs with mean `x` for any `x` in [−1,1]. Their cost is the number requested. No other observation depends on `x`.

The [reference](offset.py) chooses the entire batch before reading a sign. Its probability of requesting anything is the minimum possible for an exact posterior draw under this information model. The total number of signs has no fixed cap.

## Integrate the Root Update

Maximize `q d − KL((p,1−p) || (q,1−q))` over the posterior mass q of A. The objective is strictly concave and its interior optimum satisfies `d q(1−q) = q−p`. Put `y = 2q−1`, `c = 2p−1`, and `g = 1−c² > 0`. For any d,

```text
y = c + d (1−y²)/2
  = integral from 0 to 1 of (c+s d) / sqrt(g+(c+s d)²) ds.
```

For nonzero d, integrate by differentiating the square root. The result is `(sqrt(1+2c d+d²)−1)/d`, the root in (−1,1). At zero the integral is c. If the radius is zero, compare a uniform draw directly with the optimum using the first-order condition and request no signs.

## Choose Public Votes Before the Query

Take one uniform s on [0,1] and keep it for this draw. Write

```text
b = c+s d₀,   v = s r,   h = |b|+v,
a = h / sqrt(g+h²),     u = g / (g+h²).
```

1. With probability `1−a` return a fair sign immediately. This includes `h = 0`.
2. Otherwise let J count failures before a success with probability u. Plan `2J+1` votes.
3. Assign each slot independently to a public vote of `sign(b)` with probability `|b|/h`. Each remaining slot needs a fresh sign. A strict public majority decides the output immediately. Otherwise request every remaining sign together and return the majority.

The conditional mean of each vote is `z = (b+v x)/h`. With `M_n` denoting the signed majority mean from the [equal-prior proof](../proof.md), the conditional sum has derivative

```text
d/dz sum_j u (1−u)^j M_{2j+1}(z)
 = u / (u+(1−u) z²)^(3/2).
```

For fixed u > 0, each weighted derivative is at most `u (1−u)^j (2j+1)`. The sum of these bounds is finite. Integrate from zero. The result is `z / sqrt(u+(1−u) z²)`. Multiplication by a gives precisely `(b+v x)/sqrt(g+(b+v x)²)`. Averaging over s proves the claimed law. Rational interval comparisons refine a shared s and fresh independent coins as needed. Ties have probability zero for independent fair bits. Seeded bit streams in the tests only exercise the implementation.

## Minimum Probability of Opening a Batch

Couple the endpoints of the unknown mean by sharing all public coins. Any exact algorithm that never opens a batch on a given tape must return the same output at both endpoints. Its query probability must therefore be at least `q(d₀+r)−q(d₀−r)`. This also applies to a sequential scheme at the time of its first call.

For the construction above, all public votes agree. A requested batch means there was no public majority. All positive signs now force A and all negative signs force B. The outputs differ exactly on the query event. This proves equality, including when the gap interval does not straddle zero.

The expected sign count before removing public majorities, conditional on s, is

```text
a (2/u−1) v/h = v (1+2h²/g) / sqrt(g+h²).
```

Use zero when h vanishes. This upper bound stays finite for fixed interior p and bounded public inputs. It can become large near a boundary prior or with a small penalty. The minimum probability of opening a batch does not imply the fewest signs or good hardware utilization. Changing the interval after inspecting scores, truncating the width, or sharing random signs across slots breaks the argument. This result says nothing about a root with more than two actions or the accuracy of a model supplying the gap.

Run `python3 -BS crates/bench/compare/compute/parallel/majority/offset/test_offset.py`. The tests include a rational conditional mixture with a bounded remainder, independent brackets for the integral, fixed bit tapes, and the pivotal event on reflected priors.
