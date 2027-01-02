# Exact Reverse KL Draws in One Batch

[duel.py](duel.py) implements the [common interval construction](reverse.md#one-common-interval-at-any-width) on a fixed finite menu. It requires positive integer prior masses, a positive integer `k`, and a positive penalty. Supply the penalty, endpoints, and deterministic scores as Python integers or `Fraction` values. Each `rng.randrange(stop)` must yield a fresh uniform integer in `[0, stop)`. The seeded generator below illustrates the interface.

```python
from fractions import Fraction
from random import Random
from duel import evaluate, plan

rng = Random(42)
batch = plan((2, 1), 0, 1, Fraction(1, 2), 4, rng, limit=64)
q = (0, Fraction(5, 9))
answers = {i: q[i] for i in batch.needs}
result = evaluate(batch, answers, rng)
assert result.scores == tuple(q[i] for i in result.winners)
```

Planning sees no scores. Request exactly the sorted, unique indices in `batch.needs` at once. Evaluation reads each answer once and returns the ordered winners and their original scores. Missing dictionary keys raise `KeyError`. Invalid inputs and out-of-range answers raise `ValueError`. The caller must enforce the bounds on rows outside the batch. A single unknown row costs one query even for repeated wins. If the endpoints coincide, every score is known and prior draws cost zero queries. Use a fresh plan and fresh randomness for each independent batch. There is no cache across calls.

## Prefixes and Limits

For width `R = hi − lo > 0`, put `x = (q − lo)/R`, `t = penalty/R` and `u = max(t,1/t)`. A nonempty prefix represents the tree with parameter u. At t below one this branch has probability t. Every hole needs an independent draw from `π(u)`. An empty prefix indicates survival and requires one draw from `[π(t) − t π(1/t)]/(1−t)`. Both cases requiring dense draws reserve the entire menu before evaluation.

Each tree records positions in depth-first order, parent before left child before right child, with `-1` for splits and nonnegative indices for leaves. Planning stops at closure or full label coverage. Repeated labels count once toward coverage. An optional positive `limit` stops after that many positions per tree. Evaluation reads backward, pops the left child first and calls the hole sampler only on an empty stack. Every contest between distinct labels uses its exact rational probability. Identical labels win outright.

The limit preserves the law. The stopped prefix still has independent unseen subtrees with root distribution `π(u)`. Keep the prefix and integrate those subtrees by drawing their winners. Any open position now requires buying the whole menu even if only some labels occurred. For example, with `t = 1` and prior `(3/4, 1/4)` the second label costs a query with probability `1/2` without a limit. At `limit=1` every split reserves it, as does a leaf with that label. This raises the probability to `1/2 + 1/8 = 5/8`. Leave the limit unset for the simultaneous coverage optimum in the common interval model.

## Dense Draws Without Floating Point

For parameter s, normalize the prior masses to probabilities p. Let P be the total prior probability at the peak score h of x. The unique normalizer ν solving `Σᵢ s pᵢ/(ν−xᵢ) = 1` lies in `[h+sP, h+s]`. The peak terms alone reach one at the lower end. The total is at most one at the upper end. Bisect with rational arithmetic. Each cumulative probability decreases with the trial normalizer, giving lower and upper bounds in reverse endpoint order. For the residual subtract the upper finite bound from the lower original bound with the indicated coefficients, and conversely for the upper bound.

Keep a single lazy uniform variate per draw. After d bits its half-open interval has length `2⁻ᵈ`. Accept an index only if the whole interval lies between the upper bound for the preceding cumulative mass and the lower bound for the current one. Otherwise bisect again and append an independent bit. This permits zero residual masses and severe cancellation near `t = 1` without rounding or clipping.

After d bisections the normalizer gap is at most `s 2⁻ᵈ`. The absolute derivative of any cumulative mass is at most `s/(sP)²`. Its enclosure thus has width at most `B 2⁻ᵈ` with `B = 1/P²`. For the residual multiply B by `(1+t)/(1−t)`. If a draw remains undecided, its uniform variate lies within `(1+B) 2⁻ᵈ` of one of the n−1 internal boundaries. A union bound gives a tail of at most `min(1, 2(n−1)(1+B) 2⁻ᵈ)`. This gives finite mean bit count and almost sure termination under the stated randomness assumption. A fixed tape exactly at a boundary can stall. For example, with `t = 1`, scores `(0,1)` and prior `(3/4,1/4)`, the first cumulative mass is `1/2`. The root ν is one third of the way across the initial bracket, so bisection never hits it exactly.

## Work and Checks

Count n labels, k trees, L total recorded positions, m paid rows, H holes, J residual draws, and D bits in `result.dense_bits`. D excludes prior tickets, branching, and contest randomness. Under unit-cost arithmetic, uniform integer calls, and expected constant-time dictionary operations, planning costs `O(n + k + L log(n+1) + m log(m+1))`. Evaluation costs `O(k + L + m + n(H+J+D))`. Both need `O(n + k + L)` objects, including stored prefixes. Big integers and fraction denominators can grow substantially. Each dense draw recomputes its bounds. The [mean prefix bounds](reverse.md#avoid-building-a-large-frontier) depend on the prior, particularly at criticality. With a position limit c, `L ≤ kc` and `H ≤ k(c+1)`. This bounds the recorded positions, leaving random bit use and total latency unbounded.

Run `python3 -BS test_duel.py -v` in this directory. The [tests](test_duel.py) enumerate bounded tree shapes, labels, paid sets, and contests with exact dense coins. For the code example, the second label has probability `3/5` under the target, `2/5` in a finite tree, and `4/5` conditional on survival. Replacing the residual with the target gives `1/2` overall. Checks cover the joint law for two trees and their shared payment. Separate tests exercise the actual dense sampler, including differences of `2⁻¹²⁰` around a decision boundary, a prior mass of `2⁻¹⁸⁰`, and `1−t = 2⁻⁸⁰`. These are synthetic correctness checks. They establish no runtime advantage for a model backend.
