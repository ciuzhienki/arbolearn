# Sharp Risk at a Fixed Floor

Fix **any** real floor `0 < s < 1`, menu size n ≥ 2 and K ≥ 2. Draw K independent [proposal lists](pairs.md) and reveal only the teacher scores in their union. Allow full knowledge of the student, prior, lists, and randomization of the estimator. Over **all** positive priors and feasible students and teachers, the smallest C for which an unbiased label can guarantee

```text
E ‖Y−π‖²₂ ≤ C KL(π ‖ u)
```

is **4/K**. The same holds for the gradient `u−π`. For the mean of features in any Hilbert ball of radius R, the sharp constant uniform over feature maps is **8 R²/K**. The estimator can target the feature mean directly. For the upper bounds use [symmetric pairs](sharp.md) with the [shared uniform coupling](features.md) for features. Feasible students suffice for the lower bounds. Hence the same constants apply to arbitrary positive students with the KL projection when the student distribution is known.

## A Perturbation Hidden by Missing One Score

Use a binary menu and let

```text
p = (ε, 1−ε),     m = (1,s),     x = (1−t,s),     0 < t < 1−s.
```

A list discovers the first action with probability `z=ε/(s+(1−s)ε)` by summing a geometric series. This equals its student probability. The teacher probability is `b=z(1−t)/(1−zt)`. Discovery by any list has probability `P=1−(1−z)^K`.

At t=0 the risk must vanish. On a miss couple the same tickets and auxiliary randomness in both experiments. Every answer is identical, so Y must equal u almost surely there. Unbiasedness forces the conditional mean of `Y−u` on discovery to be `(π−u)/P`. Thus

```text
risk ≥ 2 (b−z)² (1/P−1)
KL(π ‖ u) = b log(1−t) − log(1−zt).
```

At fixed z as t decreases to zero, `b−z` divided by t tends to `−z(1−z)` and KL divided by t² tends to `z(1−z)/2`. The limiting lower bound on the ratio is `4 z(1−z) (1/P−1)`. Now send ε to zero to obtain `4/K`. The floor never changes.

For larger menus split the common action in fixed positive proportions q. The probabilities of hitting the rare action and the divergence remain the same. The factor 2 in the squared separation becomes `1+Σ q_i²`. Let one common proportion approach one in a final limit. Giving the rare action scalar feature R and the others −R replaces that factor by `4 R²` for any split. A direct gradient estimator at agreement must similarly vanish, and gives the same lower bounds.

These are suprema over real inputs. Fixing the prior, fixing the student to the prior, using a finite machine grid or changing the experiment can change the best constant. With a single list there is a [larger obstruction](one.md).

### A Computable Check

[fixed.py](checks/fixed.py) checks the lower expression and the [weighted graph examples](graph.md#lower-limit) with rational arithmetic and two-sided logarithm bounds. For the graph it conditions only on the K rare discovery indicators. This gives a lower bound for every integration that retains these indicators. It verifies the conditional probabilities independently by absorbing the two roles together on the full discovery process.
