# Check the Policy That Actually Runs

The [execution bound](README.md) needs a consistent relationship between a policy and its scores. A stored floating point value or the weights before sampling need not satisfy it. A positive probability vector and a value determine exact scores under the raw reverse KL rule. This lets a checker work backwards from the deployed policy.

## Invert One Row

Use fixed positive prior masses $\alpha_i$ summing to one and a fixed penalty $\lambda>0$. Take $s=1$ for a maximizing row and $s=-1$ for a minimizing row in a common payoff coordinate. For any supplied value $U$ and any strictly positive distribution $z$, choose

$$
Q_i=U+s\lambda(1-\alpha_i/z_i).
$$

Indeed $z\cdot Q=U$ and $\alpha_i/[1+s(U-Q_i)/\lambda]=z_i$. These are the [posterior equations](../duality/reference.md). The optimizer is unique. The default proxy is the exact deployment law $p$. A zero in $p$ precludes this inversion at finite scores. One can still certify that law using a separate positive distribution $z$ as a proxy. The checker keeps the actual $p$ in the execution calculation. It does not claim that the inverse reproduces the planner's original scores.

## One Pass in Rational Arithmetic

At each state form $y=g+PU'$, $e=Q-y$, and $b=U-p\cdot y$. Terminals use their exact payoffs. Define $\mu_i$ by normalizing $z_i^2/\alpha_i$. For the **fixed** reverse KL rule this is the slope at $Q$. Choose local endpoints $l,h$ according to the row.

| Row | Lower Endpoint $l$ | Upper Endpoint $h$ |
| --- | --- | --- |
| Maximize | $\min_i e_i$ | $\mu\cdot e$ |
| Minimize | $\mu\cdot e$ | $\max_i e_i$ |

The score differences between $Q$ and the true scores are $e+P(U'-V')$. For maximization the raw map is convex, so its tangent at $Q$ bounds $U-V$ above by $h+\max(U'-V')$. Monotonicity and common shifts give the lower bound $l+\min(U'-V')$. For minimization the raw map is concave and the tangent gives the lower bound. These statements apply row by row, even when the senses differ. Changing the prior, supported actions, or penalty with the scores can invalidate the slope calculation.

Similarly, $U-J=b+p\cdot P(U'-J')$. Subtract the two enclosures. Each layer contributes the following interval to the bound on $V-J$.

$$
[\min_{\rm states} b-\max_{\rm states} h,\quad
 \max_{\rm states} b-\min_{\rm states} l].
$$

Add these intervals over the suffix. All four extrema range over the entire layer. When $p=z$, $b=p\cdot e$ and the absolute bound cannot exceed the sum of the layer spans. For $p\ne z$ the identity becomes $b=p\cdot e+U-p\cdot Q$. Silently dropping this last correction can give a zero bound on a nonzero error. The sign follows the [execution identity](README.md). A positive $V-J$ is a loss and a negative one is a gain relative to the recursive reference.

## An Exact Sampling Example

From this directory, run the following with Python 3.11 or newer.

```python
from fractions import Fraction as F
from inverse import Row, audit, cdf_grid, normalize

z = normalize((1, 2))
p = cdf_grid((F(1, 3), 1), bits=2)
row = Row(F(1, 2), 1, normalize((1, 1)), p, (0, F(3, 4)), ((1,), (1,)), proxy=z)
print(audit(((row,),), (0,))[0])
```

The exact scores are $(0,3/4)$ and the ideal posterior is $(1/3,2/3)$. A draw uniformly distributed on $0,1/4,1/2,3/4$ selects the first cut **strictly above** it. This gives $p=(1/2,1/2)$, so $J=3/8$ and $V=1/2$. Both interval endpoints are $1/8$. Using the ideal weights for execution would have certified zero. Executing only the score winner instead gives $V-J=-1/4$.

The [checker](inverse.py) accepts integers, fractions, and finite Python floats. It converts floats to exact binary rationals. It rejects probability vectors that do not sum to one exactly. Use `normalize` only for a sampler drawing in exact proportion to the supplied weights. For `cdf_grid` pass the actual cumulative cuts including the final one. A cut $c$ has exactly $\lceil 2^b c\rceil$ grid points below it for $b$ uniform random bits. Different rounding, tie conventions, or random number generation require their own conditional probabilities. Correlated draws that depend on hidden history may require additional state. The check assumes the supplied model and deployment law are correct.

## Conditioning and Cost

With equal priors, penalty one, zero values and rewards, and $p=z=(1-2^{-40},2^{-40})$, both returns are zero. Yet the inverse bound has radius $2^{39}-1$. Using the prior as the proxy gives zero in this example. Very small denominators in the inverse can make it useless.

The implementation computes each action expectation once. It takes a linear number of rational operations in the dense transition entries plus the action count, then accumulates two suffix sums. It uses storage for adjacent layers and the resulting intervals. Integer sizes can grow with the horizon. In the [denominator test](test_inverse.py) a single state has two actions in each of 16 layers, with probabilities on a grid of spacing $1/256$. The lower and upper endpoint denominators at the root need 201 and 70 bits respectively. One local x86-64 check with `CPython 3.11.18` took about 1.9 ms of CPU time per call to `audit` on this example after one warmup. This is the median of nine batches of 16 calls using `process_time_ns`, excluding model construction. These exact checks for small models provide no timing guarantee for an online solver.

```sh
python3 -BS crates/bench/compare/compute/parallel/payoff/test_inverse.py
```
