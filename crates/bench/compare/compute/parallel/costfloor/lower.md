# A Query Lower Bound for Nonnegative Teachers

Fix one label, its public information, positive weights `w`, and positive lower endpoints `l <= w`. Let `W = sum(w)` and `pi_i = w_i/W`. The target loss is `E ||Y - pi||²`, a sum over coordinates. For a coordinate mean, divide the bound by the number of coordinates.

## Observation Model

For each charged coordinate `i`, compare the actual world with one that replaces only `w_i` by `l_i`. Require both worlds to be allowed. Before the first query of `i`, the two executions have the same observations under shared random coins. Hence the probability `d_i` of ever querying it and the output distribution conditional on missing it agree. The teacher is nonnegative and unbiased in both worlds. A single batch suffices for the observation assumption. Adaptive policies also satisfy it if no other observation reveals information that changes between these worlds. Query events may be dependent.

Count distinct queried coordinates with `sum d_i <= B` in the actual world. For a pooled or averaged teacher count the union of its queries. Repeated reads need no extra charge. Exclude cached information by setting `l_i=w_i` on free coordinates and using a budget for new queries. A group oracle that reveals several weights costs as many coordinates as it reveals under this model.

This argument requires the same prior and the same other weights in the comparison world. For quantized targets use an attainable endpoint for that exact target. A loose unattainable lower bound could exaggerate the result. Signed estimators, biased teachers, teachers that are unbiased only after averaging over inputs, and models coupling the allowed weights require separate arguments. The inequality concerns expected squared error, with no implication for realized outcomes, accuracy of a greedy choice, or latency.

## Coordinate Inequality

Write `C_i = pi_i^- = l_i/(W-w_i+l_i)`, `alpha_i = C_i/pi_i`, `delta_i = 1-alpha_i`, and `A_i = pi_i-C_i`. Since outputs are nonnegative, the comparison world bounds the conditional mean on a miss by `C_i/(1-d_i)`. The between-group variance in the actual world therefore gives

```text
Var(Y_i) >= f_i(d_i)
f_i(d) = [max(0, (1-d) pi_i - C_i)]² / [d(1-d)].
```

For `0 < d < delta_i` the equivalent formula and its derivatives are

```text
f_i(d)  = A_i²/d + C_i²/(1-d) - pi_i²
f_i'(d) = -A_i²/d² + C_i²/(1-d)²
f_i''(d) = 2 A_i²/d³ + 2 C_i²/(1-d)³ > 0.
```

The function is zero on `[delta_i,1]` and joins with zero slope. For positive `delta_i`, a zero query probability is impossible, so set `f_i(0)=+infinity`. When `l_i=w_i` or there is only one action, `delta_i=0` and the whole function vanishes. Compute `delta_i=(w_i-l_i)(W-w_i)/(w_i(W-w_i+l_i))` directly in integers. This avoids losing the complement when a dominant probability rounds to one. For equal coordinates Jensen gives the simpler bound `N f(min(1,B/N))` on any homogeneous subset of size `N`.

## Convex Relaxation and Certificate

Minimize `sum f_i(d_i)` subject to `sum d_i <= B`. If `B >= sum delta_i`, this relaxation gives zero. Otherwise for `B>0` the unique positive multiplier `lambda` satisfies `-f_i'(d_i)=lambda` on active coordinates and `sum d_i=B`. Each active root decreases continuously from `delta_i` to zero. Inactive coordinates can take `d_i=0`. The relaxation is a lower bound. It does not claim the minimizing query rates or conditional means are jointly achievable.

For any `lambda=x² >= 0`, pick `y_i >= 0` and `0 <= u_i <= sqrt(x²+y_i²)`. For `0 < d <= delta_i` completing two squares gives

```text
f_i(d) + x² d
 >= 2 A_i u_i + 2 C_i y_i - pi_i² - y_i² + d(x²+y_i²-u_i²)
 >= 2 A_i u_i + 2 C_i y_i - pi_i² - y_i².
```

For larger rates only the last, constant bound carries over. The left side increases beyond the join. The middle expression can exceed it there. If the coordinate has no gap, the constant is at most zero. Each local bound may be clipped below at zero before summing. Subtract `x² B` once and clip the total below at zero. At an interior optimum, take `y_i=C_i/(1-d_i)` and `u_i=A_i/d_i`. Thus the numerical search solves `A_i/hypot(x,y_i)+C_i/y_i=1` on `[C_i,pi_i]`. The initial bracket for `x` is `[0,sum(A_i)/B]` since `d_i <= A_i/x`.

In [cert.py](cert.py), binary64 bisection uses at most ten Newton updates per coordinate per outer step. For a fixed machine precision this takes `O(n log(1/epsilon))` operations for the searched bracket resolution and linear storage. The search carries no guaranteed optimality tolerance. Small budgets, extreme scales, or a poorly resolved root may weaken the certificate. Integer arithmetic alone establishes validity.

Let `D = 2**bits`. The witness consists of integers `X` and `Y_i` representing `x=X/D` and `y_i=Y_i/D`. The verifier uses `u_i=isqrt(X²+Y_i²)/D`, floors each local bound to a multiple of `1/D²`, and subtracts `B X²/D²` exactly. Any nonnegative integer witness works. The verifier takes linear arithmetic operations with an integer square root per active row. Bit costs depend on the inputs and grid precision.

```python
from cert import certify, verify, float_down, pooled_lower_bound

w, lo, budget = (32, 16, 4, 3, 2), (10, 4, 3, 3, 1), 1
witness = certify(w, lo, budget)
bound = verify(w, lo, budget, witness)
print(bound, float_down(bound))
print(pooled_lower_bound([(w, lo), (w, lo)], budget))
```

Prefer integer or rational weights. Floats represent their exact stored values. Use an upper bound on expected spend for `budget`. A single observed count need not bound the expectation. Preserve the returned fraction or round downward when quoting a certificate.

When each label has its own budget, average the individual bounds. For only a mean budget across equally weighted labels, use one shared multiplier, subtract the total budget penalty, and divide by the label count. Giving each label the same individual budget can overstate what a flexible aggregate constraint implies. The tests include an example where concentrating the budget on one label strictly improves the relaxation.

Run `python3 -BS test_cert.py -v` to check the signs, homogeneous solutions, independently feasible allocations, arbitrary witnesses, concentration, and pooled budgets.
