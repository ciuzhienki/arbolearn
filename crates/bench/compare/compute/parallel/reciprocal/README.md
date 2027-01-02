# One Exact Draw from a Reverse KL Policy

A sampler can avoid estimating the normalizer. **At penalty `t >= 1` it needs only a prior sampler and fresh returns for actions it has drawn.** Below one, the answer depends on what the sampler knows about support. These thresholds use returns in `[0,1]`. Rescale the penalty by the same factor as the returns.

| Available Information | Penalty | Result |
| --- | --- | --- |
| Unknown finite support | `t > 1` | Exact with a uniform expected cost bound |
| Unknown finite support | `t = 1` | Exact with almost sure termination. The mean cost can be infinite. |
| Unknown finite support | `0 < t < 1` | No algorithm can always terminate almost surely and be exact. |
| Two known positive actions | Any positive `t` | Explicit exact sampler with finite mean cost at each input |
| Known finite positive support | Any positive `t` | Existence argument with no efficiency guarantee |

## Target and Access

Each call to `prior()` returns an independent label with probabilities `p`. Each `reward(i)` returns an independent observation with fixed mean `q_i`. An independent `coin(r)` succeeds with exact probability `r`. Passing a fresh return to this coin gives a Bernoulli variable with mean `q_i`. Rational probabilities can use a uniform integer below the denominator. The [two constructions](draw.py) take callbacks and a positive rational penalty. They never inspect population means or prior weights. Known labels can be queried directly. If a label must first appear, wait for both labels in the binary method and charge those prior draws separately. The expected extra cost is `1/p + 1/(1-p) - 1` for prior mass p on label 1.

Restrict the menu to positive prior mass. This matters when a label disappears. For the [fixed evidence objective](../factor/semantics.md), maximize expected return less `t KL(p || x)`. The [Grill et al. solution](https://proceedings.mlr.press/v119/grill20a-supp.pdf) has one normalizer above all supported means. Multiplying through and summing gives

```text
x_i = p_i / (z + (max q - q_i) / t) = t p_i / (lambda - q_i)
lambda = max q + t z = t + m,    m = sum_i x_i q_i
t(x_i - p_i) = x_i (q_i - m).
```

The normalizing sum decreases strictly from infinity to zero. One draw from this law supplies neither the full training policy nor the most likely move. Adaptive backups whose means change during a draw violate the oracle assumption.

## A Lazy Draw on Arbitrary Support

Write `r = 1/(1+t)`. With probability `1-r` return a prior draw. Otherwise recursively draw X. Keep X on a successful reward coin for X. On failure, return a fresh recursive draw. The implementation `lazy` stores only a count of pending tests. With child law x, the output mass of i is

```text
(1-r) p_i + r [x_i q_i + (1-m) x_i] = x_i.
```

[Local correctness](https://arxiv.org/abs/1907.06748) also needs termination. The full tree has zero or two children. Its extinction probability is the smallest root in `[0,1]` of `s = 1-r + r s^2`, hence one for `t >= 1`. Skipping unused children preserves termination. At lower penalties all-zero returns require the whole tree, which survives with probability `1-t`.

**Exact condition on an individual input.** Even below one, the lazy recursion terminates almost surely if and only if `lambda = t+m >= 1`. Let `w_i` be the probability it finishes with i, `s = sum_i w_i` and `a = sum_i (1-q_i) w_i`. Conditioning on the first node and summing gives

```text
(1+t) w_i = t p_i + (q_i + a) w_i,     (1-s)(t-a) = 0.
```

If `s < 1`, every supported mean must be below one and `w_i = t p_i/(1-q_i)`. Thus `s = H = sum_i t p_i/(1-q_i) < 1`. By monotonicity of the normalizing sum, this requires `lambda < 1`. Conversely, if `lambda < 1`, these masses form a fixed point with total H below one. Iterating the recursion from zero counts completions in finite trees of increasing depth. This monotone limit cannot exceed that fixed point, so the termination probability is H. Conditioning on success can change the target.

When `s = 1`, each reached node has fresh randomness and expected child count `r (2-m)`. Sum expected generation sizes and multiply by `r` and `1-r` respectively. Expected reward and prior calls are `1/(lambda-1)` and `t/(lambda-1)` if `lambda > 1`. At equality both means are infinite. For example, `t=1/2` and all means equal to 1/2 give equality. An external promise that some supported mean is one suffices for strict inequality. The callback interface alone cannot certify the low penalty condition. The code rejects `t < 1` without a cap. No uncapped call has a hard deadline.

**Sharp boundary.** Compare a sole zero-return action to the same action with a new unit-return rival of prior mass p. The rival's posterior x obeys `x(t-1+x) = tp`. Couple the prior streams until the rival first appears. If the zero-support run takes N prior draws, the new action can have probability at most `E[1-(1-p)^N]`. Almost sure termination forces that bound to zero as p decreases to zero. For `t < 1`, x instead tends to `1-t`. For `t = 1`, `x = sqrt(p)`, so the upper bound `p E[N]` forces infinite mean cost on the original input. For `t > 1`, taking the limit of `x/p` gives the lower bound `t/(t-1)` there. The lazy rule attains it. This bound concerns prior calls under unknown support.

## Two Positive Actions at Any Penalty

Let p be the prior of action 1 and `d = q_1 - q_0`. Expand one fixed random tree a layer at a time. Each fresh leaf independently becomes a prior bit with probability `1-r`. Otherwise choose a fair label. Use OR if label 1 succeeds on its reward coin or label 0 fails. Use AND in the other cases. Give each gate two unresolved children. Resolve constants after each layer, discarding branches that cannot affect the answer. Never redraw an existing gate. This is a Boolean [random tree recursion](https://arxiv.org/abs/1808.03019).

```text
u = r(1+d)/2,    v = r(1-d)/2                 (OR and AND probabilities)
F(y) = (1-r)p + u(2y-y^2) + v y^2
     = (tp + y + d y(1-y))/(1+t)
L_h = F^h(0),    U_h = F^h(1).
```

Both gates are monotone. Filling all unresolved bits with zero or one bounds the result on the same tree. The probability of disagreement after h layers is exactly `U_h-L_h`. The limits coincide since F is increasing and `F(y)-y` is at most quadratic with opposite strict signs at the endpoints. The fixed point satisfies `t(x-p)=d x(1-x)`. This proves almost sure termination and exactness even when the full tree can survive.

Let B count expected live leaves at a depth. A particular path stays live if each ancestor is a gate and its sibling has not forced the gate. Sibling subtrees along the path are independent. Counting both child positions gives

```text
B_0 = 1,    B_(h+1) = a_h B_h,    a_h = 2[u(1-L_h) + v U_h]
a_h decreases to F'(x) = 1 - sqrt((t-d)^2 + 4tpd)/(1+t) < 1.
```

Each expansion consumes exactly one prior or reward call. Expected calls sum to `C = sum_h B_h`, split as `(1-r)C` prior and `r C` reward calls. Once `a_h < 1`, the remaining sum starting at h is at most `B_h/(1-a_h)`. This proves finite expectation. The cost may still be prohibitive.

**Support is a promise.** The callbacks cannot verify it. Suppose the absent label 1 could still supply rewards. With `p=0` and `d>t`, the lower sequence stays zero and the upper sequence tends to `1-t/d`. This is the probability of running forever, equal to 1/2 for `d=1` and `t=1/2`. At `d=t` the method terminates almost surely but the limiting factor is one, so the mean cost is infinite. Exchange the labels for the opposite boundary. A layer cap limits resource use but the fair fallback can emit an absent label.

## More Than Two Known Labels

For k positive labels set `g = min_i p_i` and `f_i = g x_i`. Extend each function by zero when any prior vanishes. The extension is continuous since `0 <= f_i <= g`. On the compact product of the prior simplex and reward cube with `k >= 2`,

```text
f_i >= [t/(t+1)] (product_j p_j)^2,      1-f_i >= 1-1/k.
```

Here `lambda <= t+1`. [Theorem 5.2 for compact domains](https://arxiv.org/pdf/2202.07216#page=13) requires continuity and a polynomial bound on each function and its complement. On every open face meeting the domain where f is positive, all prior coordinates are interior. The theorem's face product therefore contains every `p_j`. All other factors lie in `[0,1]`, so exponent two works everywhere. The complement has a constant lower bound. Use a separate fresh prior call for each label indicator to keep the input coins independent. The theorem gives an almost surely terminating coin for each f. Propose i uniformly and repeat until its coin succeeds. Expected proposals are `k/g` and the accepted law is x. This argument provides no inner cost bound or implementation. At g zero the outer procedure never accepts.

## Fixed Budgets

Even a known binary prior in `(0,1)` cannot make a finite return cap exact for arbitrary unknown means. Fix `q_0=0` and let action 1 give Bernoulli returns of mean s. Draw the capped stream in advance. Output probability is a polynomial in s after integrating all independent randomness. Substitution in `t(x-p)=s x(1-x)` contradicts degrees for x of positive degree and fails for constants. A bounded prior stream alone also fails with fixed unit gap because `x(t-1+x)=tp` has no polynomial solution in p.

Two capped samplers give explicit error bounds.

- Limit `lazy` to B gates. On overflow return a fresh prior. Total variation is at most the overflow probability for every positive t. To see this, complete a depth B+1 tree with independent target draws at its boundary. Its root has law x by local correctness. It agrees with the capped run whenever that run avoids overflow. The full tree has at least as many gates and its mass at j gates is `binom(2j,j) r^j (1-r)^(j+1)/(j+1)` by counting ordered binary trees. The lazy overflow probability tends to `1-H` when `lambda < 1`.
- Limit `binary` to h layers. A fair fallback has marginal probability `(L_h+U_h)/2` and error at most `(U_h-L_h)/2`.

[The calculations](bounds.py) compare a hard ceiling of 15 calls. The seven-gate rule spends at most seven returns and eight prior draws. Four binary layers spend at most 15 combined. A plug-in control uses five calls each for the prior and two reward streams, then solves on the observed support. The control uses Bernoulli returns. Its weights come from the three binomial laws. These costs count each oracle call equally and exclude auxiliary coin flips. The methods differ in expected cost and type of call.

| Penalty | Prior | Uncapped Lazy Calls | Exact Binary Calls | Four-Layer Error | Seven-Gate Error | Empirical Error |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 45/64 | 24/13 | 2.038 | 0.002406 | 0.000593 | 0.008586 |
| 1 | 21/32 | 16/5 | 3.368 | 0.015205 | 0.010424 | 0.016243 |
| 1/2 | 9/16 | 12 | 7.533 | 0.064890 | 0.075107 | 0.032152 |
| 1/4 | 3/8 | infinite | 30.800 | 0.183668 | 0.283472 | 0.094377 |

Each row uses `q_1 = 3/4`, `q_0 = 1/4` and chooses p to keep x at 3/4. The call columns are uncapped expectations with known labels. Waiting to see both would add about 3.79 prior calls to binary in the first row. The theoretical lazy rule at t of 1/2 has `lambda=9/8`. At t of 1/4, `lambda=7/8` and `H=(5/6+3/2)/4=7/12`. Its finite outcomes have conditional probability `9/14` of label 1. Seven gates apply in both cases.

Errors are absolute differences in marginal output probability. Even with equal means and p of 1/2, the exact binary construction costs 7,940.975 calls in expectation at t of 1/10. This is a cost of the construction. These examples support further work at research level one only. They establish no search quality gain or default change.

## An Empirical Bound for Any Menu

Use n prior draws and n independent returns per observed label. Solve on the observed support. This costs at most `n(k+1)` calls for k labels. Write y for the empirical policy and hats for empirical inputs. Put `D_i=lambda-q_i`, `a_i=t(p_i-p_hat_i)+y_i(q_i-q_hat_i)`. Subtracting the two equations gives

```text
x_i-y_i = a_i/D_i - (lambda-lambda_hat) y_i/D_i.
```

Call the two terms on the right u and v, so `x-y = u-v`. The second term has constant sign. Hence `sum |v| = |sum v| = |sum u| <= sum |u|`. By the triangle inequality total variation is at most `sum_i |a_i|/D_i`. Use `D_i = t p_i/x_i`, `y_i <= 1` and the standard deviations of the sample proportions and means. Writing g for the smallest positive prior, expected total variation is at most `1/sqrt(n g) + 1/(2 t g sqrt(n))`, also bounding the marginal error. Unseen labels need no return estimate because their empirical mass is zero. The bound can exceed one for rare labels.

Run from this directory with Python 3.11 or later. The [tests](test_reciprocal.py) enumerate short coin histories. The bounds use rational arithmetic, outward rounding for the infinite sum and bisection brackets for the plug-in control.

```sh
python3 -BS test_reciprocal.py
python3 -BS bounds.py
```
