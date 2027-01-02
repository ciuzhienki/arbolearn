# When a Moving Baseline Gives an Unbiased Gradient

## Predict First, Then Act

At one decision let F contain the history available before the action, the current state, the legal menu, a scalar feature x in [−1, 1], a target policy q, and the sampling probabilities ρ. All may depend on previous decisions. The return R lies in [0, 1]. Write `Y = 2R − 1` and `μᵢ = E[R | F,A=i]`. The target is the expected return of a new action on this state under those conditional return laws. A change to the distribution of states or later actions requires a separate argument.

Let gᵢ be the gradient of qᵢ with respect to the vector of current logits. Require positive sampling probability wherever gᵢ is nonzero. Use the actual conditional probabilities, including masks and exploration. Predict a scalar c from F. Treat it as a constant in the gradient. After sampling A and observing R, use

```text
G = (g_A / ρ_A)(Y − c)
E[G | F] = sum_i gᵢ (2μᵢ − 1 − c) = 2 sum_i μᵢ gᵢ.
```

The equality follows from `sum_i gᵢ = 0`. This gives twice the local gradient of expected reward, holding the return laws fixed. For a policy sampled from previously logged data the conditional mean applies when that row's outcome has not helped choose its policy or feature. The sampling action itself must also be hidden at prediction time. A stale network snapshot can supply x. A head fitted on the same row generally cannot.

For probabilities from a softmax over legal actions, `gᵢ = qᵢ(eᵢ − q)`. The squared norm of `eᵢ − q` is `1 − 2qᵢ + sum_j qⱼ² ≤ 2`. Choose one bound B before the run so that qᵢ/ρᵢ ≤ B on every supported row. Using a maximum from later observations to set earlier weights would leak information. Take `C² = 2B²`. With q = ρ, B = 1. If no common finite bound is available, the expectation identity still holds when integrable. The uniform cost bound below then needs other assumptions. Clipping a probability ratio can change the expectation.

## Two Accumulators and One Comparison

Start H at one and S at zero. Use the following order for each completed observation, with each prediction made from the prefix ending immediately before that row.

```text
c = clip(x S / H, −1, 1)
sample A, observe Y
w = ‖g_A / ρ_A‖² / C²
H ← H + w x²
S ← S + w x Y
```

With q = ρ the extra arithmetic for w is a sum of squares over the available action probabilities. It needs no second network or extra backward pass. This is an exact norm for the logits. The corresponding norm for a shared nonlinear model includes its Jacobian. A fixed normalized last-layer input can preserve the comparison up to a common factor. A varying input norm needs its own weight. Adding a value loss or transforming the gradient with an optimizer can change the result.

For **every realized sequence** with `0 ≤ w ≤ 1`, every finite prefix N, and every real λ, the scalar update satisfies

```text
sum_t wₜ(Yₜ − cₜ)² ≤ sum_t wₜ(Yₜ − λxₜ)² + λ² + 4 log H_N.
```

To prove it, the minimum of the right-hand quadratic with the penalty λ² is `sum_t wₜYₜ² − S²/H`. With H and S denoting their values before one observation, this minimum increases by

```text
w (Y − x S/H)² H / (H + w x²).
```

Clipping the prediction toward [−1, 1] can only reduce squared error. Thus the loss minus the increase is at most `4w²x²/(H + w x²)`, bounded by `4 log((H + w x²)/H)`. Sum and telescope.

Multiplying by C² gives a bound on the total squared norm of G against the gradient with any fixed baseline λx on the **same observed sequence**. With a fixed horizon, subtracting the common conditional mean in expectation gives the same excess bound for the mean squared error of the sum of gradients. More precisely, the bound on the difference of expected squared errors is `C²(λ² + 4 E[log H_N])`. Each innovation has conditional mean zero, so its cross terms with earlier innovations vanish. This step uses complete sequential feedback and a fixed comparator. Selecting λ with future outcomes invalidates that step even though the deterministic inequality still holds.

The deterministic inequality allows any coefficient, including one that happens to match the hidden shift. The population comparison Fixed in the [experiment](protocol.md) has less information and optimizes return. For the binary contrast with unit weight and x² = 1, the excess allowance against zero is 4 log(1 + N). It is about 6.44 and 8.79 at N = 4 and 8. Both exceed the entire loss N of Zero. This bound does not explain the short-budget gains.

An adaptive learner can change x or q after each outcome. Its past then determines the comparison path. Another training algorithm may see a different path. The inequality gives no bound on that difference, on tracking a changing best λ, on the error of a mean divided by an outcome-dependent stopping time, or on greedy accuracy. A concurrent implementation needs to account for stale accumulators and dependence between overlapping trajectories.

## Why the Midpoint Matters for Two Actions

With uniform sampling and A = ±1 the contrast `D = A(Y − c)` has conditional mean `d = μ₊ − μ₋`. Write `b = μ₊ + μ₋ − 1` and let σ² denote conditional return variance for each action. Expanding gives

```text
Var(D | F) = 2(σ₊² + σ₋²) + (b − c)².
```

For estimated action values h₊ and h₋, the usual residual correction reduces to the same statistic.

```text
h₊ − h₋ + 2A(R − h_A) = A(2R − h₊ − h₋).
```

Only the midpoint matters here. A perfect estimate of the action difference can still be a poor control. For this scalar contrast the multiplier has norm one, so the calculation in the [protocol](protocol.md) uses w = 1. For unequal positive sampling probabilities p and 1 − p, the corresponding correction is `(1[A=+1] − p)(R − b′)/(p(1−p))` with `b′ = (1−p)h₊ + p h₋`.

## Three Ways to Leak Information

The [unit tests](test_calibration.py) check each example with rational arithmetic.

- **Current action.** Sample from q = (4/5, 1/5), with R always 1/2. Start this row at H = 2 and S = x = 1, attainable after four uniform binary draws with x = Y = 1. Moving the updated denominator into the prediction gives `c₊ = 25/51` and `c₋ = 25/66`. Before seeing the return this already makes the expected first component of G equal to −10/561. Its correct value is zero.
- **Current return.** On the first row let (x,d) be (1, 0.3) or (0, −0.2) with equal probability and Y = Ad. The correct mean contrast is 0.05. Fitting on this row before scoring it subtracts `x²Y/(1+x²)` from Y and changes the mean to −0.025.
- **Future feature.** With two independent uniform actions take `x₁ = 1, Y₁ = 0, x₂ = A₁, Y₂ = 1`. The true gaps are zero. Using the other row as the coefficient for each row gives mean gap −1/2. Holding out one row does not remove its influence on later features.

Even perfect centering can hurt. Suppose action +1 gives 0.55 or 1 equally often, and action −1 gives 0.45. A single uniform draw with c = 0 always yields the right sign. At the optimal c = 9/40, variance falls from 243/1600 to 81/800, yet the positive action's lower outcome reverses the decision. Accuracy falls to 3/4.

## Relation to Earlier Work

[A study of policy gradients](https://jmlr.org/papers/v5/greensmith04a.html) analyzes optimal baselines and the limits of value prediction. [Gupta and colleagues](https://arxiv.org/abs/2405.05736) study baseline correction with logged bandit feedback and publish [evaluation and learning code](https://github.com/shashankg7/recsys2024_optimal_baseline). [Li and colleagues](https://proceedings.mlr.press/v306/li26hy.html) use a logit gradient proxy for long sequences. Here a single decision lets us calculate the logit norm exactly.

The update uses ordinary online ridge regression. [Recent work on online linear regression](https://arxiv.org/abs/2405.19175) discusses forecasts that incorporate the current input in the denominator and discount older data. Here the input weight can depend on the sampled action, so the prediction uses only the old denominator. The [earlier branch analysis](../../parallel/control/README.md) pays for extra trajectories to center a prediction. Here the known action probabilities give the cancellation directly.
