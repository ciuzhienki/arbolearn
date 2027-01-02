# Conditional Controls for Simulated Decisions

**Defer sampling on the hidden deadline.** At a paid prefix, simulate a short additional branch to estimate the local mean of a visible prediction. Subtract a multiple of the difference between the main prediction and its local mean. The estimate can stay unbiased even when the predictor is wrong. The extra branch must save enough variance to justify its cost.

This note derives the mechanism and tests finite examples. There is no fitted coefficient, sampled panel, or performance claim. [Approximate control variates](https://arxiv.org/abs/1811.04988) provide background on spending cheaper evaluations to estimate unknown means. A separate [deadline identity](deadline.md) can reuse recorded observations under substantially stronger assumptions.

On that deadline, fixed branches cost too many steps. Even the ideal pair coefficient saves under 0.83% of variance. [Branching after two alerts](gate.md) can reduce variance times expected steps, yet raises severe loss at width 128. Revisit with cheaper conditional observations, stronger information, or exact conditional means. Test return and severe loss separately under a hard budget.

## What Must Be Observable

Let H include the full simulator prefix, private state, and any information used to set the sampling design. The planner uses the observable part only. Given H, one continuation yields an observation Z and eventually a square-integrable outcome F. Generate k additional short continuations to the same observation point. Use the same conditional law as the main branch. Fix the predictor f, coefficient λ, and branch count before drawing any of these continuations. For example, train f on separate data and use the current public observations as its inputs.

```text
D = f(Z) − average of f over the k short branches
Y = F − λ D
```

Conditional means of the two prediction terms agree, so `E[D | H] = 0` and `E[Y] = E[F]`. Integrability of the products is required. The argument allows time-varying dynamics and imperfect predictions. Apply it separately to every estimated action. A particle may multiply the adjustment by an absolute mass known at the prefix. Reusing the resulting estimate after selecting the best action requires a separate bias check.

There are three ways to center a signal.

- If its conditional expectation is available, subtract that directly. For example, sum a predictor over the known randomization of a public policy. Charge the terms evaluated.
- Otherwise an exact simulator copy can supply the short continuations. Hidden state can be opaque. The main path keeps its original continuation rule. Side observations serve only the adjustment.
- Independent restarts give a difference with zero **unconditional** mean for fixed functions of the entire prefix. Charge each restart from the beginning. Conditioning one term on a selected prefix and leaving the other unconditional generally introduces bias.

A visible observation alone need not determine the simulator state. Simulating from a guessed state after copying a visible observation can change the conditional law.

## How Much Can Be Saved?

Assume independent side draws given H, independent of the entire main continuation. Use a fixed positive integer k. Suppress H in the inputs of f and define

```text
V = Var(F)
v = E[Var(f(Z) | H)]
c = E[Cov(F, f(Z) | H)]
L = (1 + 1/k) v
U = E[Var(E[F | H,Z] | H)]
```

Conditional centering gives `Var(D) = L` and `Cov(F,D) = c`. For a constant coefficient the residual variance is `V − 2λc + λ²L`. If L is zero the difference vanishes almost surely. Otherwise completing the square gives the best possible saving for this f as `c²/L`, attained at `λ = c/L`. A positive λ helps only if c is positive and `λ < 2c/L`.

Replacing F by its conditional expectation given H and Z leaves c unchanged. The Cauchy inequality then gives `c² ≤ vU`. Thus even an ideal predictor saves at most `kU/(k+1)`. Equality is possible when the relevant conditional expectations are available as predictions. An unobservable component can prevent equality. The bound also holds with a prefix-dependent coefficient absorbed into f.

At several nested observation times, center each increment using fresh side draws. The next prefix includes all earlier adjustments. Every later increment has conditional mean zero given those earlier increments, so their pairwise covariances vanish. The best savings for fixed predictors add. At each time the conditional prediction update is a projection onto a part of the information revealed before the next prefix. These updates are orthogonal by iterated expectation. Their variances sum to at most V. These claims concern one main trajectory. Shared ancestry requires a covariance calculation across trajectories.

## Work and Training

Count prefix copies, predictor evaluations, integration, all simulated steps, and coefficient estimation. If n adjusted estimates consume a budget that buys M independent complete paths, a fixed design with independent replicates must reach variance below `nV/M` per adjusted estimate to save work. With only one charged block of relative cost d per short branch, no other overhead, and divisible work, this requires `U/V > (k+1)d/(1+kd)` for positive V. If the additional branches cover every step k times at the same unit cost, the best residual variance is bounded below by `V/(k+1)`. The same work already buys `k+1` ordinary paths. Parallel latency is a separate comparison.

For a fixed predictor and a coefficient fitted on an independent pilot, the per-path variance becomes

```text
V − c²/L + L E[(fitted coefficient − c/L)²].
```

The conditional mean stays constant across pilot outcomes. Averaging n fresh independent paths conditional on the pilot divides this variance by n. Include the pilot in the budget. The formula assumes `L > 0` and finite second moments.

[Learning control variates](https://arxiv.org/abs/1606.02261) motivates separating fit and evaluation. With cross-fitting hold out whole independent batches, including all relatives of each trajectory. Center both prediction terms using the same fitted function. Training on the same difference can give bias. For the difference D of two independent fair bits, setting `λ = D` shifts the mean by `−1/2`. With two independent differences, using each as the other's coefficient is unbiased. Yet the two adjustments are identical products with covariance `1/4`. Use independent repetitions of the whole procedure for uncertainty.

## When a Side Branch Has the Wrong Law

If side draws come from Q while the main law is P, the bias is `E[λ(E_Q f − E_P f)]`, with expectations conditional on the prefix. For bounded f its magnitude is at most the mean of `|λ| × range(f) × TV(P,Q)`, using total variation distance. A known conditional likelihood ratio can weight each side prediction by `dP/dQ` provided support covers the target integrand. Check the second moment of the weighted prediction. Very small proposal probabilities can make it arbitrarily large. A missing region with nonzero contribution requires additional support beyond the observed draws. Dividing by the realized mean ratio can introduce bias. With one draw it simply removes the weight when positive.

Correlated branches with the right individual marginals retain zero mean. The variance formula above requires the stated independence. Sharing the entire random stream can make D identically zero while still incurring cost.

## Finite Examples

Take a binary alert of probability `1/4` and an independent copy. Failure occurs on three quarters of alerts and never otherwise. Using λ equal to `1/4` reduces variance from `39/256` to `27/256`. If the full path costs eight transitions and the side observation costs one, the ratio of variance times transitions is `81/104`. With the same overall risk, failure on a quarter of quiet paths and never on alerts raises adjusted variance to `51/256`. Raising the side alert probability alone to `1/2` biases the estimate upward by `1/16`.

Lower variance can harm a threshold decision. In the first example, acceptance when estimated risk is below `1/5` is desirable because true risk is `3/16`. Acceptance drops from `52/64` to `40/64`. Clipping one adjusted risk to the unit interval biases the estimate upward by `3/256`. Clipping a final mean preserves decisions at interior thresholds. Clipping individual scores before averaging can reverse them. Scores of `−1/4` and `1/4` average zero but average `1/8` after clipping. The latter crosses the deadline threshold of `1/64`.

For an unbiased estimate with variance W and true risk a distance h greater than zero from a fixed threshold, the probability of choosing the wrong side is at most `W/(W + h²)`. To see this, orient the centered error toward the wrong side, add `W/h`, and apply the second-moment bound at `h + W/h`. A smaller upper bound can still accompany a higher actual error probability.

Run the [enumerations](test_control.py) with `python3 -BS crates/bench/compare/compute/parallel/control/test_control.py`. They also cover an exact tie with doubled work, dependent folds, and the separate paired identity.
