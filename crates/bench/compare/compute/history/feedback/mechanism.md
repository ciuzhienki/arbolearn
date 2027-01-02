# When an Average Feeds Its Own Target

## What Is Being Averaged?

The [schedule-free paper](https://arxiv.org/pdf/2405.15682) interpolates between a fast iterate z and an average x at the gradient query y. Its first two theorems assume a fixed convex objective and independent, identically distributed samples. A detached target that depends on the learner's moving estimates falls outside those guarantees.

We follow the [reference SGD update](https://github.com/facebookresearch/schedule_free/blob/main/schedulefree/sgd_schedulefree_reference.py#L114-L164) with constant step size η, no decay or warmup, and equal weight for each updated z. Set x₀ = z₀. At step t use the preceding x and z. Form y = (1 − β)z + βx. Take the gradient at y, move z, then average the new z into x with weight 1/t. Unlike [Triangle](../triangle/running.rs), the first update replaces initialization. The [compact implementation](https://github.com/facebookresearch/schedule_free/blob/main/schedulefree/sgd_schedulefree.py#L152-L173) carries y and z instead, recovering x at evaluation.

Here the link to the target is an additional choice. At A in the [two-state problem](protocol.md#process-and-clocks), the learner predicts y. The continuation value has expectation ρ times the model's scalar prediction. Write d for the discount and R for the reward observation. Use the half squared residual with a detached label.

```text
target = R + ρ[(d − k)y + kx]
g = y − target = a z + (h − a)x − R
h = 1 − dρ
a = (1 − β)[1 − ρ(d − k)]
z' = z − ηg
x' = x + (z' − x)/t
```

Sharing the entire inference average X sets k = d. Immediate evaluation Y sets k = 0. Regular instantaneous SGD Z uses y = z and k = 0.

## Persistent Values

For ρ = 1, canceling the coefficient of x in g requires a = h. This gives k = β(1 − d)/(1 − β). Rule C caps k at d to keep the target a convex mixture after factoring out the discount. For d ≥ β the cap is inactive. Then g = (1 − d)z − R, exactly the instantaneous Z update. D sets β = d with k = d and has the same property. Rules C and X coincide for d below 0.9. At d = 1 an undiscounted recurrent reward can have no finite value. Cancellation does not solve that problem.

This identity on the persistent scalar mode holds with identical per-step noise. It also survives using the same clipped residual and the same optimizer on z if their complete states match and the derivative of the scalar score is one. It says nothing about unequal rates selected during development. In a nonlinear model the Jacobian at y and the interpolated scores can both differ from those at z.

### A Wrong Action over an Entire Range of Rates

Set d = 0.99, β = 0.9, and R = 0.01 without noise. Starting in A earns 0.01 on every transition, so A is worth 1. Entry at the preceding root earns zero now and 0.99 in discounted future value. Exit pays 0.58 now and stops. Start the scalar learners at zero.

For X, z' is a convex combination of z and 0.9x + 0.1 when 0 < η ≤ 10, with weight 0.1η on the latter. Induction preserves x ≤ z ≤ 0.9x + 0.1, and x never decreases. The largest possible x follows the upper endpoint at every step. Thus

```text
x(T) ≤ 1 − product over t = 1..T of (1 − 0.1/t)
     ≤ 1 − exp(−(1 + log T)/9).
```

The second bound follows from log(1 − u) ≥ −u/(1 − u) and the harmonic sum bound. It stays below 0.566 through step 672. X exits at every requested stop. For C, D, and Z with 1 ≤ η ≤ 10, z(t) = 1 − (1 − 0.01η)ᵗ and x(T) ≥ 1 − 99/T. Even at T = 252 the discounted estimate exceeds 0.58. The [fraction checks](test_feedback.py) verify both endpoint trajectories.

### How Noise Enters

Keep ρ = 1, β = 0.9, and take η = 10. Let R have independent additive noise ξ with constant positive variance. For X the error e of x around a fixed truth obeys

```text
e(t) = (1 − b/t)e(t−1) + 10 ξ(t)/t,   b = 10(1 − d).
```

For b positive at most one half, the product of the factors after observation i through T is bounded above and below by constant multiples of (i/T)ᵇ. Take logarithms, use the harmonic sum, and bound the remainder by a constant times the sum of 1/t². Independence therefore gives variance proportional in order to T⁻²ᵇ times the sum of i^(2b−2). This is order `T^(-0.2)` at d = 0.99 and log(T)/T at d = 0.95.

For C in these examples the coefficient of ξ(i) in x(T) is [1 − (1 − η(1 − d))^(T−i+1)] divided by (1 − d)T. Its variance is of order 1/T. The constant can be large. At finite T a smaller variance can accompany a larger bias. The [grid](README.md#persistent-mode) uses separately selected rates, so the rates in this proof do not describe every row.

## Other Modes and Switching

With a fixed transition matrix P, linear values, and d ≥ β, the vector of C residuals minus the vector of instantaneous Z residuals is β(I − P)(x − z). The constant component cancels. On an alternating component `Pz = −z`, take x = −z, zero rewards and d = 0.99. At β = 0.9, C gives −1.61z while Z gives +1.99z. This is a local example of opposite updates. It is independent of how frequently that state occurs in training.

There is a second way to see the distinction. Write Δx(t) for x(t) − x(t−1). For t ≥ 2, z(t−1) = x(t−1) + (t−2)Δx(t−1). Substitution gives

```text
Δx(t) = η[R(t) − h x(t−1)]/t + [(t−2)/t](1 − ηa)Δx(t−1).
```

At fixed rate the coupling changes only the coefficient on the previous displacement. This conclusion holds for the present scalar linear update. Y makes the coefficient depend on h, while X uses the same a on all modes. At rate 5, d = 0.99, and β = 0.9 the limiting displacement coefficients under Y are 0.995, 0.97025, and 0.005 for ρ = 1, 0.95, and −1. The [independent audit](audit.py) uses this recurrence to propagate the variance of x, the variance of Δx, and their covariance.

Even perfect tracking by z cannot by itself ensure immediate adaptation of x. If z equals +1 for H steps and then −1 for s steps, the full mean equals (H − s)/(H + s). It reaches zero only at s = H. Actual z can overshoot that range. On the uninterrupted trajectory the post-change mean of z equals [T x(T) − H x(H)]/(T − H). It can have the right sign but a poor value estimate. Clearing the training average at H also changes y, and can give a different answer.

## Related Settings

[Target-based TD](https://proceedings.mlr.press/v97/lee19a.html) studies several forms of target updates for linear policy evaluation. [A study of slower online networks](https://arxiv.org/abs/2112.05848) regularizes the distance between online and target networks. [Work on learning without a target network](https://arxiv.org/abs/2612.31470) compares online policies with and without that network. Our setting fixes the action inside every backup. It cannot represent overestimation from maximizing noisy actions or predict how training changes the data distribution.

[ScheduleFree+](https://arxiv.org/abs/2605.19095) and its [implementation](https://github.com/facebookresearch/schedule_free/blob/main/schedulefree/adamc_schedulefree_plus_paper.py) add mechanisms for adapting optimization during language model training. Those extra changes are outside this comparison.
