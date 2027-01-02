# Check the Delivered Policy

[The checker](enclose.rs) reads the [two-state model](task.md), terminal values, and every saved [decision](../chains/serial.rs) in chronological order. Call `certify(rows, terminal, out)`. Treat each supplied binary64 number as a real number. Use the indicated probability x for action one and its exact complement for action zero. Negative and positive zero have the same real value. The model and the probabilities used at execution must agree with these inputs. A rounded sampling grid, a policy mode, and a greedy replacement can give different returns.

## Residuals From the Deployment Law

Write α for the prior probability of action one, λ for the positive penalty, and U for the stored value. Both α and x must lie strictly between zero and one. Apply the [inverse posterior identity](../payoff/inverse.md) to a single row.

```text
c    = λ (x − α)
Q̂₀   = U − c / (1 − x)
Q̂₁   = U + c / x
eₐ   = Q̂ₐ − rₐ − Pₐ U′
```

The recovered scores have posterior x and raw expectation U. The prime denotes the next time, and P is the full two-entry transition law. This argument allows the planner to use any internal arithmetic. In particular, the recovered score difference can disagree with the stored gap.

Let V denote the exact real recursion and J the return from executing x at every state on the same model. All three values share the given terminal payoff. In each layer take m and M to be the minimum and maximum e across **both states and both actions**.

- The [raw reverse KL map](../curvature/proof.md#one-row) is monotone and preserves common shifts. Its output difference lies between the smallest and largest score differences. Apply this to `e + P(U′ − V′)`.
- The difference U − J is a policy average of `e + P(U′ − J′)`.

By induction both differences lie between the suffix sums of m and M. As in the [execution bound](../payoff/README.md), the full sums below cover every suffix and every initial distribution.

```text
value      ≥ Σ max(|m|, |M|) ≥ max |U − V|
execution  ≥ Σ (M − m)       ≥ max |V − J|
```

A common error in all four scores at a layer contributes nothing to the exact execution bound. A shift confined to one state can change earlier decisions.

## Which Decisions Are Certain?

Write q for the transition probability of reaching state one. Let K bound the absolute difference between the two states' errors U − V. Start at zero at the terminal. At each state the value error lies in the range of its two score errors. Subtracting any two such ranges requires all four pairs of actions. The common part of the next error cancels, leaving the recurrence

```text
K = max over a,b of |e₁ₐ − e₀ᵦ| + |q₁ₐ − q₀ᵦ| K′.
```

Before updating K, enclose the true gap g at each state using

```text
g ∈ r₁ − r₀ + (q₁ − q₀) (U′₁ − U′₀ + [−K′, K′]).
```

The field `gap` bounds the maximum absolute difference between g and the stored gap. The count `uncertain` includes each decision where the true gap interval and the saved gap fail to establish the same strict sign as the greedy action. When rewards and transitions coincide across actions, accept a stored zero gap with greedy action zero. Other ties remain uncertified.

For a candidate probability y, the [binary inverse](../curvature/policy.md) gives the strictly increasing function

```text
G(y) = λ (y − α) / [y (1 − y)].
```

The true probability solves G(y) = g. The flag `probability` requires a proof of absolute error at most 1/100000 at every state. Use a lower test point just above x minus that tolerance and an upper point just below x plus the tolerance. Compare G at the lower point with the lower gap endpoint and G at the upper point with the upper endpoint. Require the first comparison to give ≤ and the second ≥. Multiply through by the positive denominator. Skip a lower point at or below zero and an upper point at or above one. The open support already proves those inequalities.

## Rounding and Failure

Use ordinary binary64 rounding to nearest with gradual underflow. Keep the default Rust arithmetic. Avoid changing the order of operations or flushing small values to zero. Every rounded interval endpoint moves out one representable step using `next_down` or `next_up`. The product uses all four corners. Division uses the sign of each numerator endpoint and a strictly positive denominator interval. The K update rounds a fused multiply and add up. Exact signs, identical input differences, and selected extrema need no rounding. For the probability test move the rounded tolerance down and both test points inward. These choices can reject borderline cases. To compare a bound with a real decimal limit such as 0.0001, the next lower float is a conservative cutoff.

Empty or mismatched shapes, invalid fields, probabilities of zero or one, or unbounded arithmetic give three infinite bounds, a false probability flag, and a positive uncertainty count. A small positive probability can also make a valid bound too loose to use. A failed test provides no proof of an actual error.

The checker takes one serial backward pass, constant scratch space, and no model calls beyond reading the supplied rows. Per layer it forms four residual intervals with eight scalar endpoint divisions, two gap intervals, up to four probability tests, and four pairs for K. Charge this work separately from planning. It never recomputes the true recursion.

## Hand Checks

The [tests](test_enclose.rs) use only hand-built chains. In a three-step example the final true values are (0, 2) and the reported values are (1, 1). The middle states share the same transitions for each action, but their exact posteriors differ. Testing only identical actions across states would drop the uncertainty. The saved first gap is −1/4 while the true gap is +1/4.

Run the following commands from the repository root.

```sh
d=crates/bench/compare/compute/parallel/horizons
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/enclose.XXXXXXXX")
rustc --edition=2024 -Dwarnings --test "$d/test_enclose.rs" -o "$w/tests"
"$w/tests" --test-threads=1 checks::
```
