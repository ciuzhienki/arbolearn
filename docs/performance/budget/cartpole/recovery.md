# Checking Short Recovery Paths in CartPole

A fitted feedback controller can supply a value, a prior, and a short sequence of actions. Test its predictions near failure and charge every extra transition to the controller that requested it.

[Budget study](../../budget.md#the-remaining-loss-at-128-visits) · [Tracing a CartPole Failure to Its First Changed Action](forks.md) · [Separating CartPole Value Estimates from Survival Checks](cost.md)

## Use a Local Value and Prior

Use the local linear approximation of the cubic displacement fit at the upright state for a [200-step quadratic backup](../../../design/equivalence.md#solve-a-continuous-decision-at-a-leaf). Divide cart position and pole angle by their respective limits before squaring them. Penalize squared push by 0.25 and use the same state cost at the horizon. The direct controller rounds the unconstrained scalar feedback to one of the two pushes. [Search](../../../../examples/cart_pole_model/feedback.rs) can consume the same solution twice. Use the negative excess cost of each push as its prior logit and subtract the state cost-to-go from the discounted survival ceiling of 100 for a leaf, floored at one. Each simulated edge still earns one. Keep the temperatures at one at the root and four inside the tree.

Fit 128 transitions on each of 32 new seeds. Use 24 ordinary starts per fit. The base controller uses the original motion, prior, and leaf. The next three columns use the cubic motion and change neither prediction, only the prior, or only the leaf. The last column changes both predictions.

| Visits | Base | Cubic | Prior | Leaf | Both |
|---:|---:|---:|---:|---:|---:|
| 16 | 308.37 | 309.56 | 407.67 | 481.77 | 500.00 |
| 64 | 402.14 | 414.87 | 473.79 | 499.77 | 500.00 |
| 256 | 465.47 | 475.33 | 473.70 | 500.00 | 500.00 |
| 1,024 | 465.19 | 473.31 | 469.82 | 500.00 | 500.00 |

Increasing the budget from 256 to 1,024 hurt six base fits, five cubic fits and seven prior-only fits. The corresponding mean changes were −0.28 ± 13.64, −2.02 ± 15.17 and −3.87 ± 10.31 steps. Those means are poorly resolved. Changing the leaf alone removed the observed losses at this increase. With both predictions every episode reached the 500-step cap, also with the original search dynamics or depth limited to eight. The direct controller reached the same cap without searching. To tell the policies apart, widen the starting distribution.

```sh
cargo build --locked --release --example cart_pole_model
cart=${CARGO_TARGET_DIR:-target}/release/examples/cart_pole_model
for n in 16 64 256 1024; do
    for i in $(seq 0 31); do
        "$cart" --budget-feedback "$((145000 + i))" "$((3560793 + 128*i))" "$n" 24 128
    done
done
```

## Check for Forced Failure

Draw each initial coordinate uniformly about zero with half-widths 2.4, 1.5, 12 degrees, and 2 respectively. In trial 28 with fit 131017 and start seed 4511353, all controllers agree for five steps. At the fork the cart is already 1.52 units to the right of center and moving right at 2.38. The pole angle is 0.0081 radians. The root log odds for right versus left stay at −0.8464.

| Visits | Right Q Minus Left Q | Scale | Move | Episode Steps |
|---:|---:|---:|---|---:|
| 4 | −0.8335 | 3.5533 | Left | 500 |
| 16 | +0.3338 | 4.4803 | Right | 13 |
| 64 | −12.8109 | 6.7203 | Left | 500 |

Force just the 16-visit move and return to four visits. The episode ends at 13. Keep the first left move and switch to 16 visits. It ends at 14. The same left move followed by 64 visits reaches 500. Both the model and the environment agree that **every** continuation after right terminates within eight pushes. At least one path after left survives twelve. The intermediate budget has reversed the Q ranking before the tree adequately represents that failure. A change to the first action alone recovers only one step.

The [bounded readout](../../../design/planning.md#check-for-forced-termination) explores every legal continuation of the recommendation until it finds a survivor, proves a forced termination, or runs out of work. Only a proof plus a longer alternative can change the move. Ordinary bootstrapping, a truncated rollout or an empty budget supplies no such proof. The result concerns a model and a horizon. The agent still plans again at the next state.

Trial 9 with fit 155003 and start seed 8542037 shows why this distinction matters. After 15 shared moves both models again put the latest failure after right at eight steps. The returned path `0 1 0 0 0 0 0 1` survives eight steps in the environment. Switching to its first move and planning again with the original 64-visit controller ends the episode at step 22 instead of 23. It abandoned a valid continuation. Keep this counterexample when evaluating a guard.

```sh
for i in $(seq 0 31); do
    for n in 64 256 1024; do
        "$cart" --budget-dynamics "$((134000 + i))" "$((1941371 + 128*i))" "$n" 24 128
    done
    for n in 16 64 256 1024; do
        "$cart" --budget-feedback "$((145000 + i))" "$((3560793 + 128*i))" "$n" 24 128
    done
done
for n in 16 64; do
    "$cart" --recovery-trace 131017 4511353 "$n" 48 128
done
"$cart" --guard-trace 131017 4511353 16 48 128
"$cart" --guard-trace 155003 8542037 64 48 128
```

## Spend Extra Calls Where Failure Is Plausible

Use 32 fresh fits and 48 recovery starts per fit in each panel. Check through 12 pushes, sharing at most 256 additional model calls across the two actions. Compare each trigger with unmodified search on the same starts. Count the actual calls per decision over the full episodes, including decisions where the guard never runs. Reading a stored edge costs no model call but still takes work.

First trigger only when the direct controller disagrees with the proposed action. At 16 visits this gained 3.28 ± 0.94 steps for 0.539 extra calls per decision. At 64 visits it gained 0.001 ± 0.001, with one fit worse. The example above shows a gap in this trigger. When both policies prefer a losing push it never checks the opposite one. In a second panel at 16 visits the disagreement check gained 5.11 ± 1.35 steps for 0.513 calls. Checking every decision gained 5.68 ± 1.33 for 8.061 calls.

For the third panel also check when a terminal appears anywhere in the current tree. Ignore artificial search-horizon leaves for this trigger. Count a step ending in failure on the last allowed push as a failure.

| Visits | Base Steps | Trigger | Gain in Steps | Fits Up / Down | Extra Calls | Fewer Failures |
|---:|---:|---|---:|---:|---:|---:|
| 4 | 369.50 | Either | 0.028 ± 0.011 | 11 / 0 | 0.175 | 0 |
| 4 | 369.50 | Always | 3.126 ± 0.827 | 32 / 0 | 10.281 | 6 |
| 16 | 370.52 | Disagreement | 3.534 ± 1.151 | 13 / 0 | 0.524 | 11 |
| 16 | 370.52 | Terminal | 1.083 ± 0.431 | 32 / 0 | 0.232 | 2 |
| 16 | 370.52 | Either | 3.911 ± 1.146 | 32 / 0 | 0.723 | 11 |
| 16 | 370.52 | Always | 4.050 ± 1.145 | 32 / 0 | 8.052 | 11 |
| 64 | 375.32 | Disagreement | 0.002 ± 0.003 | 6 / 1 | 0.207 | 0 |
| 64 | 375.32 | Terminal | 0.282 ± 0.044 | 30 / 0 | 0.358 | 0 |
| 64 | 375.32 | Either | 0.282 ± 0.044 | 30 / 0 | 0.470 | 0 |
| 64 | 375.32 | Always | 0.282 ± 0.044 | 30 / 0 | 2.517 | 0 |

At 16 visits the combined trigger recovered most of the gain for about 9% of the additional calls. At four visits too few failures were visible. At 64 visits the terminal trigger alone recovered the observed benefit, all from delaying failures. A larger tree can supply both the trigger and cached evidence. The comparison uses a fixed **search** budget plus measured verification work. It does not compare equal wall times or establish improvement on every episode.

```sh
for seeds in "155000 8541653" "165000 12521653" "175000 16221653"; do
    set -- $seeds
    for i in $(seq 0 31); do
        for n in 4 16 64; do
            "$cart" --recovery-guard "$(($1 + i))" "$(($2 + 128*i))" "$n" 48 128
        done
    done
done
```

## Use the Fitted Cost to Trigger a Check

The controller already estimates how costly it will be to stabilize the current state. Test that estimate at the **real root** before requesting a proof. On eight development fits, a threshold of 16 retained the gains at four visits. A threshold of 64 missed one recovery. Keep both settings for comparison on 32 fresh fits. Use 48 starts per fit and the same horizon of 12 with at most 256 extra calls. The threshold has units of this controller's quadratic objective and would change with its coefficients.

| Visits | Unchecked Steps | Check at Cost ≥ 16, Paired Gain ± SE | More Episodes at 500 | Extra Calls per Decision, Always / ≥ 16 | Gain at ≥ 64 |
|---:|---:|---:|---:|---:|---:|
| 4 | 352.885 | 5.493 ± 1.425 | 12 | 10.382 / 1.316 | 2.229 |
| 16 | 352.152 | 5.263 ± 1.111 | 14 | 8.193 / 1.079 | 4.917 |
| 64 | 357.044 | 0.438 ± 0.061 | 0 | 2.674 / 0.540 | 0.438 |

The 16 threshold used 12.7%, 13.2% and 20.2% of the extra simulator calls. At each budget, every fit agreed with checking every decision on total steps, changed moves, and both termination counts. These totals cannot establish per-step identity. Every fit gained some steps over unchecked search at each budget. Increasing the budget from four to 16 still lowered the mean. The trigger saves work and the proof catches some failures. Neither guarantees a monotone return.

## Test the Remaining Witness

With the same threshold and 256-call cap, the [continuation experiment](../../../../examples/cart_pole_model/continuation.rs) tests whether keeping the rest of a verified line helps. Clear it on every environment reset. Commit plays out the line. Check first simulates the remaining line from the latest observation. Renew charges those simulations to the same cap and keeps the old line only if it is still valid and longer than the newly certified one. A fresh action that survives the full horizon always takes precedence in Renew. All variants run the same planner before reviewing a decision.

| Visits | Plan at Each Step | Commit, Difference | Check, Difference | Renew, Difference |
|---:|---:|---:|---:|---:|
| 4 | 385.065 | −2.146 | −2.146 | 0.000 |
| 16 | 384.844 | −0.333 | −0.333 | −0.125 |
| 64 | 386.195 | −0.201 | −0.201 | −0.052 |

These are exploratory results on the eight development fits. All checked commitments remained valid in the fitted simulator. A path can certify a short lower bound while delivering the cart to a state with few recovery options. Blindly keeping the first witness lost steps on all eight fits at four and 16 visits. The library returns the witness and leaves the decision about later steps to the caller.

```sh
for n in 4 16 64; do
    for i in $(seq 0 7); do
        "$cart" --recovery-risk "$((185000 + i))" "$((20078793 + 128*i))" "$n" 48 128
        "$cart" --recovery-plan "$((185000 + i))" "$((20078793 + 128*i))" "$n" 48 128
    done
    for i in $(seq 0 31); do
        "$cart" --recovery-risk "$((195000 + i))" "$((25759713 + 128*i))" "$n" 48 128
    done
done
```

## Try One Continuation per Push

[Follow the fitted feedback](../../../../examples/cart_pole_model/follow.rs) instead of checking every legal continuation. Apply the same cost trigger and reuse live edges from the same tree. If the policy loses after the chosen push, follow the alternative only up to that failure step. Switch if the alternative is still active. A failed rollout reveals a weakness of that particular continuation. Another sequence of actions might still recover.

| Horizon | 4 Visits | 16 Visits | 64 Visits | Extra Calls per Real Step at 16 Visits |
|---:|---:|---:|---:|---:|
| No review | 382.581 | 380.445 | 385.909 | 0 |
| 4 | 383.083 | 380.568 | 385.932 | 0.012 |
| 8 | 383.060 | 382.057 | 385.841 | 0.224 |
| 12 | 383.089 | 383.310 | 385.786 | 0.503 |
| 24 | 384.180 | 385.586 | 385.669 | 1.318 |
| 48 | 384.229 | 385.586 | 385.669 | 2.904 |
| 96 | 384.229 | 385.586 | 385.669 | 6.056 |

Use `--recovery-follow` on the same eight development fits as `--recovery-plan`. At 16 and 64 visits, extending the horizon beyond 24 costs more without changing the score. At 64 visits the mean even trails the original planner. This variant stays in the example.
