# Separating CartPole Value Estimates from Survival Checks

The recovery planner uses a stabilization cost at the leaf. Vary its scale, where the cost enters the return and how the root reads partially explored actions. Keep the short survival check separate.

[Budget study](../../budget.md#the-remaining-loss-at-128-visits) · [Checking Short Recovery Paths in CartPole](recovery.md) · [Replaying a CartPole Tree at Several Depths](horizon.md)

## Change the Scale of the Leaf Cost

Does flattening the estimate below one explain the dip at 16 visits? Keep the [same model and prior](../../../../examples/cart_pole_model/stabilization.rs) and change only the mapping from the fitted cost `c` to the estimated remaining return. Evaluate 32 fresh fits, each with 48 recovery starts. Differences below are paired by fit with one standard error, in steps. The first column of results gives the reference score for `max(1, 100 − c)`.

| Visits | Reference | Quarter Cost | Four Times Cost | Rational | Exponential | Rounded Corner |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 364.881 | +0.046 ± 0.019 | +1.395 ± 0.878 | +0.027 ± 0.426 | +0.042 ± 0.426 | +0.006 ± 0.426 |
| 16 | 362.929 | +0.191 ± 0.077 | −62.071 ± 4.379 | −2.750 ± 1.019 | −2.775 ± 0.915 | −1.157 ± 0.585 |
| 64 | 370.571 | −0.145 ± 0.273 | −2.217 ± 0.682 | +0.422 ± 0.260 | +0.445 ± 0.259 | +0.344 ± 0.275 |

At 16 visits the steeper slope hurt every fit and cost 213 successful recoveries. The fraction of estimates at the floor rose from 0.324% to 5.200%. The two smooth tails start with slope −1. Rounding only the corner also leaves a dip. Quarter cost almost eliminates hits at the floor, yet the mean at 16 visits still trails four visits. These experiments show sensitivity to the scale of the value relative to the prior and unit rewards. They cannot attribute the reversal to flooring alone. Each variant follows its own states after a changed push, so the counts of estimates also depend on the controller.

```sh
cargo build --locked --release --example cart_pole_model
cart=${CARGO_TARGET_DIR:-target}/release/examples/cart_pole_model
for n in 4 16 64; do
    for i in $(seq 0 31); do
        "$cart" --recovery-leaf "$((215000 + i))" "$((30974507 + 128*i))" "$n" 48 128
    done
done
```

## Separate the Final Choice from a Survival Check

After search, take the greedy value over visited actions at each interior decision. Mix it with that node's prediction. The weight of the deeper value is `λ` times the prior mass of the visited actions. At the root play the mode of the prior multiplied by `exp(Q)`. This [tree readout](../../../../examples/cart_pole_model/stabilization.rs) changes no simulation or visit. The optional [review](../../../../src/rl/planning/_review.rs) can then override its choice under the same cost trigger of 16, 12-step horizon and cap of 256 **extra** simulator calls. The search teacher still owns the training targets.

```rust
let rule = TreeRule::from(Rule::GREEDY)
    .with_prior_coverage()
    .with_trace_decay(lambda);
planner.play = Play::Mode;
let policy = planner.recurrent().with_tree_policy(TreeReadout::prior(rule, 1.));
```

After trying ten readouts on eight development fits, cross three of them with review on 32 new fits with 48 recovery starts each. Each row gives mean survival in steps. The last column counts fits losing steps from four to 16 visits and then from 16 to 64, comparing **the same policy** across budgets.

| Choice | Review | 4 | 16 | 64 | Losing Fits |
|---|:---:|---:|---:|---:|---:|
| Original | No | 363.745 | 362.109 | 368.017 | 11 / 3 |
| Original | Yes | 367.630 | 367.969 | 368.283 | 18 / 15 |
| Interior prior update | No | 360.821 | 359.711 | 363.900 | 12 / 10 |
| Interior prior update | Yes | 369.592 | 366.738 | 363.981 | 23 / 31 |
| Coverage, λ = 1 | No | 363.721 | 365.989 | 369.669 | 6 / 0 |
| Coverage, λ = 1 | Yes | 367.910 | 369.842 | 370.193 | 6 / 8 |
| Coverage, λ = 0.5 | No | 363.768 | 366.104 | 366.682 | 2 / 2 |
| Coverage, λ = 0.5 | Yes | 367.088 | 367.954 | 367.975 | 0 / 0 |

With coverage, λ = 1 and review, the paired gains over the original planner **at the same visit count** are 4.165 ± 0.984, 7.734 ± 1.560 and 2.176 ± 0.756 steps. The numbers of improved / worse fits are 32 / 0, 32 / 0 and 31 / 0. The reviewer needs an average of 1.207, 0.841 and 0.340 extra calls per decision. Coverage alone also lifts the mean at 16 visits, though 17 individual fits lose against the original planner at that budget. Shortening the return to λ = 0.5 removes all observed losses *between the three budgets* with review, yet at 64 visits it trails the original planner on six fits and by 0.042 steps on average. A flat curve can hide a worse controller.

```sh
for n in 4 16 64; do
    for i in $(seq 0 7); do
        "$cart" --recovery-read "$((185000 + i))" "$((20078793 + 128*i))" "$n" 48 128
    done
    for i in $(seq 0 31); do
        "$cart" --recovery-select "$((225000 + i))" "$((33978551 + 128*i))" "$n" 48 128
    done
done
```

## Which Extra Visits Change the Outcome?

Keep the cost-triggered guard and vary only the decay in the covered readout. Use 16 further fits with 48 starts each. Each column gives the mean episode length at the indicated visit budget.

| Decay | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|---:|---:|
| Original planner without review | 364.289 | 360.915 | 361.991 | 368.073 | 369.339 | 369.534 |
| 0 | 367.508 | 367.508 | 367.509 | 367.522 | 367.522 | 367.522 |
| 0.5 | 368.560 | 368.612 | 368.622 | 368.661 | 368.663 | 368.663 |
| 0.625 | 368.572 | 368.652 | 370.169 | 370.227 | 370.234 | 370.236 |
| 0.75 | 368.585 | 370.199 | 370.754 | 370.854 | 370.891 | 370.917 |
| 0.875 | 368.604 | 370.232 | 370.836 | 372.001 | 372.551 | 372.548 |
| 1 | 368.612 | 370.771 | 371.387 | 371.949 | 371.988 | 371.417 |

Replay *every* adjacent budget pair for λ = 0.625, 0.875 and 1. Keep the common prefix, then independently choose which budget supplies the first differing push and which controls all later steps. The two unchanged policies reproduce every fit mean in the table. Of the 3,840 comparisons at each decay, 2, 7, and 26 respectively lose steps. Even λ = 0.625 loses two individual trials while every fit mean holds or rises. At all 35 losing forks both first pushes admit at least one 12-step continuation in both the fitted and physical dynamics. The bounded search found such a line for both recommendations in 34 cases. It ran out of calls on one check.

Three examples at λ = 1 share training seed 235012 and reset seed 36898039. The two middle columns swap only one part of the larger-budget policy into the smaller one. The prefix is the number of pushes before the first disagreement.

| Trial | Visits | Prefix | Lower Throughout | Higher Once | Higher Later | Higher Throughout |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 16 → 32 | 8 | 500 | 81 | 98 | 73 |
| 33 | 32 → 64 | 10 | 500 | 96 | 98 | 88 |
| 1 | 64 → 128 | 34 | 500 | 500 | 500 | 95 |

The last row accounts for 405 of the 439 net steps lost when doubling from 64 to 128 visits. At the fork the difference `Q(1) − Q(0)` changes from +0.8962 to −0.7850. Both guards reuse 12 stored edges and make zero extra calls. This time, changing either part alone leaves survival at 500. The damage depends on how later searches react to the changed state. A local test for inevitable short failures cannot detect this interaction.

```sh
for i in $(seq 0 15); do
    t=$((235000+i))
    s=$((36896503+128*i))
    for n in 4 8 16 32 64 128; do
        "$cart" --recovery-decay "$t" "$s" "$n" 48 128
        if [ "$n" -gt 4 ]; then
            for lambda in 0.625 0.875 1; do
                "$cart" --decay-trace "$t" "$s" "$n" 48 128 "$lambda"
            done
        fi
    done
done
```

Repeat `--recovery-decay` with 32 new training seeds `235500 + i`, starts `41856509 + 128*i`, 48 trials, and 128 training transitions. Skip intermediate doublings and extend to 256 visits. The last column counts fit means that fall over each successive **fourfold** increase.

| Readout | 4 | 16 | 64 | 256 | Losing Fits |
|---|---:|---:|---:|---:|---:|
| Original without review | 350.737 | 349.265 | 355.608 | 357.411 | 13 / 2 / 8 |
| Original with review | 354.367 | 354.721 | 355.973 | 357.583 | 19 / 8 / 15 |
| λ = 0.5 | 353.533 | 354.417 | 354.973 | 354.973 | 0 / 0 / 0 |
| λ = 0.625 | 353.823 | 354.969 | 355.814 | 355.814 | 0 / 0 / 0 |
| λ = 0.75 | 354.087 | 356.350 | 357.561 | 358.092 | 0 / 2 / 1 |
| λ = 0.875 | 354.115 | 357.223 | 358.413 | 358.409 | 1 / 3 / 5 |
| λ = 1 | 354.656 | 357.770 | 357.823 | 357.732 | 4 / 11 / 17 |

From 64 to 256 visits λ = 1 loses 0.091 ± 0.025 steps, λ = 0.875 loses 0.004 ± 0.002 and λ = 0.75 gains 0.532 ± 0.365. The flat result at λ = 0.625 costs 2.595 steps against λ = 0.875 at 256 visits.

## Charge a Stabilization Cost on Each Simulated Step

With λ = 1 the leaf predicts discounted stabilization cost but all simulated pushes receive the same survival reward. Use `--recovery-cost` on the same 16 fits to subtract a cost at the **parent** of each simulated transition. The terms are squared position divided by 2.4², squared angle in degrees divided by 12², and 0.25 for either push. Leave the real task reward and the check unchanged.

| Cost | 4 | 16 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|---:|
| None | 368.612 | 371.387 | 371.949 | 371.988 | 371.417 |
| Control | 368.612 | 370.848 | 371.966 | 372.000 | 371.960 |
| Position | 368.612 | 371.467 | 372.538 | 371.997 | 372.003 |
| Angle | 368.612 | 370.315 | 370.884 | 370.876 | 371.408 |
| Position and angle | 368.611 | 370.358 | 370.836 | 370.267 | 369.691 |
| All three × 0.25 | 368.612 | 370.855 | 372.018 | 371.983 | 371.424 |
| All three × 0.5 | 368.612 | 370.895 | 371.958 | 372.016 | 371.996 |
| All three | 368.604 | 368.599 | 369.661 | 369.104 | 369.116 |
| Sum capped at one | 368.611 | 371.447 | 372.544 | 372.539 | 372.076 |

Charging the entire cost can make a live step worth less than zero. It loses 2.884 steps at 64 visits against the unchanged objective. Capping the cost improves the mean at 64 visits, but the next doubling loses 0.464 ± 0.479 steps. Keep this change confined to the experiment.
