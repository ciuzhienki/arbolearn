# Tracing a CartPole Failure to Its First Changed Action

Find the first two recommendations that disagree. Replay each push with both continuation policies to distinguish the immediate decision from every later search.

[Budget study](../../budget.md#the-remaining-loss-at-128-visits) · [Choosing Root and Interior Priors in CartPole](priors.md) · [Checking Short Recovery Paths in CartPole](recovery.md)

## Check Whether One Changed Push Causes a Fall

With only 128 random training transitions, use training seeds 131000 through 131031. Give each 24 starts beginning at `1473607 + 128 * (train - 131000)`. Each controller observes the real environment after each action. The five recommendations share a search with checkpoints at `B/16`, `B/8`, `B/4`, `B/2` and `B`. The unanimous override changes the final move only if all four earlier moves agree against it.

| Visits | Readout | Mean Steps | Rail / Pole Failures | Changes from Final | Fits Better / Worse Than Final |
|---:|---|---:|---:|---:|---:|
| 64 | Final | 474.87 | 29 / 59 | 0 | 0 / 0 |
| 64 | All five | 360.61 | 87 / 228 | 61,883 | 7 / 16 |
| 64 | Last three | 443.69 | 46 / 111 | 62,624 | 6 / 12 |
| 64 | Unanimous override | 444.65 | 40 / 112 | 47,885 | 8 / 8 |
| 256 | Final | 488.38 | 1 / 28 | 0 | 0 / 0 |
| 256 | All five | 484.64 | 6 / 34 | 76,761 | 2 / 7 |
| 256 | Last three | 483.76 | 3 / 37 | 33,754 | 1 / 7 |
| 256 | Unanimous override | 486.94 | 0 / 28 | 26,533 | 2 / 1 |

Use [a shared prefix](../../../design/learning.md#separate-an-action-change-from-a-policy-change). At the first disagreement clone the environment, joint policy, and their random streams. Try both pushes and from each resulting state let either controller play the remaining steps. All four scores include the common prefix. There was a fork in 763 of 768 episodes at 64 visits and in 765 at 256 visits. The median first disagreement was at step four, counting from zero, at both budgets. The means include episodes without a fork.

| First Disagreement | Later Moves | Steps at 64 | Steps at 256 |
|---|---|---:|---:|
| Final | Final | 474.87 | 488.38 |
| Vote | Final | 473.88 | 487.70 |
| Final | Vote | 363.45 | 484.22 |
| Vote | Vote | 360.61 | 484.64 |

At 64 visits, changing just the first move lost 0.99 ± 0.71 steps. Keeping that move and switching only the later policy lost 111.42 ± 29.77 steps. Standard errors use paired differences across 32 fits. On seed 131002 the two final continuations both reached 500, while the voting continuations averaged 48.79 and 49.42. The later policy explains most of the loss here. The checkpoints share one tree and its model errors, so agreement provides less independent evidence than the vote count suggests. Keep voting optional.

```sh
cargo build --locked --release --example cart_pole_model
cart=${CARGO_TARGET_DIR:-target}/release/examples/cart_pole_model
for train in $(seq 131000 131031); do
    for budget in 64 256; do
        for probe in --budget-vote-study --budget-vote-trace; do
            "$cart" "$probe" "$train" "$((1473607 + 128 * (train - 131000)))" "$budget" 24 128
        done
    done
done
```

## Increase Visits at the Fork and Afterward

Use the same 32 small fits, starts, and split prior. Compare the recommendations after 64 and 256 visits in one uninterrupted search. All 768 episodes reached a disagreement. The median first difference came at step two, counting from zero. Score changes are relative to using 64 throughout. The standard errors treat the 32 fitted models as independent units.

| Visits at Fork | Later Visits | Mean Steps | Change ± SE | Episodes Better / Worse |
|---:|---:|---:|---:|---:|
| 64 | 64 | 474.868 | 0 | 0 / 0 |
| 256 | 64 | 475.440 | +0.572 ± 1.048 | 64 / 60 |
| 64 | 256 | 487.199 | +12.331 ± 5.887 | 80 / 20 |
| 256 | 256 | 488.378 | +13.509 ± 5.884 | 79 / 14 |

More visits helped on 11 fits and hurt on two. Test those two on 96 **new** starts each. Their mean scores for the same four interventions were 500.00, 500.00, 495.79, 491.49 on fit 131017 and 497.44, 488.52, 453.61, 450.14 on fit 131028. Keeping the cheap first action and paying for deeper searches thereafter still caused losses on both fits.

## Change One Search Component at a Time

At 256 visits keep the same new starts and replace only the indicated component. The reference leaf and prior use 8,192 transitions from the same training seed. The original uses 128. Exact physics replaces the learned step while retaining the original leaf and prior. The two temperatures stay fixed throughout. Count a failure on the last move even when the score reaches 500.

| Change | 131017 Steps | Rail / Pole | 131028 Steps | Rail / Pole |
|---|---:|---:|---:|---:|
| None | 491.49 | 2 / 0 | 450.14 | 0 / 25 |
| Exact physics | 487.22 | 3 / 0 | 500.00 | 0 / 0 |
| Reference leaf | 500.00 | 0 / 0 | 496.71 | 0 / 4 |
| Reference prior | 487.10 | 2 / 1 | 500.00 | 0 / 0 |
| Both references | 500.00 | 0 / 0 | 500.00 | 0 / 0 |
| Limit the scale to 32 visits | 491.49 | 2 / 0 | 396.51 | 0 / 42 |
| Depth eight | 500.00 | 0 / 0 | 500.00 | 0 / 0 |
| λ = 0.75 | 128.06 | 35 / 61 | 500.00 | 0 / 0 |

On 131028 the learned transition contributes to the losses. Changing just the prior also prevents them. On 131017 accurate transitions alone still leave rail exits. Improving the leaf removes them. Earlier bootstrapping can amplify an inaccurate value, as the λ result shows. The fitted functions interact through the states the controller visits. These interventions identify paths to recovery on selected fits. They do not establish a safe depth or trace setting for other fits.

Repeating with 1,024 visits produced 382.90 steps on 131017 with 19 rail exits and 32 falls. Voting restored 500.00. On 131028 the last action scored 457.78 with 22 falls. Voting reduced that to 439.83 with 28 falls. Both interventions change the distribution of later decisions.

```sh
for train in $(seq 131000 131031); do
    "$cart" --budget-increase "$train" "$((1473607 + 128 * (train - 131000)))" 256 24 128
done
for train in 131017 131028; do
    start=$((1761623 + 128 * (train - 131000)))
    for probe in --budget-increase --budget-components --budget-dynamics; do
        "$cart" "$probe" "$train" "$start" 256 96 128
    done
    "$cart" --budget-votes "$train" "$start" 1024 96 128
done
```

## Test the Motion Fit on New Data

A depth cap fixed the two selected failures. On 32 fresh fits it cost **100.64 ± 27.08 steps** at 256 visits, with losses on 18 fits and gains on two. Use the same 24 starts per fit at all three budgets. Here and below, ± gives the standard error of paired differences over independent fits. Each fit still uses 128 transitions.

| Motion or Intervention | Relative Velocity Error | Relative Angular Velocity Error | 64 Visits | 256 Visits | 1,024 Visits |
|---|---:|---:|---:|---:|---:|
| Original | 0.001073 | 0.006979 | 434.48 | 474.94 | 490.86 |
| Original, depth eight | 0.001073 | 0.006979 | 426.21 | 374.29 | 358.14 |
| Translation invariant | 0.001023 | 0.006754 | 437.85 | 480.39 | 492.63 |
| Local linear | 0.001025 | 0.006485 | 437.69 | 483.01 | 492.36 |
| Cubic | 0.00000425 | 0.00001513 | 443.04 | 486.13 | 496.22 |

The [restricted fit](../../../../examples/cart_pole_model/motion.rs) drops absolute cart position from the displacement model. The local version also learns separate integration rates and allows only angle and push in the acceleration terms. The cubic version adds angle cubed, squared angle times push, and angle times squared angular velocity. These terms respect reflection symmetry. None changes the leaf or prior. For each velocity compare the root mean square prediction error to predicting no change on 4,096 held-out transitions, then average those ratios across fits.

At 256 visits the cubic model gains 11.19 ± 7.82 steps relative to the original. Six fits improve and none lose. Increasing its budget to 1,024 still **hurts four fits**, despite a mean gain of 10.09 ± 9.92. The one-step boundary classification has zero errors on all five rows. That diagnostic alone misses reversals after many pushes. With the depth cap, more simulations concentrate on a short horizon with the original approximate leaf. Even the mean drops by 51.92 ± 24.38 from 64 to 256 visits.
