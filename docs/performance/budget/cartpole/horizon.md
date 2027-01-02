# Replaying a CartPole Tree at Several Depths

Build a search once. Restrict its backup or change the fitted leaves without modifying the simulation allocation. Then test the chosen horizon on new training data and measure the cost of reading the tree.

[Budget study](../../budget.md#the-remaining-loss-at-128-visits) · [Separating CartPole Value Estimates from Survival Checks](cost.md)

## Stop the Backup on the Same Tree

[Limit the read](../../../design/estimation.md) to a fixed number of transitions from the root. At that depth use the original prediction, keeping terminal returns and proofs. Use prior coverage with λ = 1 above the boundary. Keep the original search allocation, the cost threshold of 16 and the 12-step check with up to 256 calls. Run `--recovery-horizon` at the six budgets on the same 16 fits and 48 resets per fit as the decay experiment.

| Read Depth | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 367.508 | 367.508 | 367.509 | 367.522 | 367.522 | 367.522 |
| 3 | 368.612 | 370.772 | 370.811 | 370.836 | 370.836 | 370.836 |
| 4 | 368.612 | 370.771 | 371.375 | 372.017 | 372.017 | 372.017 |
| 6 | 368.612 | 370.771 | 371.387 | 372.547 | 372.552 | 372.553 |
| 8 | 368.612 | 370.771 | 371.387 | 371.974 | 372.549 | 372.551 |
| 12 | 368.612 | 370.771 | 371.387 | 371.949 | 372.542 | 372.540 |
| 16 | 368.612 | 370.771 | 371.387 | 371.949 | 371.988 | 371.456 |
| Full | 368.612 | 370.771 | 371.387 | 371.949 | 371.988 | 371.417 |

Depth six still loses nine steps across 48 resets on fit 235011 from 8 to 16 visits, and one step on 235013 from 16 to 32 visits. At the last doubling one fit gains a single step and 15 tie. With a full read six fits regress and one improves. This experiment selected the depth on these fits.

```sh
cargo build --locked --release --example cart_pole_model
cart=${CARGO_TARGET_DIR:-target}/release/examples/cart_pole_model
"$cart" --recovery-horizon 235012 36898039 128 48 128
"$cart" --horizon-trace 235012 36898039 128 48 128 6
```

The [crossed trace](../../../../examples/cart_pole_model/feedback.rs) generates both recommendations from a single search at each observation. Here `low` means the depth-six read and `high` the full read, both with 128 visits. At trial 1, after 34 common pushes, limiting the read changes `Q(1) − Q(0)` from −0.7850 to +0.8652. Both checks find 12 cached steps. The full read alone fails after 95 pushes. Changing just the first differing action, just the later policy, or both gives 500. Deeper backup suffices to reproduce the sign change and the 405-step loss without changing the states in the tree. A short surviving path gives no guarantee that the next search will follow it.

## Check the Depth on 32 More Fits

Fix depth six before generating new data. Use 128 training rows and 48 starts per fit. At each observation, `--horizon-trace` reads both policies from the same allocation. Compare the endpoints over all 1,536 episodes at each budget. The middle two interventions in that trace compare depths, so use a separate `--decay-trace` to compare **budgets** with the depth fixed.

```sh
for i in $(seq 0 31); do
    for v in 8 16 32 64 128 256; do
        "$cart" --horizon-trace "$((239500+i))" "$((42121199+128*i))" "$v" 48 128 6
    done
done
"$cart" --decay-trace 239523 42124143 32 41 128 1 6
"$cart" --decay-trace 239518 42123503 32 22 128 1 6
"$cart" --decay-trace 239520 42123759 32 12 128 1 6
"$cart" --decay-trace 239515 42123119 128 7 128 1 6
"$cart" --decay-trace 239522 42124015 128 37 128 1 6
```

| Visits | Depth Six | Full | Depth Six Change ± SE | Episodes Up / Down | Full Change ± SE | Episodes Up / Down |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 370.8464 | 370.8464 | -- | -- | -- | -- |
| 16 | 372.7161 | 372.7161 | +1.8698 ± 0.6295 | 17 / 7 | +1.8698 ± 0.6295 | 17 / 7 |
| 32 | 372.5039 | 372.4746 | −0.2122 ± 0.4571 | 11 / 7 | −0.2415 ± 0.4687 | 8 / 13 |
| 64 | 373.0124 | 372.7129 | +0.5085 ± 0.3499 | 8 / 2 | +0.2383 ± 0.2741 | 13 / 26 |
| 128 | 373.0111 | 372.6810 | −0.0013 ± 0.0009 | 0 / 2 | −0.0319 ± 0.0186 | 11 / 17 |
| 256 | 373.0111 | 372.6745 | 0 | 0 / 0 | −0.0065 ± 0.0053 | 3 / 8 |

Each change is paired with the preceding budget. The standard error is across the 32 fit means. At the 64 to 128 doubling, limiting the read reduces the net loss from 49 steps to two. No episode changes length at the next doubling. A short read still loses badly on some earlier doublings.

| Fit / Trial | Visits | Common Pushes | Lower | Switch Once | Switch Later | Higher | Q(1) − Q(0), Lower → Higher |
|---|---|---:|---:|---:|---:|---:|---:|
| 239523 / 40 | 16 → 32 | 10 | 500 | 94 | 500 | 95 | +0.514 → −0.380 |
| 239518 / 21 | 16 → 32 | 13 | 500 | 111 | 500 | 135 | +0.210 → −0.326 |
| 239520 / 11 | 16 → 32 | 5 | 67 | 500 | 500 | 500 | −1.657 → +1.558 |
| 239515 / 6 | 64 → 128 | 9 | 33 | 32 | 33 | 32 | +1.468 → +2.632 |
| 239522 / 36 | 64 → 128 | 6 | 31 | 30 | 31 | 30 | +0.941 → +1.756 |

For the first two losses the first different push alone takes the trajectory off a successful path. The 12-step check finds a continuation for each proposal. It cannot distinguish these later failures. Both losses disappear at 64 visits. Conversely the third case gains 433 steps. Freezing the earlier action can forfeit this gain.

The last two losses start near `x = −2.381`. The Q margin stays positive at both budgets. The improved policy margin changes from −0.513 to +0.016 on the first fit and from −0.298 to +0.099 on the second. With the prior included, both decisions flip from 0 to 1. This is a different failure mechanism from changing the sign of the estimated return.

## Separate Leaf Values from Allocation

At each root, subtract the best action value separately at depths 6, 4, and 8. Take the median of each action's three differences, add its log prior and otherwise keep the same continuation check. The 32 fits above give mean scores 370.846, 372.716, 372.743, 373.015, 373.015 and 373.015 from 8 through 256 visits. From 16 to 32 visits the paired change is +0.027 ± 0.390 across fit means. The aggregate hides an episode that lost **408 steps**.

On fit 239523, trial 40, the median policy lasts 500 steps with 16 visits and 92 with 32. The first ten pushes agree. The clipped leaf returns 1 for every stabilization cost beyond the linear range. To preserve distinctions near that boundary, join the linear estimate at value `1 + w` to `1 + w / (1 + excess / w)`, where excess is the cost past the join. Both value and slope agree there. With `w = 12` the 32-visit controller lasts 500 steps. Switching only the first disputed action also gives 500. Switching only the subsequent actions gives 92.

At the disputed state, run both searches, then [replace the predictions](../../../design/estimation.md#change-predictions-while-holding-visits-fixed) in each stored tree. Both searches visit each root action 16 times and give action 1 a prior of 0.524314. Each entry below is Q(1) − Q(0).

| Allocation | Leaf Read | Depth 6 | Depth 4 | Depth 8 | Choice |
|---|---|---:|---:|---:|---:|
| Clipped | Clipped | −0.380 | 0 | −1.582 | 0 |
| Clipped | Smooth | −0.235 | +0.115 | −1.638 | 0 |
| Smooth | Clipped | +0.058 | 0 | +0.940 | 1 |
| Smooth | Smooth | +0.171 | +0.115 | +0.266 | 1 |

On this tree the change in **interior allocation** decides the move. Swapping the leaf values alone changes 27 predictions in the clipped tree and 30 in the smooth tree, yet preserves the decision in each. The prior contributes about +0.097 to the log odds of action 1.

| Leaf Read | 8 Visits | 16 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|---:|
| Clipped | 370.846 | 372.716 | 372.743 | 373.015 | 373.015 |
| Smooth, width 4 | 371.111 | 372.722 | 373.017 | 373.023 | 373.023 |
| Smooth, width 12 | 371.111 | 372.721 | 373.015 | 373.027 | 373.027 |
| Smooth, width 24 | 371.101 | 372.721 | 373.014 | 373.032 | 373.043 |
| Smooth, width 48 | 370.758 | 371.441 | 373.013 | 373.033 | 373.040 |
| Rational over the full range | 370.754 | 371.103 | 372.486 | 372.245 | 372.523 |

These are repeated reads of the same 32 fits used to find the failure. On a separate 16-fit development set, width 12 changes the mean at 32 visits from 371.387 to 371.406. The small aggregate effects and the sensitivity to width leave this as a task experiment. The reusable part is the ability to cross allocations and predictions.

```sh
"$cart" --consensus-trace 239523 42124143 32 41 128 taper 12
"$cart" --consensus-trace 239523 42124143 32 41 128 budgets
for v in 8 16 32 64 128; do
    for i in $(seq 0 31); do
        "$cart" --recovery-taper "$((239500+i))" "$((42121199+128*i))" "$v" 48 128
    done
    for i in $(seq 0 15); do
        "$cart" --recovery-taper "$((235000+i))" "$((36896503+128*i))" "$v" 48 128
    done
done
```

## Re-Evaluate the Remaining Plan

Run `--recovery-rebase` at 4, 16, 64 and 128 visits on the same fits. For a state above the cost threshold, try the first 1, 4 or 12 actions of the stored variation followed by local feedback for up to 48 steps. Shorten the plan at the episode limit. If the recommendation fails, try the alternative. If both samples fail, the guard can use the remainder of the same 256-call allowance. A single failed sample cannot establish forced termination.

The [rolling version](../../../../examples/cart_pole_model/fortify.rs) first tries to keep the surviving suffix from the previous decision. It copies action indices only. It recomputes transitions from the current observation, reuses edges while the prefix follows the current tree and extends the horizon with feedback. Count calls beyond the original search per real decision, pooled over all four budgets. The change count compares the executed action to the initial recommendation.

| Trace Decay | Prefix | Keep Suffix | Calls | Reused Edges | Changes |
|---|---:|---|---:|---:|---:|
| 1 | 1 | No | 2.928 | 0.696 | 1,761 |
| 1 | 1 | Yes | 3.510 | 0.959 | 26,274 |
| 1 | 12 | No | 2.779 | 0.860 | 1,745 |
| 1 | 12 | Yes | 3.496 | 0.993 | 26,145 |
| 0.875 | 1 | No | 3.193 | 0.836 | 1,892 |
| 0.875 | 1 | Yes | 3.500 | 0.956 | 17,477 |

At λ = 1, both methods with a one-action prefix give 369.691, 371.385, 371.987 and 371.417. For λ = 0.875 the corresponding means are 369.684, 370.835, 372.549 and 372.548. Reusing the suffix changes many decisions, adds calls and leaves the last drop at λ = 1 intact. Keep it optional.

## Timing the Binary Tree

In a [single visit](../../../../src/search/_route/_tracker.rs) with both actions available, the tracker can read their counts, priors, and Q directly. Complete a missing sibling with the ordinary mixture. [Compare the two deficits](../../../../src/alloc/_gumbel.rs) in the same arithmetic order as a full packet. Missing statistics after a reset, narrowed support and nonstandard transforms still use the general path. A single eligible move in a one-action node has no competing deficit.

Report microseconds per root. Time 128 fixed roots from training seed 95007, taking every 64th transition. Include construction, predictions, allocation, backup, and readout. Every run checks a digest of the selected moves, prior log odds, Q differences, and scale. The benchmarks used one Arm core and 18 measured rounds after warmup. Rotate three versions at every round. The first uses the packet allocator below the root, the second shortcuts two visited actions, and the third also covers one untouched action.

| Visits | Full Allocator | Two Visited | Either |
| ---: | ---: | ---: | ---: |
| 32 | 40.71 | 35.10 | 33.24 |
| 128 | 375.44 | 222.54 | 216.38 |
| 512 | 4,776.11 | 2,828.60 | 2,764.81 |

These are median elapsed times per root. All digests agreed. The combined process CPU medians for the three budgets were 607.86, 364.06 and 358.21 ms. The host shared its CPUs with other jobs. At 128 visits the last version had a higher elapsed P95 than the first, 485 versus 429 µs. The process CPU P95 for the full panel fell from 610 to 362 ms. Recheck latency on a dedicated core.

An independent run pinned to one [HW9](../../../../crates/bench/measurements/hardware.md) logical CPU used 32 measured rounds, alternating the first and last versions. The median time per root fell from 42.17 to 34.88 µs at 32 visits, 331.75 to 217.65 µs at 128 and 4,296.77 to 2,484.14 µs at 512. The respective P95s fell from 82.15 to 69.95, 537.05 to 370.72 and 6,359.74 to 3,471.48 µs. The combined process CPU median fell from 612.56 to 366.90 ms and P95 from 897.90 to 507.68 ms. The decision digests matched throughout.

Three more paired experiments on Arm started from the last version above. For each change, alternate the preceding build and the next build on one core. The last two columns give process CPU milliseconds per run of all three budgets. Both include all 384 decisions. Every pair gave identical digests.

| Change | Rounds | Before Median / P95 | After Median / P95 |
| --- | ---: | ---: | ---: |
| [Reuse unchanged paid edges](../../../../src/search/_backup.rs) | 25 | 358.64 / 362.24 | 341.49 / 342.87 |
| [Share the noise denominator within a descent](../../../../src/alloc/_noise.rs) | 17 | 341.06 / 341.90 | 319.95 / 321.49 |
| [Expand a paid edge on the single-visit path](../../../../src/search/_route/_single.rs) | 21 | 320.14 / 322.70 | 310.19 / 311.94 |

The final medians were 28.56, 184.84, and 2,362.05 microseconds per root. Time still grows with the sum of the lengths of the visited paths. Each backup preserves slot order, including the reward and discount on changed or shared children.

A separate three-way replay on HW9 used 21 rotated trials and 128 roots per budget. Across all three budgets the combined median fell from 638.86 ms in the original build to 380.60 ms after the first optimizations and 335.39 ms after the remaining changes. The last build took 30.36, 202.05 and 2,285.87 microseconds per root. The decision digests matched.

```sh
cargo test --release --example cart_pole_model time_decisions -- --ignored --nocapture
```
