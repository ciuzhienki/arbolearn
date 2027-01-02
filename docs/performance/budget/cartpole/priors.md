# Choosing Root and Interior Priors in CartPole

Hold the dynamics and leaf model fixed while varying the prior at the root and deeper in the search. Compare fresh runs with repeated reads of a 512-visit tree.

[Budget study](../../budget.md#the-remaining-loss-at-128-visits) · [Tracing a CartPole Failure to Its First Changed Action](forks.md)

## Separate Root Choice from Simulated Play

Keep the translated fit, mean leaf, and dynamics fixed. Replace uniform probabilities by weights proportional to `exp(Q / T)` on selected decisions using [`Guided`](../../../../src/rl/planning/_guided.rs). Both actions remain legal. A higher temperature `T` weakens the preference. The first three means use the 2000 series of fits. The last three repeat the experiment on the 3000 series with different starts.

| Where to Change Priors | 8 Visits | 32 Visits | 128 Visits | Repeat 8 | Repeat 32 | Repeat 128 |
|---|---:|---:|---:|---:|---:|---:|
| Nowhere | 498.55 | 499.99 | 498.70 | 499.31 | 499.97 | 499.19 |
| Root, T = 1 | 499.93 | 500.00 | 499.62 | 499.83 | 500.00 | 499.85 |
| Interior, T = 1 | 293.89 | 353.54 | 406.31 | 286.38 | 294.74 | 343.52 |
| Everywhere, T = 1 | 399.17 | 432.68 | 454.07 | 434.10 | 395.81 | 427.55 |
| Interior, T = 4 | 484.13 | 500.00 | 500.00 | 493.92 | 500.00 | 500.00 |

The last row changes only the distribution of simulated actions. At 32 and 128 visits it removed every failure in each set of 2,048 episodes. At eight visits it lowered both means. A stronger interior preference caused 458 rail failures at 128 visits on the first set, up from 14. The score is therefore sensitive to how the tree allocates work after choosing the first action. These interventions reuse the fitted Q and the history of earlier experiments. They neither identify a universally best temperature nor guarantee that deeper search improves the policy. The default keeps the original priors.

A separate [experiment with learned states](../../latent.md#why-the-same-two-predictions-can-reverse-a-decision) fixes all returns at depth one. It isolates a change in the relative weight of Q and the prior even when the tree gathers no new evidence.

## Use Separate Temperatures at the Two Decisions

Fix the root temperature at 1 and the interior temperature at 4 before collecting another set of 32 fits. Reuse the same Q function with [`Guided::with_interior_rule`](../../../../src/rl/planning/_guided.rs). Each decision scores only its legal actions once. Keep the temperatures fixed across budgets, including at eight visits. Run `--split-priors` with seeds 84000 through 84031 and 64 starts from seed 981047.

| Guidance | 8 Visits | 32 Visits | 128 Visits | Rail at 8 | Rail at 128 | Outside at 128 |
|---|---:|---:|---:|---:|---:|---:|
| None | 497.57 | 499.99 | 498.07 | 19 | 19 | 46.49% |
| Root only | 497.94 | 500.00 | 499.61 | 18 | 5 | 43.42% |
| Interior only | 480.79 | 500.00 | 500.00 | 166 | 0 | 26.24% |
| Both | 498.41 | 500.00 | 500.00 | 14 | 0 | 12.33% |

Outside counts predictions beyond the 99th percentile of absolute cart position in the original data before translation, as a fraction of all predictions. These rates include differences in the real states reached by each controller. They measure exposure to the tails of the original distribution.

With both changes, all 2,048 episodes at each of 32 and 128 visits reached the time limit. Relative to the uniform prior, the gain was 0.84 ± 0.80 at eight visits and 1.93 ± 1.31 at 128, with gains concentrated in three and four fits respectively. The two temperatures avoided the large loss seen at eight visits with interior guidance alone. They leave 14 failures at eight visits. No setting here guarantees monotonic improvement on new fits.

## Double the Budget Across New Fits

Run `--budget-curve` for 32 more fits (95000 through 95031) and 64 starts per fit beginning at 991027. Both controllers use the original dynamics, the return model fitted to translated data, and averaged leaf estimates. Split priors use temperatures 1 at the root and 4 inside the tree. The last two columns count early terminations out of 2,048.

| Visits | Uniform Score | Split Score | Uniform Failures | Split Failures |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 489.20 | 495.35 | 83 | 46 |
| 4 | 439.04 | 498.95 | 793 | 25 |
| 8 | 496.64 | 498.36 | 36 | 25 |
| 16 | 499.92 | 500.00 | 6 | 0 |
| 32 | 499.67 | 500.00 | 12 | 0 |
| 64 | 497.79 | 500.00 | 51 | 0 |
| 128 | 498.21 | 500.00 | 21 | 0 |
| 256 | 493.81 | 500.00 | 59 | 0 |
| 512 | 471.25 | 497.26 | 225 | 19 |

Going from 256 to 512 visits with uniform priors reduces the mean by 22.56 ± 6.91 steps (paired standard error across fits). Twenty-seven fits lose and three gain. At 512 visits the split improves the mean by 26.02 ± 5.16 over uniform. Its remaining 19 failures all come from one fit. Counting each episode as an independent trial would hide this concentration.

## Replay the Same 512-Visit Tree

The split priors still leave a failure at high budgets. On training seed 95007, the 64 starts from 991027 all reach 500 at 256 visits. At 512 visits the mean drops to 412.36. The cart reaches a rail 17 times and the pole falls twice. This fit was selected after seeing the drop.

Run [`--budget-tail`](../../../../examples/cart_pole_model/tail.rs). On 26,391 real observations from the failing controller, changing from 256 to 512 visits reverses 3,245 recommendations. Both moves get half the budget. The right move wins when the log prior odds plus the scaled Q difference is positive. Starting at 512 visits, replace the count factor, the noise estimate and the Q difference in turn with their 256-visit counterparts. The action changes 879, 27 and 2,947 times respectively. One observation can change more than once. In new rollouts, limiting the final count factor to 128 or 64 visits per move gives 449.75 or 466.97. Exact physics in place of learned dynamics gives 451.13.

Run `--budget-prefix` to keep the same 512 visits, priors, and scale. Then [replay shorter returns](../../../design/estimation.md#hold-visits-fixed-and-change-the-horizon). Separately run fresh searches with each depth limit on the same observations. The first two counts below compare recommendations against the unrestricted search. The overlap counts observations where both changes reverse its choice. The scores come from independent rollouts of each controller on the same 64 starts.

| Depth | Changed by Return | Changed by New Search | Overlap | Replay Score | New Search Score |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 7,075 | 7,007 | 6,844 | 500.00 | 500.00 |
| 32 | 6,205 | 6,160 | 6,015 | 462.09 | 451.31 |

Holding the original scale fixed, moving from replay to the freshly allocated tree changes 385 and 316 choices. Recomputing the scale changes another 25 and 39. At depth 16, replacing the deeper returns alone removes all failures on this fit. At depth 32 the replay still has ten rail exits and one fall. The improvement depends on the depth.

On training seed 109002 with 64 starts from 1009037, the same intervention has the opposite effect. All 64 unrestricted rollouts reach 500 at 512 visits. The depth-16 replay scores 236.17 with 45 rail exits and four falls. A fresh depth-16 search scores 225.70. The depth-32 replay scores 474.78 with nine rail exits. On the 32,000 original observations the depth-16 replay changes 6,895 decisions, and the fresh search changes 6,922. They agree on 6,759 reversals. Both fits are sensitive to the depth of returns even with the original visits held fixed. Which depth works better depends on the fit.

## Check the Depth Limit on Fresh Fits

Run `cargo run --release --example cart_pole_model -- --budget-tail-confirm`. Compare full depth with a depth limit of 16 fixed after replaying fit 95007. Use 32 training seeds from 109000 through 109031. All cases use the same 64 starts from 1009037 and the split prior. Each row covers 2,048 episodes per controller. The paired standard error uses the 32 fits as units. Failures are rail exits followed by pole falls.

| Visits | Full Score | Limited Score | Limited Minus Full ± SE | Full Failures | Limited Failures | Fits Hurt by Limit |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 500.00 | 500.00 | 0 ± 0 | 0 / 0 | 0 / 0 | 0 |
| 256 | 500.00 | 499.49 | −0.512 ± 0.318 | 0 / 0 | 8 / 2 | 3 |
| 512 | 499.80 | 463.13 | −36.669 ± 15.332 | 1 / 0 | 250 / 16 | 7 |
| 1024 | 500.00 | 432.47 | −67.527 ± 23.022 | 0 / 0 | 415 / 31 | 11 |

No fit improved under the limit. The full search lost 0.202 ± 0.202 steps from 256 to 512 visits, all from one failure on fit 109008, then recovered at 1,024. Depth 16 lost another 30.657 ± 10.667 from 512 to 1,024. Shortening the horizon helped the original failure by removing influential deep estimates. It also moves every longer path's bootstrap closer, so a biased estimate at the new boundary can affect many visits. Keep the horizon under [validation](../../validation.md) for each fitted model.

## Voting at Five Budgets

[Record recommendations](../../../design/runtime.md#voting-at-budgets) after 32, 64, 128, 256, and 512 visits in a single uninterrupted search. Choose the majority action. On 60 observations sampled every 137 rows from the first training set, all 300 recorded moves match those of separate searches. The two actions split the visits equally here. Halving with a larger candidate set can give a different allocation.

[Play the vote](../../../../examples/cart_pole_model/votes.rs) from each of the original starts. Count disagreements with the last recommendation **along the voting controller's trajectories**. These may visit different states from the original rollouts.

| Fit | First Start | Last Score | Vote Score | Disagreements in 32,000 Decisions |
| ---: | ---: | ---: | ---: | ---: |
| 95007 | 991027 | 412.36 | 500.00 | 5,267 |
| 109002 | 1009037 | 500.00 | 500.00 | 672 |
| 109008 | 1009037 | 493.55 | 500.00 | 2,448 |
| 109008 | 1583003 | 487.11 | 500.00 | 3,078 |

On 16 new starts from 1174021, the last recommendation for fit 95007 at 512 visits scored 447.875 with two cart failures and one pole failure. Voting scored 500. At 1,024 visits both scored 500. Fit 109002 scored 500 in all four cases. The search uses `CheckpointVote` for the teaching distribution when requested. To play the most frequent action in the host planner, set `Play::Mode` as in the [driver example](../../../design/runtime.md#voting-at-budgets).

The 512-visit controller on fit 109008 hit a rail once on the initial 64 starts and twice on another 64 from 1583003. Voting eliminated those three failures. These fits were selected after observing their behavior. The scores measure recovery on those examples. They cannot estimate the average benefit on independent fits.

For an independent comparison, freeze the readouts and use 32 new training seeds from 127000 through 127031. Use 32 evaluation starts per seed, beginning with `1326097 + 128 * (train - 127000)`. Both controllers scored 500 on **all** 1,024 episodes at each budget. Along the voting controller's trajectories, the vote disagreed with the final recommendation at 9,183 of 512,000 roots at budget 512 and 9,473 of 512,000 at budget 1,024. The vote did change the policy. The score ceiling prevents estimating any improvement in this panel. Keep the final recommendation as the default.

```sh
cargo run --release --example cart_pole_model -- --budget-prefix 109002 1009037
cargo run --release --example cart_pole_model -- --budget-votes 95007 991027 512 64
cargo run --release --example cart_pole_model -- --budget-votes 109002 1009037 512 64
cargo run --release --example cart_pole_model -- --budget-votes 109008 1009037 512 64
cargo run --release --example cart_pole_model -- --budget-votes 109008 1583003 512 64
for train in $(seq 127000 127031); do
    for budget in 512 1024; do
        cargo run --release --example cart_pole_model -- --budget-votes \
            "$train" "$((1326097 + 128 * (train - 127000)))" "$budget" 32
    done
done
```
