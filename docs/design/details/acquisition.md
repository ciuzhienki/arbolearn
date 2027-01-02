# Which Pendulum Observations Should Get Labels?

The [example](../../../crates/validation/examples/acquisition.rs) keeps one observation after four random pushes from each fresh [Pendulum](../../../crates/envs/src/classic.rs) reset. The [teacher](../../../crates/validation/examples/acquisition/task.rs) tries torques 0, −2, and +2 in order. It holds each torque for eight `Pendulum::predict` steps from that observation. The highest summed reward wins. Ties favor the first torque.

The target is the best **eight-step commitment**. At the upright position with positive unit speed, zero torque maximizes immediate reward while −2 wins this comparison. Classification scores cannot establish the best first action with later changes of torque or the return over an episode.

## Data and Labels

Each rule gets the same 12 labelled starts, 96 unlabelled candidates, and 32 paid validation labels per seed. Each of 21 purchases removes and labels one candidate. Fit [the classifier](../../../src/learning/linear/_classification.rs) from scratch initially and after every purchase. Use penalty 0.25 and four features (one, cosine, sine, and speed divided by eight). Score each fit on the same validation rows.

| Rule | Next Purchase |
| --- | --- |
| Random | Draw uniformly without replacement. |
| Uncertain | Pick the lowest maximum class probability across the pool. |
| Cycle | Alternate halves, starting with cosine ≥ 0. Choose the least confident candidate in that half. Use the other half when empty. |
| Zero | Let a [work root](../../../src/sampled/_work.rs) choose the half, then use the same selection within it. Return zero gain. |
| Adaptive | Give the root the decrease in mean half Brier loss on validation rows, including negative gains. |

Half Brier loss is half the sum of squared differences between probabilities and the one-hot label. Lower is better. The root schedules one purchase at a time by optimistic gain per quoted cost. The model and pool change after each purchase. Reusing validation rows can bias later decisions. Compare Adaptive with Zero to isolate the effect of feedback.

## Reproduce the Results

Run from the repository root. Compare the [200 archived rows](../../../crates/bench/measurements/index.md#acquisition) in order, omitting the three `*_us` timing columns. The development panel uses seeds 0 through 7. The held-out panel uses 40,000 through 40,031 with the same rules.

```sh
{
  cargo run --locked --release -p arbolearn-validation --features tuning --example acquisition |
    cut -d, -f1-18,20-21 | sed -e '1s/^/panel,/' -e '2,$s/^/development,/'
  cargo run --locked --release -p arbolearn-validation --features tuning --example acquisition -- --held-out |
    cut -d, -f1-18,20-21 | sed -e '1d' -e 's/^/held-out,/'
} | diff -u docs/design/details/acquisition.csv -
```

Each complete run pays for 140 resets, 560 prefix steps, 96 assignments to halves, and 65 labels including validation. Each label costs 24 simulated steps. Add one unit per fit row (495), validation prediction (704), candidate prediction, random draw, and scheduling quote. [Reservations](../../../src/root/_reservation.rs) and the root share a cap of 5,823 units per method. Unused work cannot buy extra labels.

After all five models for a seed freeze, generate 256 test labels once. Count `shared_test_work` (7,424 units) once per seed, then add each model's test predictions. A failed schedule leaves a row in the CSV and causes a nonzero exit status.

## Feedback Failed to Improve Test Loss

All 200 runs completed. Average `test_loss` by panel and rule. Accuracy and mean work use the 32 held-out seeds. For each such seed, subtract each rule's test loss from the loss for Adaptive. The last column gives the mean difference ± one paired standard error. Positive differences favor the other rule.

| Rule | Development Loss | Test Loss | Accuracy | Work | Paired Difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random | 0.115311 | 0.121308 | 83.276% | 3,597.0 | +0.001722 ± 0.002701 |
| Uncertain | 0.123195 | 0.119707 | 85.144% | 5,382.0 | +0.003323 ± 0.001596 |
| Cycle | 0.121779 | 0.121670 | 84.399% | 4,473.6 | +0.001361 ± 0.000673 |
| Zero | 0.119563 | 0.122918 | 84.204% | 4,458.8 | +0.000113 ± 0.000195 |
| Adaptive | 0.118459 | 0.123030 | 84.216% | 4,457.1 | 0 |

Adaptive kept all 317 purchases that raised validation loss out of 672. Its test loss matched Zero exactly on 26 seeds and differed by less than 10⁻¹⁶ on four more. The remaining differences had opposite signs, −0.002161 on seed 40,020 and +0.005768 on seed 40,023. Scanning the full pool gave the lowest mean test loss and highest accuracy. Random required the least work.

## Why Did Feedback Change So Few Labels?

The [purchase records](../../../crates/validation/examples/acquisition/feedback.rs) explain the near tie. On the 32 held-out seeds, Adaptive and Zero bought observations in a different order on ten seeds. Eight of those runs ended with the same set. On seeds 40,020 and 40,023, each rule bought one observation that the other missed.

The first two purchases cover both halves. After `t` purchases, the root scores each half with `n` purchases, mean credited gain `g`, and current quote `c` by

```text
(g + sqrt(2 × ln(1 + t) / n)) / c
```

For each later purchase, keep the actual counts, pool, and prices. Set both means to zero for this comparison alone. The half with the smaller `n × c²` then wins. Ties favor the lower quote and then the upper half. This check changes the next choice in just **15 of 608** comparisons. It does not simulate later purchases. To compare entire runs, follow Zero separately and match observations by the bits of their three public coordinates.

For the half Adaptive chose, the median absolute mean gain was 0.001813. The median exploration bonus was 0.971805. The table gives the median and maximum of the **individual** ratios of absolute mean gain to bonus. Orders and sets count seeds where the full run differed from Zero. Replacements count observations bought only by the indicated rule.

| Seeds and Rule | Median Ratio | Maximum Ratio | Changed Next Choice | Orders | Sets | Replacements |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 40,000 to 40,031 Adaptive | 0.202% | 2.003% | 15 / 608 | 10 | 2 | 2 |
| 41,000 to 41,031 Adaptive | 0.187% | 3.178% | 13 / 608 | 10 | 2 | 2 |
| 41,000 to 41,031 Calibrated | 5.702% | 47.678% | 248 / 608 | 32 | 24 | 50 |

## Does a Larger Feedback Signal Help?

For a separate check, use the first two Adaptive purchases on each of the eight development seeds. The mean absolute validation gain over these 16 purchases gives a fixed scale `s = 0.025604747871167993`. Calibrated credits a gain `d` as `d / (s + abs(d))`. This preserves its sign and limits the influence of large gains. The root now averages the transformed gains. The same observations, quotes, classifier, and purchase limit apply. Replaying the eight complete development runs to recover the scale costs 35,521 training units once. Test labels play no part in this calculation.

On the [additional 32 seeds](../../../crates/bench/measurements/index.md#acquisition), Calibrated changed the final set on 24 seeds. Its test loss minus Zero's averaged **−0.000223 ± 0.000931**. It won on 11 seeds and lost on 13, counting differences within 10⁻¹² as ties. Against Adaptive the difference was −0.000245 ± 0.000929. Each interval shows one paired standard error. Calibrated spent 4,452.3 training units per seed on average, compared with 4,445.8 for Zero and 4,446.3 for Adaptive. Stronger feedback changed the allocation. The test losses give little evidence of an improvement.

The [check](../../../crates/validation/examples/acquisition/feedback.py) reconstructs every quote and choice from the purchase records. It checks the two original schedules against the archive and reports the comparisons on standard error. The command compares the new rows with the saved results.

```sh
cargo run --locked --release -p arbolearn-validation --features tuning --example acquisition -- --feedback |
  python3 -BS crates/validation/examples/acquisition/feedback.py |
  diff -u docs/design/details/acquisition-feedback.csv -
```
