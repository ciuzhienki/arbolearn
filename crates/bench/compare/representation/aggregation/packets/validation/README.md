# Does Independent Validation Help Choose Actions?

Requiring two independent samples to support an action change lowered mean return in **seven of eight comparisons** against the simpler rule that trusted a positive gain on the fitted graph. Relative to the original policy, the extra check reduced the number of losing starts from 980 to 524. It also reduced the number of winning starts from 2,614 to 1,712. These results show a tradeoff between keeping gains and avoiding losses. They give no consistent reason to spend the extra data on this rule by default.

## What the Policies Use

This [follow-up](protocol.md) keeps the [learned packet experiment's](../README.md) two fitted panels, three views, and two packet widths. Both panels informed the question. The validation transitions and deployment starts are new. The [Rust replay](../validation.rs) rebuilds each partition from its original data, checks the [cluster anchors](../readout/policies.py), and uses the two frozen action tables. No new search enters the comparison.

- **Original** uses the earlier table. **Fixed** uses the table from the revised packet limit.
- **Positive** changes to Fixed only where the fitted graph assigns it a strictly higher action value. The difference `g` uses the graph's converged continuation at discount 0.97. The search trees' own edge values play no role in this test.
- **Confirmed** also requires two independent uniform streams to support the change. In each stream, average `reward + discounted continuation` by cluster and action, using the same frozen graph values. Subtract the Original action's average from the Fixed action's average to obtain `u` or `v`. Both must be available and strictly positive.

The extra check costs 8,192 environment transitions per task and training block, twice the original training sample. Each stream contains 4,096 transitions. All views and widths share those observations. A true terminal has zero continuation. A time limit retains the continuation of the last observation.

## Value of the Extra Data

The main contrast is the change in undiscounted episode return from Positive to Confirmed. Each row covers 768 comparisons from 32 starts, three views, and eight blocks. Means and standard errors use the eight block averages. Views and packet widths reuse starts within each block. Wins and losses count strict changes. The last columns locate the lowest individual change with zero-based block and start indices.

| Task, Panel, Width | Confirmed − Positive ± SE | Wins | Losses | Worst | View, Block, Start |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cart Confirmation 2 | -0.081 ± 0.486 | 24 | 41 | -131.00 | Full 6 21 |
| Cart Confirmation 4 | -2.665 ± 1.565 | 88 | 213 | -82.00 | History 6 2 |
| Cart Holdout 2 | -1.255 ± 2.177 | 81 | 129 | -133.00 | History 4 9 |
| Cart Holdout 4 | -6.531 ± 2.367 | 48 | 303 | -127.00 | History 7 1 |
| Pendulum Confirmation 2 | +6.035 ± 11.407 | 85 | 90 | -580.06 | Position 2 0 |
| Pendulum Confirmation 4 | -28.028 ± 12.757 | 202 | 292 | -595.48 | Position 1 23 |
| Pendulum Holdout 2 | -7.680 ± 4.511 | 87 | 145 | -387.36 | History 5 29 |
| Pendulum Holdout 4 | -24.250 ± 20.298 | 162 | 263 | -844.55 | Position 4 21 |

At width four, confirmation reduced mean return on both tasks in both panels. The size of the loss varied. The largest individual drop came on Pendulum Position in Holdout, block 4, start 21. Positive scored −262.24 and Confirmed scored −1,106.78. Both still improved on Original at −1,266.13. The standard errors describe variation across blocks. Several mean changes are small relative to that variation.

## Independent Estimates

Only clusters where Original and Fixed choose different actions enter this table. Covered requires both streams to contain both actions. Both Reversed counts cases where both fresh estimates strictly oppose `g`, among covered cases with nonzero `g`. Positive and Confirmed count the changes each rule accepts, including all changes eligible for Positive even if a validation action is missing.

Squared Difference averages `(g − u)(g − v)` and Noise averages `(u − v)² / 2` over covered changes. With identically distributed independent streams, conditional on coverage and the fitted graph, these estimate the squared difference from the expected fresh contrast and the variance of a single fresh contrast. The two terms sum to the mean of the two squared discrepancies. Individual products can be negative and enter the mean unchanged.

| Task, Panel, Width | Covered | Both Reversed | Squared Difference | Noise | Positive | Confirmed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cart Confirmation 2 | 57/64 (89.1%) | 7/57 (12.3%) | 7.1292 | 2.9333 | 58 | 24 |
| Cart Confirmation 4 | 202/205 (98.5%) | 25/202 (12.4%) | 5.9864 | 0.7858 | 145 | 72 |
| Cart Holdout 2 | 63/77 (81.8%) | 18/63 (28.6%) | 5.2232 | 3.4177 | 71 | 22 |
| Cart Holdout 4 | 215/224 (96.0%) | 41/215 (19.1%) | 1.1852 | 1.5423 | 172 | 79 |
| Pendulum Confirmation 2 | 39/39 (100.0%) | 8/39 (20.5%) | 6.5667 | 7.3366 | 23 | 12 |
| Pendulum Confirmation 4 | 194/194 (100.0%) | 29/194 (14.9%) | 6.9512 | 7.9186 | 125 | 69 |
| Pendulum Holdout 2 | 42/42 (100.0%) | 8/42 (19.0%) | 0.0780 | 7.0498 | 18 | 4 |
| Pendulum Holdout 4 | 180/180 (100.0%) | 27/180 (15.0%) | 3.7255 | 5.1195 | 102 | 48 |

Of 1,025 changed choices, 992 had both estimates. Both streams reversed the fitted preference on 163 of these choices. All three ties in the fitted graph lacked full coverage. The squared difference includes 339 negative products. Positive accepted 714 changes. Confirmed kept 330 of them. Of the remaining 384, 30 lacked support, 121 had two negative estimates, and 233 had coverage without agreement in either direction.

Coverage alone says little about precision. Even one occurrence provides an average. The archive contains contrasts without visit counts. Transitions within a stream can be correlated, support can be selective, and errors in the shared continuation can affect every estimate.

## Returns Relative to Original

Each cell gives mean change ± block standard error / losses / lowest change. The comparison uses the same new deployment starts for all four policies.

| Task, Panel, Width | Fixed | Positive | Confirmed |
| --- | ---: | ---: | ---: |
| Cart Confirmation 2 | +1.749 ± 1.361 / 53 / -34.00 | +1.986 ± 1.478 / 46 / -34.00 | +1.905 ± 1.087 / 22 / -23.00 |
| Cart Confirmation 4 | +16.366 ± 6.191 / 113 / -39.00 | +14.699 ± 3.711 / 92 / -34.00 | +12.034 ± 2.714 / 17 / -21.00 |
| Cart Holdout 2 | +4.384 ± 3.456 / 98 / -38.00 | +4.102 ± 2.760 / 84 / -38.00 | +2.846 ± 1.846 / 3 / -8.00 |
| Cart Holdout 4 | +25.344 ± 4.350 / 70 / -39.00 | +24.102 ± 2.646 / 54 / -39.00 | +17.570 ± 1.108 / 11 / -26.00 |
| Pendulum Confirmation 2 | -10.735 ± 12.556 / 253 / -480.09 | +3.592 ± 9.352 / 128 / -338.31 | +9.627 ± 4.690 / 76 / -355.65 |
| Pendulum Confirmation 4 | -7.919 ± 15.917 / 414 / -681.08 | +62.873 ± 10.913 / 271 / -681.08 | +34.846 ± 15.618 / 215 / -526.02 |
| Pendulum Holdout 2 | +2.602 ± 9.308 / 192 / -544.43 | +9.264 ± 4.474 / 108 / -476.60 | +1.584 ± 1.122 / 34 / -221.89 |
| Pendulum Holdout 4 | +1.900 ± 31.781 / 364 / -1555.08 | +77.649 ± 29.439 / 197 / -1576.75 | +53.399 ± 26.810 / 146 / -1230.83 |

Pendulum at width four shows why the mean alone is insufficient. Positive gained 62.87 points on average in Confirmation and 77.65 in Holdout. On Holdout History, block 0, start 29, its return fell from Original's −9.86 to −1,586.61. Confirmed scored −17.20. It rejected the changes at clusters 25 and 29 and kept the change at cluster 30, the [first differing cluster in the earlier worst case](../readout/fork/README.md). The new starts differ from the earlier ones. This comparison cannot isolate either rejected decision.

On Holdout Full in block 4 at the same width, Positive and Confirmed chose identical actions at every cluster. Both lost 1,230.83 points relative to Original on start 7. Agreement on a one-step estimate under a uniform collection policy can coexist with a poor sequence of actions during deployment.

## Reproduce

The [review script](review.py) checks the [archive](../../../../../measurements/index.md#representation-aggregation), the protocol, and the earlier action tables and gaps. It checks repeated action contrasts across packet widths and requires identical policies on the same partition to give identical returns. The export retains all 6,144 paired comparisons.

```sh
d=crates/bench/compare/representation/aggregation/packets
python3 -BS "$d/validation/test_review.py"
python3 -BS "$d/validation/review.py" --readme
python3 -BS "$d/validation/review.py" --pairs > validation-pairs.csv
```

To compare a fresh run byte for byte with the archive, stream the checked policy pairs to a single build.

```sh
set -e
d=crates/bench/compare/representation/aggregation/packets
out=$(mktemp -d)
python3 -BS "$d/readout/policies.py" |
    cargo run --locked --release -p arbolearn --example aggregation -- --packet-validation > "$out/validation.csv"
python3 -BS "$d/validation/review.py" --raw "$out/validation.csv" --readme
```
