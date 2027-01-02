# Which Root Statistic Changed the Action?

This post hoc analysis revisits the [packet study](../README.md) on learned models with a 33-node ceiling. Original and Fixed chose different actions at **1,025 of 6,144 roots**. At 785 of those roots, swapping just the visit counts reproduced the Fixed action and swapping just the values kept the Original action. Both inputs changed at all 785 roots. Counting the changes in each input alone would miss that distinction.

## Crossed Decisions

The [planner](../../../../../../../src/search/_root/_play.rs) compares completed visit counts across all initial candidates, including candidates eliminated earlier. These searches use equal priors, zero noise, and standardized values. With this configuration and positive scale, the [ranking rule](../../../../../../../src/search/_root/_ranking.rs) breaks ties by comparing the stored Q values directly. Exact ties favor the earlier edge. At zero scale only the edge order breaks a count tie. Every recorded scale was positive.

For each root, let A be the Original action and B the Fixed action. The first swap uses Fixed counts with Original Q and scale. The second uses Original counts with Fixed Q and scale. For A different from B, the two answers define the following classes.

- **Visits** gives B then A.
- **Q** gives A then B.
- **Joint** gives A twice. Both inputs must change to reproduce B.
- **Either** gives B twice.
- **Third** means at least one swap picks an action outside the pair. This class takes precedence.

Masked counts roots where A and B agree but at least one swap changes the action. These roots fall outside Changed. Each row pools the two panels, eight blocks per panel, and 32 clusters per block.

| Task, View, Width | Roots | Changed | Visits | Q | Joint | Either | Third | Masked |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cart Position 2 | 512 | 39 | 39 | 0 | 0 | 0 | 0 | 0 |
| Cart Position 4 | 512 | 85 | 71 | 2 | 12 | 0 | 0 | 1 |
| Cart History 2 | 512 | 51 | 51 | 0 | 0 | 0 | 0 | 0 |
| Cart History 4 | 512 | 179 | 108 | 0 | 71 | 0 | 0 | 2 |
| Cart Full 2 | 512 | 51 | 51 | 0 | 0 | 0 | 0 | 0 |
| Cart Full 4 | 512 | 165 | 136 | 0 | 29 | 0 | 0 | 0 |
| Pendulum Position 2 | 512 | 39 | 24 | 0 | 4 | 0 | 11 | 55 |
| Pendulum Position 4 | 512 | 98 | 62 | 16 | 3 | 0 | 17 | 102 |
| Pendulum History 2 | 512 | 23 | 14 | 0 | 5 | 0 | 4 | 41 |
| Pendulum History 4 | 512 | 145 | 117 | 4 | 6 | 0 | 18 | 79 |
| Pendulum Full 2 | 512 | 19 | 14 | 0 | 0 | 0 | 5 | 37 |
| Pendulum Full 4 | 512 | 131 | 98 | 8 | 2 | 0 | 23 | 77 |
| Total | 6144 | 1025 | 785 | 30 | 132 | 0 | 78 | 394 |

The 30 Q cases all kept the same count vector. Among the 785 Visits cases, 677 kept the same total number of visits while redistributing them across actions. All 78 Third cases occurred on Pendulum, which has three actions. The count swap reproduced B in 63 cases and the Q swap in three. Neither swap reproduced B in the remaining twelve. The swaps isolate the final choice given the two sets of statistics. Visit allocation and Q estimates influence each other during search.

## First Difference in Deployment

Each frozen policy uses a table of cluster actions. On the same reset, both deployments follow the same decisions until they encounter a cluster where the tables disagree. The earliest arrival at any such cluster identifies the first different action. We can recover that decision from the first arrival at each cluster without storing every visit. A start can encounter many changed clusters or none.

Each start represents one paired episode. At Reset counts differences on decision one. None means the policies never disagreed along the path. Lower Gap counts pairs where the Fixed action had a smaller gap to the best action on the learned graph at that first cluster. Parentheses count real return losses within this subset. Δ is the undiscounted return of Fixed minus Original. A dash marks an inapplicable field.

| Task | First Difference | Starts | At Reset | Median Step | Wins | Same | Losses | Lower Gap (Losses) | Mean Δ | Worst Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cart | None | 901 | 0 | - | 0 | 901 | 0 | - | +0.00 | +0.00 |
| Cart | Visits | 1585 | 214 | 10 | 1033 | 339 | 213 | 1436 (169) | +15.32 | -41.00 |
| Cart | Q | 24 | 11 | 3 | 7 | 0 | 17 | 24 (17) | -2.42 | -15.00 |
| Cart | Joint | 562 | 201 | 3 | 478 | 6 | 78 | 353 (55) | +21.57 | -38.00 |
| Pendulum | None | 628 | 0 | - | 0 | 628 | 0 | - | +0.00 | +0.00 |
| Pendulum | Visits | 1650 | 456 | 9 | 811 | 0 | 839 | 1026 (498) | +2.05 | -1526.20 |
| Pendulum | Q | 118 | 22 | 10 | 45 | 0 | 73 | 49 (30) | -61.21 | -766.72 |
| Pendulum | Joint | 127 | 25 | 12 | 71 | 0 | 56 | 52 (21) | +11.15 | -847.37 |
| Pendulum | Third | 549 | 87 | 11 | 279 | 1 | 269 | 344 (144) | +1.17 | -552.10 |

Of 6,144 paired starts, 1,529 never encountered a difference and 346 encountered one but tied on return. Even when the first action change reduced the gap on the learned graph, 241 of 1,813 CartPole starts and 693 of 1,471 Pendulum starts lost return. The graph merges observations and uses discounted values. The episode totals include all later decisions. The count and Q swaps evaluate only the readout. A [separate replay](fork/README.md) crosses the first different action with both continuation policies in the real environments. Views and widths reuse the same starts, and many starts share a learned policy.

## Largest Loss in Each View

The Actions column lists Original, the count swap, the Q swap, and Fixed in order. Block, Start, and Root use zero-based indices. Step starts at one.

| Task and View | Panel | Width | Block | Start | Step | Root | Class | Actions | Original | Fixed | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cart Position | Holdout | 4 | 7 | 31 | 19 | 9 | Visits | 0/1/0/1 | 65.00 | 24.00 | -41.00 |
| Cart History | Holdout | 2 | 1 | 10 | 38 | 5 | Visits | 0/1/0/1 | 80.00 | 41.00 | -39.00 |
| Cart Full | Holdout | 2 | 0 | 19 | 26 | 26 | Visits | 0/1/0/1 | 66.00 | 33.00 | -33.00 |
| Pendulum Position | Holdout | 4 | 7 | 21 | 1 | 22 | Visits | 2/1/2/1 | -191.28 | -1244.59 | -1053.30 |
| Pendulum History | Holdout | 4 | 0 | 19 | 1 | 30 | Visits | 1/2/1/2 | -9.13 | -1535.33 | -1526.20 |
| Pendulum Full | Holdout | 4 | 4 | 24 | 1 | 25 | Visits | 0/2/0/2 | -1.15 | -1341.08 | -1339.93 |

For Pendulum History at width four, Holdout block 0, root 30, the counts for actions 0, 1, and 2 changed from `11 11 10` to `10 11 11`. Action 2 had the highest Q in both searches. It could win the tie only in Fixed. The learned gap fell from 1.0782 to zero. Five starts reached this cluster on the first decision. Starts 2, 19, 22, 24, and 25 changed by +5.48, −1,526.20, −168.23, −1,517.53, and −224.28 respectively. One cluster and the same first action change cover both a gain and the largest observed loss.

## Reproduce

The [archive](../../../../../measurements/index.md#representation-aggregation) combines four CSV files from the [Rust exporter](../readout.rs) under one header with panel and version columns. Each row records one cluster. The feature index identifies the first training observation assigned to that cluster. The 32 entries in `first` record arrival steps for the 32 starts, using zero for an unreachable cluster.

The [review script](review.py) checks the archive digest and reuses the [packet verifier](../review.py) for the published returns and gaps. Both the Rust and Python reconstructions matched all 18,432 native decisions including serial controls. The script checks serial equality, cluster anchors, action order, counts, ties, resets, and first arrivals against the available evidence. Both deployments must agree on the first difference and on all recorded arrivals through that point. With no difference they must agree on episode length and return.

Run these commands from the repository root to verify the tables and export every paired start. Rows without a difference use step zero and leave the root details blank.

```sh
d=crates/bench/compare/representation/aggregation/packets/readout
python3 -BS "$d/review.py" --readme
python3 -BS "$d/review.py" --pairs > first.csv
```

For a fresh run, start from two clean disposable copies of the current sources in sibling directories named `original` and `fixed`. From their parent directory, reverse the [planner patch](../planner.patch) only in Original. Use separate build directories and a fresh output directory because the files share names with the parent study.

```sh
set -e
d=crates/bench/compare/representation/aggregation/packets
out=$(mktemp -d)
(cd original && patch -R -p1 < "$d/planner.patch")
for version in original fixed
do
    (
        cd "$version"
        export CARGO_TARGET_DIR="$out/build-$version"
        cargo run --locked --release -p arbolearn --example aggregation -- --packet-readout \
            > "$out/$version-confirmation.csv"
        cargo run --locked --release -p arbolearn --example aggregation -- --packet-readout-repeat \
            > "$out/$version-holdout.csv"
    )
done
python3 -BS "fixed/$d/readout/review.py" --raw "$out" --readme
```
