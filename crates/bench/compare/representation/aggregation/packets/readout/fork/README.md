# First Action and Later Decisions

In the [learned packet study](../../README.md), the largest loss was 1,526.20 points on Pendulum. Switching only the first different action from Original to Fixed lost 0.46 points. Keeping the Original action there and switching to Fixed afterward lost 1,519.44. Across 6,144 comparisons the later policy often mattered more, though the effect of either change could depend strongly on the other.

## Four Paths from One State

This post hoc analysis uses the [archived recommendations](../README.md). Each policy is a frozen table of cluster actions. The [Rust replay](../../readout.rs) reconstructs the clusters from the same training data. It checks the first training index of every cluster and the support of both actions. At the first disagreement, [EpisodeStart::cross](../../../../../../../../src/rl/_evaluation/_cross.rs) clones the environment. All four paths preserve the shared rewards, observation history, and time limit. The later policy uses the cluster reached on each real step. Neither policy plans again during the episode.

We record four undiscounted returns.

- **Original (A)** uses the original table throughout.
- **Once (B)** takes the Fixed action at the first disagreement and resumes Original.
- **Later Only (C)** takes the Original action there and follows Fixed afterward.
- **Fixed (D)** uses the revised table throughout.

Switching the first action changes return by `B − A` under the Original continuation and `D − C` under the Fixed continuation. First averages these two changes. Later averages `C − A` and `D − B`, the changes from switching the continuation after each possible action. First plus Later equals `Δ = D − A` before rounding.

The interaction `(D − C) − (B − A)` measures how much the first action's effect changes with the continuation. The symmetric decomposition splits this interaction equally. This is an attribution convention. The first action can change which states the later policy visits, so the two contributions need not represent independent mechanisms.

## Sensitivity across Panels

Each row covers 768 paired starts across three observation views and eight training blocks. The Forks column counts the starts where the policies actually disagreed. When they agreed throughout, all four returns matched. These 1,529 comparisons contribute zeros to the means below.

First Size and Later Size take absolute values of the two changes **before** averaging. Size Difference subtracts First Size from Later Size. Interaction Size averages the absolute interaction. Standard errors use the eight block means. Views and widths reuse the same starts. Comparisons within a block share training data.

| Task, Panel, Width | Forks | First | Later | Δ ± SE | First Size | Later Size | Size Difference ± SE | Interaction Size |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cart Confirmation 2 | 313 | +0.72 | +0.94 | +1.661 ± 1.249 | 1.56 | 2.58 | +1.014 ± 0.362 | 2.50 |
| Cart Confirmation 4 | 680 | +0.95 | +16.03 | +16.978 ± 6.058 | 6.32 | 18.30 | +11.984 ± 4.620 | 11.02 |
| Cart Holdout 2 | 461 | +0.99 | +3.43 | +4.423 ± 2.620 | 2.68 | 5.31 | +2.629 ± 1.254 | 4.38 |
| Cart Holdout 4 | 717 | +2.49 | +21.76 | +24.251 ± 3.798 | 8.55 | 23.35 | +14.799 ± 2.229 | 15.40 |
| Pendulum Confirmation 2 | 504 | -5.51 | -18.69 | -24.205 ± 14.935 | 32.07 | 54.75 | +22.675 ± 8.379 | 42.88 |
| Pendulum Confirmation 4 | 755 | -4.38 | -3.03 | -7.416 ± 20.626 | 49.30 | 127.81 | +78.509 ± 15.078 | 69.51 |
| Pendulum Holdout 2 | 464 | +1.69 | +0.97 | +2.657 ± 10.898 | 34.06 | 50.52 | +16.463 ± 4.857 | 44.66 |
| Pendulum Holdout 4 | 721 | +7.53 | +19.11 | +26.642 ± 28.406 | 58.20 | 201.26 | +143.068 ± 23.022 | 90.66 |

Later Size exceeded First Size in all eight rows. On Pendulum at width four the mean total change even switched sign between panels. A large sensitivity alone gives no direction for a policy improvement.

## Losses Despite a Smaller Model Gap

Lower counts starts where Fixed reduced the gap to the best action on the learned graph at the first disagreement. Lost counts the subset that also lost real return. All other columns describe **only these losses**. Selecting on the observed outcome limits these comparisons to diagnosis.

F Down counts losses where switching the first action hurt under both continuations. L Down counts losses where switching the later policy hurt after both first actions. Both counts their overlap. F Up requires two strict gains from switching the first action. F Flip and L Flip count opposite signs in the two comparisons of that change. A zero counts toward neither sign.

| Task, Panel, Width | Lower | Lost | First | Later | F Down | L Down | Both | F Up | F Flip | L Flip |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cart Confirmation 2 | 296 | 41 | -3.18 | -13.21 | 20 | 24 | 6 | 0 | 14 | 0 |
| Cart Confirmation 4 | 441 | 58 | -4.05 | -9.17 | 33 | 42 | 24 | 0 | 22 | 6 |
| Cart Holdout 2 | 438 | 77 | -0.55 | -7.18 | 34 | 47 | 14 | 0 | 30 | 2 |
| Cart Holdout 4 | 638 | 65 | -4.34 | -5.77 | 18 | 36 | 12 | 2 | 40 | 22 |
| Pendulum Confirmation 2 | 302 | 144 | -27.08 | -85.74 | 61 | 89 | 35 | 17 | 66 | 41 |
| Pendulum Confirmation 4 | 549 | 272 | -26.04 | -113.34 | 110 | 213 | 75 | 54 | 108 | 41 |
| Pendulum Holdout 2 | 177 | 59 | -65.81 | -39.16 | 32 | 23 | 12 | 2 | 25 | 26 |
| Pendulum Holdout 4 | 443 | 218 | -14.86 | -204.11 | 58 | 180 | 40 | 61 | 99 | 34 |

Of 3,284 comparisons with a lower model gap, 934 lost return. In those losses the later policy hurt after either first action 654 times. The first action hurt under either continuation 366 times. The counts overlap on 218 starts. The first action helped under both continuations 136 times and switched sign on 404 starts. In Pendulum Holdout at width two, the mean loss assigned to the first action exceeded that assigned to later decisions. The reverse held in the other seven groups.

## The Cluster with the Largest Loss

These are all seven starts where the first disagreement occurred at root 30 in Pendulum History, Holdout block 0, width four. Original chose action 1 and Fixed chose action 2. Step starts at one. The Changes column counts subsequent disagreements on the Later Only and Fixed paths, respectively. It excludes the fork itself.

| Start | Step | Original | Once | Later Only | Fixed | First | Later | Δ | Interaction | Changes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 1 | -1371.06 | -1356.18 | -1410.51 | -1365.58 | +29.91 | -24.43 | +5.48 | +30.05 | 66/65 |
| 7 | 2 | -1363.69 | -1369.27 | -1403.35 | -1443.07 | -22.65 | -56.73 | -79.37 | -34.13 | 71/66 |
| 13 | 2 | -1395.64 | -1366.27 | -1539.79 | -1507.21 | +30.97 | -142.54 | -111.57 | +3.21 | 58/60 |
| 19 | 1 | -9.13 | -9.59 | -1528.56 | -1535.33 | -3.61 | -1522.59 | -1526.20 | -6.31 | 64/63 |
| 22 | 1 | -1333.90 | -1297.23 | -1525.97 | -1502.14 | +30.25 | -198.49 | -168.23 | -12.84 | 61/72 |
| 24 | 1 | -9.57 | -9.87 | -1545.17 | -1527.10 | +8.89 | -1526.42 | -1517.53 | +18.37 | 59/67 |
| 25 | 1 | -1314.31 | -8.81 | -1521.51 | -1538.59 | +644.21 | -868.49 | -224.28 | -1322.59 | 60/58 |

At start 19, changing the first action cost 0.46 points with the Original continuation and 6.77 with Fixed. The later change cost over 1,500 after either action. At start 25 the first action gained 1,305.50 points with the Original continuation and lost 17.08 with Fixed. The interaction reached −1,322.59. A single averaged effect would hide that reversal.

A [state comparison](states/README.md) checks how often distinct starts in the same cluster prefer opposite actions under both continuations and whether velocity helps predict those preferences on a separate panel.

## Reproduce

The [review script](review.py) checks the [archive](../../../../../../measurements/index.md#representation-aggregation) against its digest and replays the [root checks](../review.py). It matches all Original and Fixed returns exactly, along with the first differing step, cluster, and both actions. It checks the [observation fields](../../../../observation.rs), episode lengths, and later disagreement counts. With no later disagreements, switching the continuation must leave the return unchanged.

Run these commands from the repository root to verify the tables and export every paired observation and contrast.

```sh
d=crates/bench/compare/representation/aggregation/packets/readout
python3 -BS "$d/fork/review.py" --readme
python3 -BS "$d/fork/review.py" --pairs > contrasts.csv
```

For a fresh replay, stream the [checked action pairs](../policies.py) to a single build of the current sources. The final command compares its output byte for byte with the saved evidence.

```sh
set -e
d=crates/bench/compare/representation/aggregation/packets/readout
out=$(mktemp -d)
python3 -BS "$d/policies.py" |
    cargo run --locked --release -p arbolearn --example aggregation -- --packet-fork > "$out/forks.csv"
python3 -BS "$d/fork/review.py" --raw "$out/forks.csv" --readme
```
