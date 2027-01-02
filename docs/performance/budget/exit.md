# Checking a Search Decision at the First Change of State

**Keep the default unchanged.** The check improved the slippery cliff on both new panels, hurt FrozenLake on both, and left every Contracts policy unchanged at a fixed budget. Reserving visits for the check cut median deployment time by 15% to 22%. Only the cliff met the quality requirements in the [protocol](exit-protocol.md).

## Where the Gain Came From

Each row covers 256 paired fits. L is search alone. X compares L with the highest prior action using the first exit calculation below. J uses a single ordinary update instead. The suffix `r` marks the reduced budget. This left 110 visits on both grids and 106 on Contracts. Values are mean differences in true return from reset. The two main comparisons include paired standard errors.

| Task | Panel | X128 − L128 | X128 − J128 | `Lr` − L128 | `Xr` − `Lr` | `Xr` − L128 |
|---|---:|---:|---:|---:|---:|---:|
| FrozenLake | 9020 | −0.000361 ± 0.000172 | −0.000145 | −0.000082 | −0.000377 | −0.000459 ± 0.000293 |
| FrozenLake | 9021 | −0.000135 ± 0.000151 | −0.000038 | +0.000322 | −0.000160 | +0.000162 ± 0.000299 |
| Slippery cliff | 9020 | +0.007385 ± 0.000316 | +0.000088 | +0.000005 | +0.007247 | +0.007253 ± 0.000341 |
| Slippery cliff | 9021 | +0.007329 ± 0.000298 | −0.000021 | +0.000304 | +0.006928 | +0.007232 ± 0.000349 |
| Contracts | 9020 | 0 | +0.046677 | −0.008889 | 0 | −0.008889 ± 0.004899 |
| Contracts | 9021 | 0 | +0.039111 | +0.000429 | 0 | +0.000429 ± 0.006017 |

- **Cliff.** X128 beat L128 on 477 fits and lost on 18. Losses relative to eight visits fell from 283 to 76. The ordinary update already gained 0.007298 and 0.007351 over L128. Even the original critic gained 0.006975 and 0.007181 when used to compare the two choices. Repeating self transitions added little. On seed 9020230 even the 511-step fitted continuation favored all three switches. Together they lost 0.005614 on the true task.
- **Lake.** X128 won 18 times and lost 39. Each panel mean stayed negative after any one omission. On panel 9021 the mean shortfall below eight visits grew from 0.000256 to 0.000295. Cutting visits alone improved this panel enough to hide the loss from the check. On seed 9021029, X128 and J128 differed only at state 9. Changing action 1 to 2 cost 0.016943.
- **Contracts.** X and the 511-step comparison always kept L. X128 beat J128 on 25 fits and lost on seven. The reduced budget alone cost 1.018145 on seed 9021214. Both the reduced search and the prior picked contract 1, leaving no way for the check to restore contract 3.

## What the Check Can Correct

At each possible successor, follow the original L until the state changes. The critic supplies the value at that first exit. Both proposed actions use the same continuation.

Let w be the expected discounted weight of returning immediately to the same state under L. Let b include all immediate rewards and the critic's discounted value on transitions to other states. The ordinary one-step continuation is J = b + wC. The first exit continuation X solves X = b + wX. This gives

```text
X = b / (1 − w)
X − J = w (J − C) / (1 − w)
```

The correction pushes J farther in the direction of its change from the critic C. With w = 0 there is no correction. With a permanent self transition and discount 0.9 it replaces the critic with ten times the fitted reward. On Contracts, this recovers the fitted value of accepting a contract in a single update. Errors in the fitted payment remain.

For a more general row, let V be the infinite discounted value of L **in the fitted model**. Suppose the largest absolute error of C relative to V is e. Subtracting the two first exit equations cancels the immediate rewards. The total discounted weight that can lead to a different live state is at most γ − w, so

```text
|X − V| ≤ (γ − w) e / (1 − w) ≤ γe.
```

The bound concerns a single evaluation with a fixed policy. It cannot guarantee a better ranking of two actions. The [tests](../../../crates/bench/compare/budget/exit/tests.rs) include an overvalued exit and five historical failures. They replay the archived moves so future planners can avoid those choices.

## Cost of Deployment

The [quality records](../../../crates/bench/measurements/index.md#budget-exit) cover 3,276,800 observations and 25,088 decision states per search budget. At 128 visits the prior and L disagreed at 4,281 decisions. The check queried 12,448 distinct live successors across fits, including 5,845 with a self transition. The largest absolute error in the first exit identity was below 1.78e-15.

With the reservation, X used 2,624,809 recurrent search rows and 41,450 additional row visits covering 123,262 outcome slots. Charging one unit per recurrent row or additional slot gives 9.87% less work than the 3,048,922 actual recurrent rows of L128. All 1,536 fits saved work under this convention. The separate scan of 106,496 legal rows and their priors is included in the timings.

The [timing records](../../../crates/bench/measurements/index.md#budget-exit) give one run per arm and fit with rotating order. The table reports median / 95th percentile microseconds for the complete policy. The release build used Rust 1.100.1 on AArch64, [HW1](../../../crates/bench/measurements/hardware.md), pinned to logical CPU 2. Quality, timing, and replay ran separately with no other project workload on the host. All timed decisions and work counts matched the quality run.

| Task | Panel | L128 | X128 | `Lr` | `Xr` |
|---|---:|---:|---:|---:|---:|
| FrozenLake | 9020 | 1202.25 / 1237.01 | 1203.59 / 1238.61 | 1018.75 / 1053.16 | 1019.39 / 1050.01 |
| FrozenLake | 9021 | 1198.25 / 1233.13 | 1199.75 / 1231.77 | 1017.37 / 1043.77 | 1016.66 / 1044.72 |
| Slippery cliff | 9020 | 4567.82 / 4638.82 | 4572.66 / 4642.02 | 3831.50 / 3874.02 | 3834.48 / 3891.70 |
| Slippery cliff | 9021 | 4569.08 / 4634.02 | 4570.24 / 4633.66 | 3833.52 / 3888.90 | 3834.42 / 3880.34 |
| Contracts | 9020 | 100.04 / 109.28 | 100.50 / 110.20 | 78.40 / 83.88 | 78.32 / 85.56 |
| Contracts | 9021 | 100.12 / 105.96 | 100.48 / 109.88 | 78.36 / 83.40 | 78.32 / 84.64 |

## Reproduce the Comparison

Run the [Rust experiment](exit-protocol.md#reproduce) for new measurements, or summarize the archived results with the [optional checker](../../../crates/bench/compare/budget/exit.py).

```sh
python3 -B -S -m unittest discover -s crates/bench/compare/budget -p test_exit.py
data=docs/performance/budget/data
python3 -B -S crates/bench/compare/budget/exit.py "$data/exit-cases.csv" "$data/exit-costs.csv" > exit-summary.csv
```

The summary includes every policy's return and downside, action changes, paired effects, extreme seeds, and means after single omissions. The [timing path](../../../crates/bench/compare/budget/exit/records.rs) excludes common fitting, scoring, and diagnostic policies.
