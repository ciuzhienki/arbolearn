# Sustained Target Periods across Three Tasks

Double DQN on CliffWalking reached the goal from reset on **13 of 48 seeds** with a copy every seven updates and **25 of 48** with a copy every fourteen. The longer period improved the average return across all starts in 40 pairs, tied in one and lost in seven. On slippery FrozenLake and inventory, the endpoint differences were small relative to their uncertainty. These results give no reason to change a shared default.

## What Was Held Fixed

The [single-copy experiment](../README.md) follows a skipped copy for one interval and discards the branch. In this [protocol](protocol.md) every second copy is skipped throughout training. Each [fit](collect.py) uses the same initialization and batches as its paired control. All 576 CPU fits use 1,024 updates of 128 rows. The two periods entail 146 and 73 target copies. Update counts are fixed. Timing and peak memory are outside the comparison.

The archived records include two independent panels of 24 seeds for each task and estimator. For all 288 pairs, initial predictions and the first seven loss values agreed. Skipping only step 7 reproduced the longer schedule's step 14 result in each pair. The [reviewer](review.py) reconstructs all transition laws, solves for optimal Q values, and evaluates the greedy policy from each live state over 256 steps at discount 0.95. It checks every retained Q table, its legal order, and the original Rust scores. Each 48-seed estimate below combines the two panels. Standard errors use paired seed differences.

## Return after 1,024 Updates

Each change is period 7 minus period 14. Positive changes favor period 7. Each task uses its own reward scale. The last column averages the four shared copy times 252, 504, 756 and 1,008 within a seed before comparing seeds.

| Task | Estimator | First Panel | Second Panel | Combined Change ± SE | Shared Times ± SE |
|---|---|---:|---:|---:|---:|
| CliffWalking | DQN | −0.444 | −1.065 | −0.754 ± 0.477 | −1.427 ± 0.303 |
| CliffWalking | Double DQN | −1.541 | −2.881 | −2.211 ± 0.335 | −2.138 ± 0.324 |
| Slippery lake | DQN | −0.00068 | −0.00065 | −0.00066 ± 0.00136 | +0.00114 ± 0.00144 |
| Slippery lake | Double DQN | +0.00066 | +0.00044 | +0.00055 ± 0.00204 | +0.00975 ± 0.00183 |
| Inventory | DQN | +0.194 | −0.020 | +0.087 ± 0.063 | −0.081 ± 0.050 |
| Inventory | Double DQN | +0.106 | −0.057 | +0.025 ± 0.076 | −0.046 ± 0.044 |

The [full table](../../../../../measurements/samples.md) (`summary.tsv`) includes reset returns and losses for every comparison. Both inventory endpoints changed sign across panels. On the lake, Double DQN showed a larger early advantage for period 7 than the endpoint alone suggests.

For Double DQN on the cliff, the reset success gap was −25 percentage points on each panel at the endpoint, yet only −0.52 points across shared copy times. Over the other 36 starts the changes were −18.17 and −16.04 points respectively. Looking only at reset or only at the last checkpoint can give a different picture. The earlier positive 3.44-point reset effect of keeping one copy was conditional on a period-7 history. Repeating the omission changes that history.

## Why a Lower Error Can Give a Worse Policy

This diagnostic follows the primary comparison. For each state, take the mean prediction error across its four actions. Subtract that offset from each action's error to get the centered error. The mean squared error equals the squared offset plus the mean squared centered error. Only the latter can change action ordering. We also measure the true value gap between the optimal action and the selected action, assuming optimal play thereafter.

| Final Double DQN on CliffWalking | Period 7 | Period 14 |
|---|---:|---:|
| Mean Q RMSE across fits | 0.7354 | 1.2914 |
| Mean squared offset | 0.3912 | 1.5675 |
| Mean squared centered error | 0.2101 | 0.2076 |
| Mean true value gap | 0.1202 | 0.0492 |
| Mean count of suboptimal choices out of 37 | 4.85 | 2.10 |

Period 7 had lower Q RMSE on 43 seeds. Of those, 35 also had worse mean return and 15 lost reset success. For seed 2877002 the period-14 policy is optimal at every start. Period 7 has lower RMSE and five suboptimal choices, including a path from reset that never reaches the goal. A [regression check](../test_review.py) preserves this case. Most of the difference in mean squared error comes from state offsets. The similar centered errors still leave different greedy policies.

## Reproduce

Use the [parent worker build](../README.md#reproduce). Repeating collection on x86-64 with four workers instead of five reproduced the complete archive byte for byte, including the SHA-256 digest of each raw run. The archive retains the initial, step 14, four shared checkpoints and final Q tables, plus the first skipped step-7 branch. Recollection is required to verify the digests of the full output.

```sh
set -o pipefail
d=crates/bench/compare/training/quality/refresh/periods
python3 -BS "$d/review.py" | diff -u "$d/summary.tsv" -
out=$(mktemp -d)
python3 -BS "$d/collect.py" crates/burn/target/release/examples/q_control "$out/runs.xz" --jobs 4
cmp <(xz -dc "$d/runs.jsonl.xz") <(xz -dc "$out/runs.xz")
```
