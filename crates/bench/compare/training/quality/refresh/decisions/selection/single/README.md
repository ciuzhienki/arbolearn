# One Network for an Averaged Policy

Across two new panels, we fit one network for each trajectory and spacing. **All 3,072 refitted networks matched their own nine-checkpoint teachers on every greedy choice**, covering 62,464 decisions in total. In the primary Huber comparison, simple weight averaging changed 417 actions out of 15,616 and improved mean return over the final model on all three tasks.

## Return after Compression

Each entry is the change from the final model at step 1,536. The primary tests use Huber, a target period of 28, and nine checkpoints 128 updates apart. Brackets give approximate simultaneous 95% intervals across nine contrasts. All nine lower bounds and both panel means were positive. Teacher and refitted returns coincide because their policies agreed in this sample. They are paired observations on the same fits.

| Task | Average Parameters | Average Q or Refitted Output Layer | Refitted Wins / Ties / Losses |
|---|---:|---:|---:|
| CliffWalking | +0.241 [0.089, 0.393] | +0.241 [0.089, 0.393] | 44 / 212 / 0 |
| FrozenLake | +0.02343 [0.01777, 0.02910] | +0.02063 [0.01488, 0.02638] | 174 / 24 / 58 |
| Inventory | +0.744 [0.594, 0.895] | +0.740 [0.590, 0.890] | 200 / 29 / 27 |

The [previous experiment](../README.md) first identified the benefit of averaging predictions. Here the gain remained when every snapshot was taken 24 steps after a target copy. With this alternative spacing of 140, the Huber teacher gained 0.242, 0.02029, and 0.744 respectively. This comparison also changes the first snapshot from step 512 to 416. Treat it as a sensitivity check.

## How Much of the State Space Is Needed?

The [worker](../../../../../../../../burn/bench/q_control/average.rs) averages nine parameter vectors from a single trajectory. It can then freeze the hidden layer and fit a small linear correction per output, using only teacher predictions where that action is legal. It uses no new simulator draws. Inference uses the existing single-precision CPU path. Ridge regression and computing teacher scores carry offline costs.

| Readout | Different Actions | Differences on Withheld Rows | Exact Policy Matches |
|---|---:|---:|---:|
| Final checkpoint | 14,507 | 4,829 | 199 |
| Average parameters | 2,230 | 728 | 1,790 |
| Refit on two thirds | 887 | 887 | 2,369 |
| Refit on all live rows | 0 | 0 | 3,072 |

The denominator is 62,464 state decisions, including 20,808 in the designated subset. The 3,072 policies come from 256 seeds, three tasks, two objectives, and two spacings. The spacings share the same 1,536 fits. With all rows, the largest absolute score discrepancy was 0.0000407. Withholding approximately a third of the rows from the correction changed 4.26% of actions on those rows. The underlying networks still trained on them.

These tasks have at most 37 live states, fewer than the 128 coefficients per output. Fitting all teacher labels is largely an interpolation test. With fixed, enumerable states, a cached table of actions would also avoid repeated evaluations. These results measure the quality of a single forward pass and give no deployment latency guarantee.

## Reproduce

The [protocol](protocol.md), [worker and analysis inputs](sources.sha256), [reviewer](review.py), and [seed commitment](commitment.sha256) were frozen locally before the two panels ran. The file list is selective. The [replay manifest](replay.sha256) adds two scoring dependencies and cross-host digests recorded after evaluation. On the development seed, the [comparison](verify.py) recovered all 18 shared predictions per task from the previous worker. The [first](../../../../../../../measurements/index.md#q-single) and [second](../../../../../../../measurements/index.md#q-single) archives retain every legal score required to reconstruct the teacher and evaluate the alternatives. Replaying all 1,536 fits on x86-64 reproduced the AArch64 archives byte for byte, including compression. The [table](../../../../../../../measurements/samples.md) (`summary.tsv`) reports errors, exact policy matches, regret, return, and gains over both references. Counts pool the indicated rows. The withheld rate averages per-seed fractions.

Run these checks from the repository root. To regenerate the predictions, build the test executable as in the [previous study](../README.md), then run the second block with `binary` set to its path.

```sh
set -e -o pipefail
d=crates/bench/compare/training/quality/refresh/decisions/selection/single
sha256sum -c "$d/sources.sha256" "$d/replay.sha256"
(cd "$d" && sha256sum -c protocol.sha256 commitment.sha256 records.sha256)
python3 -BS "$d/test_review.py"
python3 -BS "$d/review.py" | diff -u "$d/summary.tsv" -
```

```sh
python3 -BS "$d/verify.py" "$binary"
out=$(mktemp -d)
while read -r panel first initial n; do
  python3 -BS "$d/gather.py" "$binary" "$out/$panel.jsonl.xz" "$first" "$initial" "$n" --jobs 4
  cmp <(xz -dc "$out/$panel.jsonl.xz") <(xz -dc "$d/$panel.jsonl.xz")
done < "$d/seeds.tsv"
```
