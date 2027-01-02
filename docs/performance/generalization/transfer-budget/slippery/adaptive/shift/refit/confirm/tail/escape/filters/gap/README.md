# Variation at the Calibration Threshold

Variation lost return to Guard on 144 of 96,768 matched policies across seven new levels of noise. The first panel had 96 losses and the second had 48. The [previous zero count](../README.md) covered no calibration near the threshold. Here 19 calibrations produced 197 disagreements and 11 produced 198, the first count that enables Escape.

## How Often Did Variation Activate?

The [protocol](protocol.md) keeps the same 1,184 setup calls and both online budgets. Each panel has 96 histories. The table counts each calibration once, even though 12 offsets, two caps, and three menus share it. The last two columns compare Variation with Guard over both panels.

| Intended Motion | Enabled in Panel 2000 | Enabled in Panel 2200 | Pooled Rate | Wins | Losses |
|---|---:|---:|---:|---:|---:|
| 88% | 0 | 0 | 0% | 0 | 0 |
| 86% | 1 | 0 | 0.5% | 6 | 0 |
| 85% | 2 | 4 | 3.1% | 42 | 0 |
| 84% | 14 | 20 | 17.7% | 159 | 9 |
| 83% | 49 | 40 | 46.4% | 407 | 38 |
| 82% | 76 | 74 | 78.1% | 588 | 56 |
| 80% | 96 | 96 | 100% | 694 | 41 |

Variation enabled Escape on 472 of 1,344 calibrations. Only 2,040 policies changed. The [full table](../../../../../../../../../../../../../crates/bench/measurements/samples.md) (`summary.tsv`) separates the activation rate from actual changes and reports each panel and cap.

## Returns and Repeated Steps at Reset

| Rule | Wins vs. Guard | Losses vs. Guard | Mean Return Change | Reset Return Change | Stay at Reset | Fall Rate |
|---|---:|---:|---:|---:|---:|---:|
| Guard | 0 | 0 | 0 | 0 | 7.96% | 4.00% |
| Escape | 5,594 | 698 | +3.017 ± 0.200 | +28.465 ± 1.622 | 2.22% | 3.52% |
| Fall | 2,985 | 0 | +1.594 ± 0.182 | +15.590 ± 1.624 | 4.90% | 3.74% |
| Variation | 1,896 | 144 | +1.203 ± 0.108 | +11.194 ± 0.904 | 6.01% | 3.82% |

Changes use Guard as the reference. Each ± gives one paired standard error over 192 history means. Mean return, completion, and fall probability use all 37 starts. Completion rounded to 13.44% for every rule. Staying at reset means never leaving state 36 during 64 steps, including falls that return the agent there. No expected reset return fell below −1,000. The worst was −697.60, so this severe outcome count did not distinguish the rules.

Fall gave up 2,609 of Escape's wins and avoided all 698 losses. Variation gave up 3,698 wins and avoided 554 losses. For the 4,252 blocked substitutions, Variation averaged 393.05 less return from reset than Escape. The sample gives no safety guarantee for either restriction.

## Where the Losses Came From

A [post hoc check](changes.py) traced all 144 Variation losses to 21 histories and 25 history and offset pairs. All used 96 calls. Every loss changed only the reset action from left to up. All 698 Escape losses made that same switch. Fall blocked each one. Left cannot fall on the first step here. Up can slip right onto the cliff with probability `(1 - p) / 2`, where `p` is the intended motion probability.

Across the 144 Variation losses the chance of at least one fall over 64 steps from reset rose by 24.52 percentage points on average. The largest loss in mean return occurred in history 2043 at 82% intended motion, with the positive menu and offset 4. Mean return dropped from −62.99 to −146.20. Fall probability from reset rose from 4.69% to 93.02%.

An AArch64 replay of all 192 histories reproduced both compressed x86-64 panels byte for byte.

## Reproduce

The [collector](sample.py) checks the [original source manifest](../../collector.sha256) before and after collection. It copies the required workspace files into a temporary directory, changes only the `LAWS` line in its copy of `refit.rs`, and verifies the resulting digest before compiling. The [reviewer](review.py) reuses the frozen filters and treats all seven laws as stochastic. An [independent calculation](../../../../../../forward.rs) verified all 57,256 stored policies.

Run from the repository root in Bash. The output directory must be new and outside the source tree.

```sh
set -e -o pipefail
d=docs/performance/generalization/transfer-budget/slippery/adaptive/shift/refit/confirm/tail/escape/filters/gap
(cd "$d" && sha256sum -c protocol.sha256 && sha256sum -c records.sha256)
python3 -BS "$d/review.py" | diff -u "$d/summary.tsv" -
python3 -BS "$d/test_review.py"
python3 -BS "$d/changes.py"
work=$(mktemp -d)
python3 -BS "$d/sample.py" "$work/repeat" --jobs 4
for panel in "$work/repeat"/panel-*.csv.xz; do
  cmp <(xz -dc "$panel") <(xz -dc "$d/${panel##*/}")
done
```
