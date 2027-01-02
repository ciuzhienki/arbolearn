# Calibrating Search Spending by Budget

A threshold chosen on the [exploratory histories](../README.md) improved the 37-start mean on two fresh panels. **The reset result moved in the opposite direction.** Thirteen rare paired failures accounted for more than the entire decrease in average reset return.

## What Changed

Every run has 1,184 setup draws before search. Count deviations from the modal outcome for each state and primitive. At 96 online calls per state, use Whole at 18 or fewer disagreements. At 768 calls, require zero disagreements. Otherwise use Adaptive. Whole spends all calls on search and vetoes a command if any first execution fell. Adaptive pays for additional probes within the same cap. The [choice](spending.py) sees only the cap and calibration count. The previous threshold was 37 for both caps.

The [protocol](protocol.md) keeps three menus, seven laws, two caps, 12 search seeds, and eight demonstrations per source history. We included identical menus and empty libraries. Each of the 192 histories contributes one average to the primary analysis. The two panels scored +0.455 and +0.463 relative to always using Adaptive. The pooled change of +0.459 had an approximate 95% interval of [0.416, 0.502], meeting both requirements. This test uses exact 64-step expected returns.

| Calls | Mean Return Change | Reset Change | Goal Change in Points | Any Fall Change in Points | Wins / Ties / Losses |
|---|---:|---:|---:|---:|---:|
| 96 | +0.883 ± 0.043 | −1.259 ± 0.677 | +1.411 | −0.097 | 9,385 / 35,861 / 3,138 |
| 768 | +0.034 ± 0.006 | 0 | +0.058 | 0 | 795 / 47,206 / 383 |
| Both | +0.459 ± 0.022 | −0.629 ± 0.338 | +0.734 | −0.049 | 10,180 / 83,067 / 3,521 |

Each row compares the revised rule to Adaptive. The ± values are paired standard errors across histories. The rules chose the same search procedure in 78.61% of pairs. The [results](../../../../../../../../../crates/bench/measurements/samples.md) (`summary.tsv`) label this share `same_rule`. A different procedure can still yield the same policy or return. Against the previous rule the mean gain was +0.076 ± 0.042, with 0.256 percentage points lower completion. That comparison was secondary.

## The Reset Failure

At 99% intended motion and 96 calls, the change averaged +3.295 ± 0.231 across starts and −8.756 ± 4.735 at reset. The full search made one complete visit to each primitive at reset in 13 adverse cases. A rare slip on the rightward attempt hid the fall. Whole then chose right. After falling the policy returns to the same decision, so the penalty can repeat. The calibration data already contained seven or eight falls from eight attempts at this action.

The 13 pairs involved only five distinct combinations of history and search offset. See the [diagnostic replay](../../../../../../../../../crates/bench/measurements/index.md#general-transfer-shift) and [fresh evaluation](tail/README.md) of a local trigger. This is one reason to retain separate reset and uniform-start scores.

## Reproduce

Each of four `panel-*.csv.xz` archives holds 48 histories. On a separate x86-64 CPU the 228,192 decompressed lines matched the AArch64 collection byte for byte. The [analysis](review.py) evaluates both thresholds on the same paired searches. The [forward verifier](../../README.md) covers all stored scores.

Run from the repository root with `binary` set as in the [collection instructions](../../README.md).

```sh
set -e -o pipefail
d=docs/performance/generalization/transfer-budget/slippery/adaptive/shift/refit/confirm
(cd "$d" && sha256sum -c protocol.sha256 records.sha256)
python3 -BS "$d/test_review.py"
python3 -BS "$d/review.py" | diff -u "$d/summary.tsv" -
out=$(mktemp -d)
bash "$d/sample.sh" "$binary" "$out/panels"
for file in "$out"/panels/*.csv.xz; do
  cmp <(xz -dc "$file") <(xz -dc "$d/${file##*/}")
done
```
