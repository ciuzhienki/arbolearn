# Can a Last-Step Fallback Rescue Stability?

Using all nine reads when the stability window collapsed to one improved mean return against the unprotected rule on every task at both budgets. All six improvements also passed the severe-loss criterion. Both tuned fixed controls still beat the fallback in every cell. The protected rule failed the overall recommendation criterion. Use a fixed average for these tasks.

The table shows paired return changes from adding the fallback, corrected Student intervals for those changes, and separate comparisons to the fixed choice selected before blind collection. Severe counts use 1,024 blind trajectories per row. The risk test counts pairs of trajectories.

| Task | Updates | Change from Stability | Interval | Fixed Choice | Change from Fixed | Severe vs. Fixed |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| Cliff | 768 | 0.3440 | 0.2156 to 0.4725 | Last 7 | −0.0645 | 29 |
| Cliff | 1,536 | 0.1715 | 0.0844 to 0.2585 | Uniform | −0.0292 | 7 |
| Lake | 768 | 0.00711 | 0.00459 to 0.00964 | Last 5 | −0.00538 | 52 |
| Lake | 1,536 | 0.00802 | 0.00583 to 0.01021 | Uniform | −0.00278 | 12 |
| Inventory | 768 | 0.5659 | 0.4626 to 0.6693 | Uniform | −0.1433 | 63 |
| Inventory | 1,536 | 0.4259 | 0.3469 to 0.5050 | Uniform | −0.1313 | 55 |

The fallback triggered in 2,082 of 6,144 windows across correlated tasks and budgets. Against stability it won 1,441 times and lost 185 times. Its ten severe losses all occurred on short lake runs. Starting only from reset exposed 44 severe losses there. Against the selected fixed choice, 218 trajectories had severe losses across 212 pairs counted within cells. The protected rule kept the original window in 199 of these trajectories, including the largest loss of 11.022 on short cliff runs in panel B at offset 488. The other 19 used the full average.

Across 30 registered comparisons the protected rule gained in six, lost in 16, and left eight inconclusive. Thirteen met the risk limit. Six met both requirements. In four cells the selected fixed reference was uniform. In two others it matched the restricted selection. Counting each distinct reference once per cell leaves six gains, ten losses, and eight unresolved comparisons. The tests retain all 30 comparisons and the budgets share training histories. Uniform averaging beat it in four cells. The remaining two comparisons to uniform and all six comparisons to exchange were inconclusive. There is no demonstrated advantage from using the current fit's schedule over its partner's.

## What the Controls Tell Us

The [protocol](protocol.md) and [numerical conventions](notes.md) use new seeds on the same tasks as the [original study](../README.md). Only the comparison to unprotected stability isolates this fallback. A protected model always agrees with stability when it keeps multiple reads. It always agrees with uniform averaging when it falls back. The exchanged schedule transfers both reset and fallback decisions to the independent partner. The [conditional groups](../../../../measurements/samples.md) (`groups.tsv`) depend on the fitted models. Compare the unconditional rows for evidence of a gain.

The two [fixed selections](../../../../measurements/samples.md) (`selection.tsv`) use 96 development and 96 validation fits per task. The tolerance applies to the current maximum at each choice. No transitive grouping of near ties is assumed. Both searches chose the last seven reads for short cliff and the last five for short lake. On the remaining four cells, the full search selected uniform averaging. The restricted search chose the last seven reads for long lake and an exponential average with incoming weight 1/4 elsewhere.

Each [summary row](../../../../measurements/samples.md) (`summary.tsv`) compares 1,024 paired returns. The two seed panels each contribute 256 independent pairs. The correction counts all 30 tests even when two controls agree. The bootstrap uses the 167th draw from each end of 200,000. The `worst5` column averages the lowest 52 individual differences. The `start` columns are separate diagnostics from reset. The primary severe loss uses mean return across live starts and counts a pair if either partner crosses the task threshold. Eleven such pairs give an upper bound of 4.764%. Twelve raise it to 5.034%.

All [decisions](../../../../measurements/samples.md) (`gates.tsv`) condition on the selected references. The 5% error budgets for the mean and risk families are separate. The intervals for the mean are approximate. Rare unobserved losses can escape both the Student and bootstrap calculations. The single-comparison power calculation cannot establish the power of the full recommendation. An inconclusive row can also reflect very few opportunities for improvement against a strong control.

## Costs

The [ledger](../../../../measurements/samples.md) (`ledger.tsv`) includes 3,648 fits on 461,340,672 training rows and 5,603,328 optimizer updates. It counts 65,664 dense probes and 109,440 additional forward passes. The 14 online averages and a direct sum each require one evaluation per budget. The worker scores 226,176 policies including overlapping checkpoints and cached Q averages. It retains 138,624 sets of legal predictions. The fallback reuses predictions of a component model.

Collection used three single-threaded workers on the shared machine [HW4](../../../../measurements/hardware.md) with Rust 1.101.0 and Python 3.15.3. The four panels took 380.00 seconds elapsed, 1,066.35 aggregate worker CPU seconds, and 25.30 controller CPU seconds. These clocks cover worker startup through compression. They exclude compilation, control selection, and independent review.

The [per-method matrix](../../../../measurements/samples.md) (`metrics.tsv`) charges the same probes and transitions in a matched run. A deployed fallback needs nine dense probes, two double-precision parameter buffers, and the ordering of legal pairs. The stable rule alone needs one buffer. The payload columns exclude serialization headers, vector overhead, and transient copies. The `continuation_bytes` column gives the extra copy when training continues past an early checkpoint. A standalone fixed checkpoint can stop there. Each model uses one inference pass. Exchange controls also require the peer's training and nine probes. The `selection_rows` in the summary apply to one control and horizon. The same trajectories supply both searches and both horizons. These rows cannot be added across comparisons.

## Reproduce

The [seed commitment](commitment.sha256), [collector inputs](collector.sha256), and [analysis inputs](analysis.sha256) are local reproducibility checks. They cannot prove the order of events to an external observer. The independent policy evaluator reconstructed both calibration panels and confirmed the [choices](../../../../measurements/samples.md) (`picks.json`) before blind collection.

These synthetic checks run offline without any records.

```sh
g=crates/bench/compare/compute/stream/guard
python3 -BS "$g/test_review.py"
python3 -BS "$g/test_ledger.py"
```

The archive review checks both fixed choices. It recomputes schedules, parameter projections, and policy returns from recorded outputs without retraining the models.

```sh
set -euo pipefail
d=crates/bench/compare/compute/stream
g="$d/guard"
r="$d/records/guard"
python3 -BS "$g/review.py" --records "$r" | diff -u "$g/summary.tsv" -
python3 -BS "$g/ledger.py" --records "$r" | diff -u "$g/ledger.tsv" -
```

To train again, use a regular checkout and the Cargo cache for `crates/burn/Cargo.lock`. The export restores the measured description in a fresh copy. This uses no old experimental records.

```sh
set -euo pipefail
g=bench/compare/compute/stream/guard
mkdir -p archives/lab
out=$(mktemp -d "$PWD/archives/lab/guard.XXXXXXXX")
export CARGO_TARGET_DIR="$PWD/crates/burn/target" CARGO_INCREMENTAL=0
python3 -BS scripts/measurements.py sources --output "$out/source"
cd "$out/source"
python3 -BS "$g/prepare.py" "$out/build"
"$out/build/worker" stream::guard:: --test-threads=1
for panel in development validation; do
  python3 -BS "$g/train.py" "$out/build/worker" "$out/records" "$panel" --jobs 3
done
python3 -BS "$g/ledger.py" --calibration --records "$out/records" | diff -u "$g/picks.json" -
for panel in a b; do
  python3 -BS "$g/train.py" "$out/build/worker" "$out/records" "$panel" --jobs 3
done
python3 -BS "$g/review.py" --records "$out/records" --retrained --write "$out/report" | diff -u "$g/summary.tsv" -
```
