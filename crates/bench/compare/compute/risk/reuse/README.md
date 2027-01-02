# Reuse Passed Both CliffWalking Budgets

**Keeping more evidence improved three pooled comparisons with the same allocation. Only the two CliffWalking comparisons also passed the checks in each noise band.** At 96 calls Bridge failed the rare-band check. At 768 calls its pooled normal intervals crossed zero. Under the same reuse rules Uncertain lost to the selected fixed split in three settings and showed no clear advantage in the fourth. Keep both methods experimental and preserve the defaults.

## Two Paired Questions

The [protocol](protocol.md) compared two uses of the same observations and two ways to allocate calls. Each of 768 fresh draws in two blind panels contributed two equally weighted noise bands per task. Both models use Joint, with the same terminal preference. Reported returns exclude that preference.

1. Compare Reuse with First under the same uncertainty rule on the same sampled commands. First retains whole probes and first commands. Reuse also puts the primitive steps of those skills and all subsequent simulation steps into the primitive model.
2. Under Reuse, compare Uncertain with the [fixed share](../../../../measurements/samples.md) (`selection.tsv`) chosen on separate development and validation draws.

Each effect cell gives the change in reset return and its two-sided normal interval, followed by the change in completion in percentage points. The [full table](../../../../measurements/samples.md) (`primary.tsv`) includes completion intervals, both panel means, 50,000 paired bootstrap samples for each primary comparison, and descriptive band checks. The primary intervals use Bonferroni family coverage of 95% across 16 contrasts. Separate band and tail vetoes use unadjusted intervals. With no new severe cases the one-sided 95% upper bound is 0.389% per band and budget. It gives no simultaneous guarantee.

| Task | Calls per State | Reuse Minus First | Fixed Probe Share | Uncertain Minus Fixed |
|---|---:|---:|---:|---:|
| CliffWalking | 96 | +27.43 [25.00, 29.87], +4.75 | 0% | −3.87 [−4.92, −2.81], −1.04 |
| CliffWalking | 768 | +9.39 [8.15, 10.64], +3.34 | 50% | −3.13 [−3.84, −2.43], −0.76 |
| Bridge | 96 | +25.06 [20.85, 29.27], +5.03 | 75% | −30.61 [−35.50, −25.72], −6.13 |
| Bridge | 768 | +0.166 [−0.033, 0.365], +0.014 | 0% | +0.0028 [−0.0016, 0.0073], +0.00003 |

Bridge at 96 calls failed the rare-band veto even against First. The return change was −0.0037. The completion change was −0.000019 percentage points. Both panel means were negative. At 768 calls the bootstrap favored keeping more evidence while the normal intervals crossed zero.

The [interaction](../../../../measurements/samples.md) (`interaction.tsv`) measures the change in the reset return gap between Uncertain and the selected fixed share. Hold that share constant across First and Reuse. The fixed gain is Reuse minus First at that same share, averaged across the two bands in the [matrix](../../../../measurements/samples.md) (`matrix.tsv`). The last column compares Uncertain with the earlier Adaptive rule under Reuse. Intervals here are descriptive, two-sided, and unadjusted at 95%.

| Task | Calls | Fixed Gain | Gap under First | Change in Gap | Uncertain Minus Adaptive |
|---|---:|---:|---:|---:|---:|
| CliffWalking | 96 | +51.62 | +20.32 | −24.18 [−26.31, −22.06] | +0.22 [−1.00, +1.44] |
| CliffWalking | 768 | +0.33 | −12.20 | +9.07 [8.24, 9.89] | −3.14 [−3.61, −2.68] |
| Bridge | 96 | +0.05 | −55.62 | +25.01 [22.21, 27.81] | −26.22 [−29.55, −22.89] |
| Bridge | 768 | +2.05 | +1.89 | −1.89 [−2.37, −1.40] | +0.0031 [0.00012, 0.0061] |

At 768 calls on the cliff and 96 calls on Bridge the fixed controls gained little. Reuse narrowed the original deficits without closing them. At 96 calls on the cliff a larger gain for the fixed control reversed the ranking. Against 75% probes there the margin instead increased by 23.68. On Bridge at 96 calls Uncertain beat zero probes by 7.81. These controls match total calls. Mean probe shares differ. For example Uncertain spent 16.79% on probes on Bridge at 96 calls, against 71.57% for the nominal 75% split. The experiment cannot isolate the effect of varying the share by state.

## Delayed Falls at Low Budget

The [matrix](../../../../measurements/samples.md) (`matrix.tsv`) exposes the largest difference on the delayed band of Bridge with 96 calls. Severe here means expected reset return below −200. Each row uses 768 draws. Every step, including a discarded fragment, counts toward the budget.

| Evidence under Uncertain | Return | Completion | Any Fall | Severe Cases |
|---|---:|---:|---:|---:|
| First | −159.42 | 74.43% | 58.62% | 235 |
| Add only direct skill interiors | −145.71 | 77.21% | 53.06% | 205 |
| Add only later steps | −110.62 | 84.23% | 38.60% | 136 |
| Reuse both | −109.29 | 84.50% | 38.07% | 133 |
| Add the censored primitive suffix | −99.45 | 86.51% | 34.05% | 107 |

At a fixed 75% share, Reuse reached −48.08 with 96.76% completion and seven severe cases. Uncertain removed four of those seven and introduced 130. At draw 6328 the return loss was 239.23. The mean of the worst 5% of returns decreased by 83.16. On the cliff neither primary Reuse policy crossed −1,000. Some other controls did. At 768 calls on the noisy band the worst 5% mean under Uncertain fell by 41.15 relative to the selected split. The suffix comparison is a sensitivity check. It never turns a partial skill into a completed command.

## What the Model Observed

On the same band and budget, the [ledger](../../../../measurements/samples.md) (`costs.tsv`) shows 13.69 direct primitive observations per root for Uncertain, plus 10.10 steps inside direct skills and 59.14 later steps. The other 13.07 calls fell into discarded fragments. An average of 2.21 simulations per root ended before depth 24. Reaching a goal frees remaining calls for that root.

At the last three positions, Uncertain observed 8,501 whole skills with 3,177 falls. The 75% split observed 35,942 with 15,900 falls. The added primitive samples did not close the performance gap here. Across those positions, the average signed posterior error of Uncertain on primitives fell from +1.56 to +0.50 percentage points. [Coverage](../../../../measurements/samples.md) (`coverage.tsv`) uses equal weights per state and primitive, including calibration. The columns for hidden risk average true failure probability among rows without an observed fall. The audit computes the error after freezing the policies. The `edge` subset denotes the cliff skill initiation row (24 through 34) or the last three Bridge positions. A [post hoc check](../../../../measurements/samples.md) (`hazards.tsv`) counts accepted primitive transitions from states where the next step can fall. On the cliff these are 25 through 34 and reset at 36. On the noisy band at 96 calls, 100,019 of 192,915 falls in the Uncertain samples came from reset. These counts exclude calibration, count a step within a skill once, and report discarded calls separately.

The model smooths the immediate cost and keeps empirical successors. For example, one fall in ten samples yields a posterior risk of one sixth but still sends only one tenth of the probability to reset. This can undervalue the cost of losing progress. A command longer than the remaining horizon pays for the remaining steps alone. The model charges the fine at release and omits it beyond the horizon. Skill and primitive estimates can share observations.

The [original environment and compiler](../README.md#cost-and-scope) apply. Collection includes building the observation histograms. Across 7,680 cases Uncertain averaged 1.504 ms for collection and 0.214 ms for both Reuse backups together, compared with 0.158 ms for First. At the 75% split collection averaged 0.949 ms and Reuse added 0.230 ms. The six rows in each timing file report nanoseconds for collection followed by First, Inside, Later, Reuse, and Tail. Timings include contention and cannot establish a speed advantage.

## Reproduction

The suffixes follow the [original convention](../README.md#reading-and-replaying-the-records). Each prefix pair below denotes Plain and Joint respectively.

| Samples | Prefixes |
|---|---|
| First | `old`, `first` |
| Inside | `inner`, `inside` |
| Later | `after`, `later` |
| Reuse | `plain`, `joint` |
| Tail | `extra`, `tail` |

Use Python 3.11 or later and Rust 1.91 or later from the repository root. Set `records` to the original risk records directory. The full check reconstructs all 460,800 policies from stored observations and independently propagates their outcome probabilities. The optional details directory receives the per-state and per-panel tables. Without `--forward` the reviewer checks the ledgers, digests, selections, paired statistics, and outcome tables alone.

```sh
set -e -o pipefail
d=crates/bench/compare/compute/risk/reuse
work=$(mktemp -d)
python3 -BS "$d/audit.py" --records "$records/reuse" --forward --details "$work/details"
python3 -BS "$d/hazards.py" --states "$work/details/states.tsv" | diff -u "$d/hazards.tsv" -
```

For a fresh copy, the [collector](fresh.py) exposes command boundaries in a temporary copy of the original search. The [offline control](../smoke.py) compares the original policies and ledgers with and without that observation code. The collector checks source fingerprints and seed commitments.

```sh
python3 -BS "$d/fresh.py" --records "$work/repeat"
python3 -BS "$d/audit.py" --records "$work/repeat" --forward
```
