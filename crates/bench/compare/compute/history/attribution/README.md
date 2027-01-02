# What Made the First Linear Policy Risky?

**Check action coverage before changing the penalty.** In the [original screen](../first/README.md), two tasks each had 18 high-regret histories out of 160 after dynamics changed. Removing sampling noise alone left six on Recovery and nine on Throughput. Giving every action equal weight at the same total budget then removed the remaining cases in this calculation.

These are [post hoc comparisons](protocol.md) using the original logs. The hypothetical calculations need the true source probabilities. They cannot tell a deployed learner which action to take or change the earlier decision to stop.

## Noise and Coverage

High regret means losing at least half the return gap from uniform actions to optimal play. The first three columns of counts use the same histories. Expected keeps the original one-action mask and replaces sampled totals by their expectations. Balanced uses those expectations with 256/3 observations of weight per action. The last column returns to actual observations, two actions with 128 draws each.

| Changed Task | Observed | Expected | Balanced | Observed with Two Actions |
| --- | ---: | ---: | ---: | ---: |
| Recovery | 18 | 6 | 0 | 1 |
| Throughput | 18 | 9 | 0 | 0 |
| Buffer | 0 | 0 | 0 | 0 |

The [individual changes](../../../../measurements/samples.md) (`steps.tsv`) can go in both directions. Exact expectations removed 14 high-regret cases on Recovery and introduced two. On Throughput they removed 11 and introduced two. The mean of the lowest 16 returns on Throughput rose from 0.10504 to 0.12032 with exact expectations, then to 0.18581 with balanced coverage.

Before the unit penalty, at least one reward or transition regression lacked full rank in 82 Recovery logs and 76 Throughput logs. These included 13 and 14 of the 18 observed high-regret cases respectively. Every two-action log had full rank. Rank alone cannot identify risk. Buffer had deficient designs in 84 logs and zero high-regret cases. Its absolute threshold was much higher.

## What Remains With Full Coverage?

The table splits mean regret after the change into five consecutive gains in return. Each row starts with one observed action. The approximation column measures the gain from replacing the linear projection on five anchors with the exact source optimum. Transfer then permits decisions informed by the new dynamics.

| Task | Remove Noise | Balance Actions | Remove Penalty | Remove Approximation | Transfer | Regret |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Recovery | +0.00885 | +0.01687 | −0.00136 | −0.00135 | +0.02044 | 0.04347 |
| Throughput | +0.00372 | +0.02606 | 0 | −0.02207 | +0.02710 | 0.03481 |
| Buffer | +0.00044 | +0.01328 | 0 | −0.01235 | +0.01707 | 0.01844 |

On source Buffer the projection left 0.01086 of regret even without the penalty. On changed Throughput the same kind of approximation helped. The balanced linear model earned 0.18581, above the transferred source optimum of 0.16374. The two final terms nearly cancel. This ordering measures shrinkage only under full coverage. It tells us little about changing the penalty on a sparse log.

## What Can No Fixed Policy Recover?

With both laws equally likely, the [best common action table](../../../../measurements/samples.md) (`bounds.tsv`) still loses 0.00489, 0.00647, and 0.00176 on average in task order. We enumerated all 729 policies per coordinate using exact fractions. This bound applies to policies seeing only coordinate, stage, and condition. The cost of transferring the source optimum alone overstates what an unknown law necessarily costs.

## Reproduce

The [reader](diagnose.py) checks the archived scores and actions, computes the hypothetical projections at 44-digit precision, and verifies each regret sum. It reproduced the published means, lower tails, worst returns, and high-regret counts. Use Python 3.12 or newer. The four tests need no records. The full check uses only the existing First archive.

```sh
g=crates/bench/compare/compute/history/attribution
python3 -BS "$g/test_diagnose.py"
python3 -BS "$g/diagnose.py" --records crates/bench/compare/compute/history/first/records
```
