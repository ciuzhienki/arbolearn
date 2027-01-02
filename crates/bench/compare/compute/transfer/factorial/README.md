# Unequal Exploration Bonuses Reversed the Ranking

**At either shared exploration bonus, Evidence lost to Quarter when the two paying routes occupied separate guard zones and won when they shared one.** The [original comparison](../layout/README.md#paired-returns) gave only Evidence a bonus and found the opposite ranking. The shared settings of 0 and 0.25 gave the same ranking within every assignment. They differed in the size of the return gap.

This is a **post hoc diagnostic**. We chose the question after seeing the two original panels. We kept all 768 histories, all eight games per history, all six conditions, and the original decisions. We added only the two missing policy combinations. The result provides no new blind evidence.

## Which Settings Matter?

Evidence (E) starts at 50% source weight and updates the weight after each attempt at a destination. Quarter (Q) holds it at 25%. The suffix 0 or 25 denotes an exploration coefficient of 0 or 0.25. Both policies infer guard behavior from the last four deliveries. The [scoring rule](protocol.md#complete-the-four-combinations) awards more for exploring a route when the predicted chance of interception is low. Information about the guard comes only from deliveries. Different actions can therefore expose different guard outcomes even with identical random draws.

The original comparison used E25 and Q0. We added E0 and Q25. A positive rule difference favors Evidence at a shared bonus. A positive bonus difference favors adding the bonus to that policy. Entries are paired return differences per stage over 48 stages. The control also splits the paying routes, with [different companions](../layout/README.md#what-the-control-rules-out) in the two zones.

| Map | Routes | E0 − Q0 and Interval | E25 − Q25 and Interval | E25 − E0 | Q25 − Q0 |
|---|---|---:|---:|---:|---:|
| AE | Split | −0.1268 [−0.1465, −0.1071] | −0.0115 [−0.0186, −0.0045] | +0.1788 | +0.0635 |
| BE | Split | −0.1233 [−0.1436, −0.1030] | −0.0117 [−0.0188, −0.0045] | +0.1763 | +0.0646 |
| AE | Together | +0.0457 [+0.0431, +0.0484] | +0.0521 [+0.0492, +0.0551] | −0.1058 | −0.1122 |
| BE | Together | +0.0455 [+0.0429, +0.0481] | +0.0530 [+0.0501, +0.0559] | −0.1050 | −0.1125 |
| AE | Control | −0.1115 [−0.1301, −0.0929] | −0.0134 [−0.0200, −0.0068] | +0.1661 | +0.0680 |
| BE | Control | −0.1154 [−0.1333, −0.0974] | −0.0133 [−0.0199, −0.0066] | +0.1684 | +0.0663 |

Neither shared bonus met the [original direction test](../../../../measurements/samples.md) (`reversal.tsv`). The sample differences point the other way in every cell. The [four policy means](../../../../measurements/samples.md) (`summary.tsv`) also show why a fixed exploration choice remains difficult. Q25 led on both split assignments. E0 led when the routes were together. The policies do not know which routes pay in advance.

## Why Equal Bonuses Give Different Results

Adding a bonus helped both policies on split routes, especially Evidence. It hurt both when the routes shared a zone. On AE, the bonus helped Evidence more than Quarter by 0.1153 [0.0956, 0.1349] with split routes. It hurt Evidence less than Quarter by 0.0064 [0.0031, 0.0097] with routes together. The difference between these interactions was **0.1089 [0.0891, 0.1287]** on AE and **0.1041 [0.0839, 0.1243]** on BE. These paired contrasts measure how the interaction changes across the two primary assignments.

For AE split, changing the rule first takes away 0.1268 and then adding the bonus gives 0.1788. Adding the bonus first gives 0.0635 and then changing the rule takes away 0.0115. Both paths lead from Q0 to E25.

One way to describe the original difference is to average those two orders. For AE split, the average rule effect of −0.06916 plus the average bonus effect of +0.12114 gives the original +0.05198. With both routes together, +0.0489417 and −0.1089766 sum to −0.0600349. This convention splits the interaction equally. It gives no unique causal share to either factor. The rule comparison still bundles the initial weight with later updates. Graph probes stay fixed.

## Uncertainty and Failures

The [36 paired contrasts](../../../../measurements/samples.md) (`contrasts.tsv`) use histories as the independent units and stratify by instructor quality. Both panel means agreed in sign for all 36. All normal intervals with Bonferroni adjustment excluded zero. All 36 distribution-free Hoeffding intervals included zero. The latter require no normal approximation and use the full possible score range. The [protocol](protocol.md#checks-before-collection) describes the sensitivity check. Neither method corrects for choosing this question after seeing E25 and Q0. AE and BE share the same histories and have [symmetric assignments](../layout/README.md#what-changed). They test one game under a fixed guard probability of 0.78 and slip rate of 0.09.

A severe loss exceeds 12 cumulative points over 48 stages. A history counts as severe when its average loss over all eight games exceeds 12 points. The [risk table](../../../../measurements/samples.md) (`risks.tsv`) gives exact upper bounds for the first policy's severe history rate by instructor quality. It gives descriptive counts for both directions and for single games.

| Comparison on Split Routes | Severe Histories of 768 | Severe Games of 6,144 | Worst Game | Reverse Severe Games |
|---|---:|---:|---:|---:|
| AE, E0 − Q0 | 177 | 1,523 | −67 | 331 |
| BE, E0 − Q0 | 184 | 1,495 | −64 | 327 |
| AE, E25 − Q25 | 1 | 270 | −58 | 171 |
| BE, E25 − Q25 | 1 | 272 | −61 | 175 |

On AE split, 116 of 384 lower quality histories lost severely with E0 versus Q0, with an upper bound of 38.36%. At the shared 0.25 bonus the corresponding count was one, with an upper bound of 2.56% after rounding. In the reverse direction, Q0 lost 72 points to E0 in at least one AE game. Even when the bonus helped Evidence on average, E25 lost up to 72 points to E0 in at least one BE game. These tails argue against changing defaults. A new blind comparison should also hold the initial weight fixed, vary the guard and slip laws, and measure losses in individual games.

## Cost of the Extra Comparisons

The [original run](../../../../measurements/samples.md) (`../layout/costs.tsv`) already paid for E25 and Q0. Each of the [two new panels](../../../../measurements/samples.md) (`costs.tsv`) reconstructs setup once per history and runs only E0 and Q25. Together they add 205,824 setup steps, 3,538,944 decisions, 10,616,832 live steps, 28,311,552 route scores, and 1,769,472 likelihood updates. Each total doubles when counting both studies. There was no additional tuning or target practice.

For one deployed policy on one tape, setup uses 98 steps with a complete source fit, 196 with demonstrations, or 268 from scratch. Add 144 live steps and 384 scores in every case. Evidence makes 48 additional likelihood updates. The equal step and scoring budgets do not imply equal arithmetic cost.

## Reproduce

The two additional policies used one Rust worker and a Python compressor sharing a logical core on [HW4](../../../../measurements/hardware.md) under x86-64 Linux. We used Rust 1.101.0 with edition 2024, `-C opt-level=3`, and `-C codegen-units=1` and Python 3.12.12. The [collector](capture.py) exchanges two bonus indices in a temporary copy of the [original worker](../layout/worker.rs). The [fingerprints](protocol.sha256) bind the scripts and the original inputs.

Run the [small tests](test_factorial.py) offline with Python 3.11 or later from the repository root.

```sh
d=crates/bench/compare/compute/transfer
python3 -BS "$d/factorial/test_factorial.py"
```

Complete review needs both [original](../../../../measurements/index.md#compute-layout) and [additional](../../../../measurements/index.md#compute-factorial) records. Neither has a published URL. Follow the [offline import instructions](../../../../measurements/README.md#import-and-use-records-offline) with local attachments.

```sh
python3 -EsB scripts/data fetch --group compute-layout --group compute-factorial
scripts/test/compute factorial
```

Within an extracted review tree, run the [auditor](diagnose.py) directly. It shares the panel reader with the collector. Python independently reconstructs the histories and decisions for all four policies. It compares costs, payments, [stream hashes](streams.sha256), and all summaries. Missing inputs stop the review. We repeated the full check on an independent backup with Python 3.15.3.

```sh
python3 -BS "$d/factorial/diagnose.py" --base "$d/layout/records" --records "$d/factorial/records"
```

For a fresh run with no stored records, collect the original pair first. Skip that step if the verified original records are already available and supply their directory to `--base`.

```sh
mkdir -p archives/lab
work=$(mktemp -d archives/lab/factorial.XXXXXXXX)
python3 -BS scripts/measurements.py sources --output "$work/source"
python3 -BS "$work/source/$d/layout/collect_layout.py" --records "$work/base"
python3 -BS "$work/source/$d/factorial/capture.py" --records "$work/records"
python3 -BS "$work/source/$d/factorial/diagnose.py" --base "$work/base" --records "$work/records"
```
