# Do Frequent Choices Deserve More Weight?

**Keep the visit mean.** Weighting a child by its squared visit count left the average Othello score unchanged and removed 5.7% of the remaining storage regret under the default allocator. Neither task met the [screen](../../../../measurements/samples.md) (`gates.tsv`). We opened no validation or blind panel.

## What Changed

The [protocol](protocol.md) changes the weight of a visited child in an internal decision. It keeps one vote for the initial prediction. Sampling two past visits with replacement and keeping only pairs that agree gives the squared counts. This gives more influence to an edge which search keeps choosing. Exploration can also concentrate on the wrong edge. The [numerical tests](checks.rs) include an example where the new backup reverses a correct ranking even though the best edge has more visits in **each** subtree.

We [froze the code](../../../../measurements/samples.md) (`freeze.json`) and [committed the seeds](../../../../measurements/samples.md) (`commitments.json`) locally. The first 64 positions and eight markets chose one fixed root setting per method. The next 128 positions and 16 markets supplied the comparisons below. Each [market](environment.md#storage-under-a-tariff-change) has eight starts. Average over starts, two priors, two leaf qualities, and two budgets **before** estimating spread across markets. In Othello the unit is a position. A correct move assumes optimal subsequent play. These data do not measure whole games under the tested policy.

## Paired Results

Positive numbers favor Pair. One game unit spans the difference between a loss and a win. Storage uses price units. The [paired intervals](../../../../measurements/samples.md) (`effects.tsv`) use a Student approximation with a Bonferroni adjustment for four comparisons. The last column counts severe gains and losses out of 1,024 decisions in each row.

| Task | Pair Versus Mean | Change at 64 | Change at 256 | Mean Change | Adjusted Interval | Severe Gains / Losses |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| Othello | T16 versus T16 | +0.006836 | −0.006836 | 0 | [−0.013831, 0.013831] | 11 / 13 |
| Othello | T16 versus Q16 | +0.003906 | −0.006836 | −0.001465 | [−0.019674, 0.016744] | 12 / 17 |
| Storage | T16 versus T16 | +0.000134 | +0.000152 | +0.000143 | [−0.000044, 0.000329] | 0 / 0 |
| Storage | Q16 versus Q16 | +0.000218 | +0.000196 | +0.000207 | [−0.000300, 0.000714] | 2 / 0 |

**Othello has limited precision and opposite signs across budgets.** In the first row, 181 decisions changed. Only 32 changed the score. Thirteen of those changed a win into a loss. In [position 75](../../../../measurements/samples.md) (`cases.tsv`), with uniform weights, one continuation, and 256 visits, Pair played square 1 instead of 7. Position 175 illustrates the budget dependence. With the informed prior and one continuation, Pair found the only win on square 48 at 64 visits and both Mean controls lost on square 13. At 256 visits their results reversed. At either budget, all three methods had the same six candidates, maximum root count, and number of model rows. This is a retrospective example. After [equal tuning](../../../../measurements/samples.md) (`selected.tsv`), Pair took 18.0% longer than Mean, above the 15% allowance.

**Storage exposes a problem with the screening threshold.** Pair improved all ten changed decisions at T16, but these were only ten decisions in 16 markets. The mean gain of 0.000143 compares with 0.002516 regret for Mean. The minimum improvement of 0.0025 would have required removing 99.4% of that regret. At 256 visits even an exact policy could only remove 0.002311. The rule applies to the pooled budgets and stays in force. For subsequent studies estimate the available improvement on separate development data before setting a practical threshold. The intervals here rule out the registered magnitude under the approximation. They leave room for a smaller effect.

**Coverage and choice differ.** At T16 a best action entered the candidates and received a visit in every case. Mean still missed it in 113 Othello and 86 storage decisions. A narrower cap lost coverage on 56 and 72 decisions respectively. In the [matrix](../../../../measurements/samples.md) (`matrix.tsv`), `menu` sums the candidate counts. `admitted` and `tried` count decisions whose corresponding set contained an optimal action. `best` counts optimal recommendations. Budget zero denotes pooling over 64 and 256.

Middle raised the Othello mean by 0.007324 at T16 but lost 0.002930 with the two separately selected Q16 controls. Mix changed the default result by −0.000488. Both were diagnostics. Neither replaces the registered candidate.

## Work and a Stronger Control

At T16 in Othello, Pair needed 157,685 model rows and 4,637,945 extra simulated moves. Mean used 158,243 and 4,552,704 respectively. Equal visits allowed different amounts of computation. Decision times include the extra scan of visited edges for the alternative backups. A single timed pass cannot establish a speedup.

The [solver costs](../../../../measurements/samples.md) (`costs.tsv`) change the practical interpretation. Given the storage graph, backward induction solved **all eight starts** in 12.6 microseconds per market on average. One Mean T16 decision averaged 204 microseconds. The measurement separates graph and model preparation, scoring, and formatting. The exact solver skips the forecast and the search model. Prefer backward induction when this small finite graph is available. This comparison does not apply when only a simulator is available. The Othello solver averaged 395 microseconds per board, compared with 145 and 652 microseconds for one T16 decision at the two budgets. Board difficulty varies.

Four processes on [HW1](../../../../measurements/hardware.md) used 10.34 CPU seconds over 3.10 seconds including job input and output. Compression took another 0.04 seconds. Transfer, collection, and cleanup together took 13.36 seconds. The cross-linker ignored a deprecated linker optimization flag. A separate synthetic game and market agreed in all 936 decisions across x86-64 and AArch64 after excluding clocks. An independent reader recomputed the selections and paired comparisons from the original labels. [The second solver](panels.py) also checked each action value.

## Reproduction

Use the measured source tree, Python 3.11 or later, and Rust 1.101.0. Run the offline protocol tests and optionally exercise the private build. Only the archived review needs the [four original files](records.sha256). A fresh run uses the [opened seed](../../../../measurements/samples.md) (`reveals.json`) alone.

~~~sh
d=crates/bench/compare/compute/width/agreement
mkdir -p archives/lab
w=$(mktemp -d archives/lab/agreement.XXXXXXXX)
python3 -BS "$d/test_agreement.py"
python3 -BS "$d/build.py" --work "$w/check" --check
python3 -BS "$d/review.py" --records "$d/records"
~~~

To collect again on the current CPU, run the following in the same source tree. The worker builds from a disposable library copy. Use `--arm` on the build command only when cross-compiling with Zig and run the resulting worker on AArch64. Replay requires the [non-clock fields](decisions.sha256) to agree. New timings and the resulting cost filters go into separate tables.

~~~sh
python3 -BS "$d/build.py" --work "$w/run"
python3 -BS "$d/review.py" --worker "$w/run/worker" --threads 4 \
  --records "$w/replay" --fresh "$w/tables"
~~~
