# Choosing the Final Move from a Completed Tree

**Keep the official recommendation.** On fresh Othello, lake, stock, and dispatch panels, every simpler rule lost ground on average during both development and validation. The [screen](../../../../measurements/samples.md) (`screen.tsv`) stopped there. We did not collect a blind panel or change the library.

## Why Retain the Last Prior?

The [default](../defaults/method.rs) compares the original Sequential Halving candidates by completed visits, then by standardized Q plus log prior. Leader0 removes only that last log term. It keeps the same tree, prior order on ties, and proof handling. [Development](../../../../measurements/samples.md) (`selection.tsv`) selected this rule as the least costly in payoff among four alternatives. We locked the choice before inspecting validation outcomes. The [protocol](protocol.md) specifies the tests and the fixed Q32 search comparator.

The table gives changes in the fraction of available payoff captured. Within each task, the denominator sums the difference between the best and worst action on every decision. Each of the four tasks then receives equal weight. A negative value means the rule lost payoff relative to the reference.

| Reader | Development vs Native | Validation vs Native | Validation vs Q32 |
| --- | ---: | ---: | ---: |
| Leader0 | -0.00532 | -0.00377 | -0.01146 |
| Count | -0.02870 | -0.03444 | -0.04213 |
| All1 | -0.01467 | -0.01228 | -0.01997 |
| All0 | -0.02659 | -0.02598 | -0.03367 |

Count breaks visit ties in stored order. All1 and All0 let any visited candidate win by score or by Q alone. Leader1 reconstructed Native on every eligible tree and could never be selected. All simplified readers met the 5% elapsed-time condition. None passed the payoff and safety requirements.

### The Development Winner on Validation

Each task contributes 2,048 decisions, with both priors and both budgets on each starting point. The interval uses the original board or shared fit as the independent unit. There are 512 boards and only 64 independent fits per control task. Treat these paired 95% intervals as descriptive. See [all task statistics](../../../../measurements/samples.md) (`tasks.tsv`) and [failure locations](../../../../measurements/samples.md) (`worst.tsv`).

| Task | Change | Interval | Changed Moves | Changed Payoffs | Severe Losses | Reverse | Units Harmed |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Othello | -0.00224 | [-0.00738, 0.00290] | 65 | 7 | 3 | 2 | 3/512 |
| FrozenLake8 | -0.00538 | [-0.01105, 0.00030] | 55 | 51 | 3 | 1 | 3/64 |
| Stock | -0.00173 | [-0.00287, -0.00059] | 112 | 112 | 9 | 2 | 9/64 |
| Dispatch | -0.00573 | [-0.00809, -0.00337] | 101 | 101 | 54 | 17 | 36/64 |

Othello had too few payoff changes to support safety. Removing the prior changed no actions under Uniform, as expected. Under Informed it hurt in every task and budget on validation. In dispatch, 43 severe losses came at 32 visits and 11 at 128. On pool 7, slot 0, at 32 visits, changing from action 30 to 27 cost 0.34116. Here both actions were already in the paid tree.

[The full matrix](../../../../measurements/samples.md) (`matrix.tsv`) separates exact ties, near ties, narrowed bounds, decisions, and costs. More than one action tied for the most visits on 1,448 of the 2,048 game decisions and every control decision. This gives the tie rule considerable influence. The last prior can distinguish actions when the search budget leaves many at the same visit count. An earlier [shifted predictor study](../../transfer/units/README.md) showed how an outdated prior can also mislead. The present tasks offer no support for dropping the term unconditionally.

[Additional fixed trees](../../../../measurements/samples.md) (`extra.tsv`) help interpret the earlier [P4 failure analysis](../defaults/README.md). On 512 new validation boards, Leader0 gained three payoff points in total on P4 and two on Q2. It cost one decline on each, including one win turned into a loss on Q2. These were exploratory comparisons against each tree's own recommendation. They cannot identify which previously lost games a different reader would have recovered.

## Relative to Simpler Decisions

On validation a direct alternative had higher observed payoff at lower cost in 13 of 16 settings for both Leader0 and Native. These included all 12 control settings, where taking the mean of the two forecasts beat both readers. The fitted forecasts were available before search. Compare selection times only conditional on that work. For example, in Informed dispatch at 32 visits, the direct mean returned 1.01881 in 0.246 microseconds, Native returned 1.00903 in 33.20, and Leader0 returned 0.99893 in 33.53. The common fitting cost does not vanish when calling the mean.

The 13th case was Informed Othello at 32 visits, where the prior alone scored 0.21289 against 0.21094 for Native and 0.20703 for Leader0. The first difference amounts to one payoff point on the panel. This is a descriptive warning about these tasks. It does not establish a general advantage of direct play.

## Work and Reproduction

The [ledger](../../../../measurements/samples.md) (`ledger.tsv`) counts 26,871 physical trees and 2,186,823 completed visits against a cap of 2,186,976. Four proof exits left 153 visits unused. A total of 26,871 initial rows and 2,099,240 recurrent rows were evaluated serially. No reader added a model call. The root table preserves the visits, prior, and Q for every visited candidate. On games a legal menu of two made Q2 identical to Q32 and only one copy ran.

The study used one pinned CPU on [HW1](../../../../measurements/hardware.md) under Linux, glibc 2.43. Development and validation took 1.641 and 3.260 wall seconds. User plus system time totaled 4.899 seconds. The shared fits used 7,391,232 draws and took 1.280 seconds, included in 1.980 seconds of preparation and labeling. Search took 2.430 seconds, all six readers 0.069, release 0.024, audit 0.128, and the direct controls 0.150. The remaining time includes formatting and I/O. This excludes building the worker, transferring files, compression, and independent verification.

A hypothetical decision pays for search, one readout, and release. The six readers ran in shuffled order on the same drained tree. Shared caches can affect these short measurements. External readers include scanning the public statistics. At 32 visits in Informed dispatch, the median read rose from 360 to 680 nanoseconds for Leader0, even though the total elapsed time rose by only about 1%. The 95th percentiles were 400 and 760 nanoseconds. The durations are in nanoseconds and show 40-nanosecond increments. Timing transfers across machines were outside this screen.

Use the project source export to restore the [registered library](source.sha256) before the opening optimization. The [build inventory](../../../../measurements/samples.md) (`tools.tsv`) identifies the executables and extracted driver fragments. The registration uses local hashes without an external timestamp. From the repository root, the following Bash commands need only the source tree, an offline Cargo cache, Rust with Clippy, gzip, and standard-library Python.

~~~bash
set -euo pipefail
mkdir -p archives/lab
work=$(mktemp -d "$PWD/archives/lab/recommend-repeat.XXXXXXXX")
python3 -BS scripts/measurements.py sources --study compute-recommend --output "$work/source"
cd "$work/source"
f=bench/compare/compute/width/recommend
python3 -BS -m unittest discover -s "$f"
python3 -BS "$f/build.py" --work "$work" --check
python3 -BS "$f/build.py" --work "$work"
mkdir "$work/new"
for p in development validation
do
  python3 -BS "$f/review.py" --source --jobs "$p" |
    "$work/recommend" | gzip -n -6 > "$work/new/$p.tsv.gz"
done
python3 -BS "$f/review.py" --source --work "$work" --fresh "$work/new"
~~~

The [published salts](../../../../measurements/samples.md) (`seeds.json`) open both [commitments](../../../../measurements/samples.md) (`commitments.json`). The fresh check uses [decision hashes excluding clocks](../../../../measurements/samples.md) (`decisions.tsv`) and independent scores. An x86-64 replay with Python 3.12.12 and Rust 1.101.0 matched all 34,839 rows excluding clocks. The separate board solver and dynamic programs verified 63,758 action labels across both panels. There were no repeated game roots or overlaps with the earlier 9,216 game positions.

For a full review, set `records` to the absolute directory containing the two [original files](records.sha256) and run this command in the same measured source tree. It fails on missing records and checks the seven result tables, including clock fields. The archive review also passed with Python 3.15.3.

~~~sh
python3 -BS "$f/review.py" --source --records "$records" --work "$work"
~~~
