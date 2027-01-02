# Allocating Whole Visits Inside the Tree

**Keep Tracking.** Choosing a least expensive rounding of a fixed probability distribution has an appealing mathematical justification. That distribution changes on every visit. On jobs, replacing Tracking with the Webster rule increased regret by nearly one fifth of the original selection regret. The other two tasks provided no convincing gain.

## The Test

Our [protocol](protocol.md) compares the largest visit deficit (T) with the Webster divisor (W) and the most likely allocation under a multinomial distribution (M). All three follow the same improved policy and differ only in how they turn that policy into a single internal visit. [The implementation](quotients.rs) uses no additional tuning constants. The root keeps sequential halving. We included six other fixed controls, two caps, two leaf qualities, two priors, a direct policy, and two budgets of 64 and 256 visits.

We [froze](../../../../measurements/samples.md) (`freeze.json`) the code before collecting measurements. The [32 independent selection units per task](../../../../measurements/samples.md) (`selected.tsv`) fixed the settings, the strong search control, and the T16 regret H. The [screen](../../../../measurements/samples.md) (`primary.tsv`) uses 128 further instances per task. Each contributes eight observations. We compare W16 with T16 below. The adjusted intervals describe the fraction of H recovered, with positive changes favoring W16. They condition on the previously selected scales. The final column gives severe losses and gains out of 1,024 decisions per task.

| Task | H | T16 Regret | W16 Regret | Recovered | Adjusted Interval | Losses / Gains |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Othello | 0.08594 | 0.08057 | 0.07764 | +3.41% | [−9.33%, +16.15%] | 8 / 8 |
| Dots and Boxes | 0.12977 | 0.11502 | 0.11513 | −0.08% | [−5.65%, +5.48%] | 19 / 13 |
| Job scheduling | 0.00288 | 0.00297 | 0.00353 | −19.71% | [−35.47%, −3.95%] | 1 / 0 |

The pooled change was −5.46% of H, with an interval of [−12.67%, +1.74%]. Removing jobs changes its sign to +1.66%. The small scale in jobs deserves attention. The mean raw loss there was 18.6 weighted time units. One [case](../../../../measurements/samples.md) (`examples.tsv`) lost 1,744. Both budgets lost on average. After each rule selected its cap on the same development data, W trailed T by 5.24% of H. Tuned W gained 0.42% of H against the [separately selected control](../../../../measurements/samples.md) (`pairs.tsv`). Tuned T gained 5.66%. Most of the advantage on Dots and Boxes came from a smaller cap. W4 recovered 8.19% against R16 and only 0.59% against T4. On the small selection set, T16 tied Q16 in Othello and R16 barely edged T16 in scheduling. The intervals omit selection variability. M16 also lost ground on jobs. Neither [screening route](../../../../measurements/samples.md) (`gates.tsv`) opened validation.

## What Buying More Coverage Achieved

In Dots and Boxes, [T4](../../../../measurements/samples.md) (`matrix.tsv`) admitted and visited an optimum on 660 decisions. It chose one 496 times. T16 visited an optimum on all 1,024 decisions, yet chose one just 442 times and had higher regret. On jobs, T16 also reached an optimum every time and finished with 416 hits, **69 more** than T4. Increasing [visits](../../../../measurements/samples.md) (`budget.tsv`) with T16 on jobs recovered 110 previously missed optima, but lost 68. Coverage and stability alone cannot decide which search to use.

The [job dispatch rule](../../../../measurements/samples.md) (`direct.tsv`) achieved first-action regret of 0.00258. Trying every first job and using that same rule to complete each schedule reduced it to 0.00178. We scored those first choices under optimal continuation just as we did for search. Executing the entire selected schedule instead incurred 0.01105 regret. The reranking requires 144 simulated job placements per instance. It is a task-specific comparison without a time measurement.

## Cost

Relative to T16, W16 used 0.09% fewer evaluator rows and 0.10% more simulation moves on the equal-task average. Its decision time rose by 5.62%, including 22.3% at 256 visits on jobs. Timing outliers dominate this result. Across the 1,024 job pairs, the extra time was 45.27 milliseconds. Six pairs in which either method exceeded five milliseconds accounted for 41.32 milliseconds of that difference. Omitting both members of those six pairs after the fact gives a 1.63% increase on jobs. Keep all pairs in the screen. These measurements cannot establish an inherent slowdown. The quality loss persists. Removing the entire instance with the largest loss still gives −18.48% of H on jobs. Exact [scoring](../../../../measurements/samples.md) (`solver.tsv`) averaged about 69 microseconds per job instance with subset dynamic programming. A T16 decision took 250 microseconds. When the whole small scheduling problem is available, the exact solver is a stronger alternative.

Four pinned workers on an AArch64 CPU used 3.04 CPU seconds in 0.89 seconds on selection and 12.03 in 3.56 seconds on screening. Preparation, transfer, return and cleanup brought the two remote sessions to 13.11 and 15.61 seconds. The same smoke inputs produced identical non-clock fields on x86-64 and AArch64. The [independent reader](decode.py) rebuilds positions, direct choices and scores for each action, including a second solver for each task. A separate calculation from the eight returned shards checked all nine tables and the stop decision. The job dispatch check bounded ties by enumeration. The main reader also reconstructs the random tie order.

## Reproduction

Use the [study source export](../../../../measurements/README.md) for `compute-divisor`. From its root, run the offline checks with Python 3.11 or newer and Rust 1.101.0.

~~~sh
d=crates/bench/compare/compute/width/divisor
python3 -BS "$d/test_divisor.py"
python3 -BS "$d/schedule.py"
python3 -BS "$d/boxes.py"
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/divisor.XXXXXXXX")
python3 -BS "$d/compile_study.py" --work "$w/check" --check
~~~

To verify the original measurements, use `scripts/test/compute divisor` with the dataset restored. Missing records are an error. To repeat the released stages from scratch, build a private worker and write to a new directory. This checks the [deterministic fields](decisions.sha256) and reports new clocks and gates separately.

~~~sh
python3 -BS "$d/compile_study.py" --work "$w/run"
python3 -BS "$d/review.py" --worker "$w/run/worker" --threads 4 \
  --records "$w/replay" --fresh "$w/tables"
~~~
