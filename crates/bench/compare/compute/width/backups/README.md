# When Does a Greedy Backup Help?

**Keep visit averaging as the default.** Greedy backup improved the mean across four tasks. Dots and Boxes supplied the entire net gain. That task alone passed the [criteria for another experiment](../../../../measurements/samples.md) (`gates.tsv`). With a strong prior, even this result leaves a simple rival. Taking the highest prior directly often beat both searches.

## The Registered Test

M16 and T16 use the same deterministic sequential halving, 16 candidates at most, standardized values, and Tracking inside the tree. They differ at decisions below the root. T averages completed visits. M gives their total weight to the best visited actions for the mover, splitting ties by visits. Both count the initial estimate once. W16 uses [one optional redraw](../redraw/README.md). The maximum in the Bellman equation motivates M. With noisy estimates, it can amplify an accidental lead.

We froze the [protocol](protocol.md), [sources](source.sha256), [binary](../../../../measurements/samples.md) (`freeze.json`), and [seed commitments](../../../../measurements/samples.md) (`commitments.json`) before measurement. We [selected the controls](../../../../measurements/samples.md) (`selected.tsv`) on 48 starts per task. Validation used 96 others. Each blind panel used 128 new starts per task. At each start we crossed two priors, two leaf evaluators and budgets of 32 and 128 visits. The payoff measures the first move followed by exact optimal play.

For each start we divide the reduction in regret by the range of its legal payoffs. A flat menu contributes zero. The blind data include 140 flat Othello starts and four flat Dots starts. We average within starts, then within tasks, then give each task equal weight. Gains below are percentage points of the action range. The [approximate joint 95% intervals](../../../../measurements/samples.md) (`intervals.tsv`) cover 12 registered contrasts using Bonferroni adjustment. Raw regret stays in each task's own units.

| Task | T16 Regret | M16 Regret | Gain | Adjusted Interval | Severe Gains / Losses | Worst Loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Othello | 0.154 | 0.164 | −0.46 | −1.76 to +0.83 | 28 / 35 | 2 |
| Dots and Boxes | 1.062 | 0.801 | +9.42 | +6.56 to +12.29 | 91 / 11 | 3 |
| Weighted tardiness | 144.14 | 138.49 | +0.17 | −0.32 to +0.66 | 0 / 4 | 2,110 |
| Delivery | 7.303 | 7.412 | −0.03 | −0.99 to +0.93 | 4 / 6 | 41 |
| Equal task weight | | | +2.27 | +1.44 to +3.11 | | |

The [aggregate gains](../../../../measurements/samples.md) (`panels.tsv`) were +3.09 on validation, +2.18 on A and +2.37 on B. Without Dots the blind estimate is −0.11. All three other tasks had more severe losses than gains. Their average effects remain uncertain. Both methods [visited an optimum](../../../../measurements/samples.md) (`matrix.tsv`) on all 8,192 blind choices. M selected one 4,124 times and T 3,906. M improved the payoff 1,063 times and reduced it 809 times.

On the [new delivery task](ship.rs), we independently gave the prior and leaf a correct or reversed contract. With the wrong prior and correct leaf forecast, M lost 1.56 points relative to T. Reversing the inputs gave a gain of 1.35 points. All four [forecast intervals](../../../../measurements/samples.md) (`intervals.tsv`) cross zero. In [panel B, instance 41](../../../../measurements/samples.md) (`examples.tsv`), M sent six units against T's zero under the wrong prior at 32 visits. Optimal continuation returned 279 against 320.

## Controls and Costs

The selected fixed controls in task order were PUCT at 16, UCT at four, Regularized at 16 and UCT at four. Selection over 13 settings cost 19,968 decisions and 1,181,577 model rows. Choosing M between two widths cost 3,072 decisions and 181,578 rows. M16 won all four selections. Its aggregate gain against the selected controls was +1.66 points (+0.38 to +2.94). The mean task time ratio was 1.204. Giving Tracking the same two widths as M left +1.39 points. Against W16, +0.58 points (−0.03 to +1.18) leaves the ordering open.

At 128 planned visits, limiting evaluator rows gave +4.55 points (+3.11 to +5.98) for MC against TC. Proofs or visit exhaustion left 63 of 4,096 pairs with unequal row counts. The comparison includes all pairs. Only Dots matched all 1,024 pairs exactly at 64 rows. MC raised optimal hits from 373 to 621 there, using 70,510 visits against 70,447 and 2,794,218 simulated moves against 2,793,213.

M16 used 494,774 model rows against T16's 495,702 on the blind panels. Averaging the four [within-task ratios](../../../../measurements/samples.md) (`pairs.tsv`) gives 1.001 for rows, 0.996 for simulated moves and 1.040 for time. Ratios of totals weight tasks differently. Repeating T16 gave identical decisions and work, with mean time ratio 1.000. We retained all times. One timing pass with unknown host contention cannot establish speed.

Across all panels the 256,000 decisions used 19,410,437 visits, 14,369,622 model rows and 412,307,299 simulated moves including prior probes. [Decision clocks](../../../../measurements/samples.md) (`solver.tsv`) totaled 29.329 seconds. Setup, solving, and label formatting took another 0.004, 0.973 and 0.009 seconds. The eight workers ran sequentially for 33.735 seconds in total, using 31.471 CPU seconds. Each ran on one pinned CPU in a Linux guest with two virtual CPUs, [HW10](../../../../measurements/hardware.md), and glibc 2.39. We used Python 3.14.2 to collect results and Rust 1.101.0 with optimization, one code generation unit, and stripped symbols.

## What the Prior Already Knew

The next two checks are **post hoc**. They use the same blind records and leave the registered comparisons unchanged.

[Z](../../../../measurements/samples.md) (`strong.tsv`) takes the first maximal prior. It pays for one menu, including the heuristic, with no leaf evaluation. In Dots the informed menu previews all 16 edges. Over 1,024 choices it cost 16,384 placements and 0.687 ms against 3,577,588 placements and 168.736 ms for M16. No learned policy inference enters those times. Each direct choice repeats across four conditions on a start.

With a uniform prior, Dots regret was 1.656 for Z and 1.001 for M16. With the [informed prior](../divisor/boxes.md), it was 0.391 for Z, 0.602 for M16 and 0.798 for T16. W4 narrowly beat Z with four continuations at 32 visits. With informed priors, M also lost to Z on mean regret in scheduling and delivery despite more optimal hits. In delivery, moving from 32 to 128 visits with a correct prior raised M regret from 3.79 to 10.09 under the wrong leaf forecast. Under the correct forecast it fell from 1.50 to 0.66.

All 247 extra Dots hits over T16 came from 148 starts with an immediate capture. They supplied 527 of the 533 extra boxes. Z with the informed prior was optimal on 147 of those starts. In 592 comparisons, M kept that action 405 times and switched to a tied highest prior 83 times with no payoff change. It chose a strictly lower prior 104 times, losing on every switch, including 19 severe losses. The groups depend on the final action. They do not test a policy that forbids switching.

[Early cuts](mechanism.md) explain why changing the backup alone has limited scope. At 32 visits, 62 of the 68 lower-prior losses had already lost every optimal candidate before M could change a value. A new test should compare early evaluation and elimination against the direct prior, especially when a capture is possible.

## Reproduction

Use `scripts/test/compute backups` with the [measurement cache](../../../../measurements/README.md) for the registered review and both later checks. For a fresh run from the measured `compute-backups` source export use Rust, Clippy, and Python 3.12 or newer. The last command checks the original non-clock decisions and writes the new times separately. No saved measurements enter this replay.

~~~sh
d=crates/bench/compare/compute/width/backups
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/backups.XXXXXXXX")
python3 -BS "$d/test_study.py"
python3 -BS "$d/test_strong.py"
python3 -BS "$d/build.py" --work "$w/check" --check
python3 -BS "$d/build.py" --work "$w/run"
python3 -BS "$d/review.py" --worker "$w/run/worker" --records "$w/replay" --fresh "$w/tables"
~~~
