# Does a Second Chance Improve a Backup?

**A single redraw improved average decision quality in both stages. It missed the cost requirement on validation.** Keep visit averaging. The [registered rule](protocol.md) permits no further test on the two reserved panels. Greedy backup also deserves investigation on a new design. It was a diagnostic here.

## What the Search Knows

At a decision below the root, suppose we draw an edge in proportion to completed visits. Take its payoff if the mover likes it at least as much as the current visit mean. Otherwise accept an independent draw from the same distribution. The redraw policy W computes the expectation of this choice in one scan. No additional model evaluations enter the backup. Future search may follow a different path. Every method still counts the initial prediction once.

We used 32 development instances per task to [select fixed controls](../../../../measurements/samples.md) (`selected.tsv`). Each new instance has two priors, two continuation counts, and two budgets of 64 and 256 visits. On the same instance we compare W with the ordinary mean T under deterministic play. Both have a cap of 16 candidates. Every task uses the same number of instances. We divide each task's reduction in simple regret by its own mean T16 development regret H. The [paired intervals](../../../../measurements/samples.md) (`primary.tsv`) condition on these scales. They use a Bonferroni correction across four estimates within each stage.

## Does It Find Better Moves?

The initial screen of 128 new instances per task recovered 17.41% of H with an approximate joint 95% interval from 1.52% to 33.31%. It passed the quality test. The next table gives the [validation results](../../../../measurements/samples.md) (`pairs.tsv`) on 192 more instances per task. Each task contributes 1,536 paired choices. Regret uses optimal continuation after the first move. The last column counts severe reversals in both directions.

| Task | T Regret | W Regret | Recovered | Adjusted Interval | Severe Gains / Losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Othello | 0.06999 | 0.06510 | +11.90% | −14.09% to +37.90% | 19 / 11 |
| Dots and Boxes | 0.12348 | 0.09295 | +34.82% | +26.17% to +43.47% | 75 / 7 |
| Weighted tardiness | 0.00362 | 0.00333 | +8.82% | −4.93% to +22.57% | 2 / 1 |
| Equal task weight | - | - | +18.51% | +8.21% to +28.82% | 96 / 19 |

All 4,608 choices per method [visited an optimum](../../../../measurements/samples.md) (`matrix.tsv`). T chose one 2,720 times and W chose one 2,920 times. Dots and Boxes supplied 179 of the 200 extra hits. The gain in Othello amounts to 0.00488 of the full payoff range. On [board 5](../../../../measurements/samples.md) (`examples.tsv`) uniform priors and four continuations led W to play 62 for a loss at 256 visits. T played 1 for a win.

The gain averaged 18.76% of H at 64 visits and 18.27% at 256. Giving both methods a choice of four or 16 candidates left 14.75% with 6.50% more time. Against the best of eight fixed search controls chosen separately per task, the selected W policies gained 16.46%. A [direct scheduling control](../../../../measurements/samples.md) (`direct.tsv`) that tried each possible first job and then followed one dispatch rule still had lower first-action regret, 0.00191.

## Why the Experiment Stopped

The [cost ratios](../../../../measurements/samples.md) (`clocks.tsv`) compare total times within each task. W used 0.63% fewer model rows, 0.47% fewer simulated moves, and 4.41% more time after averaging the task ratios. That average met the limit of 5% extra time. Scheduling took 412.796 ms against 374.580 ms, a ratio of 1.10202 against the limit of 1.10. The median paired ratio was 1.03023. Removing the two pairs where either decision took over five milliseconds would give 1.03659. The [decision](../../../../measurements/samples.md) (`gates.tsv`) includes both pairs. This failure gives limited information about the typical overhead.

The [greedy control](../../../../measurements/samples.md) (`diagnostic.tsv`) M maximized the mover's edge value, weighting ties by visits. It passed the same numerical checks in both stages. It lost 6.35% of H on validation in Othello, turning 25 wins into losses and reversing 23. It gained 41.58% in Dots and Boxes and 12.64% in scheduling. A possible next test is whether greed still pays with biased leaf estimates, fewer visits, and tasks beyond these three families. The present experiment cannot establish that M generalizes better than W.

### Why the Prototype Needs Fresh Trees

Only the three bounded tasks on fresh trees are in scope. In the [two-edge example](checks.rs) the internal values under T, W, and M are 1/3, 1/2, and 2/3. Keeping statistics when that child becomes the root can retain an internal value instead of the ordinary root mean of 1/3. An overflow can trigger the library's recovery for ordinary means. That recovery has no rule for either experimental policy.

A rounded tie can also affect another player. Suppose three edges with one visit each return (0.5, 0), (0, 1), and (−0.5, 0). The mover uses the first coordinate. The middle offer equals its exact mean. Starting the first sum at 0.3 and subtracting that prediction at the end can put the calculated threshold just above zero. Rejecting the middle offer cuts the second player's continuation from 1/3 to 1/6. A general implementation would need a reliable comparison, consistent overflow handling, and a rule for changing roots.

## Reproduction

Use `scripts/test/compute redraw` with the [measurement cache](../../../../measurements/README.md). The [reader](assess.py) checks each opening, solution, action, early proof outcome, and table. It also checks the [commitments](../../../../measurements/samples.md) (`commitments.json`) and [source inventory](source.sha256). We recorded these locally before observing the positions.

For a fresh run in the measured `compute-redraw` source export, use Rust and Python 3.11 or newer. These commands write new measurements under `archives/lab/`. The last step checks the decision digests and reports the new times separately. Lower the thread count for a smaller CPU allocation.

~~~sh
d=crates/bench/compare/compute/width/redraw
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/redraw.XXXXXXXX")
python3 -BS "$d/test_redraw.py"
python3 -BS "$d/build.py" --work "$w/check" --check
python3 -BS "$d/build.py" --work "$w/run"
python3 -BS "$d/assess.py" --worker "$w/run/worker" --threads 4 --records "$w/replay" --fresh "$w/tables"
~~~
