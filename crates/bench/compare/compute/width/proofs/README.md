# When Delaying Elimination Costs a Winning Proof

**Keep the current default.** At 64 visits the selective rule retained 1,029 of the 1,214 Hex winning certificates that disappeared under the longer schedule. It improved mean payoff over ordinary search on both games and met the severe loss limit against that control. It exceeded the work limit on Hex. Validation selected Long among the fixed schedules. On the blind panels Long earned more than the selective rule in both games.

## What the Rule Sees

The [earlier comparison](../schedule/README.md) suggested that postponing a cut could improve the average move while interrupting a proof. We used the earlier games to explore possible signals. The [protocol](protocol.md) records that exploration and the resulting rule. New development and validation sets selected a fixed control. Two new blind panels supplied all comparisons below.

Native plans 64 visits. Long plans 96 but pauses at 64. With nine legal moves, the [first quota](../../../../../../src/alloc/_halving.rs) grows from one visit per move to two. A premature cut can discard a good move when many moves look promising. Conversely, a delay can divert visits from the move that would establish a win.

**Guard** forecasts the first random continuation for each move in board order. It uses Long only if at least three quarters win for the mover. It stops probing as soon as the answer is known, keeps Native at a terminal probe, and skips probing with two moves. The [worker](proofs.rs) stores each forecast for its first use in the chosen search. Guard never sees a control search or the offline solver. We checked that every forecast was consumed once and that actions, bounds, visit allocations, evaluation rows, and rollout counts matched the chosen fixed schedule.

A terminal probe counts as an extra move and needs no forecast row. With one visit per packet, [the first round](../../../../../../src/search/_root/_quota.rs) favors unvisited moves. Their uniform priors and identical initial scores give board order. Each first child has a distinct key. Its first evaluation supplies only a rollout, so a child that permits further play cannot provide a winning proof on that visit. An Othello placement resets the pass count. In Hex the first terminal probe wins immediately. Across all sets we checked all 16,364 such probes, including 12,552 on the blind panels. Every arm stopped on that move, with one visit per probed move and no other visits.

**Shift** rotates the same decisions to delay within groups of eligible positions with the same number of moves, charging every probe. This comparison tests the signal while holding the delay count fixed. No exchange was available at 32.92% of Othello positions and 30.66% of Hex positions. The two methods used the same horizon on 70.03% and 79.62% respectively, including rotations where the assigned horizon did not change. Guard delayed on 13,845 Othello positions and 5,035 Hex positions.

## Proofs and Payoff

Each task had 40,960 blind positions with nine empty squares. We retained all boards. Exact payoffs varied across legal moves on 17,335 Othello and 19,131 Hex positions. We found no repeated boards in the [four sets](../../../../measurements/samples.md) (`groups.tsv`). The mover earns 1 for a win, 0 for a draw, and −1 for a loss with optimal continuation. Zero plays the first legal move at no search cost. Both tasks [selected Long](../../../../measurements/samples.md) (`selected.tsv`) over the 64 and 80 plans. Guard was outside that selection. In Othello its validation mean of 0.08936 slightly exceeded Long's 0.08887. Their order reversed on the blind panels.

| Method | Othello Mean | Othello Certified Wins | Hex Mean | Hex Certified Wins |
| --- | ---: | ---: | ---: | ---: |
| Zero | −0.06072 | 0 | −0.32212 | 0 |
| Native | 0.09175 | 4 | 0.33179 | 17,530 |
| Middle | 0.09729 | 1 | 0.35967 | 16,843 |
| Long and Tuned | 0.10225 | 0 | 0.36289 | 16,834 |
| Guard | 0.09470 | 3 | 0.34287 | 17,593 |
| Shift | 0.09756 | 4 | 0.33726 | 17,402 |

We require a lower bound of +1 on the chosen move to count a **certified win**. The search can also prove which action to take without proving its value. On Hex, Native solved 21,416 decisions, including 17,548 that won offline. Of those winning decisions, 18 lacked a winning certificate. In the [matrix](../../../../measurements/samples.md) (`matrix.tsv`), `solved_wins` counts solved decisions that won and `cert` counts winning certificates.

### Why Proofs Disappeared

Long lost 1,214 of Native's Hex certificates and gained 518 others. In 1,212 of the 1,214 losses, Long gave fewer visits to the move Native certified. The [allocation records](../../../../measurements/samples.md) (`mechanism.tsv`) distinguish two patterns.

| Native Move in Long's Last Shortlist | Certificates Lost | Fewer Visits | Win to Loss | Certificates Back by 96 |
| --- | ---: | ---: | ---: | ---: |
| Present | 989 | 987 | 4 | 713 |
| Absent | 225 | 225 | 64 | 112 |

Most missing certificates involved a move still on the shortlist, yet 64 of the 68 reversals came from moves outside it. Membership reflects the last allocation. A cut, a different line, or the timing of a proof can change it. The association alone cannot establish what directing one extra visit to a specific move would achieve.

As a descriptive check we let Long finish its original schedule on the same graph. Across **all** blind Hex positions this used 560,462 extra visits. Among the 1,214 positions that lost a certificate, 275 had already solved the decision. Continuing just the remaining 939 in this subset accounted for 11,001 extra visits, 5,929 more evaluation rows, and 20,381 rollout steps. It restored 825 certificates, including 758 on the original move. Before continuation 1,146 choices won and 68 lost. Afterwards 1,177 won and 37 lost. Counting the archived actions against the legal labels shows 32 recoveries and one new reversal. All four Othello choices with a missing certificate won both before and after continuation. Two regained their certificates. Neither group had any draws.

Guard lost 185 of Native's Hex winning certificates and gained 248 new ones. Of those 185 positions, 14 turned from wins into losses. Retaining 1,029 certificates by following Native in those cases gives limited evidence about the forecast on its own. Guard delayed on just 12.29% of Hex positions. Shift provides a comparison at the same frequency among eligible groups. Its net certificate rate rose 0.154 percentage points against Native, 1.853 against Long, and 0.466 against Shift. All three gains passed the [corrected tests](../../../../measurements/samples.md) (`tests.tsv`). Native certified only four Othello wins, leaving very little information about retaining proofs there. No Othello proof gain passed. Most severe losses still arose without a winning certificate. On Hex, even restoring every certified win for free would leave Long with 453 affected pools against Native.

### What a Higher Average Costs

Each row compares the first method with the second. Payoff intervals are marginal 95% intervals from paired pools of eight games. We used one Holm family of 24 tests for payoff and certificate differences. The loss columns count individual wins turned into losses and the number of pools with any such event among 5,120. Exact upper limits cover the twelve risk comparisons together. The 5% limit allows 215 affected pools. The registered family retained both Tuned and Long even though their outcomes coincide.

| Game | Comparison | Payoff Gain and Interval | Adjusted Probability | Wins Lost | Recovered | Loss Pools | Risk Upper Limit |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Othello | Guard vs Native | +0.00295 [0.00116, 0.00475] | 0.0112 | 130 | 184 | 128 | 3.13% |
| Othello | Guard vs Long | −0.00754 [−0.01051, −0.00457] | <0.0001 | 490 | 366 | 462 | 10.13% |
| Othello | Guard vs Shift | −0.00286 [−0.00489, −0.00082] | 0.0415 | 226 | 171 | 220 | 5.10% |
| Othello | Guard vs Zero | +0.15542 [0.14901, 0.16183] | <0.0001 | 758 | 3,575 | 710 | 15.19% |
| Othello | Long vs Native | +0.01050 [0.00705, 0.01395] | <0.0001 | 496 | 674 | 477 | 10.44% |
| Hex | Guard vs Native | +0.01108 [0.00905, 0.01312] | <0.0001 | 111 | 338 | 110 | 2.74% |
| Hex | Guard vs Long | −0.02002 [−0.02342, −0.01662] | <0.0001 | 847 | 437 | 797 | 16.95% |
| Hex | Guard vs Shift | +0.00562 [0.00332, 0.00791] | <0.0001 | 236 | 351 | 231 | 5.33% |
| Hex | Guard vs Zero | +0.66499 [0.65567, 0.67431] | <0.0001 | 121 | 13,740 | 118 | 2.92% |
| Hex | Long vs Native | +0.03110 [0.02716, 0.03505] | <0.0001 | 548 | 1,185 | 511 | 11.13% |

Guard had 111 Hex reversals against Native. Fourteen started from certified wins and 97 from wins without certificates. All 130 Othello reversals came from decisions without a winning certificate. Guard also turned 50 Othello wins into draws and 28 draws into losses. The [paired table](../../../../measurements/samples.md) (`paired.tsv`) separates these declines from severe flips. A risk upper limit just above 5% leaves the safeguard unresolved.

The [cases](../../../../measurements/samples.md) (`cases.tsv`) give zero-based pool and slot indices within a panel and game. A certified decline includes a win reduced to a draw if present. All listed certified declines here were complete reversals.

- In Hex panel A, pool 12, slot 2, Native certified square 7 after 48 visits, including 17 to that move. Seven of Guard's first eight forecasts won. Long gave square 7 only two visits and chose losing square 1. It kept that choice even at 96.
- In pool 31, slot 3, Long certified square 7 after 59 visits. Three losses in the first five forecasts kept Guard on Native. It chose losing square 16.

## Work and Interpretation

The work test allows a 2% increase per panel in visits, rows, rollout steps, and rollout steps plus the extra moves played to probe the children. The probe cost matters even when cached predictions save every repeated evaluation.

| Game | Method | Visits per Root | Rows | Rollout Steps | Extra Moves | Microseconds |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Othello | Native | 64.00 | 64.12 | 553.56 | 0 | 81.74 |
| Othello | Long | 64.00 | 64.05 | 564.89 | 0 | 81.03 |
| Othello | Guard | 64.00 | 64.10 | 557.24 | 3.81 | 82.19 |
| Hex | Native | 39.30 | 36.35 | 154.63 | 0 | 91.66 |
| Hex | Long | 39.00 | 36.57 | 160.86 | 0 | 85.62 |
| Hex | Guard | 39.33 | 36.47 | 156.30 | 5.18 | 92.22 |

Guard passed against Native on Othello, where total rollout and probe steps rose 1.37% and 1.34%. On Hex, rollout steps alone rose 1.09% and 1.08%. Counting probe moves raised these figures to 4.44% and 4.42%. Long exceeded the limit against Native with up to 2.05% more rollout steps in Othello and 4.05% in Hex. Against Shift, Guard met the work condition on both games. Matching the signal to the board improved Hex payoff and hurt Othello payoff. Neither comparison passed the risk limit. These results cover the tested random endgames, uniform priors, and one rollout per evaluation.

Across all four sets we ran 425,984 searches, with 21,946,198 visits, 21,393,042 evaluations, 152,554,454 rollout steps, and 478,360 probe moves. This includes 73,728 fixed searches for selection, costing 3,783,266 visits, 3,689,168 evaluations, and 26,389,694 rollout steps. Diagnostic continuations cost an additional 2,428,557 visits, 2,234,429 evaluations, and 13,559,895 rollout steps. To sum actual costs add the Native, Middle, Guard, and Full rows of the matrix. Full includes Long and its continuation, including cumulative decision time. Shift has no time measurement. Tuned copies the selected trajectory.

## Reproduction

Use Rust 1.101.0, Cargo in offline release mode with the locked workspace, and Python 3.15.3 to match this run. We compiled the worker with `rustc --edition=2024 -O` and ran one worker on [HW4](../../../../measurements/hardware.md) under x86-64 Linux. CPU 0 reported the `powersave` governor. The worker had no dedicated core. Competing jobs and frequency changes can affect time. We timed setup through recommendation, including the probe. The clock excludes disposal, exporting diagnostics, and exact solutions. Across all sets the decisions took 37.634 seconds, including 0.443 seconds within the probes. Continuations took another 4.912 seconds. Drawing took 0.286 seconds and solving took 23.804 seconds. We completed the original collection in one attempt.

For a fresh run from the repository root, no measurement archive is needed. The commands create a private build tree and new streams.

```sh
d=crates/bench/compare/compute/width/proofs
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/proofs.XXXXXXXX")
python3 -BS "$d/test_proofs.py"
python3 -BS "$d/build.py" --work "$w/build" --check
python3 -BS "$d/build.py" --work "$w/build"
python3 -BS "$d/review.py" --collect "$w/build" --records "$w/records" --out "$w/results"
```

Add `--seeds "$d/seeds.json"` to the last command for the published positions. To review the archived run, set `r` to its restored records directory and use the corresponding source snapshot.

```sh
python3 -BS "$d/review.py" --records "$r"
```

After a new run on the published seeds, add `--repeat "$w/records"` to this review command to compare all fields except clocks. [Source hashes](source.sha256), [commitments](../../../../measurements/samples.md) (`registration.json`), [the selection lock](../../../../measurements/samples.md) (`frozen.json`), and [record hashes](records.sha256) bind the inputs and outputs. These local commitments have no independent custodian.

The independent [Othello](../endgame/oracle.rs) and [Hex](../schedule/hex_check.rs) solvers replayed 106,496 paths and checked 795,191 legal move labels. We verified a separate backup and repeated the whole collection on the same seeds. Every field except the clocks matched. This checks reproducibility on one host and adds no new observations. An independent reader reconstructed the pool assignments, both endpoints, and severe reversals. Student probabilities from the incomplete beta function and direct binomial sums using `mpmath` 1.4.1 at 36 digits agreed with the reported tests and risk limits. The ordinary review needs only Rust and the Python standard library.
