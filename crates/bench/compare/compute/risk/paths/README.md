# Paid Calibration for Reachable Goals

**Keep the existing defaults.** At two matched call budgets, directing extra samples to states with no observed route reduced true traps and improved mean return against tuned uniform sampling. The quarter round cost 118,784 extra calls over the initial policy B. It left 121 traps under directed sampling A and 152 under uniform sampling U, against 124 for B. Both budgets failed the registered veto on newly severe losses. This result concerns primitive calibration in two known tasks. It does not establish a tree search improvement or transfer to an unseen task.

## Design and Costs

The [protocol](protocol.md) fixes the hypotheses, five equally weighted bands, seed commitments, and decision rule. The two blind panels each contain 512 blocks of five independent noise levels and observation banks. The intervention A targets states with no observed path in the union of primitive actions. The tuned control U gives priority to the least sampled pairs. They share the same tie order and finite planner, including the same repair of routes in the observed graph. The [selection table](../../../../measurements/samples.md) (`selection.tsv`) records the two-stage choice from 480 development and 480 validation tasks. A quarter round selected Random over Spread by just one validation trap, 13 against 14. U and R therefore give exactly the same paired evidence at that budget. Keeping both rows in the intersection rule adds no independent support. A half round selected Spread. Group had the best validation mean return at both budgets but had already been eliminated for its development trap counts. The control is tuned for traps first. The results leave open how A would fare against uniform sampling tuned solely for return.

There are 4,455,424 physical samples including the entire unused reserve, with 703,488 in selection. Each policy pays twice the number of primitive pairs. Initial sampling requires 296 calls on Cliff and 108 on Bridge. A quarter round brings those totals to 333 and 122. A half round brings them to 370 and 135. Extra calls are integer ceilings. The budget matches simulated transitions. The directed scheduler also performs more graph checks, 14,900 against 10,415 over 5,120 quarter-round tasks and 18,056 against 10,405 over the half round. No skill, tree search, or planning during execution is included. Each deployed primitive requires one lookup.

[Costs](../../../../measurements/samples.md) (`costs.tsv`) aggregate by phase. Across the four phases there were 10,796,268 logical calls including repeated controls. To reconstruct the blind total, sum calls in the matrix for R, U, A, B, StopU, and StopA. The other readouts share those observations. The selection table gives the corresponding phase totals by summing the three orders and two budgets. Only the matrix reports blind graph and solver work by method. There are no separate method timings. The four elapsed times total 16.80 seconds on one core, including forward and backward verification. The two collection commands including compilation, compression, selection replay, and analysis took 7.63 and 44.52 seconds, respectively. Offline review against a separate verified copy took 22.40 seconds. These shared wall times do not support per-method speed comparisons.

## Matched Comparisons

Each row summarizes 5,120 paired tasks. A trap means a reachable closed class outside the goal under the actual dynamics. A missing observed path can occur even when the deployed policy has no true trap. Return counts every step and fall over 64 steps. The planner's terminal preference is excluded.

| Extra | Method | Calls | Missing Paths | Traps | Locked at Reset | Severe | Return | Success | Any Fall | Further Falls | Reset Steps | Steps |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| None | B | 937,984 | 299 | 124 | 51 | 96 | −119.86 | 83.44% | 31.07% | 0.562 | 3.33 | 33.51 |
| Quarter | U = R | 1,056,768 | 221 | 152 | 55 | 80 | −117.79 | 82.78% | 31.79% | 0.540 | 3.48 | 32.84 |
| Quarter | A | 1,056,768 | 146 | 121 | 29 | 68 | −114.50 | 83.21% | 31.71% | 0.509 | 3.17 | 32.70 |
| Half | R | 1,172,480 | 167 | 113 | 37 | 63 | −111.33 | 84.24% | 31.25% | 0.490 | 3.23 | 31.87 |
| Half | U | 1,172,480 | 156 | 90 | 46 | 64 | −111.85 | 84.54% | 31.27% | 0.498 | 3.40 | 31.62 |
| Half | A | 1,172,480 | 104 | 72 | 24 | 56 | −109.99 | 84.80% | 31.25% | 0.480 | 3.12 | 31.52 |

Against U, A removed 32 traps and introduced one at the lower budget, with net reductions of 18 and 13 by panel. At the higher budget it removed 18 without introducing any, with net reductions of 12 and six. The respective reductions in percentage points were 0.605 [0.389, 0.822] and 0.352 [0.191, 0.513]. Exact directional p-values were 3.96e−9 and 3.81e−6 under exchangeable signs. Mean return differences were +3.290 [0.959, 5.621] and +1.862 [0.224, 3.500]. Brackets show approximate paired 95% intervals over independent blocks. The one-sided level per budget was 0.025, with all gates required against both controls. Against R at the higher budget, return changed by +1.346 [−2.418, 5.109], failing the lower limit of −1.

The [band comparisons](../../../../measurements/samples.md) (`bands.tsv`) show why net counts alone mislead. Against U, noisy Cliff removed 14 severe cases and added two at a quarter round. A half round removed nine and added one. The exact upper limits on newly severe probability were 0.704% and 0.543%, both above 0.5%. Even one new event in 1,024 blocks fails this veto. Against R at a half round, there were 27 new and 34 removed severe cases across bands. Within delayed Bridge against R, A removed 17 traps on balance and gained 0.374 return but lost 4.197 in the worst 5% mean. It added 12 severe cases and removed ten there. Along with these safety failures, the half-round return interval against R crossed the −1 limit. At a true new severe rate of 0.3%, just 4.6% of samples of 1,024 tasks would have zero events and pass that one veto. This criterion has low power and does not establish that the true rate exceeds 0.5%. The [paired gates](../../../../measurements/samples.md) (`gates.tsv`) retain failed comparisons, including duplicate rows for the lower budget.

## Counterexamples and Alternative Plans

In noisy Cliff on blind panel two, block 250, quarter-round A observed three harmless waits for action 2 at reset. It chose that action and never left reset. The true law allowed a fall back to reset. Expected further falls reached 18.804 and return was −2,024.57 against −116.41 for U. Both lacked observed paths from 19 states. In panel one, block 445 at the quarter round, and panel two, block 348 at the half round, A had complete observed paths. It still chose action 1 at reset after observing two falls and just one departure among three or four trials. Returns were −1,111.19 and −1,000.97. All three severe additions against U already occurred before the repair and had the same return after it.

In noisy Cliff alone, B lacked empirical paths in 148 tasks. Its deployed policy had no route from reset in 90 tasks, and a trap was reachable in 94. These last two counts concern the true dynamics.

The initial Bridge policy had zero true traps under the recorded action order. At equal scores the planner prefers action 0, which can advance, over action 2, which always waits. A [later check](../ordercheck/README.md) on the separate Wait panels found 121 traps in the three original Bridge bands for B after reversing only ties between identical observed waits. The quarter-round U and A policies had 90 and 84 across the three Bridge bands. Coverage can improve even as a fitted action changes to waiting. In delayed Bridge on panel two, block 357, quarter-round A escaped a trap and raised success from zero to 64.54%. Expected return fell from −64 to −175.10 because progress exposed failures. Against U, the delayed band lost 0.274 and 0.063 mean return at the two budgets. The middle band tied at both budgets. Rare Bridge tied at the lower budget and removed one trap at the higher budget.

The [complete matrix](../../../../measurements/samples.md) (`matrix.tsv`) gives pooled blind counts by band. Cap 4 denotes a quarter, 2 a half, and 0 the initial or first-route variants. Missing counts tasks without a path from every state in the empirical union. Absent counts no true route from reset. Lock requires reset to be a closed singleton. Stay is the 64-step probability of never leaving reset. Tail averages the worst 5% of task returns in a band. Calls, steps, graph checks, edits, and solves are totals. The raw, repaired, and shortest path rows carry the same shared fitting counters. Read these as counters for the entire shared fit. For example, the 158 edits and 1,120 solves on the quarter-round delayed RawA row occurred in the subsequent repaired and shortest path stages. RawA itself applies no edits and needs no linear solve. Only the shortest path readout needs linear solves. The fallback column counts numerical failures. Empirical gaps that instead require partial repair appear under missing.

* Removing finite repair from A raised trap counts from 121 to 171 and from 72 to 99, but improved mean return by 0.71 and 0.14. The repair changes the objective in practice.
* The shortest path variants SU and SA used partial repair when a proper empirical policy was unavailable. There were no numerical failures. SA matched the trap counts of repaired A. It increased success by 0.21 and 0.28 percentage points, with 14 and 11 more severe cases.
* Stopping at the first complete graph removed every true trap in both arms. StopA needed 14,820 additional calls and 25,318 graph checks against 25,800 calls and 36,278 checks for StopU. Its mean return was −113.03 against −112.09 and it had 70 severe cases against 66. On delayed Bridge, StopA had 48 severe cases and −108.54 return, against 43 cases and −103.42 for B. These uneven costs allow only a descriptive comparison.

An observed route establishes no lower bound on progress within 64 steps. The evidence also cannot distinguish a harmless wait from a rare unseen fall with confidence. A follow-up should test whether acting on the observed cost of staying and departing reduces these failures without forcing unsafe movement.

## Reproduction

From the repository root, use Python 3.11 or later with its standard library and a Rust 2024 compiler. Collection used Python 3.15.3 and rustc 1.101.0 on Linux x86-64, pinned to logical CPU 4. No network, Cargo build, or training checkpoint is required. The source inventory records the actual measured files. The temporary build exposes the existing forward evaluator inside the executable. It leaves project sources unchanged.

```sh
p=crates/bench/compare/compute/risk/paths
python3 -BS "$p/tests/test_paths.py"
sha256sum --check --quiet "$p/source.sha256"
```

For a full offline audit, set `records` to the directory containing the four restored streams and their four elapsed times. Missing, extra, or modified files fail review. The executable replays only the stored outcomes and does not sample a new transition. Recorded elapsed times are checked against their digests and excluded from fresh-run equality.

```sh
python3 -BS "$p/run.py" --records "$records"
```

To regenerate from scratch without any previous measurements, use an empty records directory. Selection runs before either blind panel. The driver recomputes and checks the chosen fixed controls before generating the blind tasks, then requires matching deterministic summaries.

```sh
work=$(mktemp -d archives/lab/risk-paths.XXXXXXXX)
TMPDIR="$work" python3 -BS "$p/run.py" --phase repeat --records "$work/records"
```

Each compressed phase stream has one bank line per task with its zero-based index, hidden noise level, and eight hexadecimal bytes per primitive pair. Each byte contains the destination in its low six bits and a fall flag in bit six. The following six selection or seventeen blind rows contain the cap denominator, method, tie order, total calls, missing states, graph checks, edits, solves, a dot followed by the ordered extra calls in hex, the frozen policy, three true support flags, and six exact deployment outcomes. Each extra call selects the next observation for its pair. The first two draws at every pair are implicit and charged.

The independent forward and backward evaluators agree within 1e−8 on all eleven scores per policy. The six reset metrics enter this analysis. Python checks the deployment support flags, final empirical graph, and per-pair charge ceiling for every row and the priority constraints at every draw on each phase's first block. Exact byte replay uses the same fitting implementation. The small tests cover singular cycles, pure waits, costly movement, a first observed rare failure, and a budget overrun.
