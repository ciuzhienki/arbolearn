# Experiments of Stage 5 (Baselines)

These experiments decided the questions of the stage 5 exit gate: noisy values with flat priors, tracking at the root, and halving to tracking. The protocol and the decision rules, written before the runs, are in `docs/verification.md` (baselines). All games are 9 by 9 Go under Tromp-Taylor rules with komi 7.5, refereed by `medit match`, at 800 visits per move with one random playout per evaluation and packets of one visit.

Every search of the library in these records ran with lateral spill, its default until 14 December 2026, unless a command or an experiment sets the spill itself. To reproduce them under the later default, `Spill::Root`, add `spill=lateral` to the options of the library in `medit`, or set `spill: Spill::Lateral` in code.

## PUCT by Water-Filling

The stage built PUCT as a rule of interior nodes, `Interior::Puct`, with the conventions of the `medit` engine, so that a match against `medit` checks the implementation against a known engine:

- Raw values for the player to move.
- The factor `c * sqrt(1 + n)` over the visits of the node, with those in flight.
- Unvisited edges valued at the value of the node less `fpu * sqrt(visited prior)`.
- `c = 1.25` and `fpu = 0.2`.
- The most visits played at the root.

A test checks that, with one visit per packet, it gives exactly the visits, the played action, and the value of a plain sequential PUCT on tic-tac-toe and Othello. UCT and the tracking of `pi_bar` were not built, because no question needed them.

The `bench` engine gained options for the arms below and a player of random moves. The first run of the precondition counted wins by forfeit, because that player drew moves from the actions legal by the Markov core, some of which superko forbids. It now checks each move on the path, and the precondition was played again.

## Precondition and Calibration

| Arm | Against Random Moves | Against `medit` PUCT with Random Playouts |
|---|---|---|
| A, tracking inside, halving over 16 at the root | 40 of 40 | 6 of 40 |
| B, PUCT at every node | 40 of 40 | 13 of 40 |
| C, A with jittered priors | 40 of 40 | 3 of 40 |
| D, A with `sigma` fixed at a scale of 5 | 40 of 40 | 0 of 40 |

Every arm passes the precondition. In the third stage the default engine won only 12 of 20 games against random moves; that run preceded a fix after which a halving candidate whose lines are all illegal under superko no longer stalls the search. Stalls of that kind would explain lost games, but no run isolated the cause.

Arm B won 13 of 40 against `medit`, inside the range of 12 to 28 that the rule allows for a correct implementation, so no fault was declared. It won 3 of 20 games as Black and 10 of 20 as White, an asymmetry that 40 games cannot resolve.

## Noisy Values with Flat Priors

Arm A passes the precondition, so by the rule the statement is rejected: tracking with uniform priors and single playouts does not collapse below the strength of random moves. The rule was weaker than the question. Against `medit`, the default won 6 games of 40 in the first runs and again 6 in the corrected evaluation configuration below, while PUCT won 13, a difference that 40 games do not separate (Fisher's exact test, two-sided p about 0.11). Jittering the priors with the draws on and fixing the scale of `sigma` made the engine weaker in the first runs. The weakness that the matches suggest is registered as a narrower open question, tracking under noisy evaluations, for the strength tests.

All arms tied on the precondition, which the rule did not foresee, so the tests below used the default arm A, chosen before they ran.

## Evaluation Configuration

A review after the first runs found that the engine left the Gumbel draws on in every move, so a halving root chose its move with noise while the interior rule at the root chose without, which confounded the comparisons of the root. The second runs turned the draws off and were invalid in turn: with uniform priors and no draws, every candidate of halving ties, ties go to the lower index, and the engine considered only the first 16 points of the board, its first two lines, in every move. Its 2 wins of 40 against `medit`, the 18.2 % that tracking at the root won against it, the 46.0 % of the extension, and the 51.0 % of keys measured that degenerate engine and are discarded.

Before the third runs, the rules fixed the evaluation configuration: the default with jittered priors, which breaks the ties among candidates at random, and no draws in the final choice. That configuration won 40 of 40 games against random moves and 6 of 40 against `medit`, and the comparisons below ran with it on fresh seeds.

## Tracking at the Root and Halving to Tracking

`abtest` played 200 pairs of games for each comparison, sharing a random opening of 6 plies with colors swapped. `--compare root` set the interior rule at the root against halving over 16 candidates. `--compare extend` set halving over 400 visits extended by 400 visits under tracking at the root, with statistics kept, against halving over 800 visits known in advance.

| Comparison | Run | Games | Win Rate of the First Setting | 95 % Interval |
|---|---|---|---|---|
| Tracking at the root against halving | First, draws on | 400 | 7.0 % | 4.6 to 9.4 % |
| Tracking at the root against halving | Third, evaluation configuration | 400 | 15.5 % | 12.1 to 18.9 % |
| Halving 400 then tracking 400, against halving 800 | First, draws on | 400 | 59.8 % | 54.9 to 64.6 % |
| Halving 400 then tracking 400, against halving 800 | Third, evaluation configuration | 400 | 47.0 % | 41.9 to 52.1 % |

- Tracking at the root: The upper bound of the third run is below 50 %, so it is rejected. With single noisy playouts, a target that sharpens with the visits concentrates the root on lucky actions, and halving, which compares candidates only at equal visits, does not.
- Halving to tracking: The interval of the third run contains 45 % and 50 %, so the question stays open. The first result, which would have adopted it, came from the draws in the final choice of halving, which the extension did not have.

## Path-Dependent Values

The re-test that the third stage left pending ran with `abtest --compare keys` in the evaluation configuration, the engine with keys against the same engine without, under the rule of the Go measurements.

| Comparison | Games | Win Rate with Keys | 95 % Interval |
|---|---|---|---|
| Keys against no keys | 400 | 48.8 % | 43.6 to 53.9 % |

The interval contains both 45 % and 50 %, so by the rule the question stays open with these numbers, and keys stay provisionally, as after the third stage, whose 1200 games gave 49.3 % with an interval from 46.6 to 52.1 %.

## Review

A review by a second model after the first runs found these faults, all fixed:

- The Gumbel draws in evaluation play, described above. Its first fix, turning them off, exposed the ties among candidates with uniform priors; a consultation found that before the commit, and the third runs used jittered priors.
- PUCT froze exact children as the tracker does, so in a game with bounds its most visited action could skip a proven draw. Freezing now applies to the tracker only.
- After an extension, the engine sampled opening moves by the visits of the second search alone, and fell back to the last action when no visit was new.
- `abtest` ignored `--seed` for the engines, accepted unknown comparisons silently, and could not set the root of the PUCT arm.
- `allocate_puct` allocated a vector on every call.

It also noted that the engine and `medit` differ in more than the allocation: the engine resets visits between moves while keeping evaluations, and it searches a graph. The match against `medit` therefore checks the implementation, not the allocation alone.

## Caveats

- Random playouts are a weak and noisy evaluator. A network gives sharp priors and smoother values, which is the case that the tracker serves, and that half of the question on noisy values moves to the strength tests.
- The matches against `medit` are 40 games each, enough to detect a broken implementation, not to rank the arms finely.
