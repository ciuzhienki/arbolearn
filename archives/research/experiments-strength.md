# Strength Tests with a Network

These matches settled the open question of tracking under noisy evaluations with a network and then separated the root from the interior. The protocol and the decision rule, written before the runs, are in `docs/verification.md` (strength).

Every search of the library in these records ran with lateral spill, its default until 14 December 2026, unless a command or an experiment sets the spill itself. To reproduce them under the later default, `Spill::Root`, add `spill=lateral` to the options of the library in `medit`, or set `spill: Spill::Lateral` in code.

## Harness

The network is the 9 by 9 network `checkpoints/go9` of `medit`, which runs on the GPU through Burn and CUDA, and the sandbox of the development machine reaches the GPU only through the `medit` binary. The library therefore entered `medit` as a dependency. A player `mcts,<options>:<network>` of `medit match` searches with the library and evaluates with the network, a new search for every move that keeps the evaluations of the last. Its game wraps the position of `medit`, whose legal moves already respect superko on the history it remembers, so it declares no key and the search builds a tree. Two unit tests in `medit` check the options and that values and priors reach the library in its conventions.

All games are 9 by 9 under Tromp-Taylor rules with komi 7.5, at 800 visits per move, packets of 8, and the first 8 plies sampled in proportion to the visits with Gumbel draws on, which are off afterwards.

## Calibration and Precondition

A smoke test of 8 games gave PUCT of the library 2 wins against the search of `medit` with the same network, too few to judge. The rule then asked for 40 games.

| Match | Games | Wins of the Library | Win Rate | 95 % Interval |
|---|---|---|---|---|
| PUCT of the library against the search of `medit` | 40 | 16 | 40.0 % | 26.3 to 55.4 % |
| Tracker of the library against random moves | 40 | 40 | 100 % | 91.2 to 100 % |
| PUCT of the library against random moves | 40 | 40 | 100 % | 91.2 to 100 % |

16 wins lie inside the range of 12 to 28 that the rule allows, so the harness was accepted, and both arms pass the precondition. The library and `medit` still differ in reuse between moves, which `medit` keeps and the library resets while keeping evaluations, and in how visits in flight count, by virtual loss in `medit` and only in the exploration term here.

## Tracker against PUCT

| Comparison | Games | Win Rate of the Tracker | 95 % Interval |
|---|---|---|---|
| Tracking inside with halving over 16 at the root, against PUCT at every node | 200 | 32.5 % | 26.4 to 39.3 % |

The tracker won 27 of 100 games as Black and 38 of 100 as White. The upper bound is below 50 %, so by the rule the tracker is weaker than PUCT with a network too, and the statement that a network does not need PUCT is rejected.

## Root against Interior

The rule for this match was written after the comparison above and before its run.

| Comparison | Games | Win Rate of Halving at the Root | 95 % Interval |
|---|---|---|---|
| PUCT inside with halving over 16 at the root, against PUCT at every node | 200 | 54.0 % | 47.1 to 60.8 % |

Halving at the root won 43 of 100 games as Black and 65 of 100 as White, an estimate of +28 Elo, from -20 to +76. The lower bound is at least 45 %, so by the rule the root costs nothing, and the loss of the tracker lies in the rule of interior nodes.

## Interpretation

Halving over 16 candidates at the root, which spends at least `800 / (4 * 16)`, about 12 visits, on each candidate in its first phase however weak its prior, plays at least as well as PUCT at the root with this network. The 32.5 % of the default engine therefore comes from tracking the improved policy below the root. The network learned its priors from the visits of PUCT, so its policy may suit PUCT inside, and the constants of `sigma`, `c_visit = 50` and `c_scale = 0.1`, come from `mctx` without tuning. These remain the subject of the open question on the default rule of interior nodes.

## Standardized Transform

The transform `Transform::Standardized`, which beat the default under single random playouts on Othello endgames ([tracking under noisy values](../../docs/open-questions.md#tracking-under-noisy-values)), played the comparison as arm D under the rule in `docs/verification.md` (strength), written before its run: `medit match --a 'mcts,transform=standardized,reuse=reset:checkpoints/go9' --b 'mcts,interior=puct,candidates=0,reuse=reset:checkpoints/go9' --games 200 --visits 800 --batch 8 --rule tromp-taylor --sample-plies 8 --jobs 8`, with logs in `logs/strength-d/` of `medit`. It ran on a build from before a review fixed the transform on chance nodes, before its first sample, and in rounding, none of which arises in this match beyond the first visits of a search.

| Comparison | Games | Win Rate of the Standardized Tracker | 95 % Interval |
|---|---|---|---|
| Tracking inside with the standardized transform and halving over 16 at the root, against PUCT at every node | 200 | 37.0 % | 30.6 to 43.9 % |

It won 32 of 100 games as Black and 42 of 100 as White, an estimate of -92 Elo, from -142 to -43. The upper bound is below 50 %, so by the rule the standardized tracker is weaker than PUCT with a network too. Its 37.0 % lies 4.5 points above the 32.5 % of the default tracker, within the overlap of the two intervals.

Two runs on the CPU then looked for the loss in a setting that is cheap to vary, with the sharp static evaluator of the endgame experiments standing in for a network, and found none. On 1000 Othello endgames of seed 3, PUCT played 81.4 and 84.3 % optimal moves at 256 and 1024 visits, against 82.2 and 84.6 % for the default tracker, a difference within chance. In full games of Othello from 100 random openings of 6 plies, each played with both colors, without a key or bounds as the Go game of `medit` has none, the default tracker scored 63.5 % against PUCT at 256 visits and 47.0 % at 800, and the standardized one 51.0 and 55.5 %. With packets of 8 for both arms, as in the Go matches, the default tracker scored 69.8 and 52.8 % and the standardized one 61.2 and 57.8 %, so packets do not bring the loss either. The loss is therefore bound to Go or to this network, whose policy learned the visits of PUCT, and not to tracking as such, nor to noise in its values.

## Strength of the Transform

A diagnosis, written before its runs, of whether the default transform is too sharp or too soft for this network; it adopts no constant, as the ledger of parameters forbids tuning one to a network. Two arms change only `c_scale` of the default tracker, E1 to 0.03 and E2 to 0.3, and each plays B in 100 games under the settings of arm A: `medit match --a 'mcts,c_scale=<c>,reuse=reset:checkpoints/go9' --b 'mcts,interior=puct,candidates=0,reuse=reset:checkpoints/go9' --games 100 --visits 800 --batch 8 --rule tromp-taylor --sample-plies 8 --jobs 8`, with logs in `logs/strength-e1/` and `logs/strength-e2/` of `medit`. An arm whose interval lies above the 32.5 % of arm A shows the direction in which the strength of the transform matters with this network; if neither does, the strength of the transform is not the cause.

The control A2 was written before its own run, once the first two arms had played about 80 games each. Arm A ran on a build of the library from before the sixth stage, while E1, E2, and D ran on the working tree of 13 December 2026, so the comparison needs the default tracker on the same build. A2 plays B in 100 games with `--a 'mcts,reuse=reset:checkpoints/go9'` and the same settings, logs in `logs/strength-a2/`, and E1 and E2 are read against A2 rather than against arm A. The machine slept from 05:05 to 08:43 local time during these runs; the matches resumed where they stopped.

| Arm | `c_scale` | Games | Win Rate against PUCT | 95 % Interval |
|---|---|---|---|---|
| A2, the default on the same build | 0.1 | 100 | 27.0 % | 19.3 to 36.4 % |
| E1, softer | 0.03 | 100 | 19.0 % | 12.5 to 27.8 % |
| E2, sharper | 0.3 | 100 | 21.0 % | 14.2 to 30.0 % |

Neither E1 nor E2 lies above A2; both fall a few points below it, within chance. The strength of the transform is therefore not the cause of the loss with this network, in either direction, and the default constants sit near the best that a single constant gives here. A2 lies 5.5 points below the 32.5 % of arm A on the older build, within the overlap of their intervals, so the build shows no clear change. On this build the standardized tracker of arm D won 37.0 % of 200 games against the 27.0 % of A2, a difference that the intervals do not settle and that a direct match decides better.

## Standardized against Default

Written before its run: the standardized tracker plays the default tracker directly, both with halving over 16 at the root, on the build of A2, in 200 games under the settings of arm A: `medit match --a 'mcts,transform=standardized,reuse=reset:checkpoints/go9' --b 'mcts,reuse=reset:checkpoints/go9' --games 200 --visits 800 --batch 8 --rule tromp-taylor --sample-plies 8 --jobs 8`, with logs in `logs/strength-h/` of `medit`. If the lower bound of the 95 % interval of the standardized tracker is at least 50 %, it beats the default with this network; if the upper bound is below 50 %, it loses to it; otherwise the difference stays open with the numbers.

| Comparison | Games | Win Rate of the Standardized Tracker | 95 % Interval |
|---|---|---|---|
| Standardized tracker against the default tracker, both with halving over 16 at the root | 200 | 63.5 % | 56.6 to 69.9 % |

It won 62 of 100 games as Black and 65 of 100 as White, an estimate of +96 Elo, from +46 to +146. The lower bound is above 50 %, so by the rule the standardized tracker beats the default with this network, as the matches against PUCT suggested: +81 Elo between arm D and A2, against +96 measured here. The transform is better than the default or equal to it in every setting tested, Othello endgames under single playouts and under the sharp evaluator and Go with this network, so the condition of the [open question](../../docs/open-questions.md#tracking-under-noisy-values) for changing the default, that the strength tests with a network agree, holds. Both trackers still lose to PUCT, which leaves the [default rule of interior nodes](../../docs/open-questions.md#default-rule-of-interior-nodes) open.
