# Experiments of Stage 3 (Go)

These experiments decided the questions of the stage 3 exit gate: replay amortization, adaptive state cache, and path-dependent values. They also played the matches that the gate asks for. The protocol and the decision rules, written before the runs, are in `docs/verification.md` (Go measurements). The rules engine is Go under Tromp-Taylor rules: area scoring, positional superko as a path check, and multi-stone suicide. It lives in the `bench` crate, ported from the board of the `medit` project.

Every search of the library in these records ran with lateral spill, its default until 14 December 2026, unless a command or an experiment sets the spill itself. To reproduce them under the later default, `Spill::Root`, add `spill=lateral` to the options of the library in `medit`, or set `spill: Spill::Lateral` in code.

## Replay Amortization

`cargo run --release -p mcts-bench --bin profile` measures the CPU time of the search per request on 19 by 19 with evaluators of near zero cost, whose own time is subtracted. It runs within one tree, with the `single` driver at a budget of 20000 and its packet limit of 625 visits in flight, and across 256 trees, with `lockstep` at one visit per round and a budget of 200 each. Copies of the state and path checks are counted, and their unit costs are measured apart. Two evaluators shape the tree: a flat one, with uniform priors and zero values, gives broad and shallow trees; a sharp one, with priors from a steep softmax of hashes and hashed values, gives deeper trees, as a network does. A first version of the profile had only the flat evaluator and no late position; a review asked for both before relying on the result.

| Plies | Evaluator | Setting | Mean Depth | Search per Request | Copies per Request | Path Checks per Request | Share of Copies | Share of Path Checks |
|---|---|---|---|---|---|---|---|---|
| 0 | Flat | One tree | 2.7 | 14.9 µs | 1.8 | 1.8 | 1 % | 8 % |
| 0 | Flat | 256 trees | 7.9 | 18.4 µs | 3.7 | 3.7 | 2 % | 14 % |
| 0 | Sharp | One tree | 4.0 | 24.0 µs | 1.2 | 1.2 | 1 % | 4 % |
| 0 | Sharp | 256 trees | 8.7 | 30.5 µs | 4.5 | 4.5 | 2 % | 10 % |
| 120 | Flat | One tree | 2.8 | 12.4 µs | 1.8 | 1.8 | 2 % | 17 % |
| 120 | Flat | 256 trees | 7.9 | 20.6 µs | 3.1 | 3.1 | 2 % | 18 % |
| 120 | Sharp | One tree | 4.0 | 17.5 µs | 1.2 | 1.2 | 1 % | 8 % |
| 120 | Sharp | 256 trees | 9.2 | 30.8 µs | 4.4 | 4.4 | 2 % | 17 % |
| 250 | Flat | One tree | 2.9 | 11.7 µs | 1.7 | 1.7 | 2 % | 29 % |
| 250 | Flat | 256 trees | 7.9 | 19.0 µs | 2.5 | 2.4 | 1 % | 26 % |
| 250 | Sharp | One tree | 4.6 | 13.4 µs | 1.2 | 1.2 | 1 % | 18 % |
| 250 | Sharp | 256 trees | 9.8 | 28.7 µs | 4.4 | 4.4 | 2 % | 31 % |

The mean depth counts the plies from the root to the requested state. Across trees it counts from the first of the varied roots, which lie up to 12 plies deeper, so it overstates the depth there by about 6 plies. One copy takes 75 to 107 nanoseconds, because the board is a fixed array and the history of boards is a shared list. One path check takes 0.7 to 2.0 µs, and grows with the ply, because superko walks the list of earlier boards.

The reference evaluation is the 19 by 19 network of `medit` with 6 residual blocks and 96 channels, measured with `medit bench` on the GPU of the development machine:

| Batch | Positions per Second | Time per Request |
|---|---|---|
| 16 | 3352 | 298 µs |
| 64 | 4368 | 229 µs |
| 256 | 7528 | 133 µs |

**Decision.** The search costs at most 30.8 µs per request in the run above, and 31.9 µs in an earlier run of the same profile, with the sharp evaluator across trees, under the bound of a quarter of 133 µs, so replay amortization holds: one search thread feeds a device even in 19 by 19 Go. The margin is thin for deep trees across many games, and path checks grow with the length of the game; a set of earlier boards instead of a list would make them constant. Copies and path checks together take at most 33 % of the search time, 34 % in the earlier run, under half, so the adaptive state cache is deferred.

## Path-Dependent Values

`cargo run --release -p mcts-bench --bin abtest` plays the same engine with keys against itself without keys, in pairs that share a random opening of 6 plies with colors swapped. The settings are 9 by 9, komi 7.5, 800 visits per move, one random playout per evaluation, and sequential halving over 16 candidates at the root. The pair is the unit of the confidence interval.

| Run | Games | Win Rate with Keys | 95 % Interval |
|---|---|---|---|
| First, seed 1 | 400 | 46.2 % | 41.6 to 50.9 % |
| Extension, seed 2 | 800 | 50.9 % | 47.4 to 54.3 % |
| Together | 1200 | 49.3 % | 46.6 to 52.1 % |

The first run was inconclusive under the rule: its lower bound was below 45 % and its upper bound above 50 %. The extension was declared in `docs/verification.md` after seeing it and before running it; the first run was reproduced exactly with per-pair output to combine the two.

**Decision.** The lower bound of 46.6 % is above 45 %, so keys stay, and sharing the value of a node across paths with different legal moves is accepted under superko, provisionally. The engine of this test won only 12 of 20 games against random moves, as the matches below show, so the result says little about ko fights between sensible players; the question stays registered as adopted, and the test runs again once a configuration passes the precondition that `docs/verification.md` now states.

## Matches

The matches ran through `medit match` with the referee on Tromp-Taylor rules and komi 7.5. The engine of this library was `target/release/gtp` of the `bench` crate, at 800 visits per move with one random playout per evaluation and its first 8 plies sampled in proportion to the visits. The `medit` players were set to the same visits, one leaf per step, and no weight on the expected score, so that both sides searched on wins and losses alone. GNU Go 3.8 played at level 10 with Chinese rules, positional superko, and suicide of several stones allowed, to match the referee.

| Opponent | Root of This Engine | Games | Wins | Win Rate | 95 % Interval |
|---|---|---|---|---|---|
| `medit`, PUCT with random playouts | Tracking | 40 | 3 | 7.5 % | 2.6 to 19.9 % |
| `medit`, PUCT with random playouts | Halving over 16 candidates | 40 | 3 | 7.5 % | 2.6 to 19.9 % |
| GNU Go 3.8, level 10 | Tracking | 40 | 0 | 0 % | 0 to 8.8 % |
| `medit` with its 9 by 9 network `go9` | Tracking | 20 | 0 | 0 % | 0 to 16.1 % |

Only the first two rows compare search algorithms, because both sides use the same evaluator; the others measure random playouts against stronger evaluators. The engine also won only 12 of 20 games against a player of random moves, losing every game on the side that komi puts behind by almost the whole board.

The cause is the allocation, not a defect of the rules or of the protocol. On the empty board, with 800 visits and uniform priors, the root visited 11 to 16 of 82 actions, in their static order, which is the first line of the board, and gave one of them 756 visits after a lucky playout. The scale of the improved policy, `sigma = (c_visit + max N) * c_scale * q` with values rescaled per node, grows with the visits, so the target turns near greedy while the values still carry the noise of single playouts. Untouched edges share one value and are tried in static order, which is why the first line comes first.

**Decision.** No decision was asked of the matches. The failure is recorded as the open question of noisy values with flat priors, for the fifth stage, which brings PUCT by water-filling as a baseline. The default constants of the prior strength were set for networks and stay; the search with a network is the case that the library serves. The test of path-dependent values above ran with this engine, so it bounds the cost of shared values only for a search of this kind.
