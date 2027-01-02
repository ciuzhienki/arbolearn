# Verification

This document plans how tests establish that the library is correct and strong, given that the library itself contains no games. Tests may depend on games, networks, and reference searches from other crates or from test code; the library may not.

## Principles

- Exactness first: Wherever a quantity has an exact value, such as a minimax value, a proven bound, or the result of a greedy loop, a test compares against it.
- References over thresholds: Statistical claims compare two configurations of the library under the same seeds, rather than against a fixed number.
- One behavior per test: Each test checks a behavior that no other test checks, and new cases join existing tables first.

## Learning from Interaction

Run the [seeded learning checks](performance/learning.md). The core tests compare each batch lane with an independent runner, including episodes that stop at different times. Return tests compare multi-step discounts with explicit products and generalized advantages with direct sums of temporal differences. The optional Burn tests use known network scores to check action masks, frozen targets, clipping in both directions, and optimizer state after recovery.

The [prediction tests](../src/learning/linear/_tests.rs) check each regularized normal equation, duplicate features, extreme scales, and weight restoration. The [CartPole experiment](performance/planning.md#continuous-state-control) checks predictions against held-out steps and scores controllers on new episodes. [Selection](../src/rl/_evaluation/_selection.rs) rejects mismatched evaluation protocols and preserves candidate order on ties.

The [reanalysis tests](../src/rl/training/_reanalysis/_tests.rs) reject a teacher call and a learner update, then check the sampled observations, draw sequence, and next update after a restart. The [model tests](../src/rl/planning/_model/_tests.rs) track ownership of every handle through partial results, errors, and unwinding. Compare [equal visit budgets and frozen teachers](performance/planning.md) separately from training speed.

The [recovery tests](../src/rl/state/_tests.rs) compare 250 individual steps and updates after restoring pending multi-step targets, the current observation, the table, and a replay buffer that has wrapped. They also compare two runs of population search after restoring one of them.

Measure task success separately from return. A truncated trajectory retains the real successor for training. Evaluation reports only rewards actually received. Use the same evaluation seeds for paired comparisons and separate training seeds for variation across runs. The [comparison tests](../src/rl/_evaluation/_paired/_tests.rs) check the standard error against a direct calculation and reject mismatched seeds, time limits, or trial counts.

The [standard benchmark suite](performance/standard.md) checks native dynamics against Gymnasium and exercises eight tasks on fixed evaluation starts. [Worker tests](../crates/envs/tests/workers.rs) compare local and remote trajectories under the same seeds. [Protocol tests](../crates/envs/tests/protocol.rs) inject incomplete, out-of-order, and invalid messages. [Collector tests](../src/rl/_runner/_batch/_pool/tests.rs) check recovery when some lanes already stepped.

The [parallel learner checks](../crates/burn/tests/parallel.rs) compare a full optimizer step with uneven shards, including batches smaller than the number of devices. Run `scripts/check/learning pair` on two CUDA devices. Verify DQN targets, both PPO objectives, policy and value loss, and restoration on another replica count.

The [finite policy tests](../src/rl/mdp/_tests.rs) compare the expected returns of a full stochastic tree with deterministic and randomized policies. Use [the distillation audit](performance/standard.md#distillation) to compare every visited action at horizon one with the same frozen estimates.

Run `scripts/check/learning fast` or `scripts/check/learning cudnn` to check the [residual network](../crates/burn/src/_residual/tests.rs). Tests cover channel order, padding, odd dimensions, changes of batch size, learning, frozen snapshots, and shape checks at restore. The [network comparison](performance/residual.md#reproduce) checks every logit, every value, and the highest scoring legal move. The [decision comparison](../crates/bench/compare/python/burn_search.py) with `--strict` checks recommendations across Rust backends, then compares decisions and both training targets with JAX under matching rules. The [training audit](../crates/burn/examples/othello/diagnosis.rs) also checks the split between training and evaluation, including successors, before comparing budgets.

### Check One Decision across Implementations

- Start with [the prior alone](../src/rl/planning/proposals/_leaf/_tests.rs). Compare scalar and batched actions on the same random streams. Verify the teaching probabilities, the actual probability after exploration, and that an invalid final row consumes no draws. Then run [the same frozen actor](../crates/burn/src/ppo/_categorical_tests/leaves.rs) through the live model.
- Compare [dense and sparse targets](../src/root/_dense.rs) with the same evidence, masks, tied scores, counts, and player coordinates. Verify [recorded actions](../crates/device/tests/target_policy.rs) separately from recommendations. A new teaching rule must leave the tree unchanged.
- Give [a complete finite expansion](../src/rl/mdp/_lookahead/_tests.rs) and a tree the same predictions. Check the effect of resetting the horizon under a fixed deadline. Compare [a batched sweep](../src/rl/planning/proposals/_sweep.rs) with independent visits including all model seeds.
- On the [widening tree](../src/sampled/_tree/_tests.rs), test delayed rewards, repeated stochastic transitions, budget extension, and retries. [MCTS.jl](performance/budget/continuous.md#compare-with-mctsjl) supplies an independent implementation. For a continuous control loss, replay every changed action and check the [sum of advantages](performance/budget/continuous.md#attribute-each-lost-point) against the episode difference.
- Reproduce the [chance reversal](performance/budget/chance.md) with `cargo run --release --example stochastic`. Check both the recommendation and its Q at each budget. Run `--study` and `--validation` to compare exact policy values over separate sets of cyclic tasks. With `--diagnose` and `--diagnose-validation` check the [state contributions](performance/budget/chance.md#trace-a-loss-back-to-a-decision) and the bound from the combined moves.
- Use the [scheduling audit](performance/budget/dispatch.md#attribute-the-budget-loss) to check the reward and discount on every visited edge and reconstruct each Q from an exact reference, prediction errors, and the cost of actions below it. Compare the teacher on frozen roots and the trained actor on separate queues.
- Update the [finite critic](../src/rl/planning/finite/_tests.rs) with nonzero terminal placeholders, frozen rewards, and an overflow at the last afterstate. Compare the [full model](../crates/device/src/mdp/tests.rs) and [shared tables](../crates/device/src/table/columns.rs) at every state. Retain previous CUDA searches and trees through a second upload. Check [Python snapshots](../crates/device/python/tests/test_table_columns.py) after input mutation. Time both full and partial changes using the [changing model benchmark](performance/tables.md#update-only-the-critic).
- Run [the root benchmark](performance/targets.md) on an installed release wheel. Compare every probability and expectation to JAX. Retain a result past later calls and after the originating model is gone. Include unvisited slots with nonzero completed scores and masked counts in the tests. The [trace comparison](performance/targets.md#from-root-scores-to-off-policy-returns) checks every step against RLax, including repeated successor roots, time limits, and both kinds of action correction.

## Rust Runtime Dependencies

Run `scripts/check/learning --low-memory examples` for the [CPU quick start](../README.md#quick-start). This exercises a real file checkpoint, restores Adam into a separately initialized model, and compares continued training with an uninterrupted fit. The checkpoint in this example is temporary. Keep the training data and its order alongside any long-lived checkpoint.

Run `scripts/check/learning runtime` to inspect the locked Cargo graphs for the current host. The [check](../scripts/check/learning) covers the workspace, the CPU and CUDA device libraries, and Burn with and without search. It needs dependency metadata but no Python interpreter or GPU.

With defaults disabled, the core checks cover no features, `learning`, `learning,search`, `rl`, and `search`. The `rl` feature also enables `learning`. Each standalone Burn backend must select exactly `learning,rl` in `arbolearn`. The combined `learning,search` case checks that the [linear tree adapter](../src/learning/linear/tree.rs) builds without `rl`.

Run `scripts/check/learning native` to check the core library in each configuration before the release tests. Run `scripts/check/learning crates` to lint each library configuration with Clippy, build its documentation with warnings denied, and check the unit test code with `rustc --test --emit=metadata`. Cargo can unify features from development dependencies into tests, enabling `rl` in the core or `search` in Burn. The library checks and direct `rustc` calls exclude those dependencies.

The check inspects normal and build dependencies for Python bindings such as `pyo3`, `cpython`, and `rustpython`. It excludes development dependencies. The [optional Python extension](../crates/device/python/Cargo.toml), Gym comparisons, and JAX reference programs run separately. A Cargo graph cannot detect a command launched by a build script or a dynamically loaded library.

## Algorithm Catalogue

The [focused checks](design-evidence.md#algorithm-catalogue-checks) compare sparse reverse-KL allocations with a dense policy, stopped decisions with full search, path proofs with exhaustive minimax, chance packets with integer arithmetic and EXP3-IX weights with a dense formula. Separate experiments measure continuous-action error, optimal Othello moves under two evaluators and best-response gaps in matrix games.

Run the short suite first. The second command includes the two longer experiments for these entries. See the [recorded release output](../archives/research/experiments-algorithms.md) for the expected test names and sample sizes.

```sh
cargo test --release --lib
cargo test --release --lib -- --include-ignored --nocapture --test-threads=1 \
  gumbel_separation halving_certificates halving_can_reverse \
  reverse_kl regularized_target sparse_regularized \
  sampled::_tests::_generated indexed_moves_are_generated \
  experiment_algorithms \
  history_tree searches_converge_to_the_exact_value \
  weighted_lotteries chance_values_become_exact \
  exp3_ix_matches experiment_joint_gap simultaneous_choices_use_only
```

## Exact Tests

| Behavior | Oracle | Inputs |
|---|---|---|
| `k = 1` without visits in flight equals the sequential loop | Plain reference searches for tracking, PUCT, and UCT | Tic-tac-toe and Othello |
| Water-filling equals greedy assignment, including score ties | Unit-by-unit greedy loop, tournament, and threshold search | Random PUCT and UCT snapshots, full edges, signed zeros, infinities, and full-size packets |
| [Progressive widening](design/allocation.md#discrete-progressive-widening) admits the expected actions and preserves proofs | Count the active edges, their visits, and the value of the last reply | [4096 replies, statistics reset, keep and extend, a winning reply beyond exact draws](../src/search/_route/_widening_tests.rs), forbidden return moves, and a recurrent dice model |
| Values follow their definition | A trace of the search: every cached value equals the child value at the last backup through its edge or the last refresh of its node, and every node value equals its formula over the caches within floating-point tolerance | Random graphs with transpositions and cycles |
| Transpositions preserve search invariants and share states | Comparison with and without Markov keys | Othello with keys vs `Tree` wrapper (`src/search/_graph.rs`) |
| Bounds contain the exact value | Exhaustive minimax, expectimax, `max^n`, or subgame-perfect equilibrium sets | Small two-player, dice, and three-player games; concrete games (Kalah, Hex, EinStein würfelt nicht!, Rolit, Dots and Boxes, Ståhl-Rubinstein bargaining, Solitaire Yahtzee); constant-sum lotteries with 3, 5, 7, and 13 players |
| Solved roots are correct | Exhaustive solver | Tic-tac-toe and Othello endgames with few empty squares |
| PUCT or UCT stops only once the decision is fixed | Give every rival the full remainder in turn | 12,960 combinations of counts, exclusions, pending requests, and remaining budgets, plus full searches on Othello |
| [Cycles](../src/search/_route/_cycle_tests.rs) reach their history rule | A forced terminal on the third occurrence and exact first-edge counts | Cycles of one, two, and four moves through the root and below it, exclusions, and request cancellation |
| Path-dependent rules hold | Rules engine with full history | Go superko, Dobutsu Shogi threefold repetition (`Step::Terminal`), and a forbidden return with all the prior mass |
| Routing terminates, places at most `k`, and never issues two requests for one node | Counting and a set of requested keys | Random graphs with every capacity and support case |
| Chance values become exact once every outcome is visited | Expectimax | Synthetic dice and EinStein würfelt nicht! |
| Rewards, chance, and bounds hold together on a game with published values | Backward induction over the whole game, reproducing published expected scores and standard deviation | Endgames of Solitaire Yahtzee under three sets of rules |
| The noise and the luck of a node sum to the variance of its returns | Enumeration of every return that the search gathered, with its weight | Random trees of one to three players, with and without chance, rewards, afterstates, and bounds |
| The luck of a proven node is the variance of proven play | The second moment of optimal play, from the same backward induction | Last turns of Solitaire Yahtzee |
| Proof lengths prefer the shortest win and the longest loss | Exhaustive solver with distances | Small games with several winning moves |
| Bounded batches preserve packet semantics | Compare every input and final action statistic with an uncapped round | Unequal budgets, one and eight visits per tree, limits smaller and larger than a packet, stop between rounds |
| Batch replies take effect together in the supplied order | Compare partial [rules](../src/search/_backup/_packet_tests/_batch_tests.rs) and [model](../src/search/model/_tests/_batches.rs) batches with individual replies | Out-of-order replies, late tokens, reused slots, malformed last rows, retained handles, rewards, chance, and uncertainty |
| Cancelling one request preserves the rest | Count open paths and sum their reserved visits independently | Pending roots, both spill rules, retries, expired tokens, and evaluator handles |
| Solver proofs close the correct nodes | Minimax, expectimax, and backward induction | Mixed batches in all rules drivers, exclusions, resets, moves, constant sums, and three-player games with discounted rewards |
| Progress counters match the action statistics | Totals across root edges and comparison of the rules and model searches | Cancellation, counts beyond 32 bits, re-rooting, and retained visits |
| Tokens identify a single open request | Results leave the intended request open on rejection | Replayed tokens, another search, cancellation, and slot reuse |
| Polling a waiting search leaves it unchanged | Flight counts and held path records before and after 20 polls | Resolution and cancellation |
| Sequential halving preserves quotas and phase boundaries | Original schedule and greedy allocation | 12,000 schedules and 126 packet cases with uneven counts and saturated candidates |
| Live move reports follow the completed visits | Full scores in stored order | Compare after each step and each out-of-order reply, with exclusions, zero budgets, ties, resets, and retained statistics |
| Full-size packets preserve counts, values, and variance | Hand sums on terminal games | Three maximum budgets with reuse and three packets without a budget |
| [Training targets](../src/search/_outcome/_target_tests.rs) match complete action reports | Dense probability and value calculations in action order | Masks, prior ties, reuse, chance roots, terminals, and [2,240 sparse versus dense policy cases](../src/alloc/_gumbel/_policy.rs) |
| Recurrent predictions match equivalent rules | The same dice game with a rules engine, one visit at a time | 24 combinations of root policy, interior rule, transform, and widening, each under reset, keep, and extend |
| The compact edge layout preserves every lookup | Compare edge slots and priors with their explicit values before and after compaction | [4096 actions, gaps in a prefix](../src/search/_store/_blocks.rs), [reordered actions, uniform, nonuniform, and chance distributions](../src/search/_store/_policy_tests.rs) |
| Fitted transitions change the action as expected | Closed-form discounted returns under two empirical distributions | Reversed request order, chance predictions, reset, and extension |
| [Ordered and equality checks](../src/search/model/_validation.rs) agree on predictions | Compare action reports, played moves, and request sequences | Sorted, reversed, and shuffled actions, duplicate outcomes of zero weight, and retry after advancing |
| Every model slot is returned once | Independent table of action histories | Compaction, cancellation, failed batches, and moves without predictions |
| Training targets respect root masks and proofs | Hand calculations in player coordinates | Zero remaining prior mass, ties with different payoffs, and an unvisited action |
| Reuse preserves the reachable graph | Graph comparison after compaction | Random graphs with transpositions and cycles |
| Determinism | Identical call sequences | Any game, fixed seed |

The [sampled session cases](../src/sampled/_tests/_sessions.rs) exercise budget changes, retry after failure, and random streams. To check [cross-platform selection](design/sampled.md#replaying-a-seed-on-different-targets), run `cargo run --release --example strategies` on both targets. Compare the visit counts for each player at all 24 checkpoints and the resulting best-response gaps.

[Sampled search tests](../src/sampled/_tests.rs) check hidden information, atomic moves, chance, depth limits and action counts up to `usize::MAX`. The [short comparisons](design/sampled.md#short-comparisons) use OpenSpiel to score Kuhn poker policies and to supply two simultaneous payoff matrices. Single-pile Nim compares move generation and peak memory with a fixed simulation budget. The [independent checks](design/sampled.md#isolating-one-wide-decision) count live heap requests, inspect OpenSpiel's root children, and score policies across seeds and all 737 four-card Goofspiel histories.

The [design experiment](design-evidence.md#what-we-tested) uses 4,400 solved endgames, paired seeds, two utility objectives and separate tests for evaluation counts, chosen moves, and expected regret. It includes experimental selection rules only in test builds. The [follow-up measurements](../archives/research/experiments-followup.md) include two more sets of 1,600 roots, noisy bandits, and paired training runs.

## Statistical Tests

- [Policy improvement](#root-experiments) has an exact-value regression test for the played action and a separate expectation check on fully evaluated targets [@danihelka2022policy].
- [Simple regret](#root-experiments) has a paired bandit experiment comparing sequential halving, PUCT, and UCT. Relative rates on synthetic trees remain open [@kocsis2006bandit].
- Chance variance (tested, deferred): Compare deficit tracking against sampling on dice games and Solitaire Yahtzee; sampling lowered chance-state squared error at small budgets, while deficit tracking won on decision regret ([open question](open-questions.md#deficit-tracking-at-chance-nodes)).
- Compare packet sizes with sequential search on [Othello endgames](#endgame-accuracy). The [paired replay](design/allocation.md#packet-size) supported the `N / 32` limit with current defaults and `N / 64` with historical Gumbel scaling and lateral spill.

### Comparing Every Move

To check that a change preserves decisions, compare the two raw `panel` outputs. Save the first from the baseline checkout and run the second on the same positions after the change. These commands use the [paired study](paired-benchmarks.md) seed with four workers.

```sh
mkdir -p target
cargo run --release --locked --manifest-path crates/bench/compare/Cargo.toml -- panel 1600 11 20261219 4 > target/before.json
# After changing the checkout
cargo run --release --locked --manifest-path crates/bench/compare/Cargo.toml -- panel 1600 11 20261219 4 > target/after.json
python3 crates/bench/compare/python/report.py --compare-moves target/before.json target/after.json --check
```

The [comparison](../crates/bench/compare/python/panel_check.py) replays both histories on a plain board and checks every move, forced pass, empty count, and set of labeled moves. It checks the search seeds with the same 64-bit wraparound as the Rust runner. It rejects mismatched histories, labels, seeds, and budgets. It checks all five Rust adapters. A `strength.json` with additional OpenSpiel observations also works as either input. Each changed rule and budget reports the first differing seed and moves. The counts of gains and losses track changes in optimality. Two different optimal moves still count as a change. With `--check` any changed move fails the command. Omit it to inspect a deliberate change.

## Endgame Accuracy

The questions of the second [stage](staging.md#stage-2-graph-reuse-and-packets) were decided before any network existed ([results](../archives/research/experiments-stage-2.md)), on a measure that needs far fewer samples than matches: the rate at which the search plays an optimal move in Othello endgames whose moves an exact solver classifies.

- Positions: 400 positions with 14 empty squares, each reached by random play from the start with its own seed, kept when the moves differ in their exact value of win, draw, or loss, so that a wrong move exists.
- Ground truth: An exact solver of the win, draw, or loss value of every move; a move is optimal when its value is the best of the position.
- Evaluators: Random rollouts with uniform priors, whose targets are flat, and a heuristic of mobility, corners, and discs whose softmax gives sharp priors. The heuristic is weak on purpose; what matters is the shape of the prior, not its quality.
- Search: Sequential halving at the root with 16 candidates, keys on, and the `single` driver, whose packet size `k` is the batch width.
- Statistics: Two configurations are compared on the same positions with a sign test on the positions where exactly one of them plays an optimal move, at the 5 % level.
- Confirmation of the packet limit: With spill on, the first packet-gap run on 400 positions could not apply its rule, whose bound of 2 points is about 1.2 standard deviations of a paired difference at that size, so noise alone crossed it at ratios as small as `1/256`. The rule stays and the sample grows. A second run uses 1600 fresh positions from another seed, disjoint from the first 400, where the bound is about 2.4 standard deviations. It tests only the ratios `1/8`, `1/16`, `1/32`, and `1/64`, assuming that smaller ratios lose no more. The packets are 2, 4, and 8 at `N = 64`, then 4, 8, 16, and 32 at `N = 256`, and 16, 32, 64, and 128 at `N = 1024`, each against its own `k = 1`, for both evaluators. The divisor is the largest candidate ratio at which no budget and no evaluator plays optimal moves significantly less often than with `k = 1`, nor by more than 2 points. If no ratio passes, the divisor is 64 and the result is flagged.
- Caveat: A network gives sharper and better priors than either evaluator, so a decision taken here is revisited once a network plays, in the [strength](#strength) tests.

### Progressive Widening on Othello

The [paired comparison](../crates/bench/compare/src/probe/sharp.rs) uses the [historical panel](design/accelerator.md#compare-with-a-trained-network) of 1,000 solved positions with 14 empty squares, seed 2026. Each search gets the position index as seed, with bounds, one visit per packet, and no root noise. The tracker uses the standardized transform under halving. The two index rules apply at every decision. Each pair changes only [progressive widening](design/allocation.md#discrete-progressive-widening).

```sh
cargo test --release --manifest-path crates/bench/compare/Cargo.toml widening_on_endgames -- --ignored --nocapture
```

The entries are percentages of optimal moves with widening **off / on** from a local working-tree run. The [historical comparison](../crates/bench/measurements/samples.md) (`../bench/compare/data/benchmarks.json`) records committed revisions separately.

| Rule | Evaluator | 64 Visits | 256 Visits | 1024 Visits |
|---|---|---:|---:|---:|
| Halving and tracking | Random playout | 64.9 / 65.9 | 75.2 / 75.8 | 80.8 / 80.0 |
| Halving and tracking | Static heuristic | 77.9 / 79.2 | 80.4 / 81.3 | 81.9 / 83.1 |
| PUCT | Random playout | 67.6 / 66.3 | 75.8 / 76.2 | 82.7 / 82.3 |
| PUCT | Static heuristic | 76.9 / 77.6 | 79.7 / 80.3 | 82.2 / 82.8 |
| UCT | Random playout | 65.3 / 67.6 | 78.8 / 77.3 | 83.2 / 82.6 |
| UCT | Static heuristic | 74.6 / 75.8 | 75.4 / 77.4 | 78.1 / 78.0 |

At 1024 visits the tracker found the optimal move only with widening on 35 positions under the heuristic and missed it only with widening on 23. Under random playouts those counts were 89 and 97. The effect depends on the evaluator and budget. The test reports both counts for each pair of settings.

The same run compares the three rules at full width, pairing their choices by position. At 1024 visits with random playouts, UCT alone found an optimal move on 56 positions where PUCT missed it, and PUCT alone on 51. The two-sided sign test on those 107 disagreements gives `p = 0.699`. With the static heuristic the counts were 22 and 63 respectively, with `p < 0.00001`. UCT uses the priors only to break ties at full width. These are exploratory comparisons across multiple settings. The reported p-values have no adjustment for multiple tests.

## Bounds

The questions of the fourth [stage](staging.md#stage-4-bounds-and-stopping) are decided on Othello endgames with the utility range `[-1, 1]` declared, by the protocol of [endgame accuracy](#endgame-accuracy), with these changes, written before the runs.

- Soundness: A test walks the graph at checkpoints during searches on endgames with 9 empty squares, with keys and without, packets of 1 and 4, both root policies, and both evaluators, and checks that the bounds of every node contain the exact value of its state and that an exact node holds that value. Tic-tac-toe is solved from the empty board as a draw, and every won or lost position of tic-tac-toe is solved with a played action of the right value and the length rule of [bounds](design/bounds.md#proof-length).
- Exit gate: In every search of the runs below, a root that the search solved and every root action with an exact value must agree with the exhaustive solver; one disagreement fails the stage.
- Empty squares: Proofs must reach the root often enough for bounds to matter, and rarely enough that the searches still differ. A pilot on 100 positions from a separate seed, used for nothing else, picks the largest of 10, 12, and 14 empty squares at which at least a fifth of the searches with the heuristic at `N = 1024` end solved. If none qualifies, 10 is used and the result is flagged.
- Runs: 1000 fresh positions, sequential halving with 16 candidates, the packet limit `N / 32`, budgets of 64, 256, and 1024 visits, and both evaluators, for 6 settings.
- Clamping at interior nodes: Clamping everywhere stays unless it plays optimal moves significantly less often than clamping at the root only at some setting, by the sign test at the 5 % level, or less often over all settings together; otherwise clamping moves to the root only.
- The original halving comparison used the same decision rule as clamping. The [follow-up](design-evidence.md#halving-with-proofs) checks the played move even if the root remains open. Run `cargo test --release --lib -- --include-ignored --nocapture --test-threads=1 root_proofs_match halving_rejects_refuted a_proven_draw bounds_halving_choices throughput_of_wide_proofs bounds_exit_gate`. The interval oracle compares every pair of eligible actions across 26,411 cases. The endgame checks compare each solved move against exhaustive minimax.
- Budget spent on exact children: The share of visits that cost no evaluation, `1 - evaluations / visits`, is measured in the default configuration. It bounds from above the share spent on terminal and exact children, since visits that catch up with a transposition also cost none. If it is below 10 % at every setting, counting visits stays and the question closes, because a second counter cannot gain more than that share; otherwise counting evaluations is built and compared at equal evaluation counts. The comparison, written after the first run and before building it, gives evaluation counting a budget of `N` evaluations and visit counting the visit budget `N / (1 - f)`, where `f` is the share measured above at `N`, and reports the evaluations per search of both. Evaluation counting replaces visit counting if it plays optimal moves significantly more often at some setting and not less often over all settings; otherwise visits stay, because the schedule of sequential halving is a number of visits and counting them keeps it exact.

## Go Measurements

The questions of the third [stage](staging.md#stage-3-go) are decided on Go under Tromp-Taylor rules: area scoring, positional superko as a path check, and multi-stone suicide. The rules engine and the tools live in the `bench` crate of the workspace, outside the library. The rules were written here before the runs.

Run `cargo run --release --manifest-path crates/bench/go/Cargo.toml --bin profile` and repeat with `-- --widening` to compare the same seeded positions, budgets, and evaluators. The program reports depth from each tree's own root, path checks, and time per request. These measurements do not establish playing strength.

For [single visits](design/details/routing.md#single-visits), run `cargo run --release --manifest-path crates/bench/go/Cargo.toml --bin profile -- --single-index`. Use `--single-halving` in place of `--single-index` to compare tracking and regularized allocation under a halving root. Each rule spends 4,096 visits at the same seeded positions with zero root noise. Time starts after construction, before `begin`, and excludes the evaluator and result fingerprint. Use the same compiler to compare fingerprints. Each covers the request count, summed depths, graph size, value, principal variation, and each root action with its visits, value, and target probability.

On Linux, measure the peak resident memory of the whole run with `/usr/bin/time -f '%M' crates/bench/go/target/release/profile` after building the release binary. At the default width, the median of three runs fell from 298 to 191 MiB after the [edge layout change](design/graph.md#layout), with unchanged request totals, copies, and path checks per request. The [Othello benchmark](../crates/bench/measurements/samples.md) (`../bench/compare/data/benchmarks.json`) uses a different measure, the growth of peak memory per visit for a single Othello search.

- Precondition: A configuration of the engine counts in matches and paired tests only if it wins at least 95 % of 40 games against a player of random legal moves that fill no own eye. The third stage added this rule after its tests ran with an engine that failed it.
- Reference evaluation: The 19 by 19 network of the `medit` project with 6 residual blocks and 96 channels, measured on the GPU of the development machine, evaluates 7528 positions per second at a batch of 256, which is 133 µs per request, and 4368 at a batch of 64, which is 229 µs. A small network makes the reference strict, because a larger one leaves the CPU more time per request.
- Replay amortization: The CPU time of one search thread per request is measured with an evaluator of zero cost on 19 by 19, both within one tree, with the `single` driver at a budget of 20000 and its packet limit, and across trees, with `lockstep` over 256 games at one visit per round. The statement holds if both stay below a quarter of the reference time per request at a batch of 256, 33 µs, which leaves the rest for encoding the batch.
- Adaptive state cache: Deferred if replay amortization holds and copying states and path checks together take less than half of the CPU time per request; otherwise built in this stage.
- Path-dependent values: The same engine with and without keys, at equal visits on 9 by 9 with random playouts on both sides, plays 400 games, 200 pairs that share their sampled openings with colors swapped. Keys stay and the approximation is accepted if the lower bound of the 95 % confidence interval of the win rate with keys is at least 45 %. If its upper bound is below 50 %, sharing values across paths costs strength under superko, and the guidance to game authors becomes a key with enough history. Otherwise the question stays open with the numbers. The first 400 games were inconclusive, with the interval from 41.6 to 50.9 %, so after seeing them the test was extended once, before any further run, by 800 games on fresh openings from another seed; the 1200 games together are judged by the same rule, and a second inconclusive result leaves the question open.
- Matches: Games against GNU Go and against the engine of `medit` are reference points, not decisions. Only the comparison with the `medit` engine at equal visits and with random playouts on both sides compares search algorithms; against GNU Go, or against `medit` with a network, they measure the playouts more than the search.

### Progressive Widening on Go

The [match runner](../crates/bench/go/src/bin/abtest.rs) and the GTP player accept `--uct --c-uct 2` for UCT below the root and `--candidates 0` to use it at the root too. The match runner uses one playout per evaluation and packets of one. Here `--jitter` randomizes the order of moves with equal priors. Each pair shares a six-ply opening on 9 by 9 with komi 7.5 and swaps colors.

```sh
cargo build --release --manifest-path crates/bench/go/Cargo.toml --bin abtest
crates/bench/go/target/release/abtest --compare random --pairs 20 --opening 6 --visits 800 --seed 123 --uct --candidates 0 --jitter
crates/bench/go/target/release/abtest --compare random --pairs 20 --opening 6 --visits 800 --seed 123 --uct --candidates 0 --jitter --widening
crates/bench/go/target/release/abtest --compare widening --pairs 200 --opening 6 --visits 800 --seed 124 --uct --candidates 0 --jitter --pairs-out
```

Both settings won all 40 games against the random player. Against full width, UCT with widening won both games in 43 pairs, split 103 pairs, and lost both in 54, for 189 wins in 400 games. The approximate 95% interval of 42.4 to 52.1% includes parity, so this run gives no clear winner. The interval uses the sample standard deviation of the 200 pair scores divided by the square root of 200, multiplied by 1.96 for the half-width. Each row of `--pairs-out` gives the first setting's scores as Black and as White in opening order.

## Baselines

The questions of the fifth [stage](staging.md#stage-5-baselines-and-anytime-search) are decided by matches on 9 by 9 Go under the rules and settings of the [Go measurements](#go-measurements): komi 7.5, 800 visits per move, one random playout per evaluation, packets of one visit, and the first 8 plies sampled in proportion to the visits. The rules were written before the runs.

- Arms: (A) tracking at interior nodes and halving over 16 candidates at the root, the default; (B) PUCT by water-filling at every node with the conventions of `medit`, `c = 1.25` and a reduction of 0.2 for unvisited edges, playing the most visits; (C) the default with jittered priors, so that edges without visits are tried in random order; (D) the default with a prior strength that does not grow with the visits, `sigma` with `c_visit = 10^6` and `c_scale = 5 * 10^-6`, whose scale stays at 5.
- Precondition: Each arm plays 40 games against random moves that fill no own eye, and passes with at least 38 wins.
- Calibration: Arm B plays 40 games against the PUCT engine of `medit` with random playouts at equal visits. A result outside 12 to 28 wins, the central range of 40 fair games at a 1 % level, is taken as a fault of the implementation or the setup, to be found before any decision.
- Noisy values with flat priors: If arm A fails the precondition and some arm among B, C, and D passes it, the statement holds for that evaluator, and the arm that passes with the most wins becomes the setting of the Go tests until a network exists. If A passes, the statement is rejected. If no arm passes, the question stays open and the stage does not pass.
- Tracking at the root: With the interior rule of the best arm that passes, 200 pairs of games that share a random opening of 6 plies with colors swapped compare tracking at the root against halving over 16 candidates, both at 800 visits. Tracking at the root is adopted for searches without a budget if the lower bound of the 95 % interval of its win rate is at least 45 %, rejected if the upper bound is below 50 %, and left open otherwise.
- Halving to tracking: With the same arm, 200 pairs compare a search of halving with 400 visits extended by 400 visits of tracking at the root, with statistics kept, against halving with the 800 visits known in advance, by the same rule.
- Correction: The first runs of the two comparisons left the Gumbel draws on in every move, so a halving root chose its move with noise while the interior rule at the root chose without, which confounded the extension. A review found it after the runs. A rerun with the draws simply off was invalid too. With uniform priors and no draws, every candidate of halving ties, and the ties go to the first 16 points of the board, so the engine only ever played on its first two lines. Before the third runs, the evaluation configuration became the default with jittered priors, which draws a random candidate set and leaves the final choice without draws. That configuration plays its own precondition and its own match against `medit`, and both comparisons run again on fresh seeds and decide by the same rules. The re-test of path-dependent values, due once a configuration passes the precondition, runs with it by the rule of the [Go measurements](#go-measurements).
- Networks: The statement of noisy values also claims that the tracker works with a network. The `bench` crate has no network, so that half moves to the [strength](#strength) tests.

## Strength

The historical Go matches required the external `medit` engine and its `go9` checkpoint. Neither is distributed here. The protocol below describes the recorded runs. To check playing strength from this repository alone, use [solved Othello positions](../CONTRIBUTING.md#workflow). The [distillation example](alpha/start.md) compares a trained network and a planner against an exact reference.

The commands in this section and in [play performance](#play-performance) were written when lateral spill was the default of the library, and the archived runs they record used it; to reproduce those runs under the current default, add `spill=lateral` to the options of the library.

- Othello on 8 by 8 boards, where endgames are solvable and bounds matter.
- Go on 9 by 9 boards, against GNU Go and the existing engine of the `medit` project, which this library is meant to replace.

The first strength test, written before its runs, settled the open question of tracking under noisy evaluations with a network ([results](../archives/research/experiments-strength.md)); its result opened the question of the [default rule of interior nodes](open-questions.md#default-rule-of-interior-nodes).

- Harness: `medit match` on its GPU, with a player that searches with this library and evaluates with a network of `medit`, `mcts,<options>:<network>`. Its game has no key, because the legal moves of a position of `medit` already respect superko on its history, so the search builds a tree.
- Network: `checkpoints/go9` of `medit`, the 9 by 9 network that the matches of the third stage used.
- Settings: 9 by 9 Go under Tromp-Taylor rules with komi 7.5, 800 visits per move, packets of 8 capped at the packet limit, a new search for every move that keeps the evaluations of the last, and the first 8 plies sampled in proportion to the visits with Gumbel draws on, which are off afterwards.
- Arms: (A) tracking at interior nodes with halving over 16 candidates at the root; (B) PUCT by water-filling at every node, playing the most visits.
- Precondition: Each arm plays 40 games against random moves that fill no own eye and passes with at least 38 wins.
- Calibration: Arm B plays 40 games against the search of `medit` with the same network at equal visits. A result outside 12 to 28 wins is taken as a fault of the harness, to be found before the comparison. A smoke test of 8 games, before this rule, gave arm B 2 wins.
- Comparison: A plays B in 200 games with colors alternating. The tracker is adopted for networks if the lower bound of the 95 % interval of its win rate is at least 45 %, and found weaker than PUCT with a network too if the upper bound is below 50 %; otherwise the question stays open with the numbers.
- Separating the root, written after the comparison and before its run: Arm (C), PUCT inside with halving over 16 candidates at the root, plays B in 200 games under the same settings. If the upper bound of the interval of C is below 50 %, halving at the root loses strength with a network and explains at least part of the loss of A; if its lower bound is at least 45 %, the root costs nothing and the loss of A lies in the tracker inside; otherwise the root stays undecided with the numbers.
- The standardized transform, written after it passed on Othello endgames ([tracking under noisy values](open-questions.md#tracking-under-noisy-values)) and before its run: Arm (D), tracking inside with `Transform::Standardized` and halving over 16 candidates at the root, plays B in 200 games under the same settings, with `medit match --a 'mcts,transform=standardized,reuse=reset:checkpoints/go9' --b 'mcts,interior=puct,candidates=0,reuse=reset:checkpoints/go9' --games 200 --visits 800 --batch 8 --rule tromp-taylor --sample-plies 8 --jobs 8`. The rule of the comparison decides it: D is not weaker than PUCT with a network if the lower bound of the 95 % interval of its win rate is at least 45 %, and weaker if the upper bound is below 50 %. Either way, its rate against the 32.5 % of arm A shows what the transform changed with a network.

## Play Performance

These rules were written before the runs of the sixth stage. The reference is the search of `medit`, which this library is meant to replace. It keeps the subtree of the played move with its statistics and counts them toward the visits of the next move, and it searches one tree with several threads that share it without locks and spread out by virtual loss.

- Harness: `medit match` as in [strength](#strength), with `--threads T`, which gives each search player `T` threads that evaluate, and `--move-time`, which limits each move by wall time and keeps the visits as a cap. With a network, the requests of all threads of a player share its network thread, which merges them into one call.
- Arms: (L) the library with PUCT at every node, its statistics kept and counted toward the visits, and the threaded driver with packets of 8; (M) the search of `medit` with the same network and its parallel search, `run_parallel`. Both use `--score-utility 0`, as in the strength tests.
- Speed: `medit speed` searches 20 positions, each reached by `4 i` random plies from a fixed seed for `i` from 0 to 19, with 1600 visits from an empty tree, packets of 8, and 1, 2, and 4 threads. The speed of an engine at a thread count is the median over 3 runs of its visits divided by its wall time. L is at least as fast as M if its speed is at least that of M at every thread count; a shortfall of more than 5 % at any count is a fault to find before the match at equal time.
- Correction to the speed test, written after its first run and before any other: The first run measured each engine in a block of 3 runs, `medit` first, and the same engine moved by up to 16 % between invocations, more than the tolerance of 5 %. The speed test therefore alternates the engines run by run, `medit` and the library and then the library and `medit`, for at least 5 pairs, and judges the median over the pairs of the ratio of the speed of L to that of M; the tolerance and the rule stay. The first run stays in the [results](../archives/research/experiments-stage-6.md).
- Equal visits: L plays M in 200 games at 800 visits with one thread each, colors alternating. If the upper bound of the 95 % interval of L is below 50 %, its reuse or its search is weaker than that of `medit`, and the cause is found before the match at equal time; a lower bound of at least 45 % accepts it.
- Diagnosis and repair of equal visits, written after the first match at equal visits stopped at 160 games with the upper bound below 50 % and before the runs below: Two matches of 100 games with one visit per batch separate the spread of a batch from the rest of the search, D1 the library against M and D2 the library with packets of 8 against itself with packets of 1. A virtual loss in PUCT, which counts visits in flight as results of value minus one as M does, is the repair if the packets lose. D3 plays the library with the virtual loss and packets of 8 against the library with packets of 1 in 100 games; if the lower bound of its interval is at least 40 %, arm L takes the virtual loss and the match at equal visits runs again in full under its rule above, and otherwise the cause is searched further.
- Equal time: L plays M in 200 games with 2 threads each, 4 games at a time, a cap of 100000 visits, and a time per move chosen after the speed test so that M reaches about 800 visits per move. L is stronger at equal time if the lower bound of its interval is above 50 %, not weaker if it is at least 45 %, and weaker if the upper bound is below 50 %.
- Exit gate: L is at least as fast, not weaker at equal visits, and stronger at equal time.
- Sequential tests (replacing fixed 200-game matches under `Spill::Root`): Fixed matches of 200 games accept an engine truly at parity only about 31% of the time ([results](../archives/research/experiments-stage-6.md#power-of-the-rule)). Sequential tests instead play blocks of 40 games with seeds 1, 2, 3, and so on, each block giving each engine 20 games with each color. After each block, the log-likelihood ratio of all wins and losses so far, for a higher rate against a lower, decides. A ratio of at least `ln 19`, about `2.94`, accepts the higher; one of at most `ln(0.2 / 0.95)`, about `-1.56`, accepts the lower; otherwise another block plays, up to 1000 games, after which the 95% interval of all games decides by the rules above. Not weaker means accepting `50%` against `45%`, and weaker accepting `45%`; stronger means accepting `55%` against `50%`, and not stronger accepting `50%`. Each test stops at its decision, so its rate runs somewhat high and its interval is reported, not judged. The speed test runs again first, since the new default changes the batches of L; then L plays M at equal visits (`50%` vs `45%`) and at equal time (`55%` vs `50%`). The exit gate stays as written.

## Replaying the Full Experiments

The following commands include the slower measurements that Cargo normally skips. In the comparison package, prepare `archives/lab/othello/positions/endgames-14.json` using the [neural benchmark instructions](design/accelerator.md#compare-with-a-trained-network) first. An absolute `PROBE_DIR` works from each Cargo package. The last command requires the [Othello attachment](../crates/bench/measurements/README.md#import-and-use-records-offline). Run `mise run review:archive` for the complete set of saved comparisons.

```sh
cargo test --release --workspace --all-targets
cargo test --release --lib -- --ignored --nocapture --test-threads=1
PROBE_DIR="$PWD/archives/lab/othello/positions" cargo test --release --manifest-path crates/bench/compare/Cargo.toml -- --include-ignored --nocapture --test-threads=1
mise run test:study
mise run review:study
```

Read the measurement tables as well as the exit code. For example, a candidate packet size can fail the accuracy rule in a successful test run. See the [proof and uncertainty checks](design-evidence.md#proofs-and-uncertainty) and [device conformance and training commands](design/accelerator.md#run-on-modal).

## Root Experiments

Run these checks in order on the CPU test host. See [wide roots](design-evidence.md#wide-roots-and-simple-regret), [training targets](design-evidence.md#training-on-search-policies) and [interior rules](design-evidence.md#replication-and-regularized-tracking) for the ARM64 results.

```sh
cargo test --lib whole_rounds_agree
cargo test --lib exact_halving_never_loses
cargo test --lib noisy_bandit_smoke
cargo test --lib candidate_limit_is_maximal
cargo test --lib adaptive_penalty
cargo test --lib halving_certificates -- --nocapture
cargo test --lib sampled::_tests::_joint
cargo test --lib fitted_weights
cargo test --release --lib wide_exact_search
cargo test --release --lib
cargo test --release --lib experiment_bandit_regret -- --ignored --nocapture
cargo test --release --lib experiment_prior_reliability -- --ignored --nocapture
cargo test --release --lib experiment_inherited_quotas -- --ignored --nocapture
cargo test --release --lib experiment_after_move -- --ignored --nocapture
cargo test --release --lib experiment_joint_gap -- --ignored --nocapture
cargo test --release --manifest-path crates/bench/compare/Cargo.toml confidence_on_endgames -- --ignored --nocapture
cargo test --release --lib experiment_policy_distillation -- --ignored --nocapture
cargo test --release --lib experiment_interior_targets -- --ignored --nocapture
cargo test --release --lib -- --ignored --nocapture --test-threads=1 experiment_current_packet_limit experiment_packet_limit
```

The [adaptive trials](../archives/research/experiments-adaptive.md) preserve the paired counts for widths, quota credit, and confidence penalties. Use `PROBE_DIR="$PWD/archives/lab/othello/positions"` for the last command on saved positions in `archives/lab/othello/positions`, or let it solve the 1,000 endgames. The [simultaneous tests](design/sampled.md#private-signals-and-random-matrices) check private guesses and exact best responses.

The [packet test](../src/search/_root.rs) compares the whole-round shortcut with scored allocation, including the next phase and survivor order. The [exact bandits](../src/search/_experiments/_bandits.rs) compare each recommendation with a single candidate selected using the same draw. They vary the budget, transform, packet size, and seed. A zero-prior arm has the largest reward. The expectation check uses the improved distribution only when every positive-prior arm has a value. A separate test moves the winner through every slot of a 64-arm root and checks the [coverage ceiling](design/root.md#sequential-halving-at-the-root).

The noisy experiment uses 8 or 64 arms with one Bernoulli mean of 0.75 and all others 0.5. It randomizes the winner's slot across 1,024 seeds. For each seed, an arm's nth evaluation uses the same draw under every rule. A forced continuation supplies one new sample on each visit. Compare only move quality here, since the cost of replaying a forced line depends on how often the rule returns to that arm. The policies use the default cap, the largest cap fitting one visit per round, PUCT, UCT and a cap equal to the budget. The last option introduces no separately tuned cap. Mean regret is 0.25 times the fraction of misses. Wins and losses count disagreements in optimality against the default on the same seed.

The [distillation experiment](../src/search/_experiments/_learning.rs) fits a small policy from search on 1,600 Othello positions with eight empty squares. It repeats the fit for both transforms and for both improved and visit targets, using one random playout per evaluation. The student groups moves by corner capture and opponent mobility. In each group the fitted weight is the sum of target probabilities divided by the sum of uniform probabilities. Unseen groups get weight one. Sampling the normalized weights on 800 separate solved positions gives exact expected regret in win/draw/loss units. The paired standard error conditions on the fitted policies. This checks one supervised step with a limited feature set. The [neural self-play example](performance/learning.md#neural-self-play) tests transfer to unseen board positions across three seeds. The Othello experiment still uses a fixed training set.

## Performance

### Fixed Search Depths

Run `PYTHONPATH=research/jax python -m unittest discover -s examples/accelerator` on each target backend. The [horizon tests](../examples/accelerator/test_horizon.py) check slot counts, masked and mixed batches, and equality with explicit terminal leaves. They compare batched halving with individual visits and check unvisited returns against a separate double-precision calculation. The [short-horizon benchmark](performance.md#short-search-horizons) compares both timing and compiler memory estimates.

### Variable Visit Counts

Run `PYTHONPATH=research/jax python crates/bench/compare/python/device_oracle.py --backend jax` to compare all six result fields against Rust on [fixed and variable budgets](design/accelerator.md#check-against-rust). A [two-row regression](../examples/accelerator/test_budgets.py) checks that an early exit leaves the first row's values intact while the second row continues to descend. Compare the full, half, mixed and empty columns in the [budget benchmark](performance.md#different-visit-counts-in-one-batch). The four runs share one executable.

For the input format alone, `python -m unittest discover -s crates/bench/compare/python -p test_oracle_data.py` needs only the standard library. It tests all three export versions and malformed panels.

### Root Exclusions

The same export covers [all four-action masks](design/accelerator.md#exclude-root-actions) across decision and chance roots. On a CPU and [HW6](../crates/bench/measurements/hardware.md), JAX 0.12.1 matched Rust on all 5,760 rows. Actions and visit counts agreed exactly and the absolute tolerance on values and probabilities was 0.000002. The [device tests](../examples/accelerator/test_exclude.py) also check that exclusions leave child states alone and that short searches using bulk rounds match individual visits.

### Immediate Results

Run `cargo test --lib grouped_and_individual_backups` to compare the [combined root refresh](design/details/routing.md#backup) with individual backups after each packet. The check includes repeated states, cancelled requests, variance estimates, and changes of root policy. The [wide packet tests](../src/search/_backup/_packet_tests.rs) cover decisions, chance nodes, and shared children after a statistics reset.

### Rust Device Search

Run `scripts/check/learning cpu` or `scripts/check/learning cuda`. The [oracle reader](../crates/device/examples/oracle.rs) consumes the same 5,760 results as the JAX reference checks. It verifies all six output fields with exact actions and visit counts. The [recurrent tests](../crates/device/tests/recurrent.rs) exercise chance predictions, invalid transitions, and repeated launches. The [search tests](../crates/device/tests/search.rs) cover elimination phases, partial rounds, and large one-step budgets. The [paired benchmark](performance/standard.md#device-search) adds neural weights from Burn.

The [precision tests](../crates/device/tests/single.rs) compare direct packing with converting a double-precision table and exercise ties, masking, and compensation. The [Python checks](../crates/device/python/tests/test_f32.py) cover slices of arrays and columns of different precisions. To isolate the first differing path, run [the precision probe](performance/planners.md#precision-and-ties) with `--native-only`. With JAX installed, `--compare-native --isolate-division` also reruns the search with a wider division in the JAX backup.

For [bounded CUDA batches](design/cuda.md#limit-the-number-of-trees-on-cuda), compare the full result with single-row blocks, a short final block, and one launch. The [table tests](../crates/device/src/cuda/tests.rs) check shared noise and the predicted buffer sizes. The [recurrent tests](../crates/device/tests/recurrent.rs) use the input row as part of the reward and inject failures in later blocks. Check exact equality across block sizes on one device. Compare running means across CPU and CUDA separately because arithmetic can round differently.

The [callback tests](../crates/device/tests/callback.rs) compare repeated states, uneven budgets, masks, seeds, actions and training targets against an explicit table. The [scheduler checks](../crates/device/tests/callback/scheduler.rs) exercise thread-local handles and global row errors. [Python tests](../crates/device/python/tests/test_recurrent.py) compare opaque objects and 64-bit state IDs on the same chance cycle. [Array checks](../crates/device/python/tests/test_array_model.py) include inputs with different strides, malformed replies, and retrying the same model after an exception.

The [model adapter tests](../crates/device/tests/model.rs) compare the same Rust predictions as a live batch and a table. [Affine tests](../crates/device/tests/affine.rs) check fitted models on held-out states, and [Python tests](../crates/device/python/tests/test_affine.py) expand an exactly representable cycle with two different trace weights. [Compare all six outputs](performance/recurrent.md) with JAX for repeated and distinct states.

The [latent tests](../crates/device/tests/latent.rs) compare the first modeled returns with a separate host model and repeat deeper searches on CPU and CUDA. They cover a partial final block of hidden coordinates. The [recurrent benchmark](performance/latent.md#device-search) compares all six result fields with JAX on identical encoded roots. The [learner tests](../crates/burn/src/latent/_tests.rs) check the loss against a scalar calculation, including different units, padding, truncation, and unseen future observations. Use `scripts/check/learning pair` to compare uneven sequence shards on two GPUs with the same optimizer steps on one GPU.

The [live policy tests](../crates/device/tests/latent/live.rs) track changing masks and independent resets. They compare with newly prepared roots and check the random stream after an invalid observation. The [online benchmark](performance/latent.md#time-a-new-observation) and [Python tests](../crates/device/python/tests/test_latent.py) check one-frame updates against full histories from the same snapshot.

The [double estimator checks](../src/rl/control/_values/_tests.rs) keep legal actions and the current player aligned across two score sources. They verify tied maxima in a two-player decision. The [Burn comparison](../crates/burn/src/dqn/_tests/_rules.rs) checks the one-step tensor result, the frozen pair after the learner changes, and the priors and values of a recurrent tree.

The [leaf adapter checks](../src/rl/planning/proposals/_leaf/_tests.rs) use one evaluator for live decisions and menus. The [frozen actor test](../crates/burn/src/ppo/_categorical_tests/leaves.rs) checks priors and backed-up values separately. The [scorer tests](../src/rl/planning/_scored/_tests.rs) include malformed root masks, chance and terminal predictions, and player and action order.

The [V-trace tests](../src/rl/returns/_vtrace/_tests.rs) compare every prefix with the expanded correction. [Device tests](../crates/device/tests/vtrace.rs) cover packed trajectories on both backends. Compare [root lookups and per-step inputs with RLax](performance/vtrace.md). The [fixed menu tests](../src/rl/planning/proposals/_fixed/_tests.rs) require replaying a physical action to agree with a sampled tree and a direct backup on the same draws.

The [prefix tests](../src/rl/planning/_lambda/_tests.rs) compare backups with explicit trajectory returns and generalized advantages. The [device checks](../crates/device/tests/trace.rs) compare against a model with transformed edges. Run `crates/device/bench/quality.py` for the independent table calculation and `crates/device/bench/latent.py --trace-decay 0.5` for matching recurrent predictions in JAX. Use `--cuda 0 --compare-kernels` on the latter to exercise both CUDA schedules.

The [trajectory tests](../src/rl/returns/_off_policy/_tests.rs) enumerate siblings and independently accumulate weighted temporal differences. The [reanalysis checks](../src/rl/returns/_reanalyze/_tests.rs) verify the seeds, cuts, and prediction counts. They compare the shared baselines with GAE and check independent bootstraps after shuffling. [Potential tests](../src/rl/planning/_potential/_tests.rs) compose the same shifts in paths and trees. Compare the [packed kernels](../crates/device/tests/returns.rs) against independent streams and use [RLax](performance/returns.md#reproduce) as a separate numerical reference.

The [return example](../examples/return_targets.rs) checks live and frozen search against exact policy evaluation. Run `cargo run --example return_targets`. The [scalar tests](../crates/device/tests/target_policy/tiny.rs) compare very small returns exactly. An absolute tolerance could accept a zero value for every decision.

The [model column tests](../crates/device/src/table/columns.rs) compare the packed buffers for equivalent rows and columns. [Python tests](../crates/device/python/tests/test_table_columns.py) include noncontiguous and unaligned arrays, masked indices outside the integer range, custom constructors, and modifications to inputs after packing. Compare the [cost of rebuilding the model](performance/tables.md#rebuild-a-model-on-each-call) when the parameters change between searches.

The [retained tree tests](../crates/device/tests/forest.rs) check conditional chance probabilities, changing actors and fractional ties across signed zero. The [planner comparison](../crates/device/tests/model.rs) covers a complete two-step model and sparse action IDs. In a two-player tie, an error of one floating-point unit in the first player's score can switch the second player's target from four to zero or eight. The tests cover both exact ties and adjacent representable values. Use [`forest.py`](../crates/device/bench/forest.py) to measure four rules on identical trees and check the original report against JAX.

The [incomplete tree tests](../src/search/model/_tests/_chance.rs) verify the actor's choice, full coverage, and zero-mass outcomes. [Rust device tests](../crates/device/tests/forest/completion.rs) and [Python tests](../crates/device/python/tests/test_completion.py) repeat different backups on a retained forest. [Cyclic tasks](../examples/stochastic/_completion.rs) check a per-action error bound and a counterexample with a noisy critic. Use [`completion.py`](../crates/device/bench/completion.py) to check the bound on a CPU or CUDA batch with known optimal Q values.

The [finite correction tests](../src/rl/mdp/_policy/_model/_tests.rs) enumerate behavior paths and compare them with the expected Tree Backup, Retrace, and V-trace corrections. The [distribution tests](../src/rl/mdp/_policy/_comparison/_tests.rs) check the contribution of each policy change by replacing one decision at a time.

### Verify the Native Routes

Run `scripts/check/learning bindings` with only the installed wheel, and again with NumPy. The second run includes independent convolution and board fixtures. [`test_prepared.py`](../crates/device/python/tests/test_prepared.py) changes the recorded actions and policy in separate tests. It checks scores with zero target probability, masked actions, mismatched layouts, and independent lifetimes. [`test_native.py`](../examples/accelerator/test_native.py) checks a frozen network through direct table construction, batched predictions, memoized predictions, and enumeration. Use `ARBOLEARN_TEST_CUDA=1` with a CUDA wheel to include device checks.

The [single-precision tests](../crates/device/tests/single.rs) compare separate searches at every budget from 0 through 128 for eight initial states. They check that compensation restores a known tie and that the [planner](../crates/device/tests/single/planner.rs) validates and normalizes rounded distributions. With CUDA, `scripts/check/learning cuda` also checks [training directly from search](design/cuda.md#train-from-a-cuda-search) against the same learner with host targets.

With NumPy, test precision replay, the horizon, and the trajectory routes with no JAX installation.

```sh
PYTHONPATH=examples/accelerator python3 crates/device/bench/precision.py --native-only --workers 4
python3 crates/bench/compare/python/horizon_bench.py --native-only --workers 3 --batch 8 --repeat 1 --row-budgets
python3 crates/device/bench/build_table.py --native-only --actor --repeat 2
python3 crates/device/bench/root_traces.py --native-only --shape 32 8 64 16 --repeat 2
python3 crates/device/bench/decision_traces.py --native-only --shape 32 8 64 --repeat 2
```

The [collector tests](../src/rl/control/_collector/_tests.rs) propagate the behavior probability through Retrace and V-trace. The [search tests](../src/rl/planning/_collection/_tests.rs) cover repeated proposals and all play modes. The [device test](../crates/device/tests/collection.rs) exercises masks and uniform exploration. The [Burn tests](../crates/burn/src/planning/_tests/collection.rs) compare the optimizer steps for recorded, borrowed, and ordinary labels.

The [matched game and model tests](../src/rl/planning/_game_model/_tests.rs) compare every root statistic with afterstates, masks, equal seeds, and different packet sizes. A fresh terminal tests the capacity difference directly. For a trained network run the [paired game and model experiment](performance/host.md#use-the-same-rust-evaluator) and [the solved-move audit](performance/residual.md#trace-individual-reversals).

## When to Reconsider the JAX Backend

Use the [JAX research reference](../research/jax/README.md) to check independent trees whose rules and evaluator can run together on the device. Keep history checks, transpositions, proofs, and sparse information sets in Rust. The [earlier HW6 aggregates](../crates/bench/measurements/samples.md) (`../bench/compare/data/l4.json`) compare different policies, so they cannot isolate the cost of the backend. [`mctx`](https://github.com/google-deepmind/mctx) also runs batched search in JAX. A gap between these implementations is a reason to compare their work per visit before changing frameworks.

On the target GPU, first compare decisions and value backups with the Rust oracle. Time the same shapes and data types on the same GPU, separating the initial compile, host transfers, and warmed calls. [Synchronize each output](https://docs.jax.dev/en/latest/benchmarking.html) before stopping the timer. Repeat with cheap dynamics and then with the same trained evaluator. Record evaluated leaves, batch latency, peak memory and regret on the same held-out positions. Match masks, transform, and root rule wherever possible. If they differ, report the comparison as end-to-end performance of two policies. A persistent search-only bottleneck warrants profiling selection and backup before replacing either kernel.

The [Python table benchmark](performance/tables.md) measures the case where both engines receive resident double-precision tables and return full host arrays. Use `scripts/check/learning bindings` with the installed CPU wheel or `ARBOLEARN_TEST_CUDA=1 scripts/check/learning bindings` with the CUDA wheel. Use `--precision f32` for the native single-precision table or `--backend jax --precision f32` for the original JAX calculation. Arbitrary JAX functions stay on their explicit JAX path. The [three-way comparison](performance/planners.md) reports performance at matched precision and locates decisions that change with rounding.

### Existing Comparisons

The [Othello performance comparison](performance.md) covers concurrent full games, [neural search on HW6](performance.md#neural-search-on-hw6), single-core regression measurements, memory, and move accuracy. The [neural benchmark](design/accelerator.md#compare-with-a-trained-network) checks both implementations against the same solved test positions. The [Rust host runner](design/accelerator.md#rust-trees-with-a-device-evaluator) also compares per-action visits and checks the state of every occupied handle in a small batch. The [device conformance check](design/accelerator.md#check-against-rust) compares decisions, visits, values and policies against the current Rust implementation.

Run `cargo test --release --lib search::_throughput -- --ignored --nocapture --test-threads=1` to measure visits per second on one thread. The [workloads](../src/search/_throughput.rs) cover Othello self-play, uneven batches, reports with hundreds of pending requests, single-visit PUCT, and three searches with 4096 actions and cheap terminals. The wide searches measure sequential halving with and without reading the played action after every visit, and PUCT with early stopping. Compare repeated runs with the same build profile, seeds, and CPU.

- Routing time per request against evaluation time per request, for 19 by 19 Go (`crates/bench/go/src/bin/profile.rs`, [cost model](design/details/routing.md#cost-model)).
- Library throughput and memory (`bytes_per_visit`) on Othello across libraries (`mise run bench:compare`).
- Throughput of self-play and multi-thread search against `medit` (`medit speed`, [play performance](#play-performance)).
- Planned: Isolated per-node microbenchmarks of allocation, routing, and backup across branching factors from 10 to 362, and direct per-node / per-edge memory accounting.
