# Search with Sampled Worlds, Indexed Moves, and Generated Moves

Use [`arbolearn::sampled`](../../src/sampled.rs) for hidden information, joint moves, indexed moves, or continuous proposals. It runs on the CPU with no new dependencies. The [graph engine](interface.md) retains its own defaults, packets, model interface, exact proofs, rewards, training targets and reuse. The [JAX backend](accelerator.md) uses dense action arrays.

For a fully observed simulator that generates actions and stochastic successors, use [`sampled::Tree` or `SampledPlanner`](continuous.md). They reuse sampled outcomes and pause for new model predictions. The information-set engine here draws a fresh world for every simulation.

## What a Game Supplies

Implement `sampled::Game` on a playable world. A call to `rollouts(observer, config, sample)` draws a fresh world on every simulation. The root must be a decision for the observer or a simultaneous turn. For a known root, the sampler can copy the position. For poker, hold the observer's cards and betting history fixed and draw the unseen cards again. The sampler owns the belief model, including any conditioning on previous play.

- The table key is the acting player paired with `information(player)`. Include the player's observations and action history. Exclude hidden cards held by others. Different players can use identical keys.
- Equal keys require the same turn kind and action space. For indexed actions, keep the same ordering. For generated actions, keep the same legal proposal distribution. The engine checks the kind, generation mode and indexed count, rejects a repeated key for one player on a single tree path, and checks the observer's root key on every sample.
- `Turn::Chance` draws one outcome with `chance(rng)`. At `Turn::Simultaneous`, all players choose from the same unmodified state. Then `play` receives the joint action in player order. Give an inactive player a single pass. At a sequential or chance turn `play` receives one action.
- After every `play`, including chance, `last_transition` can supply the edge reward and effective discount as a [`Backup`](equivalence.md). Omitting it gives zero reward and unit discount. A zero discount stops before any further callbacks. Otherwise a terminal utility is the remaining return after the edge. Count a simultaneous move once. Each decision backs up only its own suffix. At a joint move `joint_range` must enclose these local returns for all players.
- Terminals and evaluators must return finite utilities for every player, including those who never acted. `rollouts` plays uniformly from indexed moves and draws generated moves from the proposal distribution. It reports a depth error on truncation. `search` accepts a value function at a new decision, after a new joint move, or at the depth cap. The evaluator can see the sampled world and must return values in player coordinates. A rollout policy using secrets unavailable to its acting player can bias the search.

Each call returns the observer's empirical distribution over visited moves. Use `sample` with independent randomness to play a mixed strategy. Run a separate search for each private observer. `best` returns a most visited move. With a fully known decision root, `best_known` first replays visited candidates to check for an immediate terminal at the supplied maximum payoff. It can also recognize a zero-discount edge that pays the maximum immediately. A single hidden deal cannot establish such a win. `targets_with` can [change the teaching rule](equivalence.md#choose-one-rule-for-the-root) without changing allocation.

To reuse a probability buffer, call `let value = result.write_targets(rule, &mut weights)?;`. Supply one element per visited slot. The [same calculation](../../src/root/_scores.rs) handles a sampled root, a fixed branch list, and a sweep with one trial per candidate. The method borrows every label. It respects duplicate actions, leaves the old distribution intact, and checks the entire row before writing. [Gaussian fitting](continuous.md#fit-a-gaussian-proposal) uses this path directly.

Use `best_slot()` and `sample_slot(&mut rng)` to keep the identity of a candidate when several slots contain the same action. The first method compares visits, then mean return, then prefers the earlier slot. The second draws in proportion to visits. In a [partial round of fixed coverage](../performance/budget/settled/sweeps/partial/README.md), use `best_mean_slot()` to let every slot compete by return. Both work even if a label cannot be cloned. `empirical_value()` reads the expected return under the stored policy. [Recorded-action queries](../../src/rl/planning/proposals/_policy.rs) use the same probabilities as collection and sum the mass over all matching slots.

Use [`result.evaluate_target(target)?`](../../src/sampled/_target.rs) to read a [root target](root.md#reuse-one-decision) and borrow the actions. `Target::Improved` reads the stored empirical probabilities. `Target::Weighted(Rule::Visits)` uses the integer counts when evaluating a cancellation. These can differ in the last bits. `visit_target` reports one slot at a time using reusable scratch space.

`row.estimate(Some(&action))` adds the mass of every matching proposal. It divides the sum of probability times Q by the matching mass, rounding only after the division. At zero mass, it uses the visit mean. `estimate_matching` also accepts a predicate mapping several local labels to one physical action.

## Pause and Resume

Use a [`Session`](../../src/sampled/_session.rs) for one observer at one root. Run a small number of simulations per call, read the distribution, and decide whether to continue. The world sampler still supplies a fresh world for each simulation. The session retains information sets, selected actions, and random streams. It needs no copy of a world.

```rust
let mut session = sampled::Session::new(player, config)?;
session.rollouts(64, &mut sample_world)?;
for choice in session.policy() {
    show(choice.action, choice.visits, choice.probability);
}
session.extend_to(4096);
session.rollouts(session.remaining(), &mut sample_world)?;
let result = session.outcome();
```

Use `session.search(limit, sample_world, evaluate)` for a custom leaf evaluator. Both methods return the number completed by that call. A limit of zero or a spent budget skips the callbacks. `extend_to` raises the total cap and ignores smaller totals. `policy()` yields visited moves without allocating a report. `outcome()` returns an owned snapshot or `None` before the first successful simulation.

For the same sequence of sampled worlds and evaluation calls, [splitting a budget](../../src/sampled/_tests/_sessions.rs) preserves the result for a given seed. Keep stateful callbacks alive across calls. If a simulation fails, `completed()` includes all earlier successes, even in the same call. The failed simulation restores both internal random streams and discards new information keys. It commits no shuffle steps, actions, rewards, or losses. The caller controls any external state changed by the sampler, game, or evaluator. Use a fresh session after a change of root or observer.

### An Exact Check for Two Players

Run `cargo run --release --example strategies` to see both sides of a single simultaneous turn. In this [public game](../../examples/common/duel.rs) the two observers replay the same joint samples with the same seed. The example reads visit counts at 16, 64, 256, 1,024, 4,096 and 16,384 rounds. In a game with private information, different observers generally need different beliefs.

Let a win with rock, paper or scissors earn `r`, `p` or `s` points respectively. The loser pays the winner. The equilibrium mix in that order is proportional to `(s, r, p)`. For instance, doubling rock's prize raises **paper** to 50%. Against that mix all three moves break even. The best-response gap adds what each side could gain by switching to its best pure move against the other's observed frequencies. Zero is optimal. With rock doubled and seed 37 the gap grew from 0.2500 to 0.6094 between the first two checkpoints, then fell to 0.1306 at the last. More samples can temporarily make a strategy easier to exploit.

### Replaying a Seed on Different Targets

Use `Session::new_portable(player, config)` for the same selection arithmetic on native and WebAssembly builds. Compare both players' visit counts from the [strategies example](../../examples/strategies.rs) at six budgets for each of the four payoff matrices. The game and callbacks must make identical decisions, return identical values, and consume the same random draws. A generated proposal receives a `usize` seed. Reduce it to a common width, for example `u64::from(seed as u32)`, when replaying between 32-bit and 64-bit builds.

The default constructor and the one-shot functions use the platform's logarithm and exponential. In the double-rock example the native and WebAssembly builds drew the same 8,192 uniform samples at 4,096 rounds. Small rounding differences fed back into the loss estimates and the first move changed at round 2,591. Using the same `ln` and `exp` results reproduced all the traced weights and moves. The portable path keeps these operations in a fixed order. It applies to UCT and EXP3-IX in sampled search. It does not control floating-point operations in a game, an evaluator, or the graph engine.

The [portable arithmetic](../../src/sampled/_math.rs) only handles `ln` of positive integer counts and `exp` of log weights at or below zero. It reduces the logarithm to a series in `(m − 1) / (m + 1)` for a mantissa near one. For the exponential it subtracts a multiple of ln(2), evaluates a degree-13 polynomial, and scales by a power of two. In a check of 12,800 inputs per function against an 85-digit decimal reference, the largest observed difference was one unit in the last place. The test suite covers extreme exponents, subnormal weights, and counts up to `u64::MAX`. These checks do not establish correct rounding for all inputs.

### Session Cost

The [CPU probe](../../crates/bench/runner/tests/sampled.rs) compares final reports, including the order of moves, means and probabilities, across four seeds, three width settings, and four workloads. Run it in release mode to include timings.

```sh
cargo test --release -p arbolearn-bench --test sampled -- --include-ignored --nocapture --test-threads=1
```

In a separate before-and-after check with Rust 1.100.1 on a pinned CPU, we measured the sum for seeds 0 through 3. Each cell is a median over eight alternating pairs following a warm-up pair. The table uses `Width::All`. Both comparisons start with the older one-shot implementation. A different container ran each comparison, so compare columns only within each pair.

| Workload | Simulations per Seed | Baseline A, `ms` | One Shot, `ms` | Baseline B, `ms` | Chunks of 256, `ms` |
|---|---:|---:|---:|---:|---:|
| Three moves, private signal, and chance | 65,536 | 41.42 | 35.53 | 52.10 | 50.43 |
| Nine simultaneous actions per side | 65,536 | 84.54 | 68.26 | 105.09 | 87.36 |
| `usize::MAX` indexed moves | 65,536 | 72.08 | 63.28 | 100.74 | 91.63 |
| Generated actions | 8,192 | 10.55 | 9.75 | 13.03 | 12.47 |

The chunked runs took one final snapshot. They include the cost of keeping a failed simulation recoverable. The one-shot path discards the entire search on failure. Output fingerprints matched the baseline for all twelve cases in each comparison. These small games measure search bookkeeping with cheap rules. World sampling and evaluation can dominate in a larger application.

## Continuous Proposals

Return `true` from `generated(player)` for each player who needs generated moves. The engine skips `action_count` and passes a uniformly random `usize` seed to `action` whenever it opens an arm. For a real-valued action in the unit interval, implement these methods in `sampled::Game` with `type Action = f64`.

```rust
fn generated(&self, _: Player) -> bool { true }
fn action(&self, _: Player, seed: usize) -> f64 {
    Rng::new(seed as u64).open01()
}
```

Generated moves always use square-root widening. At visit t the node admits at most `ceil(sqrt(t))` proposals. The search stores each proposal for reuse. The proposal function may draw a vector or map the seed to any legal action and must depend only on what the acting player knows. Repeated proposals occupy separate arms. Use indexed moves for a small discrete set where duplicates are common. At a joint turn one player can use proposals while another uses indexed moves. Generated moves support planning without an exhaustive move list. They cannot certify the continuous optimum or provide importance-corrected training targets.

In the [unit interval test](../../src/sampled/_tests/_generated.rs) a move x earns `1 − |x − target|`. We varied the target over 128 seeds. Mean error of the most visited move was 0.062731, 0.015895 and 0.008595 at 64, 1,024 and 4,096 visits. This measures a smooth one-dimensional problem. Narrow or disconnected reward regions may require a better proposal.

## Selection and Storage

Decisions use information-set UCT with random tie breaking. At a joint turn, each player uses [EXP3-IX](https://arxiv.org/abs/1506.03271) on their own payoffs. Set `joint_range` to enclose every player's payoffs. We map the upper end to loss zero and the lower end to one. For width `k > 1` and visit `t`, the learning rate is `sqrt(2 ln(k) / (k t))`. An action with cumulative estimated loss `L` gets weight `exp(-rate * L)`. Only the selected action adds `loss / (probability + rate / 2)`. This is a planning heuristic. The [theory for simultaneous search](https://arxiv.org/abs/1310.8613) requires additional assumptions. We claim no equilibrium guarantee, including for hidden information or widening.

| Width | Eligible Actions at Visit `t` |
|---|---|
| `All` | All indices. UCT draws unvisited actions without replacement before revisiting any. |
| `Progressive` | Up to `ceil(sqrt(t))` uniformly sampled indices |
| `Ranked` | The first `ceil(sqrt(t))` indices in game order |

The width applies to the root too. [Selection](../../src/sampled/_bandit.rs) stores one record per visited action. A shared sparse Fisher-Yates shuffle stores only displaced indices. Unvisited EXP3-IX actions share one probability bucket. Given constant-time indexing, a node with `v` visited moves costs `O(1 + v)` space plus its key, regardless of the legal count. Drawing a new UCT move costs expected constant time. Revisiting with UCT and sampling with EXP3-IX scan at most `v` records. Joint turns sum these costs over players. The engine never forms a Cartesian product. Tests exercise counts up to `usize::MAX`.

## Short Comparisons

These are local CPU checks on [HW4](../../crates/bench/measurements/hardware.md). Each entry is the median for seeds 1 through 5. Build the [Rust examples](../../crates/bench/compare/examples/sampled.rs) and run the [Python harness](../../crates/bench/compare/python/sampled_bench.py) on Linux with the comparison environment installed.

```sh
cargo build --release --manifest-path crates/bench/compare/Cargo.toml --example sampled
crates/bench/compare/.venv/bin/python crates/bench/compare/python/sampled_bench.py --seeds 5
```

### Kuhn Poker

Both engines estimate a visit distribution separately at each of 12 information sets. Both use a fresh uniform draw of the unseen card, one random rollout per leaf, and UCT with exploration 2. [OpenSpiel 2.0.2 IS-MCTS](https://github.com/google-deepmind/open_spiel/blob/v2.0.2/open_spiel/algorithms/is_mcts.cc) gets an extra simulation for its initial root evaluation. OpenSpiel scores both complete tables with `pyspiel.exploitability`, where lower is better. Times sum the searches, excluding process startup, bot construction, and scoring. The Rust game uses compact integer histories. OpenSpiel uses its C++ game and Python bindings. The ratio includes representation and interface costs.

| Decisions per Set | Rust `ms` | OpenSpiel `ms` | Rust Exploitability | OpenSpiel Exploitability |
|---:|---:|---:|---:|---:|
| 128 | 0.284 | 1.738 | 0.1296 | 0.1267 |
| 1024 | 1.870 | 13.164 | 0.1587 | 0.1592 |

The two policies scored similarly. Both became more exploitable at the larger budget. Increasing the number of simulations need not improve this measure.

### Simultaneous Moves

OpenSpiel supplies the zero-sum payoff matrices. With payoffs scaled to unit maximum absolute value, compute the best-response gap `max(A q) - min(p A)` for empirical row and column strategies `p` and `q` from 4096 joint actions. On `matrix_rps` the median gap was 0.0623 against zero for uniform play. On biased `matrix_brps` it was 0.0919 against 0.3333 for uniform play. This checks the strategies against the game directly. OpenSpiel's standard [`MCTSBot`](https://github.com/google-deepmind/open_spiel/blob/v2.0.2/open_spiel/algorithms/mcts.cc) requires sequential play.

### Wide Nodes

[Normal-play Nim](../../crates/bench/compare/examples/sampled/nim.rs) starts with one pile. Each engine receives 64 root decisions and uses random playouts. The Rust action order begins halfway through the pile so the graph's forward expansion and `mctrust`'s reverse expansion encounter comparable successor widths. The sampled engine shuffles indices. OpenSpiel uses its own rules and order. The graph uses UCT without bounds, `mctrust` 0.4.3 uses its defaults, and OpenSpiel uses UCT without solving. The two sampled rows check immediate terminal wins at the known root.

| Engine | 64 Actions, `ms` | 4096 Actions, `ms` | 65,536 Actions, `ms` | Peak Growth at 65,536, `KiB` | Generated Moves at 65,536 |
|---|---:|---:|---:|---:|---:|
| Sampled, all | 0.054 | 0.066 | 0.067 | 104 | 753 |
| Sampled, progressive | 0.080 | 0.087 | 0.101 | 296 | 645 |
| Graph | 0.146 | 1.099 | 14.789 | 9688 | 2,226,849 |
| `mctrust` | 0.069 | 0.433 | 4.810 | 8628 | 6,417,709 |
| OpenSpiel | 0.184 | 4.822 | 97.364 | 6272 | Not measured |

At the largest width the sampled engine held 64 action records across 65 information sets. Generated moves count all requests to the Rust move generators, including rollout moves and repeated listings. Peak resident growth per fresh process includes allocator and code pages. Small deltas are noisy. These timings include game rules, move generation and playouts and do not isolate selection.

The only winning move takes the entire pile. At width 64, full sampled search and OpenSpiel found it on all five seeds. Progressive search, graph UCT and `mctrust` missed it on all five. At widths 4096 and 65,536 every engine missed it on every seed. Cheap exploration cannot ensure coverage. A good ranking can matter more than another small increase in budget.

## Isolating One Wide Decision

Two questions determine how storage scales. Can the engine avoid reserving space for impossible actions in a global vocabulary? Can a node with `K` **legal** moves keep exploring without ever asking for all `K`? Only the second property gives a space bound in terms of distinct moves visited, `v`, when `v` is much smaller than `K`.

| Search | What Expansion Requests | What Remains at a Node |
|---|---|---|
| Rust sampled | A count and an index on first use | `v` action records and at most `v` displaced indices |
| Rust graph | Legal actions and their priors | All legal actions, with separate statistics allocated on demand |
| [`mctx`](https://github.com/google-deepmind/mctx/blob/428bfb7/mctx/_src/tree.py) | Dense logits | Arrays spanning the global action vocabulary |
| [OpenSpiel `MCTSBot`](https://github.com/google-deepmind/open_spiel/blob/v2.0.2/open_spiel/algorithms/mcts.cc) | The action-prior vector from the evaluator | One child per returned action, all legal moves with the standard rollout evaluator |
| [OpenSpiel IS-MCTS](https://github.com/google-deepmind/open_spiel/blob/v2.0.2/open_spiel/algorithms/is_mcts.cc) | Legal vector and a shuffled copy on expansion | Sparse children, with linear temporary storage and a complete root policy |
| [`zxqfl` 0.3.0](https://docs.rs/crate/mcts/0.3.0/source/src/search_tree.rs) | The move iterator consumed at creation | A `MoveInfo` with statistics per move |
| [`mctrust` 0.4.3](https://docs.rs/crate/mctrust/0.4.3/source/src/game_search/phases.rs) | The legal vector at root and child creation | The remaining moves and the children already expanded |

A custom evaluator can preselect a subset for `MCTSBot`. That freezes the menu when the node expands. Lazy indexing lets later visits reach moves outside the initial sample. When the game must enumerate moves to implement `action_count` or `action`, the end-to-end savings can disappear. [Continuous proposals](#continuous-proposals) avoid this enumeration. Proposal-corrected learning from a sampled subset [@hubert2021learning] remains outside this interface.

The [allocation probe](../../crates/bench/compare/examples/wide.rs) isolates a single decision with `u32` actions. Every successor is terminal with payoff zero, so there are no wide descendants or rollout lists. We warmed each case, then counted peak additional live bytes requested through the Rust allocator, including temporary buffers, terminal nodes, and result construction. These are search peaks on x86-64 Linux, excluding stack, allocator metadata, and unused pages. We do not compare process RSS with these totals. Two separate invocations returned identical counts.

| Search at 64 Visits | 64 Legal Moves, Bytes | 4,096 Legal Moves, Bytes | 65,536 Legal Moves, Bytes | Actions Generated at 65,536 |
|---|---:|---:|---:|---:|
| Sampled, all | 4,308 | 6,788 | 6,788 | 64 |
| Sampled, progressive | 1,020 | 1,244 | 1,244 | 8 |
| Graph, UCT | 15,928 | 100,600 | 1,390,840 | 131,072 |
| `mctrust` | 13,840 | 29,968 | 275,728 | 65,536 |
| `zxqfl` | 5,156 | 147,456 | 2,359,296 | 65,536 |

The graph generates the root list both in the game and in the evaluator. At 65,536 moves and only four visits, the sampled peaks were 848 and 680 bytes. OpenSpiel uses a separate C++ allocator. We counted the actual children returned by `MCTSBot.mcts_search` on Nim. With 65,536 legal moves it held 65,536 root records with either four or 64 visited. This diagnostic says nothing about search strength. The [Nim experiment](#wide-nodes) measures the full workload and shows how badly a small sample can miss.

## Policy Quality across Seeds

The [validation script](../../crates/bench/compare/python/validate_sampled.py) repeats the Kuhn and matrix protocols on seeds 101 through 228. The entries below give means and approximate 95% intervals using 1.96 standard errors across seeds. A whole policy table counts as one observation. These intervals describe randomness on a fixed game. They cannot establish equivalence across games.

| Decisions per Information Set | Sampled Exploitability | OpenSpiel IS-MCTS Exploitability | Sampled Minus OpenSpiel |
|---|---:|---:|---:|
| 128 | 0.12658 ± 0.00131 | 0.12488 ± 0.00122 | +0.00170 ± 0.00185 |
| 1,024 | 0.15832 ± 0.00039 | 0.15835 ± 0.00019 | −0.00002 ± 0.00043 |

OpenSpiel varied slightly across processes with the same seeds. A separate run gave 0.12470 and 0.15833. We saw the same direction of change in each run. Uniform play scored 0.45833. OpenSpiel's average CFR+ policy [@tammelin2014solving] scored 0.000068 after 1,024 whole-game iterations. This is an equilibrium reference with a different information and computation budget. For decisions from a belief, use IS-MCTS [@cowling2012information]. For a small two-player zero-sum game where exploitability is the objective, use the CFR+ reference.

| Game | Uniform Gap | 256 Visits | 4,096 Visits | 16,384 Visits |
|---|---:|---:|---:|---:|
| Rock-paper-scissors | 0 | 0.1903 ± 0.0137 | 0.0693 ± 0.0049 | 0.0340 ± 0.0023 |
| Biased rock-paper-scissors | 0.3333 | 0.2802 ± 0.0080 | 0.0976 ± 0.0025 | 0.0498 ± 0.0014 |
| Four-card Goofspiel | 1.5833 | 0.9890 ± 0.0233 | 0.3241 ± 0.0083 | Unmeasured |

Goofspiel uses the first 32 seeds, public bids after each round, ascending prizes and win/draw/loss returns. OpenSpiel supplies all 737 histories including 576 terminals. At each of the 161 decision histories we run a fresh search per player with separate seeds. We compute both best responses by backward induction, averaging over the other player's simultaneous action before optimizing our own. Only the oracle builds the joint tree. The declining gap leaves room for exploitation. The bandit analysis of @neu2015explore alone gives no convergence result for multi-stage planning with observed payoffs [@kovarik2018analysis].

```sh
cargo run --release --manifest-path crates/bench/compare/Cargo.toml --example wide
cargo build --release --manifest-path crates/bench/compare/Cargo.toml --example sampled
crates/bench/compare/.venv/bin/python crates/bench/compare/python/validate_sampled.py --seeds 128
```

## Private Signals and Random Matrices

The [joint tests](../../src/sampled/_tests/_joint.rs) start with two simultaneous choices. One player sees a bit and earns a point for reporting it. The other earns a point for guessing the report without seeing it. One bit occurs four times as often as the other. With truthful reports the best uninformed guess scores 0.8 in expectation. For each choice of majority bit, 8,192 joint simulations produced three information sets and six edges. The uninformed player chose the majority more than 90% of the time and its mean return for that guess lay between 0.74 and 0.86. The test checks separation of private observations in a single round.

For a broader test, we drew 128 zero-sum 3×3 payoff matrices with independent uniform entries in (−1, 1) using seed 14821. For each matrix we used its index as the simulation seed for both players and at every budget. Replaying the same stream yields the two marginals of empirical play. We computed the exact best-response gap `max(A q) − min(p A)` against those distributions. Constant and cyclic matrices check the gap calculation first.

| Visits | Mean Gap | Largest Gap | Games Worse than at Previous Budget |
|---:|---:|---:|---:|
| 64 | 0.41169 | 0.75236 | N/A |
| 256 | 0.29424 | 0.47656 | 13 |
| 1,024 | 0.17592 | 0.27720 | 4 |
| 4,096 | 0.09399 | 0.15144 | 0 |
| 16,384 | 0.04781 | 0.06973 | 1 |

The default EXP3-IX rate depends only on width and visits. The mean and maximum both declined at every step. A single game's gap can increase. This [experiment](../../archives/research/experiments-adaptive.md#terminal-choices-and-paired-searches) uses one stream per matrix and supplies no general convergence guarantee for hidden or multistage games.
