# Task taxonomy for a general MCTS library: how real systems serve each task

## 0. Sources and conventions

Source keys identify the implementations, papers and abstracts consulted for this historical survey. **[MEM]** marks points that were not independently verified.

| Key | Source |
|---|---|
| KG-AE | https://github.com/lightvector/KataGo/blob/master/docs/Analysis_Engine.md |
| KG-ACFG | https://github.com/lightvector/KataGo/blob/master/cpp/configs/analysis_example.cfg |
| KG-GCFG | https://github.com/lightvector/KataGo/blob/master/cpp/configs/gtp_example.cfg |
| KG-SCFG | https://github.com/lightvector/KataGo/blob/master/cpp/configs/training/selfplay1.cfg |
| KG-MCFG | https://github.com/lightvector/KataGo/blob/master/cpp/configs/match_example.cfg |
| KG-GTPX | https://github.com/lightvector/KataGo/blob/master/docs/GTP_Extensions.md |
| KG-README | https://github.com/lightvector/KataGo/blob/master/README.md |
| KG-PLAY | https://github.com/lightvector/KataGo/blob/master/cpp/program/play.cpp (`runBotWithLimits`, `getSearchLimitsThisMove`-style limit code, `GameRunner`) |
| KG-PAPER | Wu, "Accelerating Self-Play Learning in Go", https://arxiv.org/abs/1902.10565 (v5; §3.1 and Appendices D and E) |
| LC-MAIN | https://github.com/LeelaChessZero/lc0/blob/master/src/main.cc |
| LC-STOP | …/lc0/blob/master/src/search/classic/stoppers/stoppers.cc (`SmartPruningStopper`, `VisitsStopper`, `PlayoutsStopper`, `KldGainStopper`, `MemoryWatchingStopper`) |
| LC-COMMON | …/src/search/classic/stoppers/common.cc (`PopulateCommonUciStoppers`, `PopulateCommonStopperOptions`) |
| LC-FACT | …/src/search/classic/stoppers/factory.cc (`MakeTimeManager`) |
| LC-SMOOTH | …/src/search/classic/stoppers/smooth.cc |
| LC-PARAMS | …/src/search/classic/params.cc |
| LC-TOURN | …/src/selfplay/tournament.cc |
| LC-GAME | …/src/selfplay/game.cc |
| LC-MULTI | …/src/selfplay/multigame.cc |
| LC-MUX | …/src/neural/backends/network_mux.cc (`MuxingNetwork::Worker`) |
| LC-DEMUX | …/src/neural/backends/network_demux.cc |
| LC-WRAP | …/src/search/classic/wrapper.cc (`ClassicSearch::StartSearch`) |
| LC-ENGINE | …/src/engine.cc (`UciPonderForwarder`) |
| LC-BENCH | …/src/tools/benchmark.cc |
| OS-AZDOC | https://github.com/google-deepmind/open_spiel/blob/master/docs/alpha_zero.md |
| OS-MCTS | https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/python/algorithms/mcts.py |
| OS-AZ | …/open_spiel/python/algorithms/alpha_zero/alpha_zero.py (`_init_bot`, `_play_game`, `actor`, `evaluator`) |
| OS-EVAL | …/open_spiel/python/algorithms/alpha_zero/evaluator.py |
| OS-AZT | …/open_spiel/algorithms/alpha_zero_torch/alpha_zero.h and vpevaluator.h |
| MX-README | https://github.com/google-deepmind/mctx/blob/main/README.md |
| MX-SEARCH | https://github.com/google-deepmind/mctx/blob/main/mctx/_src/search.py (`search`, `instantiate_tree_from_root`) |
| MX-POL | …/mctx/_src/policies.py (`muzero_policy`, `gumbel_muzero_policy`) |
| MX-SH | …/mctx/_src/seq_halving.py (`get_sequence_of_considered_visits`) |
| PGX-AZ | https://github.com/sotetsuk/pgx/blob/main/examples/alphazero/train.py |
| PGX-PAPER | Koyamada et al., Pgx, https://arxiv.org/abs/2303.17503 |
| MZ-README | https://github.com/rlglab/minizero/blob/main/README.md |
| MZ-EVAL | https://github.com/rlglab/minizero/blob/main/docs/Evaluation.md |
| MZ-CONF | https://github.com/rlglab/minizero/blob/main/minizero/config/configuration.cpp |
| PG-README | https://github.com/facebookincubator/Polygames/blob/master/README.md |
| ELF | Tian et al., "ELF OpenGo", https://arxiv.org/abs/1902.04522 (§3 and Appendix A) |
| MUZ | Schrittwieser et al., MuZero, https://arxiv.org/abs/1911.08265 |
| OTH | Takizawa, "Othello is Solved", https://arxiv.org/abs/2310.19387 |
| MCTSS | Winands, Björnsson and Saito, "Monte-Carlo Tree Search Solver", 2008, https://dke.maastrichtuniversity.nl/m.winands/documents/uctloa.pdf. OS-MCTS cites the paper. The survey examined only the OpenSpiel implementation. |
| GUMBEL | Danihelka et al., Gumbel MuZero, https://openreview.net/forum?id=bERaNdoegnO. The survey examined only the mctx implementation. |

---

## 1. What each system does, by mode

### 1.1 KataGo

**Modes.** `gtp` is single-game play and interactive analysis. `analysis` is the JSON batch analysis engine. `match` runs many bots against each other in one process. `selfplay` generates training data. `benchmark`/`genconfig`/`tuner` are for tuning [KG-README].

**Budget terminology (important).**
- *Visits* include nodes reused from the previous turn's tree; *playouts* count only new search.
- Example: 200 nodes searched last turn, 50 still valid. `maxVisits=200` searches 150 new nodes; `maxPlayouts=200` searches 200 new nodes.
- Search may also stop early to obey time controls [KG-GCFG, "Search limits"].

**GTP play** [KG-GCFG]
- Budget: `maxVisits`/`maxPlayouts`/`maxTime` together (example config `maxVisits=500`), plus clock-driven limits.
- Time controls: `lagBuffer=1.0` s.
- Search scaling factors:
  - `searchFactorAfterOnePass=0.5` and `searchFactorWhenWinning=0.4` above 0.95 winrate, both "for human-friendliness".
  - Comment them out "if running a controlled match… with fixed compute per move".
- Pondering: `ponderingEnabled` with separate `maxVisitsPondering`/`maxPlayoutsPondering`/`maxTimePondering=60`. The time cap is recommended "so that KataGo won't … run out of RAM if left unattended".
- Threads: `numSearchThreads` on one tree. "On powerful GPUs the optimal threads may be much higher than the number of CPU cores… to feed efficient large batches"; tune with `benchmark`.
- Move selection: optional `chosenMoveTemperature*`, LCB selection (`useLcbForSelection`, `lcbStdevs=5`, `minVisitPropForLCB=0.15`). Resignation: `resignThreshold`/`resignConsecTurns`.
- Clock protocols: `kgs-time_settings` (none/absolute/canadian/byoyomi) and `kata-time_settings`, which adds fischer and fischer-capped [KG-GTPX].
- [MEM] KataGo's internal time allocation was outside the review.

**GTP analysis** [KG-GTPX]
- `lz-analyze`/`kata-analyze` "will run forever", printing `info` lines every `interval` centiseconds until any new command arrives.
- Output per move: visits, winrate, scoreLead, prior, LCB, order, PV, optional ownership. `rootInfo` gives the root totals.
- `kata-genmove_analyze` streams while doing a normal timed genmove.
- `kata-search_cancellable` searches without playing and can be cancelled. It does not start pondering, so the controller should send `play` immediately.
- `focus` re-sends keep the tree ("no search progress is lost").

**Analysis engine** [KG-AE, KG-ACFG]
- Protocol: asynchronous JSON lines. Results come back out of order. One query can analyze many turns (`analyzeTurns`).
- Per-query controls: `maxVisits` and other overrides (`overrideSettings`), `priority`, `reportDuringSearchEvery` (partial results with `isDuringSearch=true`), `avoidMoves`/`allowMoves`/`focusMoves`, `includeOwnership`/`includePolicy`/`includePVVisits`.
- Actions: `terminate` returns results so far; `clear_cache`.
- Output: per-move visits, edgeVisits, winrate, scoreLead, scoreStdev, prior, utility, LCB, order, PV and pvVisits. `rootInfo` adds raw NN values and hashes.
- Concurrency is two-dimensional: `numAnalysisThreads` (positions in parallel) × `numSearchThreadsPerAnalysisThread` (threads per tree).
  - Low latency: 2 × 16.
  - Throughput ("never care about the response latency"): 32 × 1.
  - "Using multiple threads on the same search will both make things slower and weaken the search (holding playouts fixed)".
- Batch rule: `nnMaxBatchSize × GPUs ≥ total threads`.
- Exploration: `wideRootNoise=0.04` by default "under the presumption that the analysis engine will be used mainly for analysis". Set it to 0 to maximize playing strength.
- Memory: `includeOwnership` "will double memory usage". The NN cache "is typically the largest memory usage". Overlapping queries on nearby moves benefit from the shared NN cache; there is no tree reuse across queries. An experimental `useEvalCache` remembers evaluations of nodes with ≥ `evalCacheMinVisits` across searches.

**Match** [KG-MCFG]
- Runs a pool of bots, each with its own model and parameters (`nnModelFile0`, `maxVisits1`, …), all sharing GPU batching. Example: `numGameThreads=8`, `numSearchThreads=1`, `maxVisits=500`.
- Warning in the config: with time limits, games "compete … for compute" and results are "not reflective of the strength … in a real match". With fixed visits and `numSearchThreads=1` "there should be no problem".

**Self-play** [KG-SCFG, KG-PLAY, KG-PAPER]

*Concurrency.* `numGameThreads=128`, `numSearchThreads=1`, `nnMaxBatchSize=128`. Batching comes from many games, not from threads within one tree.

*Playout cap randomization* (paper):
- Fraction p of turns get a full search (cap N); the rest get a fast search (n < N).
- Only full-search turns are recorded.
- "For fast searches, we also disable Dirichlet noise and other explorative settings".
- Main run: p=0.25, (N,n) = (600,100), annealed to (1000,200).
- Current config: `cheapSearchProb=0.75`, `cheapSearchVisits=100`, `maxVisits=600`, `cheapSearchTargetWeight=0`.

*Late game.*
- Paper: no resignation. When the losing side's winrate stays below 5% for 5 turns, visits are capped to an interpolation between n and N and the training samples are down-weighted.
- Current config: `reduceVisits` threshold 0.9 with lookback 3 and `reducedVisitsMin=100`.

*Tree reuse (from code).*
- When the same bot plays both colors, `clearBotBeforeSearchThisGame=true`, "to make sure root noise is effective on each new search".
- Cheap searches with `cheapSearchTargetWeight<=0` skip the clear (they reuse the tree) and remove root noise and root temperature.
- Net effect: noised, recorded full searches start fresh; cheap searches reuse the tree.
- LCB is disabled for the played move in self-play ("HACK") but still shapes the policy target.

*Exploration and targets.*
- Root noise: `rootDirichletNoiseTotalConcentration=10.83`, weight 0.25.
- Paper: α = 0.03·19²/N_legal, root policy softmax temperature 1.03, forced playouts with policy target pruning.
- Move temperature: `chosenMoveTemperatureEarly=0.75`, halflife 19, then 0.15.
- `rootNumSymmetriesToSample=4`.
- Game variety: forks, `initGamesWithPolicy`, komi/rule/board-size randomization.
- `switchNetsMidGame=true` hot-swaps nets.

*Gating* (paper, App. E):
- Fixed 300 visits (400 later). Komi fixed. Full search from the first turn. Temperature starts at 0.5.
- "Dirichlet noise and forced playouts and visit cap oscillation are disabled, tree reuse is enabled". Resignation on.
- Pass criterion: ≥100 of 200 games.

### 1.2 Leela Chess Zero (lc0)

**Modes.** Default UCI engine; `selfplay` ("Play games with itself", which also covers tournaments); `benchmark` ("Quick benchmark"); `bench` ("Very quick"); `backendbench` [LC-MAIN]. Benchmark defaults are 10 s × 34 positions or 0.5 s × 10 positions [LC-BENCH]. Which mode maps to which default is inferred from the labels.

**Budgets as composable stoppers** [LC-COMMON, LC-STOP]
- A `ChainedSearchStopper` combines `VisitsStopper` (UCI `go nodes`), `PlayoutsStopper` (when `NodesAsPlayouts`), `TimeLimitStopper` (`movetime` minus `MoveOverheadMs`, default 200 ms), `DepthStopper`, `MateStopper` and `MemoryWatchingStopper` (`RamLimitMb`).
- "Intrinsic" stoppers are `SmartPruningStopper` and `KldGainStopper` (`MinimumKLDGainPerNode`).
- When `infinite || ponder || mate`, intrinsic stoppers are not added and no movetime stopper is added.

**Smart pruning** [LC-COMMON, LC-STOP]
- Stops when remaining playouts (time × estimated nps / factor) < visits(best) − visits(second).
- Also stops immediately on a single legal move, when at most one non-losing move remains, or when a terminal win is found.
- Default `SmartPruningFactor` = 1.33 for UCI and 0 otherwise, so it is off in self-play.

**Time management** [LC-FACT, LC-SMOOTH]
- Pluggable managers: `legacy` (default), `smooth`, `alphazero`, `simple`; `Slowmover` scales the budget.
- `smooth` explicitly models tree reuse (`init-tree-reuse=0.52`, `max_tree_reuse`), an nps estimate and a "piggybank" of saved time.
- [MEM] The review did not cover the internals of every manager.

**UCI analysis outputs** [LC-PARAMS]
- `MultiPV` (1–500), `PerPVCounters`, `VerboseMoveStats`, `ScoreType`.
- `go infinite` runs with intrinsic stoppers disabled [LC-COMMON].

**Tree reuse in UCI.** The tree persists; `ResetToPosition` detects whether the new position continues the same game, and `ClearTree` trims it [LC-WRAP]. Pondering uses UCI `go ponder`; a ponder forwarder rewrites info for the predicted line [LC-ENGINE].

**Intra-tree batching** [LC-PARAMS]
- `MinibatchSize` (0 = backend-suggested): "Larger batches may reduce strength a bit, especially with a small number of playouts".
- `MaxCollisionVisits`/`MaxCollisionEvents`.
- `OutOfOrderEval` (default true): cache hits and terminals are evaluated immediately during gathering.
- `MaxPrefetch` (default 32) fills spare batch slots with likely-useful positions.
- `TaskWorkers` help gathering.

**Self-play/tournament defaults** [LC-TOURN, LC-GAME]
- `parallelism=8` games, `threads=1` per game, `share-trees=true` (both players share one tree), `reuse-tree=false` (`TrimTreeAtHead` each move).
- Backend `multiplexing`, `MinibatchSize=32`, `OutOfOrderEval=false`, `MaxCollisionVisits=1`, `Temperature=1.0`, `DirichletNoiseEpsilon=0.25`, `CPuct=1.2`.
- Visits, playouts or movetime are required.
- Per-player and per-color option contexts (`player1.white`, …) let one process run a model-vs-model tournament with opening books (`openings-pgn`, `mirror-openings`).
- "Policy mode" and "value mode" play deterministic search-free games batched across games [LC-MULTI, LC-TOURN].

**Backend multiplexing** [LC-MUX, LC-DEMUX]
- The `multiplexing` worker pulls whatever computations are queued from many searches into one batch, up to `max_batch` (default 256). It never waits on a timeout; batching is opportunistic.
- `demux` splits one batch across several backends or GPUs.

### 1.3 OpenSpiel

- **MCTSBot** [OS-MCTS]: `max_simulations` budget and a pluggable `Evaluator`; `RandomRolloutEvaluator` is the default.
  - `solve=True` backs up proven values (MCTS-Solver, max^n). The loop exits early once the root is proven.
  - Optional `dirichlet_noise`, `child_selection_fn` (UCT or PUCT), and `random_state` "to make it deterministic".
  - A fresh root per `mcts_search`, so no tree reuse; `restart_at` is a no-op.
  - Docstring: memory "grow[s] linearly with simulations × branching factor".
- **AlphaZero split** [OS-AZDOC, OS-AZ]:
  - *Actors* run self-play with two MCTSBots sharing one NN evaluator; trajectories go to a queue.
  - The *learner* keeps a FIFO replay buffer, trains, checkpoints, and pushes weights to actors.
  - *Evaluators* continually play the latest checkpoint against pure MCTS+Solver. The opponent gets `max_simulations·10^(difficulty/2)` simulations, cycling over `eval_levels`, with results averaged over `evaluation_window`.
- **How evaluation games differ** [OS-AZ `_init_bot`, `evaluator`]:
  - The AZ bot has no Dirichlet noise and `solve=False`.
  - Temperature 1 with `temperature_drop=0`, which means argmax from move 0.
  - The opponent uses `solve=True` with random-rollout evaluation.
  - Self-play samples moves by visit count^(1/T) until `temperature_drop` moves, then argmax.
- **Implementations.** Python uses one process per actor, no batching, CPU only. C++/LibTorch "uses threads, a shared cache, supports batched inference" [OS-AZDOC]. Config fields include `inference_batch_size`, `inference_threads`, `inference_cache`, `actors`, `evaluators`, and `cutoff_probability`/`cutoff_value` (early game cutoff) [OS-AZT]. The NN evaluator has an LRU cache keyed by observation and legal mask [OS-EVAL].

### 1.4 mctx and Pgx (fully batched on accelerators)

**mctx** [MX-README, MX-SEARCH, MX-POL, MX-SH]
- Search "operate[s] on batches of inputs, in parallel". Each simulation step advances all B trees by one leaf and calls `recurrent_fn` once on a [B]-batch, so the batch size equals the number of games and there is no virtual loss.
- The tree is preallocated arrays of `[B, num_simulations+1]` and `[B, num_simulations+1, num_actions]`; memory is fully static.
- The loop is `fori_loop` over a fixed `num_simulations`. `max_depth` and root `invalid_actions` are supported.
- A new tree per call, so no reuse. The `mctx-az` fork adds "subtree persistence".
- `muzero_policy` uses Dirichlet 0.25/0.3 and temperature. `gumbel_muzero_policy` (recommended) uses `max_num_considered_actions=16`.
- The Gumbel sequential-halving visit schedule is computed up front from `num_simulations` (`get_sequence_of_considered_visits`). **A Gumbel root therefore needs a fixed, known-in-advance simulation budget and cannot be stopped by time or interrupt.**
- Outputs are `action` and `action_weights` (the policy training target).
- Determinism comes from explicit `rng_key`.

**Pgx** [PGX-PAPER, PGX-AZ]
- JAX environments vectorized over "thousands of simultaneous simulations", 10–100× faster than Python implementations.
- The AlphaZero example uses `selfplay_batch_size=1024`, `num_simulations=32`, `max_num_steps=256`, Gumbel MuZero policy, with env `vmap` + `pmap` and auto-reset.
- Its `evaluate` is raw policy vs a baseline model, by sampling. The docstring says it is "only for debugging. Please use MCTS and run tournaments for serious evaluation." It is not a search arena.

### 1.5 MiniZero, Polygames, ELF OpenGo

**MiniZero** [MZ-README, MZ-EVAL, MZ-CONF]
- Components: server, self-play workers, optimization worker, data storage.
- Iterations are synchronous: the server stops self-play and then trains.
- "Each self-play worker maintains multiple MCTS instances to play multiple games simultaneously with batch GPU inferencing… runs the selection for each MCTS to collect a batch of leaf nodes".
- `zero_server_accept_different_model_games` accepts games from stale models.
- `actor_mcts_think_time_limit` and `actor_mcts_think_batch_size` apply "only … when running console". Time budgets and intra-tree batches exist only for interactive play; self-play uses `actor_num_simulation`.
- Evaluation:
  - *self-eval* plays iteration i vs i+k of one run and reports Elo.
  - *fight-eval* plays iteration i of run A vs iteration i of run B.
  - Recommended evaluation settings: `actor_num_simulation=400`, select by count, no Dirichlet or Gumbel noise. Random rotation or softmax may be re-added "when games become too similar".

**Polygames** [PG-README]
- Modes: `train`, `eval` (vs pure MCTS or another checkpoint, offline or `real_time` during training), `traineval`, `human` (with `total_time` and `time_ratio=0.07` of remaining time per move).
- Threads:
  - Train uses `num_game × num_actor` threads; `num_actor` = threads per tree.
  - Total parallel games = `num_game × per_thread_batchsize`.
  - Eval uses separate `num_actor_eval` and `num_actor_opponent`, with no `per_thread_batchsize`.
  - Threads-per-tree gains flatten "around 8".
  - Human mode: `num_actor` ≈ 5 × CPUs.
- Devices: the first device trains and the others generate games.
- Example eval: 400 rollouts vs pure MCTS with 1000 rollouts.

**ELF OpenGo** [ELF]
- Roles: self-play workers, a training worker, and an evaluator. The evaluator plays 400 games between the new and current model and accepts at ≥55%; this is AlphaGo Zero-style gating.
- Scale: 2,000 self-play GPUs and 8 training GPUs; 1,600 rollouts/move; cpuct 1.5; virtual loss 1.0.
- GPU co-location: 32 self-play workers per GPU × 8 game threads gives a theoretical batch of 256, limited to 128. Throughput is near-linear up to batch 16 and sublinear to 128.
- Per-game latency is about 1 hour, faster than new models arrive, so self-play is asynchronous with heterogeneous models.
- Against professionals: 50 s/move ≈ 80,000 rollouts, no pondering.

### 1.6 Solving, endgame and single-agent planning (brief)

- **MCTS-Solver** [OS-MCTS, MCTSS]: back up proven win/loss/draw values. A node is proven if any child is a proven max-utility win, or if all children are proven. Stop when the root is proven. In OpenSpiel it is a flag on the normal bot.
- **Lc0** uses terminal knowledge for early stopping: "Terminal win found", "At most one non losing move" [LC-STOP].
- **Othello endgame.** The weak solution of Othello used modified **Edax, i.e. alpha-beta with a transposition table and move ordering**, not MCTS, on positions with 36 empty squares [OTH]. Strong Othello practice is to switch to an exact alpha-beta endgame solver near the end [MEM: typically around 20–30 empties]. For an MCTS library, the exact solver should be a pluggable leaf or terminal oracle.
- **MuZero** [MUZ]:
  - Single-agent support: intermediate rewards, discount (Atari γ=0.997), and Q normalized by the min/max seen in the tree.
  - Budgets: 50 simulations in Atari (every 4th frame, action repeated) and 800 in board games.
  - Gains plateau around 100 simulations in Atari.
  - Atari trajectories are sent as intermediate sequences every 200 moves.
  - **Reanalyze** re-runs MCTS on old trajectories with the latest network to refresh targets. KataGo has an analogous internal path, `reanalyzeCheapSearchPositions` [KG-PLAY].
- **Recalled [MEM]**:
  - AlphaGo Zero keeps the played child's subtree as the new root, with its statistics, in self-play.
  - AlphaZero's per-game Dirichlet α is 0.3 for chess, 0.15 for shogi and 0.03 for Go.
  - The Gumbel paper's policy-improvement guarantee is cited only via MX-README.

---

## 2. Per-task profiles

All values below are drawn from §1; source keys appear in brackets.

### T1. Training self-play (data generation)
| Dimension | Practice |
|---|---|
| Budget kind | Fixed **visits/simulations**, often randomized per move: KataGo full/cheap caps and reduced visits when decided [KG-SCFG, KG-PAPER]. Never time, which would make data hardware-dependent. Gumbel requires a fixed budget [MX-SH]. |
| Outputs | Chosen move, **policy target** (visit distribution, possibly pruned/forced-playout-corrected [KG-PAPER]), root value, per-sample weight (KataGo target weights [KG-SCFG]), game result, auxiliary targets. Nothing streamed. |
| Concurrency/batching | **Many games × 1 thread per tree**, batched across games: KataGo 128×1 [KG-SCFG]; Lc0 `parallelism=8` with mux backend [LC-TOURN, LC-MUX]; ELF 32 workers × 8 threads per GPU [ELF]; MiniZero multi-MCTS per worker [MZ-README]; mctx lockstep B=1024 [PGX-AZ]. |
| Typical budgets | 32 (Pgx Gumbel), 100/600 (KataGo), 800 (AlphaZero/MuZero board [MUZ]), 1600 (ELF), 50 (MuZero Atari). |
| Priority | **Throughput.** Per-game latency can be about 1 hour [ELF]. |
| Tree reuse/pondering | Usually **reset** before noised, recorded searches (KataGo clears when one bot plays both sides; Lc0 `reuse-tree=false`). KataGo reuses for cheap searches. Lc0 shares one tree for both players. No pondering. |
| Noise/determinism | Root Dirichlet (ε=0.25), root policy temperature, move temperature schedule, random symmetries, opening and rules randomization. Fast searches run without noise (KataGo). Determinism not required, but seedable (mctx `rng_key`). |
| Memory | Many small, short-lived trees with bounded size (cap × branching). Static preallocation is possible (mctx). Moderate NN cache (KataGo 2^21 vs 2^23 in analysis). |
| Main optimizations | Cross-game batching; playout cap randomization; reduced visits instead of resignation; NN cache; FP16; model hot-swap mid-game; asynchronous heterogeneous-model games; policy target pruning; LCB off for the played move. |

### T2. Arena / gating / internal evaluation (model vs model, or vs pure MCTS)
| Dimension | Practice |
|---|---|
| Budget kind | Fixed **visits** (KataGo gating 300–400 [KG-PAPER]; MiniZero 400 [MZ-EVAL]; Polygames 400 vs 1000 [PG-README]). KataGo warns that time budgets in multi-game matches are unrepresentative [KG-MCFG]. |
| Outputs | Game results, Elo/winrate (`elo.csv`, Nash averaging [ELF]), game records. |
| Concurrency/batching | Many games, **two or more models in one process**, each with its own NN queue: KataGo `nnModelFile0/1` per-bot params [KG-MCFG]; Lc0 `player1/player2` contexts [LC-TOURN]. 1 thread per tree for reproducibility. |
| Typical budgets | 300–1600 visits; 200–400 games per gate (KataGo 200, ELF 400). |
| Priority | Throughput, but fairness and statistical validity dominate. |
| Tree reuse/pondering | **Reuse on** (KataGo gating) or shared trees (Lc0 default). Separate trees per player when models differ. No pondering. |
| Noise/determinism | Noise **off**, low temperature (KataGo 0.5 start; Lc0/MiniZero argmax). Diversity comes from opening books (`openings-pgn`, `mirror-openings`) or random rotations. Fixed visits + 1 thread = reproducible. |
| Memory | Like T1 but trees persist across the game. |
| Main optimizations | Shared GPU batching across games and models; mirrored openings; early resignation; per-player configs. |

### T3. External match play (GTP/UCI vs other programs, under a clock)
| Dimension | Practice |
|---|---|
| Budget kind | **Time** via a time manager (main time, byo-yomi, Fischer, lag buffer or move overhead), combined with optional visit/playout caps. Smart pruning stops early. |
| Outputs | Best move (+ ponder move in UCI), resign/pass decisions, optional streamed `info` while thinking (`kata-genmove_analyze`). |
| Concurrency/batching | **One tree, many threads**, batching inside the tree via virtual loss or collision handling (KataGo `numSearchThreads`; Lc0 minibatch, out-of-order eval, prefetch). |
| Typical budgets | Seconds to a minute per move (ELF 50 s ≈ 80k rollouts); default example `maxVisits=500` [KG-GCFG]. |
| Priority | **Latency**: meet the clock and maximize strength per second. |
| Tree reuse/pondering | **Reuse across moves** (visit vs playout accounting; Lc0 `smooth` models a reuse fraction). **Pondering** on the opponent's time, capped in time or visits to bound RAM (KataGo `maxTimePondering=60`). |
| Noise/determinism | No noise. LCB move selection; small early temperature optional. Not deterministic (multi-threaded). |
| Memory | A single large tree that grows across moves and during pondering. Needs a RAM stopper (`RamLimitMb`) and subtree pruning. |
| Main optimizations | Smart pruning; time-manager reuse model; LCB; fast play when winning or after passes (disable for controlled matches); resignation; NN cache. |

### T4. Interactive analysis (single position, human or GUI in the loop)
| Dimension | Practice |
|---|---|
| Budget kind | **Unbounded** until cancelled (`lz-analyze`, `go infinite`), or a generous cap. Intrinsic stoppers off [LC-COMMON]. |
| Outputs | **Streaming** at an interval: per-move visits, winrate/Q, score, prior, LCB, order, PV (+ PV visits), MultiPV, ownership, root info. |
| Concurrency/batching | One tree, many threads (as T3). |
| Typical budgets | Open-ended. |
| Priority | Latency of the first useful report, then anytime quality. |
| Tree reuse/pondering | Keep the tree while the user navigates (KataGo `focus` re-sends keep the tree). Optional persistent eval cache across positions (`useEvalCache`). |
| Noise/determinism | Wider root exploration to populate alternatives (`wideRootNoise=0.04`, `rootPolicyTemperature`, `rootFpuReductionMax=0`). `avoid`/`allow`/`focus` constraints. |
| Memory | Unbounded growth; needs caps. Ownership doubles memory. |
| Main optimizations | Report throttling; MultiPV; focus/avoid; root symmetry sampling for a cleaner prior. |

### T5. Batch analysis / game review / reanalysis service
| Dimension | Practice |
|---|---|
| Budget kind | Fixed **visits** per query (overridable), optional `maxTime`. |
| Outputs | One final JSON per position (optional partial reports), with the same fields as T4. Reanalysis emits refreshed training targets instead [MUZ]. |
| Concurrency/batching | **Many positions in parallel × few threads each** (KataGo 32×1 for throughput), cross-position batching; queue with priorities; out-of-order completion; terminate. |
| Typical budgets | Hundreds to thousands of visits per position (example default 500). |
| Priority | Throughput, but per-query priority lets interactive users jump the queue. |
| Tree reuse/pondering | No tree reuse across queries; the shared NN cache exploits overlap between adjacent turns [KG-AE]. |
| Noise/determinism | Small wide-root noise for analysis; `nnRandomize` symmetries. `clear_cache` gives a "fresh" look for variance studies. |
| Memory | NN cache dominates; one tree per in-flight position. |
| Main optimizations | Cross-position batching, priorities, cache sharing, request coalescing (`analyzeTurns`). |

### T6. Benchmark / tuning
| Dimension | Practice |
|---|---|
| Budget kind | Fixed visits (`kata-benchmark NVISITS`) or fixed time over a fixed position set (Lc0 10 s × 34 positions). |
| Outputs | Nodes/s, NN evals/s, batch statistics; recommended thread count. |
| Concurrency/batching | Sweeps threads-per-tree and batch size. |
| Typical budgets | Seconds per configuration. |
| Priority | Measurement fidelity. |
| Tree reuse/pondering | Off; caches cleared ("may have the side effect of clearing the nn cache" [KG-GTPX]). |
| Noise/determinism | Off; fixed seed preferred (`searchRandSeed`-style option [KG-GCFG]). |
| Memory | Not critical. |
| Main optimizations | Not applicable; it is the tool used to pick `numSearchThreads` and `nnMaxBatchSize`. |

### T7. Solving / endgame proof
| Dimension | Practice |
|---|---|
| Budget kind | **Until solved** (root proven), with a safety cap [OS-MCTS]. |
| Outputs | Proven value (W/D/L or exact score) and a proof move; best move otherwise. |
| Concurrency/batching | Mostly sequential. Exact endgames are handed to alpha-beta (Edax) [OTH]. |
| Typical budgets | Problem-dependent: hours to cluster-scale for the full Othello solution. |
| Priority | Correctness. |
| Tree reuse/pondering | Reuse is valuable because proofs persist. A transposition table matters. |
| Noise/determinism | No noise; deterministic. |
| Memory | Proof flags per node plus a TT; can be large. |
| Main optimizations | Proven-value backup, pruning proven-losing children, early stop, an exact solver at the leaf below N empties [MEM threshold]. |

### T8. Single-agent planning (MuZero/Atari)
| Dimension | Practice |
|---|---|
| Budget kind | Fixed simulations (50) [MUZ]. |
| Outputs | Action, visit policy, value with discounted n-step returns. |
| Concurrency/batching | Batched across environments (mctx-style lockstep). |
| Typical budgets | 50 (6 still works for Ms. Pacman per [MUZ]). |
| Priority | Throughput. |
| Tree reuse/pondering | None. |
| Noise/determinism | Root Dirichlet in training. |
| Memory | Learned-model embeddings stored per node (mctx `embeddings [B,N,…]`). |
| Main optimizations | Min-max Q normalization, value rescaling (`actor_mcts_value_rescale` [MZ-CONF]), reward and discount in backup. |

(T9, search-free policy/value play: budget = 1 evaluation, batched across games. Lc0 policy/value mode [LC-MULTI]; Pgx `evaluate` [PGX-AZ]. It is a degenerate preset of T2.)

---

## 3. Proposed taxonomy

### 3.1 Orthogonal axes
| # | Axis | Values seen in practice |
|---|---|---|
| A | **Stop condition** (composable, Lc0-style chain [LC-COMMON]) | max visits (tree total) · max playouts (new this search) · wall time · clock-derived time (time manager) · until-root-proven · unbounded/cancel token · RAM limit · intrinsic early-stop (smart pruning [LC-STOP], KLD-gain) |
| B | **Root policy / final selection** | argmax visits · LCB [KG-GCFG] · temperature sampling with schedule · Gumbel sequential halving [MX-POL] · target extraction (visits, pruned visits, Gumbel completed-Q weights) |
| C | **Root exploration** | Dirichlet ε/α (or shaped) · root policy temperature · root FPU · forced playouts · wide-root noise · avoid/allow/focus move sets · symmetries sampled |
| D | **Tree lifetime** | fresh per search · reuse subtree after own and opponent moves · shared between both players · persist across queries (eval cache) |
| E | **Concurrency topology** | trees in flight (games/positions) × threads per tree [KG-ACFG]; leaf collection = virtual-loss minibatch per tree vs one leaf per tree per step (mctx lockstep) |
| F | **Evaluator plumbing** | one or many models; batch collector (opportunistic mux [LC-MUX] vs fixed-size padded); NN cache; device split (demux) |
| G | **Reporting** | final only · final + training record · streamed snapshots every Δt · MultiPV/per-move stats/PV/ownership |
| H | **Value semantics** | two-player zero-sum terminal (±1) · n-player max^n · single-agent discounted rewards with min-max normalization [MUZ] · proven values (solver) |
| I | **Game-level policy** (outside search) | resignation, reduced visits when decided, fast play when winning, temperature by move number, playout cap randomization |

### 3.2 Named task types (presets)
| Preset | A (stop) | B (select) | C (noise) | D (tree) | E (topology) | G (report) |
|---|---|---|---|---|---|---|
| **SelfPlay** | visits, randomized cap per move | sample by visits with T schedule; emit target | Dirichlet on full searches only | fresh for full searches, reuse for cheap ones | many games × 1 thread | training record |
| **Arena** | fixed visits | argmax / LCB, low T | off | reuse; per-player trees | many games × 1 thread, multi-model | result + record |
| **Match** (GTP/UCI) | clock (time manager) ∧ optional caps ∧ smart pruning; ponder = unbounded with caps | LCB | off | reuse + ponder | 1 tree × N threads | best move (+ optional stream) |
| **Analyze** (interactive) | unbounded / cancel | none (report all) | wide root | keep while navigating | 1 tree × N threads | streamed MultiPV stats |
| **AnalyzeBatch** / Reanalyze | visits per query | report all / emit targets | small | none across queries; shared NN cache | many positions × few threads, priority queue | one final per query |
| **Benchmark** | fixed visits or time | n/a | off | cleared | sweep | throughput stats |
| **Solve** | until proven ∧ cap | proven move | off | reuse + TT | 1 tree | proof value |
| **Plan** (single-agent) | fixed sims | Gumbel or visits | Dirichlet (train) | fresh | batched envs | action + target |

### 3.3 What should be API options and what should be drivers

**Independent options** on a per-search request or config, since all of them vary freely across tasks:
- Stop conditions (A) as a composable list. Keep **visits vs playouts** as distinct units, because KataGo and Lc0 both distinguish them.
- Root selection and target extraction (B).
- Root exploration (C).
- Move constraints: avoid, allow, focus.
- Reporting sinks (G) with interval and fields, including MultiPV.
- Seed.
- Solver backup on or off (H).
- Value semantics/normalization (H) as a game-trait property.

**Separate drivers** (run loops). They own scheduling, the evaluator queue, tree lifetime and I/O, and differ structurally rather than by parameters:
1. **MultiGameDriver** (SelfPlay, Arena, Plan, policy-only play).
   - Many independent trees advance in lockstep or asynchronously.
   - One cross-tree batch collector, optionally per model.
   - Game-level policy (I): resign, reduced visits, temperature schedule, playout cap randomization, opening sources.
   - Training-record emission and model hot-swap.
2. **EngineDriver** (Match and interactive Analyze over GTP/UCI).
   - One persistent tree with N threads and intra-tree batching.
   - Time manager, pondering with caps, tree reuse across moves.
   - Cancellation and periodic snapshots.
3. **AnalysisServiceDriver** (AnalyzeBatch/Reanalyze).
   - Priority queue of position queries; M positions in flight × k threads.
   - Shared NN cache, terminate, partial reports, out-of-order results.
4. **Benchmark** and **Solve**: thin wrappers.
   - Benchmark = EngineDriver or service plus sweeps.
   - Solve = EngineDriver with `UntilProven` stop, solver backup, a transposition table and an optional exact-endgame leaf oracle (as Othello practice uses alpha-beta [OTH]).

All four drivers should share one core: tree + select/expand/backup + "collect leaves → evaluation requests → apply results". The leaf-collection granularity (axis E) should be a core strategy rather than a driver detail, so that both the mctx-style lockstep (one leaf per tree per step) and the KataGo/Lc0-style virtual-loss minibatch work against the same evaluator queue.

### 3.4 Coupling constraints to enforce in types and validation
1. **Gumbel root ⇒ fixed simulation count known at search start.** The halving schedule is precomputed from `num_simulations` [MX-SH]. It is incompatible with time, unbounded or smart-pruning stops; reject those combinations, or use plain PUCT for them.
2. **Arena or multi-game evaluation ⇒ visit or playout budgets and 1 thread per tree** for valid results [KG-MCFG]. Time budgets are only meaningful in EngineDriver.
3. **Ponder / infinite / mate ⇒ intrinsic stoppers disabled** (smart pruning, KLD-gain) [LC-COMMON]. Pondering still needs visit, time or RAM caps [KG-GCFG].
4. **Noised, recorded self-play search ⇒ fresh root, or at least re-noised root.** KataGo clears the tree so "root noise is effective on each new search" [KG-PLAY]. Reuse is fine for un-noised cheap searches.
5. **Intra-tree batch size trades strength for speed** at low visit counts [LC-PARAMS, KG-ACFG]. Self-play should get its batch from games, not from threads per tree.
6. **Tree reuse changes what a "visits" budget means.** Expose both units [KG-GCFG]. Time managers should model expected reuse (Lc0 `smooth` [LC-SMOOTH]).

### 3.5 Notes for the stated first targets (Go/Othello self-play on GPU, matches against other programs)
- **Self-play on a GPU.** Start with MultiGameDriver: hundreds of games × 1 thread, opportunistic batching (the Lc0 mux pattern) or lockstep batching (the mctx pattern) into one Burn/CUDA queue. Add playout cap randomization; it is the cheapest proven data-efficiency win [KG-PAPER].
- **Matches against other programs.** EngineDriver over GTP: `time_settings`/`kgs-time_settings`, a lag buffer, tree reuse, optional pondering with a time cap, LCB selection. For controlled tests, disable fast-play heuristics such as `searchFactorWhenWinning`.
- **Othello.** Plan an exact-endgame leaf oracle (alpha-beta below N empties) and MCTS-Solver backup as options, not a separate engine.
