# Implementation Stages

This document orders the implementation so that the first targets, self-play in Othello and Go, work early, and each stage settles the open questions that the next one depends on. A stage ends at its exit gate, a set of tests from [verification](verification.md) and a decision on the open questions it names. The [experiment archive](../archives/research/) records the evidence for these decisions.

## Summary

| Stage | Focus | Status | Key Outcome |
|---|---|---|---|
| 0 | Library crate layout | Passed | Standalone dependency-free crate with games kept in `#[cfg(test)]` and `crates/bench/` |
| 1 | Tree core and Othello self-play | Passed | `step`/`resolve`/`outcome` protocol, Gumbel halving, tracker, and `lockstep` driver |
| 2 | Graph, reuse, and packets | Passed | Markov keys, recomputed backups, compaction, packet limit `N / 32`, and `single` driver |
| 3 | Go and path rules | Passed | `try_play` path checks, path-dependent terminals, replay proven fast on 19 by 19 Go |
| 4 | Bounds and stopping | Passed | Two-player interval solving, `bound_epoch` skip, clamping everywhere, exact freezing |
| 5 | Baselines and anytime search | Passed | Water-filling PUCT built; tracking at root rejected; tracker noise gap registered |
| 6 | Play performance | Passed | `Statistics::Extend`, `threaded` driver, and `Spill::Root` default beat `medit` at equal time |
| 7 | Generalizations | Passed (CPU) | `N`-player boxes, rewards/discounts, chance, UCT, widening, variance/LCB, and `ModelSearch`; [device evaluation measured on HW6](performance.md#rust-trees-with-neural-evaluation) |
| 8 | Reinforcement learning | Passed on CPU and [HW6](../crates/bench/measurements/hardware.md) for the listed tasks | [Real interaction, control, and learning from search](design/learning.md) with optional Rust neural models |
| 9 | Planning from experience | Checked on finite tasks and continuous CartPole observations | [Model fitting, controller selection, and replay labels](design/planning.md) |

## Stage 0: Crate

- Scope: Library crate at `src/lib.rs` with zero runtime dependencies; test games such as Othello live only in test builds or workspace crates outside the library.
- Status: Passed.

## Stage 1: Tree Core and Othello Self-Play

- Scope: The `step`, `resolve`, and `outcome` protocol for one tree; a rules engine for two players with zero sum and scalar values; Gumbel sequential halving at the root and tracking of the improved policy at interior nodes, with the argmax path for `k = 1` and visited-only allocation; split edge layout, slab-allocated routing paths, and the `lockstep` driver across trees.
- Exit gate: Exact tree tests pass, including `k = 1` against an independent sequential reference and determinism; Othello throughput keeps device-bound self-play fed from one core. Passed.

## Stage 2: Graph, Reuse, and Packets

- Scope: Markov keys and the transposition table; catch-up; backups that recompute each node on their path; reuse by compaction with reset and kept statistics; generations; packets with `k > 1`, clip-and-return with spill, and the `single` and hybrid drivers.
- Exit gate: Decide packet gap, lateral spill, and refresh schedule on Othello. Passed. The [endgame experiments](../archives/research/experiments-stage-2.md) set the packet limit to `N / 32`, adopted spill, and replaced power-of-two refresh with recomputation at every backup.

## Stage 3: Go

- Scope: `try_play` with path-dependent answers, the side table of path-dependent terminals, and profiling on 19 by 19 Go to decide whether a state cache or undo hook is needed.
- Exit gate: Profile 19 by 19 Go across trees and within one tree; decide replay amortization, adaptive state cache, and path-dependent values; play 9 by 9 reference matches against GNU Go and `medit`. Passed. The [Go experiments](../archives/research/experiments-stage-3.md) confirmed replay is cheap enough for one thread to feed a GPU, deferred the [adaptive state cache](open-questions.md#adaptive-state-cache), and provisionally accepted shared values under superko. The matches exposed tracker weakness under flat priors and noisy values, carried into stage 5.

## Stage 4: Bounds and Stopping

- Scope: Interval bounds for two players with a constant sum, proof lengths, `bound_epoch` skip optimization, pruning, absorption, freezing exact children, and stopping rules.
- The [original bounds experiments](../archives/research/experiments-stage-4.md) matched the exhaustive solver on every proof, kept clamping at each node, froze exact children for tracking, and retained visit budgets. Stage 4 kept plain halving. A later [comparison on shorter endgames](design-evidence.md#halving-with-proofs) led to pruning refuted candidates and searching outside an exhausted shortlist.

## Stage 5: Baselines and Anytime Search

- Scope: PUCT by water-filling, evaluation of tracking at the root when no budget is known, and investigation of noisy values with flat priors.
- Exit gate: Decide tracking at the root, halving-to-tracking extension, and noisy values with flat priors in 9 by 9 Go match play. Passed. The [baseline experiments](../archives/research/experiments-stage-5.md) built PUCT by water-filling, confirmed every arm beats random play, rejected tracking at the root, left halving-to-tracking open, and registered the tracker's weakness against PUCT under noise. Stage 7 added UCT. The [catalogue checks](#algorithm-catalogue) cover the regularized policy `pi_bar`.

## Stage 6: Play Performance

- Scope: `Statistics::Extend` so kept visits count toward the budget; the `threaded` driver keeping several batches of one tree in flight across evaluator threads; and the `medit` GPU harness comparing speed and strength against `medit`'s lock-free parallel search.
- Findings: Under the earlier `Spill::Lateral` default, multi-batch search lost to `medit` at equal time (`41.5%` of 200 games) because colliding packets spilled deep into low-prior siblings ([experiments](../archives/research/experiments-stage-6.md)). Holding colliding visits on their path and returning them to the root (`Spill::Root`) reversed the result to `58.5%` of 200 games without introducing virtual loss, and became the library default ([proposal](../archives/research/proposal-stage-6.md)). Sequential log-likelihood-ratio tests replaced fixed 200-game matches for stronger statistical power.
- Exit gate: Driver tests pass (reproducibility, single-thread equivalence with `single`, packet-limit enforcement, value invariants). Under `Spill::Root`, the library is at least as fast as `medit` at two and four threads and within `0.3%` at one thread (well inside the `5%` tolerance), accepted as not weaker at equal visits (`52.8%` of 320 games), and accepted as stronger at equal time (`62.5%` of 160 games) ([exit-gate results](../archives/research/experiments-stage-6.md#the-exit-gate-under-held-visits)). Passed (within `0.3%` on one thread).

## Stage 7: Generalizations

- Scope:
  - Vector values (`GeneralSum<N>`) and `max^n` box bounds for `N` players, verified against exhaustive tie-break sets on synthetic games, Rolit, Dots and Boxes, and Ståhl-Rubinstein bargaining ([bounds](design/bounds.md#the-interval-algebra)).
  - Edge rewards and discounts (`Game::REWARDS`), verified on discounted trees, bargaining, and Solitaire Yahtzee ([bounds algebra](design/details/bounds-algebra.md#open-points)).
  - Chance nodes with transpositions and exact expectations, tested against expectimax on synthetic dice, EinStein würfelt nicht!, and Solitaire Yahtzee ([experiments](../archives/research/experiments-stage-7.md#chance-nodes)).
  - Optional [UCT by water-filling](design/allocation.md#index-rules-by-water-filling), optional [discrete progressive widening](design/allocation.md#discrete-progressive-widening), and exact solver evaluations (`Evaluator::take_proof`, `Search::resolve_exact`).
  - [Learned dynamics](design/interface.md#learned-models) (`ModelSearch`) with evaluator-owned handles, predicted chance outcomes, rewards, and discounts ([model tests](../src/search/model/_tests.rs), [handle tests](../src/search/model/_handles.rs)).
  - Optional [variance decomposition and lower confidence bounds](design/estimation.md#variance-and-uncertainty) (`Config::variance` separating noise and luck; `Config::lower_bound` for PUCT and UCT).
- Exit gate: Passed on CPU for all exact oracles and drivers. Every `N`-player box encloses all `max^n` tie-break values, discounted values and boxes match exact returns, Solitaire Yahtzee reproduces published expected scores and standard deviation, variance statistics match exact second moments, `Config::lower_bound` improved PUCT endgame play, and `ModelSearch` matches equivalent rules trees across all three drivers. At chance nodes, the [control variate](../archives/research/experiments-stage-7.md#control-variate) lost to the blend, and five repairs to [deficit tracking](open-questions.md#deficit-tracking-at-chance-nodes) failed to beat the default on decision regret, so deficit tracking remains the default.
- The [host benchmark](performance.md#rust-trees-with-neural-evaluation) measures solved move accuracy, state storage, and throughput for `ModelSearch` with a neural evaluator on HW6. Strength with learned transitions, peak device memory, and measurements on other accelerators remain open.

## Stage 8 Learning from Interaction

A task can train without game rules. The [progression](performance/learning.md) covers a contextual bandit, navigation, a delayed cue, policy search from episode scores, braking, job scheduling, continuous control, and two forms of self-play. Search remains independently usable. The optional Burn crate includes training, evaluation snapshots, and learner checkpoints. The Rust device crate runs fixed-width trees on CPU and CUDA. JAX remains available for compiled batched functions.

The checks compare scalar and batched decisions, distinguish a terminal from a time limit, and verify the next optimizer step after restoring a learner. In self-play the network is scored without search on positions earlier than any training game. The [worker and replica checks](design/distributed.md) cover separate environment processes and two GPUs. Training across multiple hosts remains open.

## Stage 9 Planning from Experience

The [planner interface](design/planning.md) shares the same policy and replay APIs across rules and recurrent dynamics. The [CartPole experiment](performance/planning.md#continuous-state-control) selects a controller in a fitted simulator and tests it on fresh starts in the real environment. The [finite model experiment](performance/planning.md#planning-in-a-learned-lake) compares search schedules on a model fitted from real transitions. The [board experiment](performance/planning.md#frozen-and-refreshed-teachers) holds the replay fixed while changing how often the teacher learns. A separate [comparison](performance/tables.md) checks the optional Python extension against JAX on CPU and CUDA.

The fitted models in these experiments take explicit state coordinates or state IDs. For hidden information, [sampled search](design/sampled.md) accepts a caller's information key and belief sampler. [Learning a state for planning](open-questions.md#learning-a-state-for-planning) from a history of observations remains open.

## Algorithm Catalogue

The Rust implementation includes reverse-KL regularized tracking, generated moves with automatic widening, exact solving on separate histories and a sufficient Gumbel stopping test with unresolved rivals. The [catalogue checks](design-evidence.md#algorithm-catalogue-checks) also cover noisy evaluations, weighted chance packets, and simultaneous decisions. Each measured entry links its conclusion to a reproducible test command. The [release run](../archives/research/experiments-algorithms.md) records the outcomes and the [register](open-questions.md) separates further research from the implemented features.
