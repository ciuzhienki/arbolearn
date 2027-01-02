# Tasks

This document classifies the tasks that the library serves, states how the design is tuned for each, and checks every task against the protocol of the core. The survey behind it, of KataGo, Leela Chess Zero, OpenSpiel, `mctx` with Pgx, MiniZero, Polygames, and ELF OpenGo, is kept in [`archives/research/g-tasks.md`](../../archives/research/g-tasks.md); claims below that come from it name the system.

## Task Types

Production systems run the same search under very different conditions. The survey finds eight task types, which differ in what ends a search, what it must return, and how searches share the device.

| Task | Budget | Output | Concurrency | Priority |
|---|---|---|---|---|
| Self-play | Fixed visits, often randomized per move | Move and training record | Many games, one tree each | Throughput |
| Arena | Fixed visits | Game results | Many games, several models | Throughput and fairness |
| Match | A clock, with optional caps | Best move, pondering | One tree | Latency per move |
| Analysis | Unbounded until cancelled | Streamed statistics per move | One tree | Time to first useful report |
| Batch analysis and reanalysis | Fixed visits per position | One record per position | Many positions | Throughput with priorities |
| Benchmark | Fixed visits or time | Speed measurements | Swept | Fidelity |
| Solving | Until the root is proven, with a cap | Proven value and move | One tree, often a CPU evaluator | Correctness |
| Planning | Fixed simulations | Action and target | Many environments | Throughput |

Search-free play, which evaluates the policy once per move, is the arena with a budget of zero.

## Axes

The survey separates nine axes. The design makes six of them inputs of a single search, leaves two to drivers, and leaves one to the caller.

| Axis | Values | Where It Lives |
|---|---|---|
| Stop condition | New visits, total visits (`Extend`), time, until proven, cancellation, memory (planned) | Intrinsic stops in the core; time and cancellation in drivers |
| Root policy | Sequential halving, over a first budget when none is known, then the interior rule if the caller extends the search | Input of a search |
| Root noise | Gumbel draws or zero | Input of a search |
| Root constraints | `exclude`, actions to avoid at the root | Input of a search, as a restriction of the root support |
| Statistics lifetime | `Reset`, `Keep`, or `Extend` across moves | Input of a search |
| Value semantics | Zero sum for two players; `N` players; rewards and discounts | Property of the game |
| Concurrency topology | Trees in flight times visits per tree per step | Driver |
| Evaluator plumbing | One or several models, batching, caching | Driver |
| Game-level policy | Resignation, randomized budgets, opening variety | Caller |

Two coupling constraints from the survey become rules of the interface:

1. Sequential halving needs its budget at the start, because its schedule is computed from it [@danihelka2022policy]. A search with a clock or without a bound halves over a first budget and continues with the interior rule if the caller extends it, because tracking at the root lost to halving in the fifth stage ([root](root.md#anytime-search)); a match driver may instead estimate a budget from the clock and the measured rate, which is an [open question](../open-questions.md#halving-under-a-clock).
2. Visits that a search inherits and visits that it adds are distinct budgets, as KataGo distinguishes visits from playouts. `Statistics::Keep` counts only visits this search adds toward the budget, while `Statistics::Extend` counts total visits below the root (inherited plus added) so reuse saves evaluations; the record reports both counts.

## Tuning per Task

Each task uses the same core with different inputs and a different driver. The table lists what makes each task efficient in this design.

| Task | Driver | Root | Noise | Statistics | Key Optimizations |
|---|---|---|---|---|---|
| Self-play | Across trees, one visit per tree per step | Sequential halving | Drawn | Reset each move; evaluations kept | Batches from games, not from packets; no barrier stalls because trees are staggered; budgets randomized by the caller, as KataGo does with playout caps |
| Arena | Across trees, requests routed to the model of each tree | Sequential halving | Zero, with opening variety from the caller | Kept | Same batching as self-play; one model per evaluator queue |
| Match | Within one tree, with packets and two batches in flight | Halving over a first or an estimated budget, then the interior rule | Zero | Kept, pondering between moves | Invariant-decision stop; cancellation for pondering; packets sized by the device |
| Analysis | Within one tree | Halving over a first budget, then the interior rule | Zero | Kept while the position stays | Outcome views between steps, so reports cost nothing when not read |
| Batch analysis | Across trees over positions | Sequential halving | Zero | Reset | Same driver as self-play; the record is the product |
| Benchmark | Either | Either | Zero | Reset | `StepReport` counts and game-wrapper profiling (`crates/bench/go/src/bin/profile.rs`) |
| Solving | One tree with an evaluator called inline | Halving over a first budget, then the interior rule | Zero | Kept | Bounds, transpositions, and an exact evaluator at shallow depth |
| Planning | Across trees | Sequential halving | Drawn | Reset | [Recurrent inference](interface.md#learned-models) with evaluator-owned handles |

## Fit with the Protocol

Every task must run on `step`, `resolve`, and `outcome` without special cases in the core. Checking each task finds four gaps, which the [interface](interface.md) closes.

1. Pondering needs a fast stop and a re-root on the move that the opponent actually played. Reuse is allowed only on a drained search, so the core gains `cancel`, which returns the visits in flight, turns children that await evaluation back into unexpanded edges, and starts a new generation, so late results are rejected. The cost is the evaluations of one batch, which is less than waiting for them.
2. Analysis reports the principal variation and statistics for several candidate moves while the search runs. The outcome view gains the principal variation, read by following the played-action rule down the graph, and per-action statistics for any number of root actions.
3. Solving with an exact evaluator, such as an alpha-beta endgame solver, needs a way to mark a result as proven. A [solver's proof](interface.md#exact-evaluations) closes the value bounds, records a move at a decision, and stops further expansion below this node.
4. Root constraints restrict the support of the root and never change the graph, so a later search without them reuses the same nodes.

What stays outside the library: time managers, protocols such as GTP and UCI, resignation, opening books, and the choice of budget per move. Drivers accept a stop callback through which a caller applies its clock.
