# Runtime

This document describes how a search runs: the protocol between the core and its caller, the drivers that batch evaluations, the order of backups, and the use of threads. The core of one tree is a deterministic state machine; everything that touches devices or threads lives outside it.

## Who Calls the Network

**Convention.** The search calls the evaluator inside its loop, and engines make this fast with search threads that block on a queue served by evaluator threads `[engine]` (KataGo, Leela Zero, ELF OpenGo [@tian2019elf]).

**Critique.** When the search owns the call, the caller cannot choose how to batch: across games in self-play, within one tree in a match, or both. Blocking threads per game waste memory and wake in storms when a batch returns, and every engine exposes constants to balance them, such as batch sizes, thread counts, and timeouts.

**Decision.** The core performs no input or output. Its protocol has three operations.

1. `step(k)`: Route one packet of up to `k` visits and return the evaluation requests it produced, each with a token, together with the number of visits it placed and a status.
2. Back up one result with `resolve(token, evaluation)` or a slice of replies with `resolve_batch`.
3. `outcome()`: Return the record of the search so far ([root](root.md#training-targets)).

A step reports `Running`, `Waiting`, or `Finished` with a reason. While waiting, polling leaves visits and requests unchanged until a result arrives or the driver cancels. With no visit to place and no outstanding request, the search stops. A step can consume budget without emitting a request when visits end at terminals, exact nodes, or transpositions.

A request carries what the evaluator needs: the stepped state for a rules engine, or a parent handle and an action for a learned model. Drivers pass slices of pending requests straight to `Evaluator::evaluate`, so the evaluator encodes directly into its device batch buffer without passing tensors through the core. The core never waits for an evaluation and needs no asynchronous runtime.

**Parameters.** None in the core. Drivers own their batch size, which follows from the hardware.

## Drivers

Drivers are small loops over the protocol, shipped with the library but separate from the core.

| Driver | Interface | Packet per Tree | Batch Formed From | Use |
|---|---|---|---|---|
| Across trees | [`lockstep`](interface.md#drivers) (`k = 1`) | 1 | One request from each of many games | Self-play |
| Hybrid | [`lockstep`](interface.md#drivers) (`k > 1`) | `k` small | A few requests from each of many games | Self-play with few games per device |
| Across trees with a row limit | [`lockstep_bounded`](interface.md#drivers) | Same as `lockstep` | Consecutive parts of a round | Device with a fixed input capacity |
| Independent pauses | [`lockstep_until`](#progress-and-pause) | Same as `lockstep` | Remaining trees up to a row limit | Inspecting a batch at different milestones |
| Across trees on several cores | [`lockstep_parallel`](interface.md#drivers) | `k` | A group of independent trees per worker | CPU evaluation, parallel batch analysis |
| Within a tree | [`single`](interface.md#drivers) | `k` | One packet of one game | Match play, analysis, solving |
| Threaded | [`threaded`](interface.md#drivers) | `k` | Several packets of one game, one per evaluator thread | Match play and analysis with several evaluators or a slow evaluator |
| Completion order | [`threaded_ready`](interface.md#drivers) | `k` | One packet per evaluator, returned as each finishes | Different evaluation latencies |

With one visit per tree per batch, every tree runs the exact sequential algorithm, and the batch size comes from the number of games; this is how KataGo and ELF OpenGo keep large batches without intra-tree distortion in self-play `[engine]` [@tian2019elf]. Within a tree, packet semantics replace virtual loss ([allocation](allocation.md#packet-semantics)).

Within each group, the across-tree drivers visit unfinished searches in their original order. An index list drops finished searches in place. When every search stays active the list needs no writes. With a row limit, the scheduler submits complete batches as packets arrive. It buffers fewer than one batch of requests between trees, plus at most one new packet. Each evaluator call starts its own proof indices at zero.

To fill a batch within one tree, a driver calls `step` again with the visits that the previous call did not place, until a call places nothing, and then waits for results. Clipped visits return to the root instead of colliding ([allocation](allocation.md#support-and-capacities)), so the batch size follows from how many distinct leaves the targets point to, not from a constant. Each call starts at the root, so a narrow tree pays close to the cost of sequential descent for its batch.

The threaded driver keeps several batches in flight, so that the CPU routes and encodes one batch while the device evaluates another ([threads](#threads)). Sequential halving forces a barrier at the end of each phase, which drains a single tree; drivers that batch across trees hide it. Whether a driver should also stop gathering when the device finishes the previous batch is an [open question](../open-questions.md#work-conserving-batches).

### Progress and Pause

Use `driver::single_until` or `model::single_until` to inspect one drained search between batches. The callback receives the outcome before each round, including the first. It can see zero visits both before and after the root evaluation. Read the outcome again when the driver returns, since a terminal visit can finish the search inside a round.

```rust
search.begin(Spec::halving(128))?;
driver::single_until(&mut search, &mut evaluator, 1, |out| out.visits().1 >= 32)?;
if let Some(phase) = search.outcome().halving() {
    println!("Moves left {:?}", phase.survivors().collect::<Vec<_>>());
}
driver::single(&mut search, &mut evaluator, 1, || false)?;
```

The first call can finish early, for example on a proof. Otherwise the second call resumes the remaining budget with the same evaluator, random streams, and root draw. A new `begin` starts another search. With a larger packet the check can overshoot the threshold by up to `k - 1` visits. For [per-phase inspection](interface.md#inspecting-sequential-halving), use `k = 1` and retain a copy of the shortlist only when its phase or length changes.

For a batch of trees, `driver::lockstep_until` and `model::lockstep_until` keep a separate pause decision for each tree. For example, stop after routing the first visit in a later phase, or after 64 new visits if the first phase lasts that long.

```rust
let mut checkpoints = vec![0; trees.len()];
driver::lockstep_until(&mut trees, &mut evaluator, 1, 128, |i, out| {
    checkpoints[i] = out.visits().1;
    checkpoints[i] >= 64 || out.halving().is_some_and(|phase| phase.phase_index() > 0)
})?;
```

The fourth argument caps evaluator rows per call. Use `usize::MAX` for a whole round. The callback runs in input order for all remaining trees before any of them takes a step. If it panics, the whole batch is still drained. A true result pauses only that tree for this call. The other indices keep their original values. Read final outcomes after the call since a tree can finish inside a round. Resume with the same evaluator and packet size to preserve each tree's trajectory when the evaluator depends only on its input row.

### Voting at Budgets

To measure how stable a recommendation is as the search grows, start a fresh [`Checkpoints`](../../src/search/_outcome/_target/_checkpoints.rs) at `begin`. Observe the outcome before each batch. The first threshold counts new visits, so statistics kept from an earlier search do not trigger a sample. Each next threshold doubles. A packet can skip several thresholds, but it produces just one observation at its actual count.

```rust
use arbolearn::search::Checkpoints;
use std::num::NonZeroU32;

let mut marks = Checkpoints::new(NonZeroU32::new(32).unwrap());
search.begin(Spec::halving(512))?;
driver::single_until(&mut search, &mut evaluator, 1, |out| {
    marks.observe(&out);
    false
})?;
let out = search.outcome();
if let (Some(last), Some(target)) = (out.played_action(), out.checkpoint_targets(&marks)) {
    let voted = target.preferred_mode(&last);
    println!("Last {last:?}, vote {voted:?}");
}
```

`observations()` contains the recorded counts and actions. `checkpoint_targets` includes the final recommendation once, even if the driver returned before the final poll. It discards excluded and refuted actions and honors a settled decision. The policy is the distribution of votes. Its value uses the final Q estimates. A chance node, a pending batch, or a missing recommendation yields `None`.

For the host planners, use `with_tree_policy` to record recommendations for action selection, replay, and action queries. The allocation and final recommendation stay the same. `Play::Mode` plays the first most frequent action. `Play::Improved` draws from the vote frequencies. `Play::Recommended` keeps the last recommendation.

```rust
use arbolearn::rl::planning::Play;
use arbolearn::search::CheckpointVote;
use std::num::NonZeroU32;

planner.play = Play::Mode;
let first = NonZeroU32::new(32).unwrap();
let controller = planner.recurrent().with_tree_policy(CheckpointVote(first));
```

Both `Search` and `ModelSearch` also support `begin_with_checkpoints(spec, first)`. Only a drained tree can supply a vote. A threaded driver may start a new batch before the previous one completes. Check `out.missed_checkpoints() == Some(0)` to require every threshold through the current count. A single visit per batch with a serial driver gives reproducible observations. Each new search clears the history.

A vote can reduce sensitivity to the final budget. It can also preserve an early mistake. Samples from the same tree are correlated, and the allocation at a checkpoint can differ from a fresh search at that budget. The [CartPole experiment](../performance/budget.md#voting-at-five-budgets) checks this distinction on two actions. Evaluate the resulting policy in new episodes before adopting it.

### Independent Groups

`lockstep_parallel` [splits the slice](../../src/driver/_parallel.rs) into consecutive groups. A worker claims one group, releases the queue lock, and runs `lockstep` on those trees. It can then take another group even while the first worker is still busy. The calling thread uses the first evaluator. The driver starts at most one extra thread per remaining evaluator or remaining group, whichever is smaller.

Each worker owns its group until it finishes. Choose finite budgets so later groups get a turn. A [smaller group](../performance.md#group-size-and-parallel-search) can help when most positions finish quickly but a few require many evaluations. Large groups give a device more inputs per call. With a fixed group size and no early interruption, changing the worker count preserves each tree's results if evaluators are interchangeable and independent of previous calls.

The stop callback can run concurrently. A true result asks every worker to stop between rounds. Groups that no worker has started stay unchanged. A protocol error or panic also signals the other workers before waiting for them. Cancel requests on any failed tree before resuming it. The [concurrency tests](../../src/search/_driving/_parallel.rs) check progress under a blocked evaluator, global stopping, and out-of-order group completion.

## Backup Before the Next Selection

**Convention.** A simulation backs up before the next one starts.

**Critique.** With a device in the loop, strict alternation idles the device while the CPU routes and idles the CPU while the device runs. Results that need no evaluation, such as terminals and transpositions, wait behind those that do.

**Decision.** Results back up as they arrive, and visits still in flight count in allocation but not in values ([allocation](allocation.md#packet-semantics)). Immediate results back up at the end of the packet that produced them ([routing](details/routing.md#immediate-results)). For stochastic bandits, delayed feedback costs additive rather than multiplicative regret [@joulani2013online]; this motivates pipelining but proves nothing for trees, whose rewards are not stationary.

**Determinism.** The graph after a sequence of calls is a function of that sequence. A driver that resolves requests in the order it received them makes whole runs reproducible from a seed.

**Request lifetime.** A token identifies one generation, path slot, and request. Resolving a request frees its slot. Reissuing that slot uses a fresh request number. A result from an independent search cannot consume it. A clone of a search accepts the tokens that were live at the time of the copy. Each branch can resolve those requests independently. Later requests get distinct numbers, even if both branches reuse the same slot. A caller may withdraw one request with `cancel_request` while its siblings continue. Withdrawing the entire batch with `cancel` or moving to a new root starts a new generation. Both invalidate late results ([routing](details/routing.md#resolve)).

## Batch Replies

A custom driver can deliver any subset of a tree's outstanding requests in any order. Pair each token with an `Evaluation` for rules or a borrowed `Transition` for a model. The [example](../../examples/requests.rs) keeps owned results alive while passing the borrowed replies to `resolve_batch`. For solver certificates use `resolve_exact` individually.

The core validates the entire slice first. If a reply fails, `BatchError.index` identifies the first rejected row, counting from zero. Its `error` field reports the same validation error as `resolve`. A token repeated in the same call returns `UnknownToken` at its second occurrence. Every previously open request stays open. The caller still owns all the predicted handles, so it can fix the failed row and retry the slice. Converting `BatchError` to `Error` drops the index.

A valid batch takes effect in slice order. An empty slice succeeds without changing the search. The core can [sum the root once](details/routing.md#backup) for several replies. Decisions, statistics, and noise match resolving the same rows one at a time.

The standard drivers accept a valid prefix of a correctly sized evaluator batch. A malformed row leaves that row and later requests open. A length mismatch rejects the whole evaluator output. In either case the model drivers retire unused returned handles. Use the custom protocol for all-or-nothing delivery to a single tree.

## Threads

**Convention.** Several threads share one tree, synchronized by locks or lock-free atomics, and spread out by virtual loss [@chaslot2008parallel; @enzenberger2010lockfree; @segal2010scalability].

**Critique.** In neural search the device sets the pace: one thread routing packets produces leaves far faster than a network evaluates them, so shared-tree threads add contention, atomic traffic, false sharing, and nondeterminism for little gain. Their scaling studies concern rollout search, in which the CPU does the evaluation [@segal2010scalability].

**Decision.** One tree belongs to one thread at a time for routing and backup, and its evaluations run on many threads at once. Parallelism comes from four places that need no shared mutable tree:

1. Many trees, one per game, spread over threads.
2. Several batches of one tree in flight, each on its own thread with its own evaluator, which the threaded driver below keeps busy.
3. Encoding of requests, a pure function of each request, spread over threads by the driver.
4. Evaluation, inside the evaluator, which may be a device or a pool of CPU threads for rollouts.

The threaded driver owns the search on the calling thread. It routes a batch, hands it to a free evaluator thread, and routes the next while the first is evaluated, until every evaluator thread holds a batch or the visits in flight reach the packet limit; then it waits for the oldest batch and resolves it. The diagram shows how two evaluator threads pipeline batches while preserving deterministic resolution order.

```mermaid
sequenceDiagram
    participant C as Caller Thread (Search)
    participant E1 as Evaluator 1
    participant E2 as Evaluator 2
    C->>E1: step -> batch 1
    C->>E2: step -> batch 2 (visits in flight)
    E1-->>C: results 1 -> resolve
    C->>E1: step -> batch 3
    E2-->>C: results 2 -> resolve
```

Visits in flight count in allocation but not in values ([allocation](allocation.md#packet-semantics)), so the batches spread over the tree without virtual loss. The `threaded` driver resolves batches in submission order and assigns evaluators in a fixed rotation. Reproducible evaluators and a fixed budget therefore give a reproducible run.

The optional `threaded_ready` driver uses one result queue for all workers. A fast worker can finish several batches while another is still computing its first. Timing can change which branches receive later visits, which evaluator sees them, and which move wins. A [paired delay experiment](../performance.md#evaluators-with-different-latencies) isolates the scheduling effect. Both drivers use the same search protocol and match `single` with one evaluator.

On a normal stop both drivers resolve outstanding predictions before returning. On a protocol error they drain the other batches without committing more visits. If an evaluator or the stop callback unwinds, the driver collects outstanding results before propagating the panic. The caller can cancel remaining requests and collect any unused handles.

What remains sequential per tree is routing and backup. The routing cost model estimates that one thread routes far more visits than a network evaluates ([cost model](details/routing.md#cost-model)), and the [play performance](../verification.md#play-performance) rules measure the driver against the shared tree of `medit`. If routing ever bounds a search, the driver will show it as time that every evaluator thread waits for the next batch.

**Parameters.** Removed: mutex pools and the virtual loss weight. The number of evaluator threads is the number of evaluators the caller passes.

## Code Shape

The rules engine and value type are generic parameters. Routing selects an allocator from the configuration. It reuses scratch space across packets and stores edge statistics in contiguous slices. The evaluator sits outside the core. Drivers can time the calls and count requests, placements, and unplaced visits from each packet report.

A [snapshot](../../src/search/_route/_buffers.rs) copies the graph, root schedule, and active request paths. It leaves the source's routing frames, allocation arrays, and backup buffers behind. The source reuses those buffers on later steps. Call `release_scratch()` on a `Search` or `ModelSearch` to give them up after an unusually deep path or a large packet. Outstanding tokens and visits held on their paths stay valid. The next packet can allocate new buffers. The graph, root schedule, and live evaluator handles still occupy memory.

With `lockstep`, the Rust driver batches requests across CPU trees and the evaluator can use an accelerator. The [JAX backend](accelerator.md) runs independent trees in fixed-size batches. Both the tree arrays and the recurrent evaluator live on one device for the entire search.

## Learned Models

A [learned model](interface.md#learned-models) keeps its latent states in evaluator buffers. Each predicted decision or chance node holds one handle. Reuse remaps the retained handles in the order of the compacted nodes. The evaluator can recover discarded handles with `take_released` and the remaining handles with `into_handles`. When a chosen move has no prediction yet, the search retains the old root handle until the next root inference resolves. The previous move's reward has already been earned, so this inference starts the new root at the predicted child value.

The [host benchmark](accelerator.md#rust-trees-with-a-device-evaluator) uses integer handles into a fixed array of states on the device. Each evaluation group owns its whole array. Once every tree in the group is dropped, the evaluator can reuse all the slots together.

All model drivers retire handles that an evaluator has written to its output buffer if that call unwinds. They leave earlier accepted predictions installed. A caller that catches the panic can call `cancel` and then `take_released` on each search. The evaluator remains responsible for any private allocations it never put into the output buffer. [Failure tests](../../src/search/model/_handles/_panics.rs) check the ownership of both complete and partial batches. This recovery requires unwinding. It cannot run when a panic aborts the process.
