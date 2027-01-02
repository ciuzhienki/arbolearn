# Open Questions

This register tracks every active hypothesis and deferred extension in the design, with its origin, test plan, and status. Origins name the research report in [`archives/research/`](../archives/research/) by letter (`A` selection, `B` backup, `C` graph, `D` model, `E` systems, `F` root) or indicate an idea of ours. When experiments settle a question, its entry moves to [Settled](#settled) and the owning design document records the decision.

Status values:

- `Open`: Not yet tested, or awaiting a decisive experiment.
- `Planned`: A test protocol is specified in [verification](verification.md).
- `Adopted`: Implemented as part of the design, pending final confirmation.
- `Deferred`: Outside the current version, or resting until a concrete workload reopens it.
- `Settled`: Decided by experiment and recorded in the design documents.

The [paired design checks](design-evidence.md) report 4,400 solved positions, transfer to disc scores, the effects of disabling catch-up and the limitations of early stopping. Separate [sampled search comparisons](design/sampled.md#policy-quality-across-seeds) cover hidden information and simultaneous play.

## Summary Index

| Question | Area | Status | Notes |
|---|---|---|---|
| [Scaling real interactions](#scaling-real-interactions) | Learning | Open | Identify when several collectors improve time to a target score |
| [Learning a state for planning](#learning-a-state-for-planning) | Learning | Open | Predict which planning horizons improve a learned policy on unseen histories |
| [Whole-tree device search in Rust](#whole-tree-device-search-in-rust) | Learning | Adopted | Fixed-width Rust search runs on CUDA. Which larger neural workloads should migrate? |
| [Deficit tracking at chance nodes](#deficit-tracking-at-chance-nodes) | Allocation | Deferred | Kept as default after five tested repairs lost on decision regret |
| [Width from surplus budget](#width-from-surplus-budget) | Allocation | Open | Batch-driven multi-child expansion at unexpanded nodes |
| [Discrete progressive widening](#discrete-progressive-widening) | Allocation | Open | Optional `Config::progressive_widening` built; mixed results |
| [Backup operators](#backup-operators) | Estimation | Open | Concentrating visit weights missed the game and storage screen. |
| [Conditional first-play value](#conditional-first-play-value) | Estimation | Open | Tested one shrinkage rule without a clear gain |
| [Training targets under the standardized transform](#training-targets-under-the-standardized-transform) | Estimation | Open | Self-play training comparison against Gumbel transform |
| [Dimensionless transform](#dimensionless-transform) | Estimation | Adopted | Supported by win/draw/loss and raw disc-margin tests at fixed visits |
| [Inverse-variance backup](#inverse-variance-backup) | Estimation | Deferred | Needs a network with a calibrated error head |
| [Self-calibrating prior strength](#self-calibrating-prior-strength) | Estimation | Open | Online calibration from search-network disagreement |
| [Default rule of interior nodes](#default-rule-of-interior-nodes) | Bounds and graph | Open | Tracking vs PUCT on networks trained on improved policies |
| [Path-dependent values](#path-dependent-values) | Bounds and graph | Adopted | Shared values under superko; Go results stay near parity |
| [Catch-up at transpositions](#catch-up-at-transpositions) | Bounds and graph | Adopted | Saves evaluations on Othello, with possible accuracy costs |
| [Path-dependence bit](#path-dependence-bit) | Bounds and graph | Deferred | HistoryTree supports exact path proofs. Sharing them across histories remains a separate optimization. |
| [Symmetric quotient graph](#symmetric-quotient-graph) | Bounds and graph | Deferred | Merging symmetric board orbits in the graph |
| [Adaptive state cache](#adaptive-state-cache) | Bounds and graph | Deferred | Replay already cheap on 19 by 19 Go |
| [Candidates from budget](#candidates-from-budget) | Root | Open | Adaptive width available. Gains depend on prior reliability. |
| [Halving under a clock](#halving-under-a-clock) | Root | Open | Estimating a halving budget from remaining clock time |
| [Halving to tracking](#halving-to-tracking) | Root | Open | Extending halving with the interior rule (`47.0%` over 400 games) |
| [Halving with reuse](#halving-with-reuse) | Root | Open | Old visits hurt short searches after a move when credited in quotas. Equal-time play remains open. |
| [Gumbel invariance stop](#gumbel-invariance-stop) | Root | Adopted | Handles singleton candidates, eligible terminal pairs and sufficient score separation with unresolved rivals. |
| [Adaptive search budget](#adaptive-search-budget) | Root | Deferred | Budget allocation by value surprise or prior entropy |
| [Work-conserving batches](#work-conserving-batches) | Runtime | Adopted | First half built; stopping early on device idle remains open |
| [Batches sampled jointly](#batches-sampled-jointly) | Runtime | Deferred | Particle MCTS alternative to frozen-value packet routing |

## Learning

### Scaling Real Interactions

The [collector](design/distributed.md) can run native tasks, subprocesses, and remote sessions concurrently. A single host owns the policy, replay, and optimizer, including when it uses multiple GPUs. The [CartPole run](performance/standard.md#parallel-training) exercises the full path. The small model spends more time in the multi-device configuration than on the CPU.

Where does parallel collection improve time to a target score? Measure environment steps, policy inference, data transfer, and optimization separately. Keep the total interaction budget, policy versions, update schedule, and evaluation starts fixed. Include runs that miss the target. A future split that also moves policy inference to workers would need a portable snapshot identifier and a policy for delayed rollouts.

### Learning a State for Planning

The [recurrent experiments](performance/latent.md) compare a fixed history and two learned encoders on the same cue recordings. A regular delay pattern allowed a model to predict well only at certain intervals. Varying the delays improved accuracy. The cue has one real choice.

In CartPole the same frozen [recurrent model](design/latent.md) supports direct decisions, one-step backups, and planning across successive real steps without velocity inputs. How can an agent choose the horizon from recorded episodes alone? Compare the predictions on recorded actions to those on paths selected by search. Count the real cost of validating the choice. Future work also needs support for changing legal actions inside the model.

### Whole-Tree Device Search in Rust

The [Rust backend](design/device.md) implements selection, expansion, backup, and reporting for finite tables and recurrent functions. The [paired checks](performance/standard.md#device-search) cover masks, unequal budgets, discounted rewards, and chance outcomes. A small learned evaluator can run inside the kernel. The [Python comparison](performance/tables.md) includes transferring a finite batch back to the host and checks agreement in double precision.

The [planner comparison](performance/planners.md) varies branching factor and the [recurrent comparison](performance/latent.md#device-search) varies hidden width. A CUDA warp can share a wide transition while one lane manages the tree. How does the best assignment change with the number of roots, model shape, and device? Compare memory use and end-to-end throughput. Keep the JAX path for structured states and vectorized network calls.

## Allocation

### Deficit Tracking at Chance Nodes

The [finite-model study](performance/budget/chance.md) keeps allocation by deficit and adjusts the simulated rewards when all one-step outcomes are known. It isolates a low-budget reversal and a separate loss at high budgets. The general rule remains open for models without full outcome estimates.

- Statement: Allocating visits to chance outcomes by largest deficit against `p` reduces the variance of chance-node values compared with sampling, without bias.
- Origin: `D` and `B`.
- Findings: On 4-round dice states and Solitaire Yahtzee, sampling had lower mean squared error than deficit tracking at 16 and 64 visits because deficit tracking always visits the likeliest outcomes first, biasing low-visit means over visited mass ([results](../archives/research/experiments-stage-7.md#chance-nodes)). Five repairs (randomized tie-breaking `Tied`, golden-ratio `Phased`, Hajek-weighted `Inclusion`, and order-sampled `Ordered`, tested under uniform and informed priors) lowered chance-state squared error in several cells but lost to deficit tracking on decision regret (`0.0027`--`0.0034` vs `0.0005` on dice at 16 visits; `1.03`--`1.04` vs `0.89`--`0.90` on Yahtzee at 256 visits). Covering all `K` outcomes in the first `K` visits lets small-branch chance nodes become exact early, which sequential halving rewards.
- Status: Deferred. Deficit tracking remains the rule of the library; its low-visit bias where outcomes outnumber visits is documented, and a game or learned model with wide chance nodes may reopen the question.

### Width from Surplus Budget

- Statement: When a packet brings more than one visit to an unexpanded node, evaluating several of its children at once uses the batch better than spilling, without a width constant.
- Origin: `A`, combining Descent [@cohensolal2020learning] and depth-first UCT [@yoshizoe2011scalable].
- Test: Othello self-play at equal evaluation counts, with and without expansion by surplus.
- Status: Open.

### Discrete Progressive Widening

- Statement: Restricting interior nodes of games with many legal moves to a prefix of their edges, growing with visits, saves memory and time without a widening constant, for instance by letting the improved policy decide the prefix.
- Origin: `A` and `D` [@coulom2007computing; @chaslot2008progressive].
- Test: Compare 19 by 19 Go at equal budgets with the [profile program](verification.md#go-measurements), tracking depth, path checks, and time per request, plus paired strength comparisons on Othello and 9 by 9 Go.
- Findings: The [square-root prefix](design/allocation.md#discrete-progressive-widening) is implemented as `Config::progressive_widening`, off by default. On 19 by 19 Go profiles, it increased mean request depth in all twelve settings and raised median time per request across 256 trees; with sharp priors, mean depth and path checks both rose from `2.7` to `5.4`. The [paired Othello experiment](verification.md#progressive-widening-on-othello) found mixed gains and losses depending on evaluator, rule, and budget. Over [400 games of 9 by 9 Go](verification.md#progressive-widening-on-go), UCT with widening won 189 games against full width (`42.4%` to `52.1%`, 95% interval). Memory savings from [compact edge storage](design/graph.md#layout) already apply with widening off.
- Separate result: [Indexed search](design/sampled.md#isolating-one-wide-decision) can avoid generating the legal vector altogether. With 65,536 moves and 64 visits, progressive widening generated eight moves. It also missed the sole winning Nim move at width 64. These are separate from the graph prefix experiment.
- Status: Open. Available as an opt-in option; adaptive or policy-driven prefixes remain untested.

## Estimation

### Backup Operators

- Statement: A backup other than the visit-weighted mean (maximum, power mean, softmax) improves strength once recomputed from children so that it stays sound on graphs.
- Origin: `B` [@dam2020generalized; @xiao2019maximum; @baier2015mcts].
- The [backup comparison](../crates/bench/compare/compute/width/agreement/README.md) pairs 12-empty Othello positions and storage markets under a tariff change. At the default root, squared visit weights had opposite effects at 64 and 256 visits in Othello. They removed 5.7% of the remaining storage regret.
- Keep the visit mean. The storage test left little room to meet the original threshold. A candidate needs a reason to beat both the tuned reference and exact finite planning where available.

### Conditional First-Play Value

- Statement: For PUCT baselines, completing unvisited edges with the value implied for the unvisited prior mass, `(U - sum_visited pi Q) / (1 - sum_visited pi)`, shrunk toward `v_mix`, behaves like a tuned first-play reduction without a constant.
- Origin: `B`.
- [Result](design-evidence.md#interior-selection-and-unvisited-actions): Shrinking with weight equal to visited prior mass changed optimal moves by −3 and 0 out of 1,600 against the usual reduction on two sets of Othello positions. On two new sets, [setting the reduction to zero](design-evidence.md#replication-and-regularized-tracking) changed static hits by −5 and −6, and rollout hits by 0 and +32.
- Status: Open.

### Training Targets under the Standardized Transform

- Statement: The improved policy computed with the standardized transform trains a network at least as well as the one computed with the Gumbel transform.
- Origin: Ours, once `Transform::Standardized` became the default for play strength, which does not establish training target quality; its factor grows with `sqrt(max N) / s` and can be sharper under low-noise evaluators.
- [Proxy](design-evidence.md#score-utilities-and-training-targets): At 256 visits, the expected disc loss from the improved target was 2.24 under standardization and 3.94 under Gumbel. A target's immediate regret cannot predict the trained network's strength.
- Test: Self-play training of the 9 by 9 network of `medit` from the same start with each transform, compared by matches of the trained networks at equal visits.
- [Othello distillation](design-evidence.md#training-on-search-policies) favored improved targets over visits for a two-feature model. In five paired neural fits, standardized improved targets averaged 168.0 optimal moves directly and 183.4 after search, compared with 161.2 and 181.0 for Gumbel improved targets. All fits used the same teacher and test split.
- Status: Open.

### Dimensionless Transform

- Statement: Normalizing completed values by their standard error instead of a range removes `c_scale` and makes the transform invariant to the utility scale.
- Origin: `B` and `F`.
- Test: Same strength on win-loss and score utilities without retuning.
- [Result](design-evidence.md#score-utilities-and-training-targets): With single random playouts, the standardized transform chose an optimal margin 837 times in 1,200 cases at 256 visits, against 675 with Gumbel. It also used more evaluations. This extends the [win/draw/loss evidence](#tracking-under-noisy-values) to another objective.
- Status: Adopted for both objectives at fixed visits. The implementation uses single-evaluation noise with a floor. A transform based on per-edge standard errors is still open.

### Inverse-Variance Backup

- Statement: Weighting evaluations by the inverse of a variance predicted by the network replaces the three constants of uncertainty-weighted playouts in KataGo; exact terminals act as infinite precision.
- Origin: `B`.
- Test: Requires a network with an error head; Go self-play.
- Status: Deferred.

### Self-Calibrating Prior Strength

- Statement: The prior strength can follow from the observed disagreement between search values and network values, removing the last search constant.
- Origin: `B`.
- Risk: Feedback in self-play, where a search that trusts the prior agrees with it more.
- Test: Training runs with fixed and calibrated strength.
- Status: Open.

## Bounds and Graph

### Default Rule of Interior Nodes

- Statement: Tracking the improved policy, the default rule of interior nodes, plays at least as well as PUCT for the evaluators that the library serves.
- Origin: Strength matches with the 9 by 9 network of `medit` (trained on PUCT visits), where tracking with Gumbel transform won `32.5%` of 200 games against PUCT (`26.4%` to `39.3%`), while PUCT inside with halving at the root won `54.0%`, isolating the gap to interior tracking ([results](../archives/research/experiments-strength.md)). Switching to `Transform::Standardized` beat the Gumbel tracker directly (`63.5%` of 200 games) and raised the score against PUCT to `37.0%`, while Othello with a sharp static heuristic showed no gap.
- Test: Train two continuations of `medit`'s `checkpoints/go9` from iteration 36 for 24 iterations---one with `medit train --search library` (improved policy targets, into `checkpoints/go9-gumbel`) and one control with PUCT visit targets (`checkpoints/go9-puct`)---then compare tracking against PUCT on each network using the sequential test in [verification](verification.md#play-performance) (`50%` vs `45%` in 40-game blocks) to separate tracker weakness from PUCT-trained prior bias.
- [Result](design-evidence.md#interior-selection-and-unvisited-actions): With a common halving root and random playouts, PUCT added 54 optimal moves in each of two sets of 1,600. In [two new sets](design-evidence.md#replication-and-regularized-tracking), it gained 15 and lost 12. Tracking the regularized policy beat sampling it on all four new comparisons. Neither beat default tracking consistently.
- Status: Open. Both rules remain first-class. Tracking stays the default, and `Interior::Puct` is documented as recommended for networks trained on PUCT visit counts.

### Path-Dependent Values

- Statement: Mixing the visits of paths on which different edges are legal into the value of one shared node costs little strength under superko and repetition rules.
- Related design: KataGo avoids this approximation with a history-sensitive key `[engine]`.
- Test: Paired 9 by 9 Go matches with and without keys ([verification](verification.md#go-measurements)). Stage 3 measured `49.3%` over 1200 games (`46.6%` to `52.1%`, [results](../archives/research/experiments-stage-3.md#path-dependent-values)) and stage 5 measured `48.8%` over 400 games (`43.6%` to `53.9%`, [results](../archives/research/experiments-stage-5.md#path-dependent-values)), leaving the rule open.
- Status: Adopted.

### Catch-Up at Transpositions

- Statement: Absorbing the visits by which a transposed child is ahead of its edge, instead of descending, saves evaluations without losing strength, because the child value already reflects those visits.
- Origin: KataGo describes stopping at such a child as an option whose benefit is not obvious [@katago-graphsearch].
- [Result](design-evidence.md#catch-up-at-transpositions): At 256 visits on two sets of 1,600 Othello positions, catch-up saved 2.7--10.1% of evaluations. On the eleven-empty set, disabling it gained 14 optimal moves with the static evaluator and 26 under random playouts. With roughly matched mean evaluation counts the gains were four and 28.
- Status: Adopted for cost. The claim of no accuracy loss remains open.

### Path-Dependence Bit

- A bit set on a failed path check cannot protect a proof reused before the illegal edge is tried. See [bounds](design/bounds.md#graph-history-interaction).
- Origin: `C`, simplifying @kishimoto2004general.
- [HistoryTree](design-evidence.md#algorithm-catalogue-checks) keeps proofs on their own paths. Future sharing schemes should also compare Go positions with triple ko and sending-two-returning-one against a tree.
- Cross-history proof sharing is deferred.

### Symmetric Quotient Graph

- Statement: Merging positions that differ by a board symmetry, with a group element on each edge, shrinks the graph by up to the order of the group in openings.
- Origin: `D`.
- Test: Node counts and strength in Othello and Go openings.
- Status: Deferred.

### Adaptive State Cache

- Statement: Caching states at nodes whose replay cost, depth times traffic, exceeds the cost of a copy removes the choice between replay and storage without a constant.
- Origin: `E`.
- Test: Go with and without the cache; time per packet.
- Status: Deferred. On 19 by 19 Go, state copies take `1%` to `2%` and path checks `4%` to `32%` of search time per request, which is under a quarter of small-network evaluation time ([results](../archives/research/experiments-stage-3.md#replay-amortization)).

## Root

### Candidates from Budget

- Statement: Choosing `m` as the largest value with `m * ceil(log2 m) <= n` is better than a fixed `m = 16`.
- Origin: Ours.
- `Spec::adaptive(800)` and JAX `candidates=None` at the same budget select up to 114 candidates. Each gets only one visit in the first phase at that width.
- [Othello result](design-evidence.md#root-decisions-and-packets) at 16 visits with five candidates. Random playouts lost 39 hits out of 1,600 with fixed tie order. Two new sets gave −21 and +20. At 256 visits these positions were too narrow to distinguish the caps.
- [Prior reliability](design-evidence.md#when-to-adapt-the-candidate-count) reversed the ranking of caps even for identical prior weights. The cap of 16 remains the default.
- [Coverage bound](design/root.md#sequential-halving-at-the-root): With one winner uniformly located among 64 equal-prior slots, the default cap limits the hit rate to 25%. In the [noisy experiment](design-evidence.md#wide-roots-and-simple-regret), the budget rule won 269 hits at 256 visits against 183 for the default. Admitting every action won 348 hits, but cut hits from 84 to 20 at 64 visits.
- Status: Open.

### Halving under a Clock

- Statement: A match driver that estimates a budget from the remaining time and the measured rate of visits, and runs sequential halving with it, plays better than extending with the interior rule under the same clock.
- Origin: The task survey; sequential halving needs its budget in advance.
- Test: Matches under a clock, both roots. Include anytime sequential halving [@sagers2024anytime].
- Status: Open.

### Halving to Tracking

- Statement: When a caller extends the budget after sequential halving ends, switching the root to the interior rule lets eliminated candidates return without losing the early guarantee.
- Origin: `F`.
- Test: Match play with extended time. Halving over 400 visits extended by 400 under the interior rule won `47.0%` of 400 games against halving over 800 known in advance (`41.9%` to `52.1%`, [results](../archives/research/experiments-stage-5.md#tracking-at-the-root-and-halving-to-tracking)), leaving the question open.
- [Result](design-evidence.md#root-decisions-and-packets): At 128 + 128 visits, extending by tracking gained 46 and 24 optimal moves out of 1,600 under random playouts. It lost 17 under the static evaluator. Elapsed time and inherited root quotas were outside the test.
- Status: Open.

### Halving with Reuse

- Statement: Sequential halving that raises every candidate to a common total of visits, instead of adding equal new visits, works with reused statistics.
- Origin: `F`.
- [Restarting at the same root](design-evidence.md#restarting-a-search) with quota credit gained hits on four rollout comparisons and lost hits on three of four static comparisons. [After a move](design-evidence.md#halving-after-a-move), crediting old visits in quotas and ranking lost 5.1 to 14.2 percentage points at 64 new visits on two sets with and without draws. The 256-visit results were mixed. Test at equal time.
- Status: Open.

### Gumbel Invariance Stop

- Statement: Stopping when the worst completion of the leader beats the best completion of every rival returns the same action as the full search.
- Origin: `F`. A certificate needs bounds on the entire final ranking.
- [Counterexample](design-evidence.md#a-counterexample-to-stopping-on-a-frozen-score): Fixed terminal Q values still reverse the choice when the Gumbel multiplier grows. Bounding Q alone while freezing today's scale is insufficient.
- [Paired tests](design-evidence.md#algorithm-catalogue-checks) found full agreement in 2,016 terminal cases and 576 searches with unresolved rivals. For keyless roots with nonnegative Gumbel scaling the [sufficient conditions](design/root.md#stopping) bound the final score and check visit counts and allocation capacity.
- Adopted as an opt-in for move selection. Training targets and retained statistics may change.

### Adaptive Search Budget

- Statement: Spending more search on positions with high value surprise or high prior entropy, with importance weights for the targets, beats random playout caps.
- Origin: `F`.
- Test: Training runs against playout cap randomization [@wu2019accelerating].
- Status: Deferred.

## Runtime

### Work-Conserving Batches

- Statement: A driver that calls `step` until it places nothing sizes batches without a constant; also stopping when the device finishes the previous batch keeps staleness low on fast networks.
- Origin: `E`; the first half is part of the runtime design.
- Test: Throughput and strength against fixed batch sizes.
- Status: Adopted for the first half; open for the second.

### Batches Sampled Jointly

- Statement: Sampling the lines of a batch together from a stochastic improved policy, and weighting the lines drawn more than once instead of avoiding them, does better with several batches in flight than packet routing with frozen values, and keeps a guarantee of policy improvement that neither virtual loss nor returning colliding visits to the root has.
- Origin: Particle MCTS [@oren2026particle]; stage 6 experiments ([results](../archives/research/experiments-stage-6.md#sequential-test-of-design-b)).
- Concern: Visits become weights, which reaches into backup, the root rules, and reuse.
- Test: Othello endgame harness with two and four batches in flight, then one sequential test at equal time against `medit` in Go.
- Status: Deferred.

## Settled

Questions below have passed their verification tests and live in the design documents; their entries stay here briefly as anchors for archived references.

### Water-Filling for Index Rules

- Result: Greedy assignment of `k` units under a frozen snapshot equals one threshold solve; verified by property tests in `src/alloc/_waterfill.rs` and documented in [water-filling](design/details/water-filling.md).
- Status: Settled.

### Tracking under Noisy Values

- Result: `Transform::Standardized` (`sigma(q) = sqrt(max N) * q / s` on raw completed values) beat per-node rescaling (`82.0%` vs `65.2%` at 1024 visits with single playouts on Othello endgames), matched it under a sharp static heuristic (within `1.0` point), and won `63.5%` of 200 games against it with a network in 9 by 9 Go ([noise diagnosis](../archives/research/experiments-noise.md#decision), [network match](../archives/research/experiments-strength.md#standardized-against-default)). Adopted as the default transform; `Transform::Gumbel` stays an option ([estimation](design/estimation.md#normalization)).
- [Replay on three position seeds](../archives/research/experiments-noise.md#replay-with-the-alpha-search): The larger budget improved the standardized rule under single playouts on all three seeds. Gumbel lost on two seeds and showed little change on the third. Some individual positions still regressed with either rule.
- Status: Settled for the choice of default. A larger budget does not guarantee better play.

### Lower Confidence Bound for the Played Action

- Result: Under `Interior::Puct` at the root on Othello endgames, playing by `Q - z * e` with KataGo's defaults (`z = 5`, minimum share `0.15`) played significantly more optimal moves in three of four cells (`p = 0.003`, `0.013`, `0.021`) and fewer in none ([results](../archives/research/experiments-stage-7.md#lower-confidence-bound-for-the-played-action)). Adopted as the opt-in option `Config::lower_bound` ([estimation](design/estimation.md#variance-and-uncertainty)).
- Status: Settled.
