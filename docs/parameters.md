# Parameter Ledger

Start with the task and a work limit. For both planners, keep the default `rl` and `search` features. A discrete [`Planner`](../src/rl/planning.rs) or generative [`SampledPlanner`](../src/rl/planning/proposals.rs) can run with **zero user-selected algorithm scalars**. The standard discrete halving and tracking combination still fixes one tuned number, the shortlist cap `m = 16`. [Adaptive width](#root-candidates) derives it from the visit budget. Neither choice guarantees that a good move survives.

| Inventory | Scope |
|---|---|
| [Search parameters](design/search-parameters.md) | Discrete, sampled, and device search, root policies, KL updates, retained trees, drivers, and validation |
| [Learning parameters](design/details/learning-parameters.md) | Data splits, supervision, interaction, estimators, replay, training schedules, model capacity, optimizer constants, and stopping |
| [Search design decisions](#inputs) | Origins of constants, optional rules, removed settings, and proposals left open |

**Task** declarations fix the problem, including utility units and valid actions. **Resource** inputs specify work, storage, precision, and reproducible streams. **Algorithm** settings select a rule or change its behavior. These roles can overlap. A hardware batch limit constrains throughput, while choosing a smaller training batch for its gradient noise adds an algorithm choice. Structural constants define a formula. Internal thresholds select implementations or protect numerical accuracy. Keep both visible when they can affect outcomes.

## Learning Parameters

An ordinary run can start with **zero to three** manually selected algorithm scalars. Count each independently chosen number once, even when several APIs consume it. Keep fixed defaults, switches, architecture, and task assumptions in the run record. These examples assume a declared discount, a given model or representation, and a resource budget.

| Path | Scalars | Choices Left to the Caller |
|---|---:|---|
| Search with a supplied evaluator | 0 | Use the native planner defaults. Record whether root noise is appropriate for play. |
| Fit a linear model to a fixed dataset | 1 | Choose a positive penalty for [`Linear::fit`](../src/learning/linear.rs) given the feature map. |
| Fit a supplied network to labeled rows | 1 | Set the Adam rate for [`Supervised`](../crates/burn/src/supervised.rs) given the objective, order, and batch sizes. |
| Fit search labels with a supplied network | 1 | Set the learning rate for [`PolicyValue`](../crates/burn/src/planning.rs). Use coherent policy and value labels and a fixed data pass. |
| Online tabular Q-learning | 2 | Set step size and behavior exploration. Start unseen values at zero and use a greedy backup. With replay, [derive the schedule from work limits](design/tuning.md#plan-online-replay-from-a-budget). |
| Tabular Q-learning with a manually chosen return horizon | 3 | Add a step count. A [frozen return plan](design/adaptive-returns.md) can replace it given independent references. |

These are starting paths. Tuning the discount for performance, choosing a new rejection margin, or optimizing training frequency adds choices. Optional learners can require more. Count each replacement against the **same baseline** using the [search deltas](design/search-parameters.md#how-many-settings-disappear) and [learning deltas](design/details/learning-parameters.md#changes-in-manual-settings). Charge calibration, rejected trials, and deployment separately. The [measured learning budgets](performance/learning.md) belong to their tasks.

Run [`scripts/check/parameters --self-test`](../scripts/check/parameters) after changing settings. The checker compares registered fields, named function arguments, planner builders, and selected defaults and constants with the tables. Its argument count includes task data and resource limits. The [shared learning interfaces](design/details/learning-parameters.md#data-and-supervision) count once across exports. The checker also reports unregistered top-level public Rust `*Config` structs in the four library source trees.

Register new interfaces in the script. It reads simple single-line `impl` headers, named arguments, and public `with_*` and `new_with_*` builders on registered planners. Review other signatures, enum variants, formulas, units, and example settings by hand.

## Inputs

| Input | Owner | Notes |
|---|---|---|
| Budget of visits | Caller | Optional; without it the root uses the interior rule instead of halving ([root](design/root.md#anytime-search)) |
| Visit a forced root move | Caller | `Config::search_single_action` spends a finite budget to improve [value targets](design/planning.md#value-targets-at-forced-moves). Off by default. |
| Device batch size | Driver | Follows from the device and the network |
| Number of concurrent trees | Driver | Follows from the device and the number of games |
| [Node limit](design/graph.md#node-limit) | Caller | Maximum stored nodes, including the root, in `Config::node_limit` |
| Drawn or zero root noise | Caller | Zero for deterministic evaluation play ([root](design/root.md#root-noise-and-temperature)) |
| Reuse of search statistics | Caller | `Reset` for training targets; `Keep` or `Extend` for play ([root](design/root.md#reuse-of-statistics)) |

## Declarations

| Declaration | Owner | Used By |
|---|---|---|
| Utility range, constant sum | Environment | Bounds only, not normalization |
| Markov key | Environment | Transpositions |
| Outcome probabilities | Environment, or the evaluator of a learned model | Chance nodes |
| Path check | Environment | Superko and repetition |

## Prior Strength

The allocator tracks `pi' = softmax(logits + sigma(q))`. The scale on completed values sets how much influence each estimate has relative to the network prior. With positive scale and its reciprocal `eta`, this policy maximizes `q . y - eta KL(y || pi_theta)`, the form of the policy step in maximum a posteriori policy optimization [@abdolmaleki2018maximum]. The regularized policy of @grill2020monte uses the reverse divergence with weight `lambda_N = c * sqrt(N) / (N + b)`. Our [regularized allocator](../src/alloc/_regularized.rs) fixes `c = 1` and takes `b` from the eligible width. This weight is independent of return trace decay.

The default `Transform::Standardized` uses `sigma(q) = sqrt(max_b N(b)) * q / s` on unscaled values. The search [estimates the noise](design/estimation.md#normalization) of one evaluation, `s`, across nodes. One standard error of the mean of `max N` evaluations weighs as much as one logit unit. This convention appears among the structural constants below. It replaced the transform of Gumbel MuZero as the default after it beat it under random playouts and with a network in Go and matched it under a sharp evaluator ([tracking under noisy values](open-questions.md#tracking-under-noisy-values)).

The option `Transform::Gumbel` keeps the transform of @danihelka2022policy, `sigma(q) = (c_visit + max_b N(b)) * c_scale * q`. Its two numbers set the offset and slope with respect to visits. Their meaning depends on the per-node normalization of `q`. The [defaults](../src/alloc/_gumbel.rs) follow `qtransform_completed_by_mix_value` in `mctx` with `c_visit = 50` and `c_scale = 0.1`. Neither transform measures prior quality. Calibrating strength online from disagreement between search and network remains an [open question](open-questions.md#self-calibrating-prior-strength).

## Root Candidates

Sequential halving defaults to 16 candidates [@danihelka2022policy]. [`RootPolicy::from_candidates(n)`](../src/search/_settings.rs) follows the native Python and JAX convention. A positive count caps the shortlist. Zero applies the interior rule at the root. An explicit Rust `RootPolicy::Halving { candidates: 0 }` requests an empty shortlist on the host. The device rejects that variant.

[`RootPolicy::adaptive(budget)`](../src/search/_settings.rs) chooses the largest positive integer `m` satisfying `m ceil(log2 m) ≤ budget`. At 256 visits this gives 42. [Measurements](design-evidence.md#when-to-adapt-the-candidate-count) favor the larger cap on wide, flat priors and the default cap on reliable, concentrated priors.

Host `Spec::adaptive(budget)` sets the cap at construction. With [device `root = None`](../crates/device/src/lib.rs) or Python and JAX `candidates=None`, each row uses its own budget after clipping to the batch limit. For example, a row with 4 visits in a batch capped at 16 gets 2 candidates. Use `Spec::adaptive(4)` to match that row. For deterministic comparisons also set `Noise::Zero` on the host. The device and JAX default to `gumbel_scale=0`.

## Structural Constants

| Constant | Where | Why It Stays |
|---|---|---|
| Weight of one visit for the evaluation `U(n)` | Node value, `v_mix` ([estimation](design/estimation.md#values-from-children)) | The evaluation counts as the first visit, as in KataGo and Gumbel MuZero |
| Weight of one visit for the afterstate value `z(n)` | Chance value ([estimation](design/estimation.md#chance-nodes)) | The same convention for chance nodes |
| `1 + sum n` as the parent count | PUCT and UCT factors ([water-filling](design/details/water-filling.md#index-rules)) | Counts the evaluation and visits in flight. The regularized target uses completed node visits including the evaluation. |
| `max(k + f, 1 + floor(sqrt(n)))` | Optional [progressive widening](design/allocation.md#discrete-progressive-widening) | The prefix grows with completed visits and leaves room for new and in-flight visits. The trade-off between breadth and depth remains open. |
| One standard error per unit of the logits | Standardized transform ([estimation](design/estimation.md#normalization)) | The choice of units that leaves the transform without a tuned constant; another weight is untested |
| Floor `10^-8` of the estimate `s` of the noise | Standardized transform ([estimation](design/estimation.md#normalization)) | As the floor of the range under per-node rescaling; an evaluator whose values never differ along a move, as a constant one does, leaves `s` there |
| Floor `10^-8` of the range in per-node rescaling | Normalization of `Transform::Gumbel` ([estimation](design/estimation.md#normalization)) | As in `mctx`; it keeps differences of rounding size from being stretched, so it belongs to the normalization choice that the prior strength depends on |
| Halving ratio one half, two final survivors, at least one visit per phase | Sequential halving ([water-filling](design/details/water-filling.md#sequential-halving)) | The algorithm of @karnin2013almost as `mctx` schedules it |
| Packet limit of a thirty-second of the budget, or of the visits of the root under reuse | Drivers ([allocation](design/allocation.md#packet-size)) | Larger packets lost accuracy with sharp priors in Othello endgames; measured with CPU evaluators, revisited with networks |

## Internal Constants

| Constant | Where | Effect |
|---|---|---|
| Up to eight CPU rows per group | [Device planning](../crates/device/src/plan/host.rs) | Bound the stride between nodes and the working set per worker. The caller sets the worker limit. Random draws stay in input order. |
| Score scaling | [Host indices](../src/alloc/_index.rs), [device kernels](../crates/device/src/kernel/policy.rs) | For extreme parameters rescale UCT by `2^-4` and PUCT by `2^-34` on the host or `2^-17` on the device to avoid overflow. The kernels reuse the host `Sigma` constants. |
| Exactness of bounds | Bounds | Exact bounds have equal endpoints, with no tolerance. At a [chance node](design/details/bounds-algebra.md#chance-nodes), each player's interval stays open while any outcome with positive probability can still change that player's return. |
| Edges with zero prior | Allocation | Excluded from the improved policy and from `pi_bar`; not a tunable floor |
| Switch between tournament and bisection | Water-filling | The split for two edges, tournament, and threshold search agree on all ties |
| Stopping rule of the bisection for `pi_bar` | Regularized policy | Bisect until the interval stops shrinking in floating point. |
| Direct lookup through 128 entries | [Ordered action sets](../src/search/_root/_actions.rs) | Short lists avoid the cost of sorting. |
| 32 slots per page at widths of at least 1,024 | [Slot lookup](design/graph.md#layout) | A page occupies 128 bytes. Smaller nodes avoid the second lookup. |
| Arena chunk size, table load factor | Store | Speed and memory only |
| Minimum key width of 128 bits | Store | A requirement on keys, not a tuning knob ([graph](design/graph.md#keys-and-collisions)) |

## Removed Constants

These removals apply to standard halving with tracking. [Other root rules](design/search-parameters.md#shared-root-readout-and-planner) can deliberately reintroduce exploration, temperature, or a different training target.

| Constant | Convention | Removed By |
|---|---|---|
| `c_puct`, `c_base`, `c_init` | AlphaZero PUCT [@silver2018general] | Tracking the improved policy |
| First-play value or reduction | MoGo [@gelly2006exploration], Leela Chess Zero, KataGo | `v_mix` completion ([estimation](design/estimation.md#unvisited-edges)) |
| Virtual loss weight | Parallel MCTS [@chaslot2008parallel] | Packet semantics ([allocation](design/allocation.md#packet-semantics)) |
| Collision caps | Leela Chess Zero | Clip-and-return ([allocation](design/allocation.md#support-and-capacities)) |
| Batch size limits, prefetch, batch timeout | Engine pipelines | Driver calls until a step places nothing ([runtime](design/runtime.md#drivers)) |
| `visits_before_expansion` | Rollout MCTS [@coulom2007efficient] | Every first visit evaluates |
| Dirichlet concentration and weight | AlphaZero [@silver2017mastering] | Gumbel sampling at the root ([root](design/root.md#root-noise-and-temperature)) |
| Move temperature and move threshold | AlphaZero | The Gumbel decision |
| Target temperature, forced playouts, target pruning | AlphaZero, KataGo [@wu2019accelerating] | Improved policy as the target ([root](design/root.md#training-targets)) |
| Hash width | Alpha-beta practice [@hyatt2005effect] | Exact or 128-bit keys ([graph](design/graph.md#keys-and-collisions)) |
| Search threads per tree, mutex pools | Tree parallelization | One thread per tree ([runtime](design/runtime.md#threads)) |

## Constants Not Introduced

These decisions concern the original graph backup. Model horizons, sampled depth caps and fixed-tree replay are available separately in the [search inventory](design/search-parameters.md).

| Constant | Where It Would Come From | Why Not |
|---|---|---|
| Mixing weight, power exponent, or softmax temperature of the backup | Alternative backups [@baier2015mcts; @dam2020generalized; @xiao2019maximum] | Not sound on graphs without recomputation; kept as an [open question](open-questions.md#backup-operators) |
| Proof-number bias | PN-MCTS [@kowalski2024proof] | Proof numbers double-count on graphs |
| Depth cutoffs | UCD [@saffidine2012ucd] | Recomputation from children needs none |
| Progressive widening constants | @couetoux2011continuous, @chaslot2008progressive | The graph prefix and sampled widening fix the exponent at one half. [Generated moves](design/sampled.md#continuous-proposals) always widen to `ceil(sqrt(t))` at visit `t`. |

## Constants of Optional Features

These exist only when a caller enables a feature that is not the default.

| Constant | Feature | Notes |
|---|---|---|
| Packet size `k > 1` within one tree | Single-tree batching | `k = 1` reproduces the sequential algorithm; drivers cap larger packets at the packet limit ([structural constants](#structural-constants)) |
| Number of batches in flight | Pipelining drivers | Two hides device latency; more adds staleness within a tree |
| `c` of PUCT or UCT | `Interior::Puct` or `Interior::Uct` | Finite and nonnegative. The Othello comparison uses 1.25 for PUCT as in `medit` and 2 for UCT as in the OpenSpiel comparison. |
| `fpu`, the reduction of the value of unvisited edges | The rule `Interior::Puct` | 0.2, as `medit` does; the default tracker values unvisited edges at `v_mix` instead |
| `loss`, the value that a visit in flight counts as | Virtual loss under `Interior::Puct` | Off by default; `medit` counts a visit in flight as a loss, -1, the worst value of the game. It closed the gap to `medit` in Go, but cost up to 3 points on Othello endgames with four batches in flight, where held visits, the default, did not ([allocation](design/allocation.md#support-and-capacities)) |
| Strength of the [regularized policy](design/details/water-filling.md#regularized-policy) | `Interior::Regularized` [@grill2020monte] | Derived from the observed value range, node visits, and eligible width. No separate exploration constant. |
| Confidence level `z` and share of the visits of the most visited action | Optional `Config::lower_bound` for PUCT or UCT roots | `LowerBound::default()` uses 5 and 0.15 as in KataGo. `LowerBound::adaptive(budget)` uses `sqrt(2 ln n)` and `1 / sqrt(n)` for `n = max(1, budget)`. [Results depend on the index rule](design-evidence.md#confidence-penalties-and-index-rules). |
