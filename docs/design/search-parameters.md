# Search Parameters

Start with `rl::planning::Planner::new(evaluator, budget)` for a discrete game or model. For a generative simulator use `SampledPlanner::new(step, model, simulations)`. Both constructors need a task and a resource limit. Both can run with **zero user-specified algorithm scalars**. Their defaults still encode algorithm choices. Deterministic play, self-play, teaching and counterfactual readout can require different choices.

Each row names the declaring type or constructor and gives its default. "Required" applies only when that type or variant is selected. **Task** defines the problem, legal support, predictions, or units. **Resource** limits work, storage or precision, or chooses a reproducible stream. **Algorithm** changes the estimator, allocation, inference, or decision. Some resource settings affect the resulting search. Data supplied per transition and statistics returned after search are outside the inventory.

## Discrete Roots and Trees

[`search::Spec` and `search::Config`](../../src/search/_settings.rs) apply to rules and recurrent searches. The defaults in the first five rows come from `Spec::halving(budget)`. Construct a different `Spec` for unbounded search.

| Setting | Kind | Default | Effect and Dependencies |
|---|---|---|---|
| `budget` | Resource | Required | Each new path costs one visit even if it crosses the root again. `None` permits an external stop with `Interior` only. `Planner` requires a finite budget. |
| `root`, `RootPolicy::Halving` field `candidates` | Algorithm | `RootPolicy::HALVING`, 16 | Shortlist before sequential halving, limited by available actions and visits. `Spec::adaptive` computes the largest width `m` with `m * ceil(log2 m) <= budget`, at least one. `Interior` uses the interior allocator at the root. |
| `noise` | Algorithm | `Drawn` | Seeded Gumbel draws at a halving root. `Zero` removes this noise. |
| `exclude` | Task | Empty | Additional root action mask. Descendants retain their support. The planner also respects the observation's legal list. |
| `statistics` | Algorithm | `Reset` | Keep structure, evaluations, and proofs. `Keep` retains statistics and adds a fresh budget. `Extend` also counts inherited visits toward the cap. |
| `seed` | Resource | 0 | Search stream. `Planner` mixes in a word from the action stream per search. |
| `shuffle_equal_priors` | Algorithm | `false` | Permute equal stored decision priors once per new node, including the root. Independent of `noise`. Affects tie breaks and widening. Chance retains its order. |
| `node_limit` | Resource | `None` | Bounds stored nodes including terminals, chance, and pending nodes. Zero still permits the root. Action lists and evaluator storage vary separately. |
| `catch_up_limit` | Algorithm | `None` | A shared child may supply its full lead without descending. A finite cap counts earlier visits per incoming edge. Zero keeps the cache but always descends. |
| `interior` | Algorithm | `Tracking` | Allocate toward the improved policy. `Regularized` uses range-normalized values and reverse KL with weight `sqrt(N)/(N + width)`. Index alternatives follow below. |
| `Uct`, `Puct` field `c` | Algorithm | Required | Finite nonnegative exploration coefficient in return units. UCT tries every eligible action. PUCT weights exploration by the prior. |
| `Puct` fields `fpu`, `loss` | Algorithm | Required | Subtract finite `fpu * sqrt(visited prior)` from the node estimate for unvisited edges. `None` counts pending visits for exploration alone. `Some(value)` assigns them that finite payoff. |
| `progressive_widening` | Algorithm | `false` | At interior decisions consider the first `max(k + f, 1 + floor(sqrt(n)))` available actions by prior for packet size `k`, pending `f` and completed outgoing visits `n`. Root, chance, and proof support remain full. |
| `reconsider` | Algorithm | `false` | Allow previous survivors in the first round after a halving cut. Packet size controls how often scores refresh. |
| `transform` | Algorithm | `Standardized` | Scale Q by `sqrt(max N)/s` using search-wide residual noise `s`. `Gumbel` uses the local min--max range and `sigma`. |
| `sigma`, [`Sigma`](../../src/alloc/_gumbel.rs) fields `c_visit`, `c_scale` | Algorithm | 50, 0.1 | Only `Gumbel` uses these finite constants, giving multiplier `(c_visit + max N) * c_scale`. |
| `root_scale_limit` | Algorithm | `None` | Optional positive cap on `max N` in final standardized targets and recommendations, including finalist ties. Allocation and Q stay unchanged. |
| `stop_when_decided` | Algorithm | `false` | [Stop on a fixed recommendation](root.md#stopping) with proof bounds off. With `lower_bound`, only UCT and PUCT roots where no rival can reach the minimum visit share qualify. Leave off when collecting full targets. |
| [`Game`](../../src/game.rs) constant `ACYCLIC_KEYS` | Task | `false` | Set only if no legal path repeats a nonempty key. Separate paths may share keys. This enables [vote and Gumbel bounds](root.md#stopping) at keyed roots. A false guarantee can change the move. |
| `search_single_action` | Algorithm | `false` | Spend a finite budget estimating a forced or settled move whose payoff is unknown. A proven return can still end search. Keep `stop_when_decided` off for this use. |
| `afterstates` | Algorithm | `false` | A rules evaluator gives a chance estimate one vote when enabled. Recurrent chance predictions already carry an estimate. |
| `limit_new_terminals` | Algorithm | `false` | Charge one visit at the first discovery of a terminal in rules search to match recurrent expansion. Cached terminals still absorb the packet. |
| `variance` | Resource | `false` | Store noise and luck per player and node and recompute them at backup. Does not change allocation. |
| `lower_bound`, `LowerBound` fields `level`, `share` | Algorithm | `None`. Explicit `LowerBound::default()` gives 5, 0.15 | UCT/PUCT roots only. Enables variance. Compare `Q − level * error` among actions with at least `share` of the leader's visits. A leader without an error estimate stays. `adaptive(budget)` uses `sqrt(2 ln n)` and `1/sqrt(n)` for `n = max(1,budget)`. Correlation precludes a general coverage claim. |
| `spill` | Algorithm | `Root` | Reroute excess work from the root. `Lateral` first considers siblings using frozen values. |
| `ModelSearch::new_with_horizon`, `ModelPlanner::with_horizon` argument `horizon` | Resource | Unbounded | Positive transition cap including chance outcomes. Keep the boundary prediction. Advancing the tree consumes the remaining horizon. A fresh tree starts with the full cap. |
| [`ModelPlanner::with_decision_horizon`](../../src/rl/planning/_model.rs) argument `horizon` | Resource | Unbounded | Count one per action leaving a decision. Resolve intervening chance outcomes until the next live decision, then keep its prediction. With [both limits](../../src/search/model/_horizon.rs), the first cutoff reached applies in either builder order. |
| `ModelPlanner::with_return_plan` | Algorithm | Off | Use [fitted continuation weights](adaptive-returns.md) at decision depths. This changes the backup without setting either cap. Avoid a second decay in the model. |
| [`Checkpoints`](../../src/search/_outcome/_target/_checkpoints.rs), `CheckpointVote` argument `first` | Algorithm | Off | First positive count of new visits. Thresholds double. A drained observation crossing several thresholds contributes one vote. The final snapshot counts once. |

## Shared Root, Readout, and Planner

[`root`](../../src/root.rs) operates on slots. A repeated proposal is a separate slot unless the caller pools it. Allocation, the distribution used as a label and the action actually executed can differ.

| Setting | Kind | Default | Effect and Dependencies |
|---|---|---|---|
| `Rule`, `rule` | Algorithm | `Visits` | Normalize counts. `Argmax` breaks ties by first slot. The following alternatives give each slot one vote before weighting. `BranchRule` chooses `Weighted(rule)` or `Prior(update)`. |
| `EpsilonGreedy` argument `epsilon` | Algorithm | Required | Mix uniform exploration in [0, 1] with a uniform choice among the best actions. `Rule::GREEDY` sets zero. |
| `Boltzmann` argument `temperature` | Algorithm | Required | Finite positive return scale for exponential weights. Reports ordinary expected Q. |
| `Elite` argument `k` | Algorithm | Required | Keep 1 through the eligible slot count, splitting ties at the boundary. |
| `Selection`, `selection` | Algorithm | Required | `Sample` draws from the weights. `Mode` picks the first maximum. |
| [`PriorUpdate`](../../src/root/_prior/limit.rs) field `inverse_temperature` | Algorithm | Required | Finite nonnegative coefficient on Q. Zero keeps the conditional prior. Zero prior excludes a slot. |
| `direction`, `max_kl` | Algorithm | `PolicyToPrior`, `None` | Exponential weights for KL(policy ‖ prior), reciprocal weights for `PriorToPolicy`. An optional nonnegative cap in natural log units reduces the coefficient. Zero cap preserves the prior. |
| `value` | Algorithm | `Expected` | `Soft` charges the actor and excludes fixed-sum utilities. `Transfer` credits a second player and requires exactly two. Both price divergence with the original coefficient. |
| `fit_temperature` argument `maximum` | Algorithm | Required | Fit in [0, maximum] on independent `PriorExample` rows of `scores`, `prior` and `target`. Each root has equal weight. Flat loss yields zero. With log model probabilities as scores and a uniform reference this calibrates model confidence. |
| `guard_policy` inputs `baseline`, `candidate`, `bounds` | Task | Required | Simultaneous action-value intervals determine whether changing the policy is safe for the declared continuation. The caller supplies the evidence. |
| `target` | Algorithm | `Improved` | Teach the engine's improved distribution or sampled frequencies. `Recommended` teaches a single slot. `Weighted` and `Prior` read valued slots, potentially including pruned ones. |
| `play` | Algorithm | `Recommended` | Execute the original recommendation. `Improved` samples the selected target. `Mode` chooses its first maximum. Some sweep constructors override both defaults. |
| [`TreeRule`](../../src/root/_tree/interior.rs) field `decision` | Algorithm | `Weighted(Visits)` | Combine visited interior branches from the stored tree. All settings below affect replay only. |
| `chance` | Algorithm | `Observed` | Renormalize visited outcome probabilities. `Predicted` preserves the modeled contribution of missing outcomes through an afterstate correction. |
| `keep_prediction` | Algorithm | `false` | At an incomplete decision retain the original utility vector when the actor strictly prefers it. Can prolong overestimation. |
| `prior_coverage`, `trace_decay` | Algorithm | `false`, 1 | Weight deeper returns by a factor in [0, 1], optionally multiplied by visited prior mass after the prediction check. Chance consumes no factor. An existing online trace weight compounds with this one. |
| `horizon` | Algorithm | `None` | A positive limit reads original predictions after that many transitions including chance. Search work is unchanged. |
| `empirical_backup` | Algorithm | `false` | `TreeRule::empirical(depth)` adds the original prediction as one vote. Requires visits, observed chance, unit decay, and both coverage and prediction switches off. |
| `TreePolicy` fields `interior`, `root` and `TreeReadout::Prior` fields `interior`, `update` | Algorithm | Required | Choose interior replay separately from the final `Rule` or `PriorUpdate`. `TreePolicy::PREDICTED` combines greedy replies, retained predictions, and predicted chance backup. |
| `TreeProfile` fields `root_player`, `others` | Algorithm | Same rule on conversion | Allow different decisions for the original actor and others. Both roles must agree on horizon, empirical backup, and chance. |
| `TreeSelector` arguments `rules` or `profiles`, `root`, `score` and `relative` | Algorithm | Required, relative off | First column supplies returns. Score several readings of the same allocation. `relative_to_best` centers each column on its visited maximum. |

### Execution and Model Adapters

| Setting | Kind | Default | Effect and Dependencies |
|---|---|---|---|
| [`Planner`](../../src/rl/planning.rs) fields `evaluator`, `config`, `spec` | Task, algorithm | Evaluator required, default config, halving | Reuse the discrete settings above. `TreePlanner` takes `inner` and a `policy` for replay. `with_critic` takes an independent payoff reader. |
| `packet`, [driver](../../src/driver.rs) argument `k` | Resource | Planner 1 | Simultaneous visits per tree, capped by the search. Larger packets can change allocation before predictions return. Use one for exact visit checkpoints. |
| `batch_limit`, driver `max_rows` | Resource | `None` on planners | Split inference after routing. Zero passed to the host setter becomes one. Row-independent predictions and valid reusable model handles preserve decisions. `one_step` inherits this limit. |
| Driver `evaluators`, `group_size`, `stop`, `pause` | Resource | Explicit on applicable calls | Worker count follows evaluators. Zero group size becomes one. Parallel lockstep uses independent groups. Threaded search resolves in order or, with `threaded_ready`, on completion. Stop or pause between rounds. |
| `ActorCritic` fields `actor`, `critic` and `SymmetryEvaluator` fields `evaluator`, `views` | Task | Required | Supply prior and value sources or a game-valid collection of transformed views. More views cost more inference. |
| `GameEnv` argument `chance_limit` | Resource | 1,024 | Consecutive chance moves allowed per reset or real step. |
| `Guided` arguments `root_rule`, `interior_rule`, `score` | Algorithm | Root temperature and scorer required, interior inherits root | Apply Boltzmann priors on legal action scores for the acting player. `with_interior_rule` changes only simulated decisions. |
| `Guided`, `Scored` field `scope` | Algorithm | `All` | Limit guidance to `Root` or `Interior`. Chance probabilities stay fixed. |
| `Scored`, `GameLeaves` fields `policy`, `fields`, optional `afterstate` callback | Task, algorithm | Source and fields required, zero afterstate | Replace `Prior`, `Value` or `Both` from the supplied policy. `GameLeaves` can supply chance values to rules search. |
| `Nested` fields `policy`, `seed` | Task, resource | Required | Inner decision policy and its reproducible stream. Its planner budget applies per nested invocation. |
| `PotentialModel` arguments `inner`, `potential` | Task | Off | Supply a fixed finite potential in model coordinates. Recenter rewards and predictions together. Absolute-score allocators and near ties can still change visits. |
| `LambdaModel` argument `lambda` | Algorithm | Off | When wrapping a model, explicitly choose a continuation weight in [0, 1] at decision predictions. One preserves the original search. |
| `SurvivalGuard` fields `horizon`, `budget` | Resource | Required | Deterministic termination check. Count the root action in the positive horizon and share an extra transition cap across the two actions. |

[`FiniteModel`](../../src/rl/planning/finite.rs) takes the `mdp`, task discount `gamma` and optional `estimates` (zero when absent). Decision `priors` default to uniform. Supply legal weights via `with_policy` or a Boltzmann `rule` via `with_lookahead` for a one-step prior. `center_chance` is an opt-in transformation for expected returns under fixed dynamics. Keep the original path rewards for risk-sensitive comparisons. The packed table also supports `with_lookahead`.

## Sampled Search

[`sampled::Config`](../../src/sampled.rs) belongs to the information-set `Session`. [`TreeConfig`](../../src/sampled/_tree.rs) belongs to a fully observed generative `Tree`. The former handles belief samples and simultaneous moves. The latter stores separate action and successor draws.

| Setting | Kind | Default | Effect and Dependencies |
|---|---|---|---|
| `Session` argument `observer` | Task | Required | Must be a player who acts at the root, including a simultaneous root. Use consistent information keys across belief samples. |
| `seed` | Resource | Session 0, tree explicit | Seeds the sampler. `Session::new_portable` also fixes the UCT and EXP3-IX logarithm and exponential across platforms. Generators still need identical inputs and word sizes. |
| `simulations` | Resource | Session 800, tree 128 | Positive root simulation budget. `SampledPlanner::new` overrides the tree default with its required argument. `extend_to(total)` can raise the existing cap. |
| `max_depth` | Resource | Session 1,024, tree 32 | Positive transition count. A chance move counts once, as does an entire joint move. A uniform rollout reaching the cap without a terminal can fail. |
| `exploration` | Algorithm | Both √2 | Finite nonnegative UCT coefficient in payoff units. Rescale it if the task's return units change. |
| [`alloc::PairedExploration`](../../src/alloc/_noise.rs) input `pairs` | Task | Off | Stream independent return pairs for each state and action. Use their root mean squared difference as the host or device UCT `c` or sampled `exploration`. No coefficient to tune. Two forced passes can supply the pairs. Identical draws give zero and can hide rare events. |
| Session `width` | Algorithm | `All` | All indexed actions eligible. `Progressive` admits `ceil(sqrt(visits + 1))` random indices without replacement. `Ranked` uses the same limit in game order. Includes the root. |
| Session `joint_range` | Task | [−1, 1] | Inclusive payoff range for every player in simultaneous EXP3-IX. Width must be finite and positive. |
| Tree `actions`, `outcomes` | Algorithm | Both `Widening::Sqrt` | Admit `ceil(sqrt(t))` draws by visit `t` to the decision or chosen action respectively. `Fixed(n)` requires positive width. `ONE` reuses one deterministic outcome. `Always` draws anew on each visit, yielding one-step evaluation on outcomes. |
| Tree `schedule`, [`RootSchedule`](../../src/sampled/_schedule.rs) field `initial_rounds` | Algorithm | 1 | Positive passes over slots before UCT or elimination. More than one requires fixed action width for UCT. Halving can also freeze a square-root menu. Cached visits count. Ordinary search can pause mid-round. |
| `scenarios` | Algorithm | `Sequential` | Draw in request order. `BySlot` indexes root outcomes by slot and draw. `Shared` pairs the same draw across slots. Pairing can amplify or cancel noise. |
| [`HalvingBudget`](../../src/sampled/_schedule/halving/batch.rs) field `episodes` | Resource | Required | Total validation episodes for a fixed menu of alternatives. Cover every initial round, including all candidates. `HalvingRoot` takes the actions and a seed and shares scenarios. |
| `initial_rounds`, `finalists`, planner argument `minimum` | Algorithm | Required for halving | Positive passes before the first cut and positive survivor floor up to the fixed width. The full width gives equal allocation without pruning. `paired_halving` corrects a partial last round using `Shared` scenarios and `Always` outcomes. |
| [`SampledPlanner`](../../src/rl/planning/proposals.rs), `Candidates`, `Enumerated` fields `step`, `model` | Task | Required | A generator and simulator, fixed menus for deterministic dynamics, or exhaustive legal actions respectively. `Candidates` additionally requires positive `width`, a per-node proposal limit. |
| `gamma`, `lambda` | Task, algorithm | Both 1 | Multiply task discounts by `gamma`. Weight continuation beyond new decisions by `lambda`. Both lie in [0, 1]. |
| `SampledPlanner` fields `config`, `batch_limit`, `target`, `play` | Resource, algorithm | Tree defaults with supplied count, `None`, `Improved`, `Recommended` | Limit predictions per call and active trees per group. For [scheduled fresh draws](continuous.md#batch-the-first-visits) with caching at any depth, the default successor limit is `max(roots, slots)` before elimination. An explicit limit takes precedence. Recommended uses most visits or the highest surviving mean under halving. |
| `ProposedPlanner::with_horizon` | Resource | Unbounded | Stop drawing fixed menus after this many simulated actions. Keep the value at the boundary. |
| `ProposedPlanner::with_return_plan`, `SampledPlanner::with_return_plan`, `SampledPolicy::with_return_plan` | Algorithm | Off | Multiply `lambda` by the [fitted continuation weight](adaptive-returns.md#plan-with-sampled-actions) at each decision. Fixed menus also stop at the last depth with positive weight if it comes first. |
| `ProposedPlanner::with_rule`, `ProposedPlanner::with_target` | Algorithm | Inherit `target` | Override the teaching distribution for this borrow. The rule sets weights on valued slots. Both affect play under `Play::Improved`. |
| `sweep` and `repeated_sweep` arguments `slots`, `schedule` | Resource, algorithm | Required on applicable calls | One-step greedy targets with uniform ties and `Play::Improved`. A sweep draws a fresh action per visit. Repeated sweeps use a fixed menu and `slots * initial_rounds` fresh outcomes. |
| `pooled_by` arguments `mode`, `key` | Algorithm, task | Off | Group equivalent actions after allocation. `ShareMeans` preserves slots. `Merge` also combines counts. |
| `LeafProposal` fields `policy`, `selection` | Task, algorithm | Policy required, `Sample` | Draw from leaf probabilities or take the first legal mode. |
| `RolloutPlan` arguments `root`, `step`, `horizon`, `gamma`, `tail` | Task, resource | Required except zero tail | Maintain the best remaining deterministic sequence under a fixed evaluator. Bootstrap the final live observation only at truncation or horizon with positive effective discount. |

## Device Search

[Device `Config`](../../crates/device/src/lib.rs) covers packed CPU and CUDA search. To compare with the host set identical noise, masks, effective budgets, candidates, return precision, and horizon. Compare fixed trees separately from allocation. Different floating-point rounding can redirect later visits. The two `Rule` types serve different stages. `device::Rule` allocates visits. `root::Rule` reads the resulting scores.

| Setting | Kind | Default | Effect and Dependencies |
|---|---|---|---|
| `budget` | Resource | 64 | Hard cap per row, strictly below `i32::MAX`. |
| `search_single_action` | Algorithm | `false` | Spend visits for value targets even on one available root move. Needed for explicit readouts requiring a visited action on such rows. |
| `max_depth` | Resource | `None` | Optional positive cap on transitions including chance. A boundary leaf keeps its prediction. |
| `trace_decay` | Algorithm | 1 | Online continuation weight in [0, 1], equivalent to host `LambdaModel`. A separate replay decay would compound with it. |
| `rule`, `Uct` field `c`, `Puct` fields `c`, `fpu` | Algorithm | `Tracking`, explicit coefficients for alternatives | Same index semantics as host, with no pending loss or regularized variant. Coefficients must remain finite at the selected precision, `c` nonnegative. |
| `root`, `candidates` | Algorithm | `Some(RootPolicy::HALVING)`, 16 | Positive fixed width, `None` for adaptive width from each effective row budget, or `Some(Interior)` for the configured rule. |
| `transform`, `root_scale_limit` | Algorithm | `Standardized`, `None` | Same residual transform and optional final cap as host. Device `Gumbel` uses `Sigma::DEFAULT`. |
| `reconsider`, `gumbel_scale` | Algorithm | `false`, 0 | Reopen the first round after a cut and multiply one Gumbel per root slot by a finite nonnegative scale. 1 corresponds to host `Drawn`. Interior roots require false and zero. |
| `seed`, `rollout_seed` | Resource | 0, 0 | Separate root noise and simulation keys. Finite tables ignore the second. |
| `Root::new` field `state` | Task | Required | Index into the table or initial predictions. |
| Row `budget`, `seed`, `exclude` | Resource, task | `None`, `None`, empty | Clip an override to the batch cap. Optionally override the root noise stream. Exclusions affect the root only. |
| `Planner`, `ModelPlanner`, `LatentPlanner` inputs `config`, `model`, `width` | Task, algorithm | Explicit | Plan on a prepared table, a supplied model with positive action width, or an encoded latent network. |
| `play`, `target` | Algorithm | `Recommended`, `Improved` | Same shared choices as host. Forest readout takes its policy separately. |
| `workers`, `batch_limit` | Resource | 1, unlimited | Parallel planner variants distribute trees. `BatchedModel` can split callbacks after worker aggregation and cache deduplication. Set a positive limit. |
| `precision`, `compensated` | Resource | `TreePrecision::F64`, false | Live trees also support `F32` or `F32Compensated` with a residual per deterministic edge. Model arithmetic has its own precision. Packed f32 tables and recurrent batches expose `with_compensated_backups`. |
| `BatchedModel`, `Recurrent` argument `chance` | Task | Automatic with a chance root | Enable `with_chance` explicitly when chance can first appear below a decision. The model planner handles chance automatically. |
| `TableGame` switches `share`, `prove` | Algorithm | Both true | Host graph adapter for acyclic tables. `with_sharing` controls transpositions. `with_proofs` controls bounds, pruning, and early solving. |
| `shared_roots`, `host_batch` | Resource | Custom models off | CPU reuse via `with_shared_roots` requires deterministic row-independent predictions and compatible masks, noise, and budgets. Built-in affine and latent constructors enable reuse. `with_host_batch` groups expansions on each worker for `HostDynamics`. |
| `grouped_projections`, `projection_limit` | Resource | Automatic | CPU latent search can group trees and cache sibling projections. The automatic CPU limit is at most 128 entries and 256 KiB per tree. Zero disables reuse. Set before CUDA upload. |
| `LatentSchedule`, `schedule` | Resource | `Auto` | CUDA latent model assigns one `Thread` or `Warp` per tree by width, precision, and root count. Override before preparing a batch. |
| `CudaLiveShape` fields `rows`, `state_width`, `players`, `actions`, `stochastic`, `compensated` | Task, resource | Positive dimensions required, flags false | Fix simultaneous roots, state storage, utility width, and slots including padding. Allow chance predictions or request compensated deterministic multi-step f32 backups explicitly. |
| `RootReadout` fields `actions`, `scores`, `rule`, `critic`, `visits`, `eligible`, `workers` | Task, algorithm, resource | First three required, optional arrays absent, 1 worker | Apply a shared root rule to dense scores with one visit per eligible slot by default. Supply masks and counts to read stored evidence. A separate critic evaluates the selected distribution. |

## Validation and Search Budgets

Freeze the compared policies, price units, and sampling plan before validation. Report on separate tasks or independent roots. These controls are optional. Each use of `risk` below protects a different event even when the numerical value is shared.

| Setting | Kind | Default | Effect and Dependencies |
|---|---|---|---|
| [`PairedGate`](../../crates/validation/src/lib.rs) and `BoundedMean` argument `bounds` | Task | Required | Finite positive-width range covering every possible episode total. Derive it before sampling. |
| `PairedGate`, `BoundedMean` argument `risk` | Algorithm | Required | Strictly between zero and one. Bounds a false promotion per gate call under the paired sampling assumptions, or a failed mean interval. Use `anytime` for repeated inspection. |
| `margin` | Algorithm | 0 | Minimum gain in return units. Finite, nonnegative, and smaller than the range width. |
| `controllers`, `rows` or paired `seed` and `max_pairs` | Task, resource | Required by method | First controller is fallback. Fix order. `race` can end a comparison before its positive cap. `race_on` uses supplied independent rows. `panel` and `screen_on` test every challenger against the first. |
| `budget_panel` argument `costs` | Resource | Required | Supply controller costs in ascending order using common units. Ties are allowed. Promote at a new ceiling only with evidence over the incumbent. Freeze equal-cost alternatives together. |
| [Grouped validation](details/learning-parameters.md#data-and-supervision) | Resource, task | Optional | Share the fold assignment across validation and learning. Supply keys for shared episodes and observations. |
| [`SearchCalibration`](../../crates/validation/src/search.rs) argument `risk` | Algorithm | Required | Strictly between zero and one. Controls the marginal probability of an uncovered promotion or remaining-gain bound on a new exchangeable root. Calibrate the entire checkpoint sequence jointly. |
| [`CandidateCalibration`](../performance/budget/menus/README.md) argument `risk` | Algorithm | Required | Strictly between zero and one. Controls the marginal probability of excluding every reference optimum from the initial set. Fit on separate exchangeable roots with one `forecast` and one `reference` row each. It gives no bound on a later switch or early stop. |
| `reference`, `trace`, `incumbent` | Task | Required | Supply all action values under a fixed external continuation, plus every declared read in order. The review starts at a legal fallback slot. Calls require the same slot order for the root. |
| `SearchReview::observe` argument `values` | Task | Required | Forecast at the next checkpoint. Promote if estimated advantage exceeds the calibrated radius. The returned remaining gain permits stopping at zero or a caller-specified cost in return units. Infinite radius means insufficient data for a finite bound. |
| `SearchReview::read` arguments `played`, `values` | Task | Optional | Give the tree recommendation and values from the same checkpoint. Check `agreed` before stopping on `potential`. A finite `confirmation` needs two consecutive agreements on the same action and a current bound. A call to `observe` clears the agreement history. |
| `SearchGuard::candidate_mask`, `CandidateGuard::candidate_mask` input `values` | Task | Optional | Use one frozen forecast in legal slot order. The first mask uses the switching radius. The second uses the radius for candidate retention. Map rejected slots to actions for `exclude`. Preserve the full retained set when applying budget and prior limits. |
| [`Reservation::charge`](../../src/root/_reservation.rs) `remaining`, `cost` | Resource | Required | Deduct a positive integer quote only if affordable. Include scheduling and nested work in the same units. |
| `Reservation::settle` `used` | Resource | Full charge if dropped | Refund the difference once for positive usage within the quote. An overrun keeps the full charge. |
| [`WorkRoot::new`](../../src/sampled/_work.rs) `actions`, `budget` | Task, resource | Required | Supply jobs in tie order and one total allowance. Each allocation uses a reservation. |
| `WorkRoot::allocate` `quote` | Resource | Required | Return a positive price or `None` for unavailable work. After affordable first visits, choose by positive UCT gain per quoted unit. |
| `Allocation::observe` `gain` | Task | Required | Pay the full quote. Use a common objective with finite changes in [−1, 1]. Confirm deployment on fresh trials. |
| `Allocation::settle` `used`, `gain` | Resource, task | Required | Record the same gain and refund unused work. Invalid feedback or excess usage keeps the original charge without recording a visit. |
| Optional `Tuner` arguments `gate`, `screening`, `pairs`, `seed` | Algorithm, resource | Required | Search with a screening budget, then confirm one challenger against the incumbent on independent starts. See [tuning](../../crates/validation/src/tuning.rs). |

## How Many Settings Disappear?

Compare **manually chosen algorithm scalars** against an explicit alternative. Resource ceilings, task definitions, and switches stay visible. Negative deltas remove choices. A constructor that already uses a fixed default has no required user input to remove.

| Change | Scalar Delta | Remaining Dependency |
|---|---:|---|
| Manually chosen UCT coefficient to `PairedExploration` | −1 | Independent simulation pairs in common units. Existing fixed-width root rounds can supply them without more visits. |
| Fixed shortlist to `Spec::adaptive` or device `root = None` | −1 | Visit budget and legal support. Small budgets can omit strong moves. |
| Fixed transition and decision ceilings | 0 | Given resource caps add no tuned scalars. Selecting the two horizons independently for return adds two. A fitted return plan sets neither ceiling. |
| Tuned UCT or PUCT to `Tracking` | −1 or −2 | Removes `c` and, for PUCT, `fpu`. A separately tuned pending `loss` would also disappear. The policies allocate differently. |
| Tuned Gumbel transform to `Standardized` | −2 | Replaces both Sigma constants with observed residual scale. Already the default. |
| Fixed sampled action or outcome width to `Sqrt` | −1 per changed axis | Requires reusable draws. [Halving](continuous.md#eliminate-candidates-between-rounds) freezes the root action count at `min(ceil(sqrt(budget)), floor(budget / initial_rounds))`. The survivor floor must fit. Discrete progressive widening adds a switch with no scalar. |
| Fixed `LowerBound` to `adaptive(budget)` | −2 | Requires an index root and uncertainty estimates. |
| Fixed shortlist to calibrated `candidate_mask` | −1 or 0 | Reuse the switching radius or fit the retention radius separately. Replacing one width with one new risk leaves the count unchanged. Both methods need labels and full visit coverage. |
| Fit model confidence with `fit_temperature` | −1 or 0 | Saves a scale only if the fit ceiling is already fixed. Requires independent calibration roots. |
| Select depth with `HalvingRoot` | −1 before scheduling choices | The experiment derives depths from the visit cap. Count any newly tuned rounds or survivor floor. Selection costs validation episodes. |
| Replace a fixed stop threshold with `SearchCalibration` | 0 | Trade one threshold for one risk. Adding a guard to fixed-budget play costs one scalar plus any tuned price. Checkpoints and the cap must be declared. |
| Check disagreement with `BoundedMean::fixed` | +1 or +2 | A confidence level and, if chosen separately, a tolerated frequency of action changes. The [shadow comparison](../performance/budget/agreement.md) sets these to 5% tail risk across both ends and 10% disagreement. Its validation panel size is a resource limit. |
| Require a confirming read or a fresh bound | 0 | Uses the existing schedule, radius, and visit price. Additional reads can lower the number of validated stops and reduce savings. |

Do not sum incompatible rows. For example, tracking and an index-root lower bound cannot govern the same interior root. The [three-task comparison](../performance/budget/calibration.md) keeps adaptive choices explicit. A fixed training budget, learned stopping bound, and separate verifier have distinct costs. Shorter searches and conservative promotion each lost some decisions on held-out roots. The [stopping price comparison](../performance/budget/pricing.md) estimates return per visit from the same held-out verifier. A [separate deployment test](../performance/budget/agreement.md) adds a validation budget, a tolerated conditional disagreement frequency, and a confidence level. Sharing the same numerical tolerance does not make it a consequence of marginal coverage. The [candidate and exploration study](../performance/budget/adaptation.md) reports the cost of collecting labels, missed actions and how changing the units affects visits.
