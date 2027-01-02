# From a Bellman Backup to a Tree

A policy may have a table of scores, a simulator, or a learned prediction for the next step. In all three cases an edge with reward `r` and effective discount `d` maps a continuation `v` to `r + d * v`. The [core](../../src/utility.rs) represents that map as `Backup<U>`. It works on scalars and vectors in fixed player coordinates. A change of player changes the coordinate read for a decision. It does not negate the entire return.

## What Can Share a Computation

| Input | Calculation | Equivalent Search Quantity | Condition |
|---|---|---|---|
| A root with a prior and a critic | [`LeafProposal::targets`](#play-the-root-prior) | The initial prediction before visiting any edges | Normalize over the same legal actions and preserve their order. No branch Q is available yet |
| Fixed action scores | `ActionValues` | One terminal branch per action | Pay the full score once and stop |
| A recorded transition | `Step::backup(gamma).apply(v)` | One backup of the same outcome | Use the same continuation and discount |
| Q-learning | Back up the highest legal next Q | Evaluate a known successor with that maximum | The learning rate changes the subsequent update |
| Double Q estimation | [`ValuePolicy::with_critic`](#separate-selection-and-evaluation) | Use one set of branch scores to select and another to evaluate | Keep action identities, masks, and tie handling aligned |
| Expected SARSA | Back up `QTable::expected_value` | Evaluate that successor with the same behavior probabilities | Include how the policy breaks ties |
| A trajectory | Compose edges with `then` in chronological order | One sampled tree path | Use the same last value |
| Lambda return | `Lambda::edge` at each new decision | Path return under `LambdaModel` | Keep the values fixed and count each time step once |
| Potential-based rewards | `Backup::shaped` | Shift the return along each path by the negative starting potential | Shift live predictions too and give actual terminals zero potential |
| Independent model steps | `bootstrap_returns` | Evaluate all first edges against the supplied continuation policy | Query the actual successor of each action |
| Generalized advantage | Lambda return minus the saved baseline | Difference between the path return above and the same baseline | Match the sampled trajectory and stop at resets |
| Tree Backup | `off_policy_returns` with `Trace::tree_backup` | Replace the sampled branch and retain every sibling Q | Use the target expectation and the same Q estimates |
| Retrace | `off_policy_returns` with `Trace::retrace` | Compose affine edges weighted by clipped ratios | Use the probability of the recorded action at collection time |
| V-trace | `reanalyze_vtrace` with a [current estimate](#correct-the-current-decision) | Mix the sampled edge and a stop at the current baseline | Clip both ratios at one. Use the recorded behavior probability even at a terminal |
| A candidate and a baseline with action bounds | [`root::guard_policy`](../performance/validation.md#guard-a-change-at-the-root) | Keep feasible probability transfers at a decision in a policy tree | Bound the same baseline tail after each action. Use `Mdp::guarded_countdown` when remaining time matters |
| A frozen policy and a critic | [`Mdp::vtrace_model`, `tree_backup_model`, or `retrace_model`](#evaluate-corrections-as-chance-nodes) | The expected correction on a tree of behavior draws | Use the same horizon, discounts, and frozen estimates |
| Priority replay | [`PrioritizedTrainer`](details/scheduling.md) | Draw a root slot in proportion to an integer count | Keep all rows supported and choose whether to correct the resulting bias |
| A repeated replay query | [`FrozenActions` or `FrozenPolicy`](planning.md#reuse-fixed-search-results) | Read the same root estimates again | Keep the same observation, support, predictions, and search randomness |
| A finite distribution | `Mdp::action_value` | [Score the first edge in `FiniteModel`](#one-expansion-across-backends) | Keep the discount and continuation fixed throughout the sweep |
| A finite policy | `Mdp::evaluate_policy` or `evaluate_mixture` | Sum over the complete tree of actions and chance outcomes | Keep a stationary policy and count steps in the environment |
| A recurrent model | `OneStep::values` | First visit to each edge in a fresh tree | The model must give the same prediction for each requested input |
| A rules game | [`GameModel`](planning.md#use-rules-as-a-recurrent-model) | Run the same game through the recurrent driver | Align terminal capacity, path legality, chance evaluation, keys, and bounds |
| A finite recurrent model | [`BatchedModel::materialize`](device.md#enumerate-a-finite-callback) | Reuse each predicted transition in a fresh tree | Equal keys have identical predictions and dynamics. Include time remaining when needed |
| A sampled set of actions | `SampledPlanner::sweep` | One fresh proposal and successor per root visit | Keep the same draws and give each slot one visit |
| Repeated trials of fixed proposals | [`SampledPlanner::repeated_sweep`](continuous.md#compare-candidates-on-the-same-scenarios) | A fixed number of root slots with a fresh outcome on each visit | Match the initial rounds, proposal order, simulator seeds, and final rule. Choose by mean after equal coverage |
| Elimination among sampled proposals | [`SampledPlanner::search_halving`](continuous.md#eliminate-candidates-between-rounds) | Apply the finite root phase schedule to fixed slots ranked by their backed-up means | Collect every result in a round before pruning. Keep the same tie stream and survivor minimum |
| Shared scenarios in a partial round | [`SampledPlanner::paired_halving`](continuous.md#compare-a-partial-last-round) | Center the last set of paired comparisons before reading survivor estimates | Require fresh transitions and compare the same draw index. An additive scenario effect cancels |
| A finite horizon | `Mdp::lookahead` | Full expansion with equal remaining steps merged at a state | Use the same rule at each decision and the same prediction at the horizon |
| Repeated full sweeps | `Mdp::iterate` | Extend the full tree one layer for each accepted sweep | Check the returned residual before treating the policy as stationary |
| Sparse changes or acyclic dependencies | [`prioritized_sweeping` or `topological_iteration`](details/scheduling.md#schedule-exact-state-backups) | Reorder state updates with the same one-visit decision backup | Check the global residual. A partial run has no single expansion depth |
| Known chance outcomes | `FiniteModel::center_chance` | Add the expected one-step return and subtract the sampled one at each chance outcome | Preserves the full expectation for a fixed continuation. [Partial coverage and later allocation](../performance/budget/chance.md) can still change Q |
| An elite update | `Rule::Elite(k)` | Uniform weighting of the best k slots with fractional ties | The parameter update still has to fit that distribution |
| Fitting a Gaussian proposal | `CrossEntropy::fit_outcome`, `distill` or `step_batch_with_rule` | Fit weighted moments of the [root proposals](continuous.md#fit-a-gaussian-proposal) | Preserve each candidate and its teaching mass. A scored fit skips constant returns |
| Eliminate controller proposals | [`HalvingRoot` and `CrossEntropy::step_halving`](continuous.md#eliminate-candidates-between-rounds) | A proposal is one root action and each fresh scenario supplies a terminal return. A phase can evaluate every active action in parallel | Use the tree's slot streams and indexed scenarios to replay its draws. Allocations match for identical rankings. Partial final rounds need [paired scores](continuous.md#compare-a-partial-last-round) |
| [Linear quadratic control](#solve-a-continuous-decision-at-a-leaf) | `Regulator::backup` | Minimize over continuous actions, then use the negative cost as the best return | Exact for the stated linear dynamics and unconstrained continuation. Retain the tree for discrete pushes or early termination |
| [Avoid forced termination](planning.md#check-for-forced-termination) | `SurvivalGuard` checks a completed model tree | Maximize the remaining lifetime over legal continuations | Deterministic, one player and all terminal outcomes are failures. A cutoff leaves the verdict open unless the simulator confirms it |
| A planner at each leaf | [`Nested`](planning.md#use-another-search-at-the-leaves) | Back up the inner target on the outer edge | Match reward units, turn, and legal actions. A nested visit budget is per leaf |
| [Controller comparison](../performance/validation.md) | `Selection::targets_with` | A controller is a root action. Each episode gives one return on its branch | Equal trial counts give uniform visit targets. The validation test makes a separate decision |
| A fixed search tree | [`ModelOutcome::revalue`](planning.md#evaluate-the-same-tree-again) | Recompute Bellman values over visited branches | Exact for a complete tree with matching boundary predictions and decision rules |
| Repeated planning | `Planner::recurrent` | The model tree itself | Reuse a search explicitly if prior visits should count |

For two edges the composed reward is `r1 + d1 * r2` and the composed discount is `d1 * d2`. The empty path has reward zero and discount one. A terminal step has zero continuation. A time limit can retain a bootstrap at its final observation. The two boundaries both end a replay sequence. An ordinary transition with zero discount cuts a return but need not clear the memory of an agent.

[Multi-step targets](../../src/rl/returns.rs) store one factor of gamma less than the whole path because the learner applies the last factor. A [model transition](../../src/search/model/_prediction.rs) carries its complete discount. Multiplying by gamma again changes the task. A lambda return mixes continuations along the recorded path. The search can instead allocate visits among several paths and use their returns to update its recommendations.

## Choose One Rule for the Root

Use [`root::Rule`](../../src/root.rs) with either Cargo feature. A [`Scores`](../../src/rl/control/_values.rs) row, `OneStepValues`, and a graph or sampled outcome each offer `targets_with(rule)`. A `QTable` also needs the observation. Every eligible slot supplies a value. One-step scores count as one visit each. A graph uses available legal actions with values. A sampled tree uses its draws. An explicit rule on a [device search](device.md#use-the-same-root-rule) uses visited slots. Match the support before expecting equality.

| Rule | Probability |
|---|---|
| `Visits` | Visit count divided by total visits |
| `Argmax` | Probability one on the first eligible maximum in the supplied order |
| `GREEDY` | Equal mass on maxima |
| `EpsilonGreedy(e)` | Spread e uniformly over all slots and the rest over maxima |
| `Boltzmann(t)` | Normalize `exp((Q − max Q) / t)` over slots |
| `Elite(k)` | Give each top slot `1/k` and split the remaining mass among ties at the cutoff |

The acting player supplies the scores. Every player receives the expected return under the resulting distribution. This also works for general-sum games. The [dense API](../../src/root/_dense.rs) writes into a supplied buffer, ignores masked padding, and supports a player count known only at runtime. `TrainingTargets::map_actions` preserves slots and probabilities. If several slots map to one physical action, sum their probabilities when computing a likelihood for that action.

For independent searches of the same decision, [`Branch::pooled_by`](../../src/root/_pooling.rs) and [`sampled::Outcome::pooled_by`](../../src/sampled/_pooling.rs) accept the same action keys. `Pooling::Merge` adds visits and weights each player's mean by those visits. `Pooling::ShareMeans` keeps each proposal and its count, so a score rule can still give a frequent proposal more mass. Both require disjoint evidence in the same return units. Two searches can follow different paths from one longer search. Combining their counts preserves the visits they made, without reconstructing the longer search.

A [sampled outcome](../../src/sampled/_target.rs) uses its recorded probabilities for `Target::Improved`. Every slot needs a finite mean, even at zero probability. The value accounts for the actual total mass, just as [`evaluate_masked_policy`](../../src/root/_projection.rs) does for a dense row. This matters when individually rounded fractions sum to slightly less or more than one. Use `Rule::Visits` to derive the policy directly from [integer counts](details/scheduling.md#sample-stored-transitions).

`ValuePolicy::new(source, rule)` adapts a `Scorer` to scalar decisions, batches, and recorded-action evaluation. Supply a borrowed Q table, a closure returning score rows, `OneStep`, `Lookahead`, an owned or borrowed [`FiniteModel`](planning.md#learn-a-finite-model), or a [Burn Q policy](../../crates/burn/src/dqn.rs). For a recorded action the evaluator reports its Q and probability as well as the policy expectation. These remain distinct when the recorded action is suboptimal. [The return example](../../examples/return_targets.rs) checks the same targets across three sources.

Use `.with_selection(Selection::Mode)` to play the first maximum of this distribution, as with `Play::Mode` after a search. A teacher with two tied best actions can assign half the mass to each and always take the first. The critic and recorded-action evaluator still use the teacher's two probabilities. The [collector](#record-the-behavior-probability) records one for the executed action before any extra exploration. Existing struct literals need `selection: Selection::Sample` to keep the constructor's default.

The teaching target and the move executed are independent settings. `Target::Improved` keeps the planner's usual target. `Target::Recommended` puts unit mass on the search recommendation and uses its Q, with completion when needed. `Target::Weighted(rule)` applies the specified rule to eligible slots. A new ranking by Q can choose a job that sequential halving already eliminated. The [scheduling audit](../performance/budget/dispatch.md#attribute-the-budget-loss) measures this effect.

`Planner::with_rule` is shorthand for `with_target(Target::Weighted(rule))`. It leaves the allocation and recommendation unchanged. `Play::Improved` draws from the teacher. `Play::Recommended` follows the search recommendation. `Play::Mode` takes the first maximum of the teaching distribution without another draw. Existing exhaustive matches on `Play` need an arm for `Mode`. With no override a graph keeps its own pruning, completion, and policy improvement. For example, [Mctx](https://github.com/google-deepmind/mctx/blob/main/mctx/_src/policies.py) uses visit proportions for some policies and a softmax of completed search logits for Gumbel MuZero. A Boltzmann distribution on raw Q generally differs from the latter.

For `Interior::Uct` at a `RootPolicy::Interior` root, every legal move gets a chance to enter the search, even if the network assigned it zero probability. The default improved target now starts from equal weights on eligible actions. Missing values use the same reference. On a [deterministic two-action root](../../src/search/model/_tests/_priors.rs), UCT visited the winning move 63 times out of 64, yet multiplication by its zero prior used to teach only the losing move. The new target favors the winner. Root halving and explicit `Target::Prior` updates still use the model prior. The tie order for allocating visits is unchanged.

A sampled root breaks visit ties by its mean, then by the first proposal. In a [halving policy](continuous.md), both recommended play and the recommended target choose the first surviving maximum by mean. A partial final pass can give a lower-scoring slot an extra draw without making that slot the recommendation. Use `Rule::Visits` when teaching the allocation itself.

For a legal score vector use `Rule::expected` for the value, `action_estimate` for a recorded slot, and `sample_scores` for a slot and its marginal probability. Each action counts once. Pass the same rule to `table.policy(rule)`, `table.expected_sarsa`, `table.learner`, `agent.policy(rule)` or `agent.target_policy(rule)` on a Burn DQN. This aligns the behavior and recorded-action queries when the weights agree. The exploration policy still comes from whichever snapshot ran at collection time.

For sampled play, `Rule::validate_sampling` also checks that a positive epsilon divided among the eligible actions remains representable. Both `ValuePolicy` and its double-critic variant check the widest row before drawing from any random stream. This matters at the smallest subnormal epsilon. A forced move is valid, but with two moves the uniform share rounds to zero. Computing a training label or playing its mode still works.

### Execute an Existing Distribution

[`root::Selection`](../../src/root/_selection.rs) acts on weights. `Sample` reports the normalized probability of the drawn slot. A draw usually consumes one random word. If floating point rounding could change the selected interval, [the sampler](../../src/rng/_quantile.rs) compares the original random fraction against the exact sums of the binary weights. Only a fraction that still straddles a boundary needs another word. This keeps small intervals reachable in any slot, including probabilities smaller than `2^-54`. Returned likelihoods still have `f64` precision. `Mode` returns the first maximum with probability one and leaves the stream untouched. By comparison, `Rule::GREEDY` is a way to form weights from Q. Tied maxima receive equal teaching mass. It is possible to teach both moves and always play the first.

For sparse targets use `targets.select(selection, rng)` and `targets.probability_of(selection, |a| *a == recorded)`. For a fixed tree and menu the second operation sums the probability of every matching proposal. A stochastic search or generator may change the menu on another run. Integrating over that randomness requires a separate model of collection. The probability of the improved policy is generally wrong for a move played under `Play::Recommended`.

A [`FrozenPolicy`](../../src/rl/control/_frozen.rs) pools the same physical action into a single dense column before choosing its mode. Ties follow column order. `with_selection(Selection::Mode)` changes both the action and its recorded likelihood while preserving the supplied state baseline. If the baseline must equal the chosen Q, use `FrozenActions::into_mode` first. It also retains the Q of zero-probability alternatives for Tree Backup and Retrace.

### Record the Behavior Probability

Wrap a planner or `ValuePolicy` in [`Collector::new`](../../src/rl/control/_collector.rs) before collection. It runs each full batch once, keeps the original label in `info.targets`, and stores the probability of the executed action in `info.probability`. By default the wrapper consumes no extra random draws. Game, recurrent, fixed menu, sampled, pooled, and device planners use the same convention.

The same collector accepts `LeafProposal`, `OneStep`, a borrowed table policy, `FrozenPolicy`, a solved MDP, and the latent `Greedy` and `Prior` policies. The inner information stays in its original format. For example, a table policy already reports the likelihood of its draw. Additional exploration can replace that draw. Use the **outer** `info.probability` for corrections to the executed action. The [collection tests](../../src/rl/control/_collector/_tests.rs) cover replacement with a previously unsupported move.

For `Play::Improved` the collector adds up the mass of every proposal that maps to the chosen physical action. For `Mode` and `Recommended` the conditional distribution is a point mass, even if the target assigns zero to the recommendation. The conditioning information includes the realized tree, sampled menu, and root noise. These probabilities are suitable for corrections conditional on that context, provided the behavior covers the target support. They do not describe the density of a continuous generator or the probability averaged over other trees.

For a complete discrete legal set use `.with_exploration(EpsilonGreedy::new(0.1)?)` to cover all actions. This keeps the search intact and replaces its choice with a uniform legal action one time in ten on average. A move of conditional probability `p` among `n` legal moves then has probability `0.9 * p + 0.1 / n`, whichever branch selected it. The [two-step example](../../src/rl/control/_collector/_tests.rs) checks this probability in both corrections. With positive exploration, a teacher restricted to visited Q values may still lack an estimate for a recorded action. Choose a target that can evaluate that action.

A planner's `spec.exclude` restricts that search. An outer `Collector::with_exploration` draws from the whole observation. [`Guarded`](../../src/rl/control/_guard.rs) can also use actions from its baseline. Remove forbidden actions from `Discrete::actions` before passing the observation to these controllers. For example, if the observation offers `[a, b]` and only the planner excludes `b`, uniform collection can still execute `b` with probability one half.

- For [Retrace](#correct-a-sampled-branch) pass `|info| Some(info.probability)`. For [V-trace](#correct-the-current-decision) pass `|info| info.probability`.
- For supervised training pass game rows to [`PolicyValue::update_recorded`](../../crates/burn/src/planning/_game.rs). It fits the teaching distribution independently of the exploration draw. The learner also accepts these rows through `ReplayTrainer`.
- A fixed seed restores the same exploration stream. For epsilon-greedy draws the generator now resolves probabilities between consecutive 53-bit fractions using another block when needed. This can alter seeded choices at a rounding boundary.

### Play the Root Prior

Start with the [initial prediction](../../src/rl/planning/proposals/_leaf/_policy.rs) to measure what visiting branches adds. The same evaluator can play directly, then supply priors and values inside the tree. A direct call takes a live observation, makes one prediction, and returns the normalized prior and the critic estimate. It needs no transition function. `act_batch` runs the evaluator once for the batch and checks every row before drawing. The label has the same type as a searched decision.

In the [Rust example](details/planning-examples.md#read-a-policy-before-search), the teacher assigns 0.75 to `'a'` and 0.25 to `'b'`. `Selection::Mode` plays the first maximum in observation order, so the behavior probability of `'b'` is zero. The teacher, `PolicyEvaluator` queries, and the proposal sampler still use the full prior. To collect either action use `Selection::Sample` or mix in exploration through `Collector`. Replay needs a live mask even for a time limit.

A frozen categorical PPO actor can supply the same two fields. Use its stochastic snapshot and set the selection on `LeafProposal` to preserve the full policy during greedy evaluation. The resulting [search labels](planning.md#use-search-as-a-teacher) are suitable for distillation and for replay with a state baseline. On-policy PPO updates still need the original actor draws. An action value for Tree Backup or Retrace needs a [separate critic](planning.md#evaluate-recorded-actions) or a visit to that edge.

## Separate Selection and Evaluation

A tree can choose the branch with the highest noisy estimate. Evaluating it with that same estimate can make the choice look better than a fresh trial. For any fixed set of [`TrainingTargets`](../../src/root.rs), `target.evaluate(|a| critic(a))?` computes a second expectation without changing the policy or its original value. Each positive slot contributes once. A repeated action can receive either a fresh sample on each call or the same value from a table. In the [repeated proposal experiment](../../examples/repeated.rs), the original label approaches 10 while playing that policy earns 5 in expectation.

For an existing search actor, use [`planner.with_critic(scorer)`](planning.md#value-a-partial-root) to apply this operation after search. Use [`Scores::evaluate_policy`](../../src/rl/control/_critic.rs) when both predictions are already in memory. It matches actions by identity, adds the probabilities of repeated proposals, and allows the critic to cover more actions than the policy. `try_evaluate` accepts a fallible lookup and skips zero weights.

The [sparse and dense readers](../../src/root/_projection.rs) share a [weighted sum](../../src/root/_mean.rs) with a score sweep. With four equally likely payoffs `[1e18, 3, -1e18, -2]` the expectation is 0.25. Adding each term to a running sum can give −0.5 and reverse the choice against a safe move worth zero. When rounding can affect the sign, the reader retries with an exact dot product of the stored weights and payoffs. A sparse lookup caches the positive slots so the retry never calls a critic twice. This matters when each call draws a new sample.

The [device planners](../../crates/device/src/planner.rs) also accept `with_critic`. The same [policy adapter](../../src/rl/control/_critic.rs) works for a policy returning training targets or a search report that converts into them. It preserves the behavior probabilities and rejects a mismatch in player coordinates before calling the critic. For existing columns use [a fixed decision batch](../performance/targets.md#change-the-critic-after-search) to reuse one distribution across critics.

For two batched scorers use [`ValuePolicy::with_critic`](../../src/rl/control/_values/_double.rs). The selector computes `pi` for the acting player. The critic supplies `Q` for every legal action and every player. The ordinary state estimate is `sum(pi * Q)`. With `PriorValue::Soft` or `Transfer`, the selector supplies the KL charge and the critic supplies the payoffs. Recorded actions use their own critic score even at zero probability. The scores must use the same player and legal order. Pass the pair directly to a runner or collector to keep the critic's value with each decision. Use `pair.selector` to skip critic inference, or `pair.targets` for labels alone. The pair also supports [recorded trajectories](planning.md#evaluate-recorded-actions) and [live decisions](planning.md#use-a-learned-score-at-each-decision).

For example, let player 1 choose from utility vectors `[9, 2]`, `[0, 6]`, and `[5, 6]`. With epsilon 0.75 the probabilities are `[1/4, 3/8, 3/8]`. A second model gives `[4, -8]`, `[8, 0]`, and `[-8, 16]`. The [paired evaluation](../../src/rl/control/_values/_tests.rs) returns `[1, 4]`. Choosing a new distribution with the second model would give `[-1, 6]`.

In [Burn](learning.md#neural-networks), `Dqn::targets_with_rule` and `update_with_rule` apply the same one-visit rule in a tensor batch. The default is `Argmax` in the legal list's order. This replaces the backend's slot tie break. With online scores `[1, 1]`, target scores `[-4, 12]`, reward 1, and effective discount 0.25, the backup is 0. Reversing the legal list makes it 4. `GREEDY` returns 2 either way. The [test](../../crates/burn/src/dqn/_tests/_rules.rs) checks both networks on CPU and CUDA. Match the order too when comparing a packed table with sparse game labels.

Use [`QTable::learner`](../../src/rl/control/_table/_learner.rs) with `.with_critic(&other)` for the tabular version. Earlier updates in a batch affect subsequent selections. The critic stays fixed. To update both tables alternate their roles between calls. A rejected batch changes neither table.

For dense rows use `Rule::expected_with` on legal actions or `Rule::write_targets_with` with masks and counts. For a batch, [`RootReadout`](../../crates/device/src/targets/projection.rs) applies the same rule to training labels, Tree Backup, Retrace, V-trace and advantages. The [two-table example](../performance/targets.md#select-and-evaluate-with-different-scores) uses the same inputs in Rust and Python.

The two models can share training data or even have identical weights. Using two snapshots does not guarantee statistically independent errors. The [Burn experiment](../performance/learning.md#separate-the-selector-and-critic) controls the interval between copies.

### One Expansion across Backends

To compare one decision layer, use the same transitions, discount, action mask, and order. Freeze the continuation `V` for the whole batch. Each row gives one Q per observed action. A Q table already holds those returns. The [Rust example](details/planning-examples.md#score-a-finite-model) checks four ways to obtain them on a root with a stochastic move and a deterministic move.

| Source | First Action Value |
|---|---|
| [`Mdp::lookahead`](../../src/rl/mdp/_lookahead.rs) | With one step left, integrate each requested action's outcomes against `V`. Earlier sweeps use the same iterator over the full legal set. |
| [`FiniteModel` as a `Scorer`](../../src/rl/planning/finite/_scores.rs) | Apply the stored edge to its child value. A chance child already holds the expected return. No transition requests or child action lists are needed. |
| [`OneStep::values`](../../src/rl/planning/_one_step.rs) | Request one transition per observed action and apply the edge to its prediction. Splitting the batch preserves action order. |
| [`ModelPlanner::revalued`](planning.md#evaluate-the-same-tree-again) | Set the model horizon to one and visit every observed action outside `spec.exclude`. Read these scores in observation order. A missing visit on any eligible action fails the query. |

Each method returns the same Q for each action under these conditions. To compare policies, apply the same root rule and any required prior to the same ordered scores. Each score counts once. A tree readout that keeps actual counts can give a different `Visits` distribution. A one-edge horizon limits depth only. The budget, priors, and allocation rule determine coverage. Enable [search on forced moves](planning.md#value-targets-at-forced-moves) if a single action also needs a visit.

Use `OneStep::evaluate` to turn the sweep into a training target or to score an action from replay. It builds the same [root evaluation](../../src/root/_tree/evaluation.rs) as a retained tree. Call `targets()` and `estimate(Some(action))` on that result to reuse the predictions. An action can have probability zero and still have a measured Q. The state value already includes any root cost. Apply `cost()` once when correcting the recorded reward.

Each observed action gets one visit, so `Rule::Visits` gives a uniform policy. `PriorUpdate` uses the initial prediction on the observed actions, with uniform weights if the mask removes all positive mass. Tie breaks follow observation order. A retained tree may sort by prior. The [comparison](../../src/rl/planning/_one_step/_tests/targets.rs) aligns the order, disables noise and checks both forms of the prior cost.

For a finite MDP, a terminal successor contributes zero continuation. A zero discount also drops the successor value, even for a live state. `Mdp::lookahead` ignores terminal entries in its leaf vector. [`FiniteModel::new` and `update_values`](planning.md#update-the-critic) require finite placeholders for those entries and store zero.

For an arbitrary model, a chance prediction can differ from the true expectation. A compiled graph with the same frozen critic integrates all outcomes. A stochastic move takes **one environment step** in the MDP and **two model edges** to reach a sampled successor. At a one-edge cutoff, the search reads the chance prediction. For a mixed policy, [rounding Q before averaging actions](#evaluate-a-policy-without-sampling) can also lose information that the complete Bellman sweep retains.

[Burn DQN](../../crates/burn/src/dqn/_batch.rs) packs only successors with a live bootstrap. DQN obtains selection and evaluation from the target network. Double DQN obtains selection from the online network and evaluation from the target network. A rule independent of scores can skip the second forward pass. `Rule::is_greedy` includes `Elite(1)`. It shares tied maxima like `GREEDY`. The maximum alone suffices only when evaluating the same scores.

The [cross-backend test](../../crates/burn/src/dqn/_tests/_contract.rs) compares every live state of dry and slippery FrozenLake and deterministic and slippery CliffWalking. It checks the finite expectation against one-step inference and a tree with one visit per action, then compares the legal root rules with both Q learners. It also runs the resident CUDA reader when enabled.

```sh
cargo test --locked --manifest-path crates/burn/Cargo.toml --lib full_expansion_matches
cargo test --locked --manifest-path crates/burn/Cargo.toml --no-default-features \
  --features cuda-fast,resident --lib full_expansion_matches
```

## Start without a Tree

If the only need is the highest Q, scan the scores. Use [`ActionValues`](../../src/rl/planning/_values.rs) to put a frozen predictor through search allocation or to obtain training targets. Use [`OneStep`](../../src/rl/planning/_one_step.rs) when a model can predict a step and a continuation. It keeps observation order and evaluates each eligible action once. `OneStep::new` takes the actions from the observation. `planner.one_step()` also removes the planner's root exclusions. The greedy decision ignores priors. An explicit prior update in `evaluate` conditions the initial weights on the eligible actions. In a batch, `with_batch_limit` caps the number of initial observations or recurrent actions per evaluator call. Handles are released after inference.

[Compare a single step with a longer search](details/planning-examples.md#compare-a-single-step-with-a-longer-search) using one deterministic simulator. The example checks the greedy first backup before running 32 visits with a four-edge horizon.

A horizon counts model edges, including edges into and out of chance nodes. The last child supplies its predicted value once per backup. No request goes below it. A fresh policy decision starts a fresh horizon. Advancing a [`ModelSearch`](../../src/search/model.rs) created with `new_with_horizon` consumes the existing horizon. Rebuild the tree to extend it.

### Solve a Continuous Decision at a Leaf

[`Regulator::backup`](../../src/learning/linear/regulator.rs) solves the [finite-horizon linear quadratic control problem](https://laurentlessard.com/teaching/me7247/supplementary/LQR%20derivations.pdf) for a linear step `x' = A x + B u`. In the Rust maps, one row holds the effect of one input. The goal is to reach the origin. The stage has state cost `L(x)`, positive diagonal effort weights `r` and no state-action cross term. Given a leaf cost `||S x'||²`, the backup decomposes the cost of every first action.

```text
L(x) + sum_i r_i u_i² + gamma ||S (A x + B u)||²
    = value(x) + extra(x, u)
```

The feedback action minimizes this expression and makes `extra` zero. Repeating the backup gives a finite-horizon policy. For a reward tree use `-value` at the leaf and `-extra` as a prior score. For a direct root comparison use `-value - extra`. If the tree has already charged the first action, continue from the successor with the shorter horizon.

The implementation stacks the square roots of the costs and uses the linear learner's QR rotations. Eliminating the action columns produces the residual for `extra`. The remaining rows contain only state coordinates. Compress them to one row per coordinate and pass those rows to the next backup. This keeps a small penalty observable even when subtracting the improvement from the original cost would cancel it.

For `x' = x + u`, unit costs on the state and action, a terminal cost of `(x')²` and unit discount, one step gives `u = −x/2` and `value = 1.5 x²`. At `x = 2` the [sampled root test](../../src/learning/linear/regulator/tests.rs) includes this optimum among four actions and recovers it with sequential halving. A fixed menu can exclude the optimum. Restricting the first action leaves the analytic continuation free to use any later action, so plan again when constraints or terminal conditions matter.

## Evaluate a Policy without Sampling

The [finite model](../../src/rl/mdp.rs) computes expectations over successor branches with the same ordered sum and cancellation fallback as a root policy. An action with rewards `[1e18, 3, -1e18, -2]` in four equally likely outcomes has value `0.25`. Putting the same rewards on four deterministic actions under a uniform policy gives the same answer. The one-step critic, value iteration, and compiled chance prediction agree. An overflowing branch return still fails before averaging.

For a known finite model, cache one chosen action in each live state and `None` in each terminal. `mdp.evaluate_policy(&actions, gamma, steps)?` gives the expected return at every start with zero continuation after the last step. For independent draws from a fixed policy, use `evaluate_mixture` with one probability per slot. Use the improved policy if that is what the actor actually samples. Redrawing a random search tree or remembering a previous choice can require additional state.

The [evaluation loop](../../src/rl/mdp/_policy.rs) uses an ordinary edge backup for a deterministic transition. At a stochastic edge the [root calculation](../../src/root/_joint.rs) keeps the action probability, outcome probability, immediate reward, and discounted continuation separate. A known action has unit probability. One sweep integrates every chance outcome and takes the policy average over actions. After `h` sweeps, each entry therefore equals the expected return of its complete `h`-step policy tree, including cycles, up to rounding. Only two value vectors and the nonzero actions need storage. A stochastic action takes one step even when the search uses two edges to represent it. The [lake experiment](../performance/standard.md#distillation) uses this identity to separate test variation from a wrong backup estimate.

Use [`mdp.mixture_from_targets(roots)?`](../../src/rl/mdp/_policy/_targets.rs) to import sparse search results. Supply one `(state, &target)` per live state. Omit terminals. The resulting probabilities use the original action indices and ignore the root values. A [shared projection](../../src/root/_projection.rs) adds the weights of proposals for the same action **after** applying the root rule. A branch can have visits but no mass in the improved policy. For an actor that samples visits, save `targets_with(Rule::Visits)`.

[`mdp.policy_model(&policy)?`](../../src/rl/mdp/_policy/_model.rs) combines each action draw and successor draw into one chance outcome. Its probability is their product. The new model has one action per live state. It can simulate the frozen policy or expose it to the same tree search as the original model. For direct evaluation, `evaluate_mixture` avoids materializing the products and keeps very small probabilities separate.

The same calculation backs up [finite lookahead](../../src/rl/mdp/_lookahead.rs) and the [compiled afterstates](../../src/rl/planning/finite.rs). A sweep first chooses action probabilities using the per-action scores. It then evaluates a mixed decision from the underlying edges and charges its policy cost once. A consumer that retains only the rounded scores loses the information needed for this last step.

A large cancellation can erase the value of a branch between levels. Suppose the first action pays either $2^{55}$ or 2 with equal probability. The second pays $-2^{54}$. The first mean rounds from $2^{54}+1$ to $2^{54}$. A uniform choice between the two actions should return **0.5**. When rounding could change the sign, the evaluator adds the binary products of both probabilities, rewards and discounted continuations before rounding the sum. The [tests](../../src/rl/mdp/_policy/_joint_tests.rs) also cover two probabilities of `1e-200` and a reward of `1e300`. The contribution is close to `1e-100` even though the joint probability rounds to zero.

When all actions lead to the same successor at the same discount, the [compiled policy](../../src/rl/mdp/_policy/_common.rs) can use one `Backup`. It verifies exact unit mass and an exactly representable mean reward. Each sweep checks the two extreme rewards against the continuation before using the fused backup. Individual values still round at each depth. [`Backup::apply`](../../src/utility.rs) uses one rounding per player for the reward and discounted successor. Tree backup, single action evaluation, and the shared successor path all use this rule. For example, with `e = f64::EPSILON` the return `-1 + (1-e)(1+e)` equals `-e²`. Rounding the product first gives zero and can [reverse a decision](../../src/rl/mdp/_policy/_joint_tests.rs) against a loss of `e²/2`. The same distinction matters at the overflow boundary. A finite mean cannot certify every branch.

### Explain a Policy Change

Freeze the actions recommended at two search budgets. [`mdp.compare_policies(&old, &new, gamma, steps)?`](../../src/rl/mdp/_policy/_comparison.rs) explains the change in expected return from `mdp.start()`. Use `compare_mixtures` for independent draws from a distribution at each visit. The sign is always new minus old. To change dynamics while keeping the policy fixed, use `mdp.compare_dynamics(&other, &policy, gamma, steps)?`. Subtract two such reports to locate errors in the predicted gain from changing policy. Inspect `residual()` before interpreting a small effect.

At time `t` let `h = H - t`. Let `D_t(s)` be the probability of reaching a live decision at `s` under the new policy, weighted on each path by the product of all preceding discounts. A discount includes both gamma and the task discount. Let `V_h` denote the old policy's value with `h` steps left. The expected contribution at that time and state is

```text
D_t(s) * (sum_a new(a | s) * Q_h(s, a) - V_h(s))
Q_h(s, a) = E[reward + gamma * task_discount * V_(h-1)(next) | s, a]
```

The next value term cancels the subtracted value at the following time. The last continuation is zero. Summing leaves the new policy's rewards minus the old start value. This is the finite-horizon version of the [performance identity in equations 1 and 2 of Trust Region Policy Optimization](https://proceedings.mlr.press/v37/schulman15.pdf#page=2). Their discounted state frequencies extend indefinitely. Here a cycle may visit the same state at several remaining depths with different advantages.

Each result row sums the contributions over time. Swapping the policies changes both the distribution of visits and the continuation. Restoring one old action for the whole episode can also change visits to other states. Measure that intervention separately, as in the [budget comparison](../performance/budget/chance.md#trace-a-loss-back-to-a-decision). The implementation [checkpoints forward distributions](../../src/rl/mdp/_policy/_comparison/_distribution.rs) in blocks of up to the square root of the horizon. It regenerates each block while backing up the old policy. Repeated visits share work only once their distribution repeats exactly and the old values have stabilized. The local advantage retains a rounding correction, so it can reveal a change hidden by the two rounded start values. A zero residual alone gives no bound on their accuracy. The [tests](../../src/rl/mdp/_policy/_comparison/_tests.rs) enumerate individual interventions on complete small trees with unequal task discounts.

For a distribution of evaluation starts, use `compare_policies_from(&starts, &old, &new, gamma, steps)` or `compare_mixtures_from`. Supply one probability per state. The initial state is drawn once. Starting on a terminal contributes zero return and no visits. The [forward pass](../../src/rl/mdp/_policy/_comparison/_distribution.rs) combines all starts before propagating the candidate's discounted visits. The [partial tree comparison](../performance/budget/chance.md#when-preserving-predictions-hurts) uses uniform starts for the policy returns and their attribution.

### Keep Track of Time Remaining

[`mdp.lookahead(gamma, steps, rule, leaf)`](../../src/rl/mdp/_lookahead.rs) evaluates a complete finite tree by merging identical states with equal remaining time. A chance distribution consumes the same environment step as its action. At each decision it backs up all legal returns and applies the rule. The result is a `ValuePolicy`. Inspect `source.at(state)` for action values and `source.continuation()` for the continuation used by the first step. `Visits` counts each action once and thus gives a uniform policy.

Calling the same policy at every step resets its planning horizon. For a fixed deadline, use `mdp.countdown(...)` and pop one layer per real step. A test gives a two-step policy a choice between an immediate payoff and waiting for a later one. The exact two-step value is 2. Resetting the horizon makes the agent wait for a third step and receive zero. A countdown collects 2. A [continuous example](../performance/budget/continuous.md#attribute-each-lost-point) exposes the related effect of assuming a different continuation when evaluating a first move.

### Retain Moves from Several Searches

[`mdp.policy_union(&[small, large])?`](../../src/rl/mdp/_policy/_union.rs) keeps each proposed action in its original slot and shares the outcome table. Supply a complete deterministic policy per search. An unavailable slot remains unavailable. The restricted model can drive simulation, `FiniteModel`, or the same full tree backups. Use its legal action lists for observations.

Use [`mdp.policy_menu(&[p, q])?`](../../src/rl/mdp/_policy/_model.rs) to choose a policy for one real transition. Each slot preserves its own distribution. The next state can choose again, using the continuation selected for the remaining horizon. With one policy this reduces to `policy_model`. Repeating a slot leaves the exact maximum unchanged, but can change how search divides a finite visit budget. To [test a plan on a second model](../performance/budget/policy-menu/README.md), apply [`backup_mixture`](../../src/rl/mdp/_policy.rs) from the last layer back to the first.

To choose individual actions, `mixture_union` keeps every slot with positive probability in any input row. Maximizing over these slots bounds each weighted average from above. With a known finite model, run `countdown(gamma, steps, Rule::GREEDY, None)` on this union. From every state its expected return is at least as high as that of any input policy, up to rounding. All have zero continuation at depth zero. At the next depth the union can take each proposal's action. Each successor value already meets the bound by induction, and every transition weight and discount is nonnegative. Taking the maximum preserves the bound. The [tests](../../src/rl/mdp/_policy/_union/_tests.rs) check all remaining depths on a cyclic task.

This construction optimizes over the retained moves at each depth. [Chang's policy switching](https://arxiv.org/pdf/2112.02177#page=4) instead chooses the action of the policy with the highest value in that state for a discounted continuing problem. For the finite guarantee, consume the countdown layers in reverse order. Reusing the first layer, approximating the restricted tree with MCTS, or deploying under different dynamics needs separate evaluation.

### Iterate the Same Tree

`model.iterate(gamma, tolerance, limit, rule)?` starts with zero continuation. In each sweep it integrates every outcome of a legal action, then combines the actions by the same root rule. A discounted cycle can reuse the current state vector. The greedy path keeps a running maximum. Other rules reuse one score and probability buffer across states. The returned `policy.source.continuation()` holds the values after `sweeps` accepted updates. The policy applies one more layer to make a decision, just like `lookahead` with `sweeps + 1` steps. The largest absolute change in this last layer is `residual`.

A low residual matters. In the [two-state test](../../src/rl/mdp/_lookahead/_tests/_iteration.rs) switching pays 2 and staying pays 0, with an extra 0.1 on either action from state zero. At discount 0.95 the greedy values converge. The expectation under `Boltzmann(1.)` still changes by more than 0.1 after 1,024 sweeps. For two scores with gap `x` the softmax expectation above the lower score is `x / (1 + exp(-x))`. Around a gap of two its slope exceeds one. In this cycle a larger value for one state increases the preference for switching from the other. The difference changes sign and grows. A softmax expectation and a log-sum-exp backup have different fixed-point properties.

### Stabilize the Value Backup

The [same two-state test](../../src/rl/mdp/_lookahead/_tests/_iteration.rs) also evaluates a KL-regularized tree. Use `PriorUpdate::new(1.).with_value(PriorValue::Soft)` as the rule in `Mdp::iterate`. With an equal prior it gives the same action probabilities as `Boltzmann(1.)` at fixed Q. It charges the actor for changing the policy. Both the uncapped version and a KL cap of 0.05 using natural logarithms reach a residual of at most `1e-10` in fewer than 512 sweeps.

For a fixed reference distribution `b` on legal moves and positive inverse temperature `β`, the scalar backup is

```text
V(Q) = max over p of [sum p(a) Q(a) − KL(p || b) / β]
```

Actions of zero prior stay excluded. A fixed cap further restricts the maximization to `KL(p || b) ≤ cap`. The solver [reduces the tilt](../../src/root/_prior/limit.rs) until the policy is feasible. The price still uses the original `β`. With zero cap or zero inverse temperature this implementation evaluates the original prior. With no cap the optimum value is `log(sum b(a) exp(β Q(a))) / β`. With a uniform prior this is the [`mellowmax` operator](https://proceedings.mlr.press/v70/asadi17a.html).

If all scores move by at most `d`, every feasible objective moves by at most `d` and so does their maximum. The scalar Bellman update with discount `γ < 1` thus contracts by at most `γ`. In exact arithmetic `residual / (1 − γ)` bounds the maximum continuation error. See [Geist et al.](https://proceedings.mlr.press/v97/geist19a.html) on regularized Markov decision processes. The argument assumes fixed priors, legal actions, model, and rewards. Growing a sampled tree changes the available evidence. See [the controlled reversal](../performance/budget/critical.md#find-the-depth-that-reverses-the-choice).

The [discounted cycle example](details/planning-examples.md#solve-a-cycle-with-a-fixed-prior) constructs a policy that supports exact planning, direct play, and leaf evaluation. A three-to-one prior favoring the lower reward gives equal action probabilities after the update.

`ValuePolicy::new(source, rule)` takes scores from a table, a network, or a one-step model. With `with_critic` only the expected payoffs come from the second scorer. The [selector](../../src/rl/control/_values/_double.rs) still determines the probabilities and the KL price, even with a constant critic. Logged Q is the critic score before the current decision's cost. Reuse either policy as a [leaf evaluator](../../src/rl/planning/_scored.rs). For zero-sum play, `PriorValue::Transfer` credits the other player with the cost to preserve the total. General-sum and adversarial trees need separate convergence arguments.

A [finite-model test](../../src/rl/planning/finite/_tests.rs) expands two real decisions from each of two states, including self-loops. Every decision has two actions, each followed by two possible outcomes. Four edges to the horizon give 31 nodes per root. [Recomputing the same tree](planning.md#evaluate-the-same-tree-again) recovers both action values and the root expectation of `Mdp::lookahead` within `1e-12` for greedy, epsilon-greedy, Boltzmann, and elite rules. This equality needs all positive-probability outcomes. A visit rule also needs matching counts.

### Share a Tree Policy across Backends

The [`TreeSearch` interface](../../src/rl/planning/_tree.rs) separates how a planner builds a tree from how it reads one. The search budget, priors, root noise, and allocation rule determine the visited support. `TreePolicy::new(interior, root)` specifies how to back up that support. Changing this pair on a frozen tree needs no new model calls.

Use the [same policy on a CPU or CUDA batch](profiles.md). A [profile](profiles.md#give-other-players-a-different-rule) lets the root player improve later decisions while leaving the opponents' reply distributions fixed on the observed tree.

## Use Lambda Returns in a Tree

On a recorded trajectory, [`lambda_returns`](../../src/rl/returns.rs) mixes the prediction at the next decision with the return farther along the path. For a search the latter is unknown when the edge is created. [`LambdaModel`](../../src/rl/planning/_lambda.rs) folds the known part into the reward and scales the discount once.

```text
r' = r + d (1 - lambda) V(next)
d' = d lambda
r' + d' G = r + d ((1 - lambda) V(next) + lambda G)
```

Applying this identity at every decision yields the same forward-view return on that path. It holds coordinate by coordinate for several players. Subtract the initial baseline to get the corresponding [generalized advantage](https://arxiv.org/abs/1506.02438) when the baselines, actions, and final bootstrap agree. The [prefix test](../../src/rl/planning/_lambda/_tests.rs) checks that the mean of these targets matches a tree edge after one, two, and more visits, including repeated visits to the end.

- Use `Planner::new(LambdaModel::new(model, 0.5)?, visits)` for recurrent search, or set `trace_decay: 0.5` in the device configuration. The Python equivalent is `search(roots, budget=32, trace_decay=0.5)`. One is the default.
- A terminal keeps its final payoff. An intermediate chance node leaves the arriving edge alone. The factor applies on reaching the next decision, so a stochastic step does not consume two factors. The horizon still counts all model edges. A search that stops at a chance node uses its afterstate prediction.
- At the first visit, `G = V(next)`, so the target cannot change except for rounding. At lambda zero the Q of a deterministic action stays at its first return. Full search can still spend visits below it, revise a chance distribution's estimate, or update the noise scale elsewhere. Use `OneStep` to skip all that work when the desired answer is the greedy first backup.
- A search selects its own paths. Its final Q can average several prefixes. A PPO batch depends on the actions and probabilities from the actual policy. Equality of the path calculations leaves these sampling requirements in place.

For a fixed tree, use `TreePolicy::new(Rule::Visits, Rule::Argmax).with_trace_decay(0.5)` or `trees.targets(interior={"use_visits": True, "trace_decay": 0.5}, root={"argmax": True})`. Each expanded decision mixes the frozen prediction with the selected child values. A chain uses its deepest available prefix, whereas the online mean can include several shorter prefixes. The policy and selected root action may change. Model calls, allocation, and visit counts stay fixed.

If search transformed an edge with weight `s` and this read uses `w`, substitution gives `r + d ((1 - s w) V + s w G)` on that edge. Leave `s = 1` to compare a range of trace lengths on the same evidence. Setting `w = 1` cannot recover information lost to `s = 0`. The [cross-check](../../src/rl/planning/_lambda/_tests.rs) compares both weights with a direct trajectory return. The [device tests](../../crates/device/tests/forest/completion.rs) also cover changing players and chance outcomes.

[Temporal-difference tree search](https://repository.essex.ac.uk/21129/1/live-5507-10333-jair.pdf) also studies bootstrapping in MCTS. This implementation uses fixed predictions and the existing tree backup. It does not update a table of action values during the simulation. The [CartPole results](../performance/budget.md#vary-the-weight-on-deeper-returns) show why the choice of bootstrap matters.

## Change the Baseline

[Potential-based shaping](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf) assigns a fixed value `p` to each state. Use the same player coordinates and the full discount `d` on each edge. The following equation applies to a real transition, a prediction in a tree, or a path already composed with `then`.

```text
r' = r + d p(child) - p(parent)
V'(child) = V(child) - p(child)
r' + d V'(child) = r + d V(child) - p(parent)
```

Intermediate potentials cancel along any path. For fixed paths from the same decision, all backed-up Q values move by the same amount before rounding. A greedy ranking or a softmax over those values stays the same. Tree allocation can still depend on absolute thresholds, numerical ties, or other features of the scores. Fit a new network to the shifted targets and the ranking can also change.

Call `edge.td_error(parent, child)` for the first line alone. Both this error and `edge.shaped(parent, child).reward` use the [same backup](../../src/utility.rs), including the low bits lost when subtracting a large baseline. This is also the error used to [explain a search](../../src/search/_outcome/_breakdown.rs) and to compute [advantages](../../src/rl/returns/_vtrace.rs). The discount on the edge already includes gamma.

- Apply `step.backup(gamma).shaped(parent, child)` to one transition. For real steps use [`env.shape_reward(gamma, potential)?`](../../src/rl/wrappers.rs). On a continuing step of zero discount the next state still gets its own baseline. An actual terminal needs no estimate. At a time limit, subtract the final observation's potential from the bootstrap. Evaluate the original reward separately.
- Wrap a recurrent model in [`PotentialModel::new(model, potential)`](../../src/rl/planning/_potential.rs). The function takes a handle. Give each handle a consistent potential while it is live, including chance afterstates. Terminals without a handle keep their final payoff. Use `potential` on every predicted value as well as every simulated reward by applying this wrapper once.
- For a [finite table on CPU or CUDA](device.md#search-a-table), call `with_potential` after preparing the predictions. It applies the same calculation once per stored edge and player.
- Setting `p` to the frozen baseline makes the shaped reward the temporal difference error. Combined with [lambda backups](#use-lambda-returns-in-a-tree) on the same recorded path this gives the [generalized advantage](https://arxiv.org/abs/1506.02438). The [composition tests](../../src/rl/planning/_potential/_tests.rs) also check that shifting before and after the lambda transformation gives the same backup.

For recorded actions [`reanalyze_advantages`](planning.md#evaluate-recorded-actions) returns both the complete target and the target relative to the teacher's value. The [integration test](../../crates/device/tests/planning.rs) shifts both the recorded rewards and the simulated predictions. It checks that the target moves by the starting potential and the advantage stays the same across time limits and terminations. This identity also covers the corrections below. Replace `V`, `Q`, and `G` at the following decision by their values minus its potential. The difference `G - Q` is unchanged and the remaining shift cancels with the added reward. See [the braking experiment](../performance/learning.md#offline-return-targets) for what survives fitting.

[`gae`](../../src/rl/returns.rs) accepts scalar or vector rewards. To obtain an advantage, evaluate a path with reward `delta = r + d * V_next - V` and discount `d * lambda`. For V-trace multiply both by the clipped current ratio using [`VTrace::advantage_edge`](../../src/rl/returns/_vtrace.rs). At a time limit retain the final prediction inside `delta` and cut the correction. Each player keeps their own coordinates.

The [streaming fold](../../src/rl/returns.rs) retains a [rounding correction](../../src/utility/_continuation.rs) for the next backup in each player coordinate. Start a custom path with `Continuation::new(leaf)` and call `prepend(edge)` in reverse order. Reading `value()` at a node keeps the correction for its parent. The same operation backs up [rollout plans](../../src/rl/planning/proposals/_rollout.rs) and [weighted trajectories](../../src/rl/returns/_total.rs). It rounds the target and the advantage independently. Even correctly rounded values of both can hide a small payoff. For rewards `[-2^54, 2^54, 1]` and baselines `[0, -2^54, 0]` at unit discounts and lambda, the second target and advantage round to `2^54` and `2^55`. Keeping the remaining unit recovers the correct first target and advantage of one. A boundary clears the continuation. The [batch interface](device.md#keep-small-rewards-on-long-paths) makes this extra work optional.

When rewards arrive in forward order, start with [`Prefix::new()`](../../src/utility/_continuation.rs) and append each edge. Call `prefix.join(suffix)` to include a `Continuation` from a reverse pass. Reading the rounded edge first can lose the correction. The prefix rescales very small positive discount products in [one word](../../src/utility/_continuation/_discount.rs). For two zero rewards with discounts `2^-600` and a final payoff of `2^1000`, `prefix.apply(payoff)` gives `2^-200` even though `prefix.edge().discount` rounds to zero. An actual zero discount closes the path. [Sampled search](../../src/sampled/_session/_returns.rs) carries the correction across the tree and rollout boundary. Repeated actions, forced game moves and episode totals use the forward form. Evaluation totals remain undiscounted.

## Correct a Sampled Branch

A [frozen action estimate](../../src/utility.rs) holds `value`, `q`, and `probability`. Write the target policy as `pi` and its value as `V = sum(pi * Q)`. The estimate describes one recorded action `a` under this policy. Get it in several ways.

- For a Q table call `table.action_estimate(obs, &action, policy)?`. For a dense vector call `epsilon_greedy.action_estimate(&values, slot)?`. Tied maxima split the greedy probability.
- For a game or model decision call `search.outcome().action_estimate(action)`. It uses the improved policy, including the same completed Q for a missing visit that contributes to its value. The probability of sampling that policy can differ from the probability of playing the recommendation.
- For a device batch call `columns.action_estimate(row, slot, player)` or `outcome.action_estimate(slot, player)` for one player. Retain the same player coordinate along a trajectory. Slots outside the legal mask have zero weight.

For the action at the **next** decision, attach `estimate.tree_backup()` or `estimate.retrace(behavior_probability)`. Use the stored collection probability in the latter. In both cases the transformed edge has the same form as a search backup.

```text
Tree Backup    c = lambda * pi(a)
Retrace        c = lambda * min(1, pi(a) / behavior(a))
r' = r + d * (V - c * Q(a))
d' = d * c
r' + d' * G = r + d * (V + c * (G - Q(a)))
```

At lambda one Tree Backup leaves every sibling at its frozen estimate, replacing the selected branch's Q by the sampled return. A deterministic target gives full weight to its own choice and cuts the path on a different action. Retrace can give a sampled action more weight than its target probability. It has the same affine calculation but the coefficients need not form a probability tree. Both rules are described by [Munos et al.](https://proceedings.neurips.cc/paper/6538-safe-and-efficient-off-policy-reinforcement-learning.pdf).

[`Trace::advantage_edge`](../../src/rl/returns/_off_policy.rs) expresses the same update relative to the starting value `B`. It takes `G - V` at the successor. Its discount is still `d * c` and its reward is `r + d * V - B + d * c * (V - Q)`. For the absolute branch [`Backup::then_target`](../../src/utility.rs) can combine the discount with the correction even if `V - c * Q` alone would overflow.

Use [`reanalyze_returns`](planning.md#evaluate-recorded-actions) with a table, a Burn Q network, a one-step predictor, or a planner to compute both estimates and returns from recorded actions. [`Dqn::update_returns`](learning.md#neural-networks) fits those targets without another Bellman backup.

Use [`off_policy_returns`](../../src/rl/returns/_off_policy.rs) on one chronological stream. The implementation looks up the following row for each entering edge. On truncation or a window boundary only the final observation supplies the bootstrap. A zero discount or a terminal ignores both callbacks. See [the comparison with RLax](../performance/returns.md) for packed batches and parallel scans.

## Correct the Current Decision

[V-trace](https://proceedings.mlr.press/v80/espeholt18a.html) builds **state** targets. Use the current recorded action, including on the last step. With both clipping thresholds set to one, attach the following edge to a decision. Here `mu` is the behavior probability, `pi` is the target probability, and `d` includes gamma.

```text
rho = min(1, pi(a) / mu(a))
r'  = (1 - rho) * V + rho * r
d'  = rho * d
G   = r' + d' * ((1 - lambda) * V_next + lambda * G_next)
```

This is a chance choice between stopping at the current prediction and taking the sampled branch. At a live cutoff use the final observation for the entire continuation. At a terminal `d` is zero and `rho` still applies to the reward. Matching policies give the ordinary lambda return and `G - V` gives the generalized advantage.

Use [`estimate.vtrace(mu).edge(step)`](../../src/rl/returns/_vtrace.rs) for one edge or `reanalyze_vtrace` for a recorded trajectory. It accepts the same `ActionEvaluator` as Retrace, or a `PolicyEvaluator` that only supplies the baseline and action probability. A bootstrapped boundary gets a separate query only if the effective continuation has positive weight. Keep the probabilities of the actions actually taken in replay. The [batch implementation](device.md#compute-state-targets) supports CPU and CUDA.

### Keep the Regularization Cost with the State

For a regularized value let `k` be the actor's chosen KL penalty divided by beta. The prior uses the visited support and the denominator uses the original beta even when a cap changes the tilt. A zero beta or zero cap costs nothing. For `Transfer` the other player's `k` has the opposite sign. Use `V = sum(pi * Q) - k` and `r' = (1 - rho) * V + rho * (r - k)`. Subtracting `k` from the whole edge charges the stopped fraction twice. At a bootstrap the continuation already includes its own charge. In Tree Backup and Retrace the initial action Q starts with the original reward and the next V includes the next charge.

The [state estimator](../../src/rl/returns/_vtrace.rs) requests charges from the evaluator. Send raw rewards to `reanalyze_vtrace`, `VTrace::edge_with_cost` and `advantage_edge_with_cost`. For a custom evaluator implement `evaluate_action_costs` or `evaluate_policy_costs` and collect `(estimate, PolicyCost)` into `PolicyBatch`. The default is zero. For replay use `FrozenActions::from_visited_prior`, `FrozenPolicy::with_costs` or `forest.prior_decisions` on CPU or CUDA. Use `read_decisions` to move a CUDA state snapshot to CPU. `DecisionBatch::freeze` keeps its charges for typed queries.

Cost queries report the same state charge even when no action is requested. For a bootstrap the state value suffices. For an [externally chosen action](../performance/validation.md#replay-the-actions-that-reached-the-environment) the state charge still belongs to the sampled reward.

Plain `VectorTargets` and `TrainingTargets` carry probabilities and values alone. They cannot recover the selector's charge, especially with a different critic. Use them for supervised labels. A fresh scalar `DecisionBatch::with_critic` evaluates the ordinary expectation in that critic's coordinate. The [replay check](../../crates/device/tests/forest/prior/charged.rs) compares both objectives with explicit clipped sums, time limits, terminal rewards, and repeated roots.

Clipping can change the expected target even with exact Q. For a single decision followed by a terminal the expectation is `V + sum_a min(pi(a), mu(a)) * (Q(a) - V)`. In [`return_targets`](../../examples/return_targets.rs) the search policy has start value 2.669762. Its clipped target averages 2.613700, the same as the explicitly weighted tree. Using the unclipped policy value as the oracle would fail this check.

The same expression gives a useful fixed point check. In a discounted tabular model with fixed policies and positive overlap at each state, setting the expected correction to zero gives a Bellman equation for the policy proportional to `min(pi(a), mu(a))`. This is the [IMPALA policy at clipping threshold one](https://proceedings.mlr.press/v80/espeholt18a/espeholt18a.pdf#page=3). [`TrainingTargets::normalized_overlap`](../../src/root.rs) returns the common mass and the corresponding distribution in slot order. In the same example the mass is 0.830238 at the second state. Starting from zero, 48 exact critic updates give 2.602237 at the start, matching the full tree under this distribution. The policy value, one update, and the fixed point are three different quantities. With disjoint support the observation cannot update the critic, so there is no overlap policy to evaluate. Use one probability per recorded action for [all payoff coordinates](planning.md#replay-multiple-players).

Use `ValuePolicy::targets_with_costs` to get the complete distributions and their charges together. On a finite task, `policy_model_with_costs` draws the policy and the transition as one chance outcome. `vtrace_model_with_costs` keeps the behavior draws and includes the charge inside the clipped correction. Give both methods the original task and a zero charge at terminal states. The [cyclic example](../../src/rl/mdp/_policy/_model/_tests.rs) checks the regularized Bellman fixed point for capped and uncapped policies, and the one-step correction under a different behavior policy.

### Evaluate Corrections as Chance Nodes

On a known finite model, each [correction tree](../../src/rl/mdp/_policy/_model.rs) draws an action from the behavior policy and an outcome from the environment. Freeze the policy probabilities, state values `V` and action estimates `Q`. Let `d` include gamma and the task discount. Set `d` to zero on termination. With zero correction at depth zero, each tree evaluates the following recurrence.

```text
C_h(s) = E[ w * (r + d * V(next) - B + d * lambda * C_(h-1)(next)) ]
```

| Model | Weight | Baseline | Read the Result |
|---|---|---|---|
| `tree_backup_model` | `pi(a)` | `Q(s,a)` | At the next decision |
| `retrace_model` | `min(1, pi(a) / mu(a))` | `Q(s,a)` | At the next decision |
| `vtrace_model` | `min(1, pi(a) / mu(a))` | `V(s)` | At the current decision |

The reward on a transformed edge is `w * (r + d * V(next) - B)`. Its discount is `w * d`. Use **lambda** as the learner discount on this model. A window boundary still includes the final live successor's value. A behavior draw with zero target probability contributes zero. Keep its probability in the expectation.

For a state target over `h` transitions read `V + C_h`. For an action target take the first action in the original model, with continuation `V + lambda * C_(h-1)`. This leaves the first action unweighted, even if the behavior policy would never choose it. With `Q(s,a) = V(s)` the Retrace and V-trace trees have identical edges. The starting position of the correction still differs.

[`return_targets`](../../examples/return_targets.rs) checks each result by averaging all behavior paths, evaluating the complete model, and [backing up the visited MCTS tree](planning.md#evaluate-the-same-tree-again). Set `planner.config.search_single_action = true` to spend the budget at the [forced root](planning.md#value-targets-at-forced-moves). With 128 visits the example covers its small tree. A rare outcome can remain unseen in a larger problem. The search then normalizes over the outcomes it visited. The [cyclic tests](../../src/rl/mdp/_policy/_model/_tests.rs) compare complete expectations with every sampled path through five transitions.

## Control the Prior and Measure the Work

Use [`Guided`](../../src/rl/planning/_guided.rs) with `Boltzmann` to turn frozen Q or policy logits into a prior. Apply it at the root, in the interior, or at both. Use `with_interior_rule` to soften the same scores during simulation while keeping a stronger preference at the real decision. The model still determines rewards, successor values, legal actions, and chance probabilities. Put `Measured` around the model to count initial and recurrent rows and calls separately. At depth one, once every action has a cached value, further visits need no recurrent calls.

With [`Scored`](planning.md#use-a-learned-score-at-each-decision) and `ScoreUse::Both` a single application of the rule also returns the continuation `V = sum(pi * Q)`. Suppose a deterministic step pays 1, discounts by 0.5, and reaches two actions with scores 0 and 6. A greedy read gives the parent `1 + 0.5 * 6 = 4`. Giving each action one visit gives `1 + 0.5 * 3 = 2.5`. This is an exact one-step backup under each policy. Further simulations change Q as well as the policy. Chance and terminal predictions pass through unchanged. Recompute any stored chance expectation in the model if its continuation policy changes.

A zero weight can keep an action out of the search. The [actor test](../../crates/burn/src/ppo/_categorical_tests/leaves.rs) offers actions 2 and 1 with prior probabilities 0.75 and 0.25. One step gives `0.5 + 0.25 * 2 = 1` for action 2 and `3 + 0.25 * 4 = 4` for action 1. Sequential halving with zero noise and 64 visits selects action 1. A greedy actor supplies weights 1 and 0. The second action is then absent from the candidates, and the tree selects action 2. Increasing the visit count cannot repair the missing candidate.

Under the default standardized transform, two equally visited root actions compete on `log(prior) + sqrt(max_visits) * Q / sigma` when noise is zero. With fixed Q and a fixed positive noise estimate, multiplying the visits by four doubles the weight on Q. Halving the softmax temperature of the root logits doubles the other term up to an additive constant. This preserves the winner when the scores are distinct and rounding is negligible. The target probabilities can change. The [calibration experiment](../performance/latent.md#why-the-same-two-predictions-can-reverse-a-decision) tests the conditions and shows what happens when search can go deeper.

### Use the Prior after Search

For a fixed tree, `outcome.tree_targets(TreeReadout::prior(interior, beta))?` first computes a Q vector per visited, available root action. The [root rule](../../src/root/_prior.rs) then weights these actions using the mover's component.

```text
pi(a) = p(a) exp(beta Q(a)) / sum_b p(b) exp(beta Q(b))
V_i   = sum_a pi(a) Q_i(a)
```

This is the policy that maximizes expected Q subject to a [relative entropy penalty](https://arxiv.org/abs/1806.06920) of `KL(pi || p) / beta` for positive beta. The default `PriorValue::Expected` excludes the penalty. Choose `Soft` to charge the actor or `Transfer` to also credit the other player in a two-player game. Beta uses the original units of the backed-up scores. Doubling every Q and halving beta preserves the policy. Equal positive priors give `Rule::Boltzmann(1. / beta)`. At zero, condition the prior on the visited support. Zero priors stay zero. If a root mask removes all positive priors the search uses uniform weights on the surviving actions. The standalone `root::prior_targets` requires at least one positive weight.

To score a student against a teacher, [`root::policy_loss(target, prediction)`](../../src/root/_loss.rs) reports target entropy, cross entropy and `KL(target || prediction)` using natural logarithms. Both arguments accept counts or nonnegative policy weights. Use the same support and slot order, summing duplicate proposals first if the unit is a physical action. A missed positive target has infinite loss. On a solved position with `k` optimal moves, a uniform target has entropy `ln(k)`. Subtracting that irreducible term isolates the policy error. The direction differs from the penalty against the old prior during improvement.

[`TreeReadout::prior`](../../src/root/_tree.rs) accepts either a number or a [`PriorUpdate`](../../src/root/_prior/limit.rs). Pass the same readout to `Outcome::tree_targets`, `Outcome::tree_estimate`, or `Planner::with_tree_policy`. The model planner also uses it for reanalysis and action probabilities. The [batched planners](#share-a-tree-policy-across-backends) also accept `.with_prior(update)` on the resulting tree planner. This keeps its interior backup and uses the original masked search prior at the root.

```rust
use arbolearn::root::{PriorUpdate, TreePolicy, TreeReadout};

let update = PriorUpdate::new(10.).with_max_kl(0.05);
let rule = TreeReadout::prior(TreePolicy::PREDICTED.interior, update);
```

For `PriorUpdate::new(beta)` the optional constraint is `KL(pi || p) <= limit` with `p` normalized on the same visited support. This direction corresponds to exponential weighting as in the [nonparametric MPO E-step](https://arxiv.org/abs/1806.06920). Here the constraint applies independently at each decision where the update runs. The derivative of this divergence with respect to beta is `beta * Var_pi(Q)`.

`PriorUpdate::reverse_kl(beta)` uses `KL(p || pi)`, as in the [regularized interpretation of PUCT](https://proceedings.mlr.press/v119/grill20a.html). On positive prior support `pi(a) = p(a) / (z + beta * (max Q - Q(a)))`. It retains more mass on very poor actions as beta grows. For scores 0 and 1, equal priors and beta 1, the probability of action 1 is `sqrt(0.5)`. Exponential weights give `1 / (1 + exp(-1))`. [Regularized allocation](details/water-filling.md) uses the same reciprocal solver with completed scores rescaled to unit range and a visit-dependent beta. Both return the same probabilities for identical scores, support, and beta. Integer visit counts can still differ.

Both the constraint and the charge follow the selected direction. To see monotonicity, write the optimum at each of two positive coefficients as maximizing `beta * E[Q] - KL`. Adding the two optimality inequalities shows that expected Q cannot decrease. Optimality at the lower coefficient then shows that KL cannot decrease either. If the fixed-temperature update exceeds the limit, bisect the scale and retain the feasible endpoint. [Tests](../../src/root/_prior/limit.rs) check both the binary optimum and weights too small to normalize directly. A zero limit leaves the conditional prior unchanged. Even a small shift in the distribution can flip its mode. [Constrained updates can still incur regret](https://arxiv.org/abs/2102.06234).

Use `outcome.revalue_with_priors(TreePolicy::PREDICTED.interior, &mut weights)?` to compare several temperatures on the same branches. A different interior rule such as `TreeRule::from(Rule::Visits).with_trace_decay(0.5)` needs a new backup on the same tree. Neither operation evaluates a leaf or changes the visit counts. The [Othello experiment](../performance/training.md) measures where retaining the prior helps and where the original recommendation is stronger.

### Apply the Update Below the Root

`BranchRule` gives each decision a choice of an ordinary `Rule` or a `PriorUpdate`. The actor's Q values determine one policy for all the payoff coordinates. Use the same update throughout a tree or choose the root policy separately.

```rust
use arbolearn::root::{PriorUpdate, Rule, TreePolicy, TreeReadout, TreeRule};

let update = PriorUpdate::new(1.).with_max_kl(0.05);
let every_decision = TreeReadout::regularized(update);
let interior = TreeRule::from(update).with_trace_decay(0.4);
let play = TreePolicy::new(interior, Rule::Argmax);
```

A batched `TreePlanner` can switch both rules with `planner.with_tree_policy(every_decision)`. It keeps the existing allocation settings and play mode. Each interior decision starts from its own model prior conditioned on the visited moves. An empty frontier retains its prediction. A nonempty set of visited moves with zero total prior produces an error. Chance nodes retain their outcome probabilities. The local constraint gives no bound on the divergence of entire trajectories. In a [controlled reversal](../performance/budget/critical.md#find-the-depth-that-reverses-the-choice), the difference between a limited policy update and a shorter backup changes all 1,000 decisions.

### Use the Same Prior on a Batch

For online play a [tree planner](../../crates/device/src/planner/tree.rs) saves the initial prior only when requested. Masking the last positive weight produces the same uniform fallback over legal slots as in search. Noise and simulation counts still affect which actions get visits. The update uses the unperturbed weights on those visits. Use `Play::Improved` to sample the update, `Play::Mode` for its mode or `Play::Recommended` for the original recommendation.

A retained forest accepts a different reference distribution on each call. Align the row-major input with the original action slots, including gaps. The [CPU](../../crates/device/src/forest/prior.rs) and [CUDA](../../crates/device/src/cuda/targets/search/project.rs) backends implement the same three operations.

| Desired Result | CPU Method | CUDA Method |
| --- | --- | --- |
| Change the policy with the original Q | `columns.prior_targets(&actors, &priors, update, workers)` | Use the host columns after download |
| Revalue the subtrees and then update | `forest.prior_targets(interior, &priors, update, workers)` | Omit `workers`. Use `prior_decisions` to keep labels on device |
| One recorded action per root | `forest.prior_estimates::<U>(interior, &priors, update, &slots, workers)` | Omit `workers` |

A [single reverse pass](../../crates/device/src/kernel/revalue/prior.rs) can answer the action queries without creating a whole matrix of labels. A recorded action with zero prior and a visit still has a Q. An unvisited action has no Q and produces a row error. Supply `None` to bootstrap just the expected return. [Tests](../../crates/device/tests/forest/prior.rs) cover reordered masks, different actors in one batch, zero mass, a tiny positive KL limit, and priors spanning the finite range of a double.

## Where the Results Can Differ

- At a chance node, `OneStep` reads the predicted afterstate value. `FiniteModel` can compute it exactly from the distribution and the frozen values. An arbitrary learned model might estimate it poorly. A later visit can replace some of that estimate with sampled evidence.
- Equal positive root visit counts, uniform priors, zero noise, fixed scores, and an order-preserving transform give a greedy choice up to ties and rounding. With two legal actions and two visits, halving visits both once. Uneven visits, elimination, priors, or deeper updates can change a recommendation. The policy target and the root mean need not match the greedy action and its score.
- A real environment may have private state, irreversible actions, or no way to simulate an alternative. A replay entry identifies the outcome of the action actually taken. A search can replace a label on that observation. It cannot supply a second real outcome.
- Replay sampling, fitting a model, gradient descent, and the on-policy objective of PPO have separate contracts. An agent can use them without allocating a tree. Compile with just `rl` for these interactions. Add `search` to use the adapters.

See [how to diagnose a drop with more visits](../performance/budget.md#diagnose-a-reversal) in control, stochastic tasks, and games. The [planner guide](planning.md) shows how to use each source of information in a training loop.

A training order can reuse the same [allocation rule](allocation.md) as search. For example, map each outcome class to a chance branch with prior equal to its empirical frequency. Allocate a packet of batch slots by cumulative deficit and draw unused rows within each class. Shuffling alone cannot restore an outcome that was excluded before training. [Keep the value pool independent](learning.md#keep-value-samples-when-the-policy-is-uninformative) when policy labels require a stricter filter.

## Design References

| Library | Relevant Interface | Choice Here |
|---|---|---|
| [MCTS.jl](https://juliapomdp.github.io/MCTS.jl/latest/dpw/) | Widen the action and transition distributions separately | [Match the solver](../performance/budget/continuous.md#compare-with-mctsjl) slot by slot. Pause at a new successor for batched inference. |
| [Sampled MuZero](https://proceedings.mlr.press/v139/hubert21a.html) and [LightZero](https://github.com/opendilab/LightZero/blob/main/lzero/policy/sampled_muzero.py) | Train on the sampled actions that produced the search target | [Fixed menus and growing support](continuous.md) share a proposal interface. Correct the prior on fixed menus explicitly. |
| [Border](https://docs.rs/border-core/latest/border_core/) | Environment, policy, agent, and replay traits in Rust | The policy can be a table, a neural model, or a planner. Replay stores the behavior data independently of the teacher. |
| [OpenSpiel](https://openspiel.readthedocs.io/en/latest/concepts.html) | Game rules, state, chance outcomes, and information available to players | Keep exact rules and hidden information explicit. A real environment can also expose only observations. |
| [Pgx](https://github.com/sotetsuk/pgx/blob/main/pgx/othello.py) | Array representation of a board, player IDs, and legal moves | Compare equivalent boards in the mover's coordinates. Match terminal rules and disable extra proofs in the [comparison adapter](../performance/residual.md#match-the-rules). |
| [RLax](https://github.com/google-deepmind/rlax/blob/main/rlax/_src/multistep.py) | Generalized off-policy returns from action and state estimates | Use the same affine backup for a tree branch and a trajectory. Check against RLax on CPU and CUDA. |
| [Mctx](https://github.com/google-deepmind/mctx) | Root predictions and batched recurrent predictions with rewards and discounts | Use them with a single backup, host trees with handles, or independent fixed-width device trees. |
| [LightZero](https://github.com/opendilab/LightZero/blob/main/lzero/mcts/buffer/game_buffer_muzero.py) | Trajectory replay and new search labels for stored states | Borrow a sequence within one episode. Refresh labels separately from the recorded actions and rewards. |

The [planner comparison](../performance/planners.md) runs Mctx directly. A [second comparison](../performance/residual.md#account-for-mctx) separates legal masks from the order of elimination. The [return benchmark](../performance/returns.md) compares every predicted target with RLax. The [paired game results](../paired-benchmarks.md) cover OpenSpiel on a separate workload. The comparisons with Border and LightZero concern their designs. They make no claim about training speed.
