# Search with Generated Actions

Start with a sampler when an action is a vector, an interval, or a choice from a very large set. The action need not implement equality or hashing. The policy returns a physical action and a distribution over sampled **slots**. A slot keeps its own score, count, and data for training, even when two slots cause the same physical move.

## Choose What to Expand

| Available Input | Planner | What One Visit Does |
|---|---|---|
| An action sampler and a continuation estimate | `SampledPlanner::sweep` | Draw a fresh candidate and score one outcome |
| A fixed number of trials for each proposal | `SampledPlanner::repeated_sweep` | Score one more fresh outcome of the current slot |
| A simulator with independent random draws | `SampledPlanner::new` | Expand a new successor or follow a stored one with UCT |
| A deterministic model and a fixed number of samples per node | `Planner::new(Candidates::new(...), visits).proposed()` | Search a local menu through the [recurrent engine](model.md) |
| An exact deterministic simulator and a finite objective | `RolloutPlan` | Compare complete paths and retain the best remaining path |
| Beliefs, joint moves, or information sets | [`sampled::Session`](sampled.md) | Sample a fresh world and reuse statistics by information set |

All three policies that draw actions accept a [`Proposal`](../../src/rl/planning/proposals.rs). Use them directly with `Policy`, `BatchPolicy`, and `rl::reanalyze`. The simulator for planning must be separate from the real interaction. The following example chooses a number near a target.

```rust
use arbolearn::rl::{Policy, Step, planning::{Generator, SampledPlanner}};
use arbolearn::rng::Rng;
use arbolearn::sampled::Widening;

let controls = Generator::new(|_: &f64, rng| rng.open01(), |_| 0.);
let step = |target: &f64, action: &f64, _: &mut Rng| {
    Ok::<_, ()>(Step::terminal(*target, 1. - (target - action).abs()))
};
let mut actor = SampledPlanner::new(step, controls, 64);
actor.config.outcomes = Widening::ONE;
let decision = actor.act(&0.7, &mut Rng::new(1))?;
assert_eq!(decision.info.policy.len(), 8);
```

Here all 64 visits end immediately. The first eight distinct slots get repeated visits, even if their scores are already exact. For deterministic one-step tasks, `SampledPlanner::sweep(step, controls, 64)` evaluates 64 candidates for 64 visits. It draws uniformly among maxima by default. Reserve the first slot for a known controller to include its action on every decision. In random dynamics a single lucky reward can win such a sweep. Use repeated sampling for an estimate of the mean.

## Separate Drawing, Visiting, and Teaching

Implement `Proposal<S>` for a frozen policy and critic. `predict` appends predictions in order. `draw` receives a node's parameters, the zero-based slot, and a dedicated stream. `action` maps the saved candidate to the move the environment accepts. Keep the distribution and the critic fixed during a search. For a simple generator, `Generator::new(draw, value)` uses the draw itself as the candidate and the action.

- A sweep is a one-level tree with `actions = Widening::Always`. There is no feedback from one score to the next draw. The [batched implementation](../../src/rl/planning/proposals/_sweep.rs) predicts all live children in one call by default. It preserves the draws, simulator seeds, and returns of a tree that opens one slot on each visit.
- A [widening tree](../../src/sampled/_tree.rs) grows a node's support as it receives visits. It uses the proposal to draw and UCT to allocate visits. The default teaches the visit distribution and plays a most-visited slot. `play = Play::Improved` samples the teaching distribution. `.with_rule(Rule::Elite(4))` needs at least four eligible slots on each root.
- A [fixed menu](../../src/rl/planning/proposals/_fixed.rs) samples every slot when a node is created. The graph engine can allocate by priors, track a target distribution, or eliminate actions in rounds. The ordinary `Planner` settings control the search. Use `planner.proposed().with_horizon(h).with_rule(rule)` to change the number of model steps and the teaching rule for one borrow.

For a small discrete support use `Enumerated::new(step, actor)` with `Planner::recurrent`. Give one nonnegative weight for each legal action, in observation order, with a positive maximum. The planner uses these weights as priors and skips `draw`. The same actor can drive a fixed menu. [Comparing both](../performance/budget/dispatch.md#separate-missing-actions-from-wrong-rankings) separates absent actions from badly ranked ones.

For a scalar proposal with a known inverse CDF, [`rng::stratified_open01(key, slot)`](../../src/rng/_stratified.rs) gives a quantile for each slot. Draw `key = [rng.next_u64(), rng.next_u64()]` once per decision, outside the per-slot callback. Use the slot from `Tree::try_request`. Every prefix spreads draws across equal dyadic intervals, and earlier proposals stay fixed when the tree widens. The slots are correlated. The [paired study](../performance/budget/sampled-width.md#stratify-the-root-proposals) measures how this affects coverage and final choices.

For independent draws from a proposal β with a desired prior π, `log_weight` on a fixed menu returns `log π(a) − log β(a)`. Normalizing these weights estimates the target distribution on the sampled support. For on-policy draws, the default of zero gives equal mass per slot. Multiplying by the policy probability again would favor common actions twice. Use negative infinity for zero prior mass. At least one weight must remain positive after normalization. A deterministic anchor, dependent draws, or a proposal missing part of the target support changes this interpretation. The widening tree uses no such prior correction.

[Sampled MuZero](https://proceedings.mlr.press/v139/hubert21a.html) motivates the finite support and importance weights. [LightZero's implementation](https://github.com/opendilab/LightZero/blob/main/lzero/policy/sampled_muzero.py) keeps sampled actions with policy targets. [AlphaZero for continuous actions](https://arxiv.org/abs/1805.09613) uses progressive widening. Here the two allocation choices share the same sampler and target format. The fixed menu can call an exact step function. Learning a latent transition is a separate [model choice](latent.md).

### Repeated Proposals for One Action

If multiple draws represent the same action and measure the same return, `outcome.pooled_by(Pooling::Merge, |a| a)?` combines them before scoring the root. The mean weights each slot by visits. The [pooling pass](../../src/sampled/_pooling.rs) uses the discrete root's exact accumulator for repeated keys. For example, three equally visited scores `2^54`, `1` and `−2^54` give a mean of one third in any order. Rounding after the first addition can erase the unit and change the winning action. Work scales with the number of slots even when a slot represents many visits. `Merge` adds visit counts and keeps the first label for each key. `ShareMeans` gives each original slot the common mean and retains its label and count. A score rule on these slots still gives repeated actions extra representation. Apply `planner.pooled_by(mode, key)` to use the result for play and training together. Both operations leave the search schedule unchanged.

Use the same key only when the actions are interchangeable. Two continuous controls that round to the same display value can have different effects. Two latent samples can encode different supervision even if the actuator saturates. For a noisy discrete action the [repeated proposal experiment](../performance/budget/continuous.md#when-more-proposals-reward-luck) separates this effect from insufficient search depth.

Fixed menus (`planner.proposed()`), `SampledPlanner`, and its pooled version implement `ActionEvaluator` when the physical actions can be compared. The query seed initializes the same action stream as `act` or `reanalyze`. For a sweep its first word is the seed passed to `SampledPlanner::search`. For a recorded action, add the target mass of all matching slots and take their conditional mean Q. At zero mass, retain the visit-weighted estimate. If there were no visits to any matching slot in a fixed menu, the default and recommended targets use the tree's completion. An explicit score rule requires a valued slot. If the proposals missed the recorded action, the query fails. A continuous point probability usually cannot replace a policy density in an importance ratio.

### Fit a Gaussian Proposal

For vector actions, [`TrainingTargets::action_moments`](../../src/root/_moments.rs) reports a center and population standard deviation per coordinate. Its center uses the same policy expectation as an independent critic that returns that coordinate. The deviation calculation scales differences and removes the rounding error in their mean. Even the two doubles `1e16` and `1e16 + 2` with equal mass give a deviation of one. A constant coordinate has zero measured spread. The optimizer applies its exploration floor only after reading these moments. The center need not be a legal move in a discrete environment.

[`CrossEntropy`](../../src/rl/evolution.rs) can supply the action distribution and learn from the resulting tree. Borrow it with `proposal::<N, _>(value)?` for a fixed number of continuously valued parameters. Use that proposal in `SampledPlanner::sweep` or in a deeper tree. When the borrow ends, `distill(&decision.info)?` fits a diagonal Gaussian to the teaching distribution. The coordinates must be the original parameters. A bounded action may have lost that information.

Each mean is the weighted average of its coordinate. The deviation is the square root of the weighted variance about that mean, with a configurable lower bound. Zero-weight coordinates do not set the numerical scale. A rule such as `Rule::Elite(k)` assigns equal shares to tied candidates at the cutoff. With the same varying scores, candidate draws, and elite count, the elite update fits the same distribution as the one-level teacher up to rounding.

Use `step_with_rule` or `step_batch_with_rule` to treat a generation as one visit per proposal. For example, `optimizer.step_with_rule(Rule::Boltzmann(0.5), score)?` fits all candidates with positive Boltzmann weights. `Rule::Argmax` keeps only the first best proposal. `Rule::Visits` fits the population uniformly. The reported cutoff is the lowest score with positive weight. The ordinary methods use `Rule::Elite(config.elite)`. They preserve the ranked summation order when continuing a saved run.

When you have a sampled tree, call [`optimizer.fit_outcome(&root, rule)?`](../../src/rl/evolution/_outcome.rs) directly. The rule uses each proposal's measured mean and visit count. The fit borrows the original coordinates, keeps duplicate proposals separate, and leaves the random stream untouched. It returns `false` and leaves both moments unchanged when all means agree, even for a single proposal. It validates all proposals before that check.

Pass a [`PriorUpdate`](../../src/root/_prior.rs) to any of the three fitting methods to favor higher returns while limiting movement away from the reference policy. For example, `PriorUpdate::reverse_kl(2.).with_max_kl(0.05)` bounds the divergence from the original distribution to the new one, before fitting the Gaussian. A generation uses equal initial weights. A sampled tree uses visit frequencies, so heavily sampled proposals keep more influence. The bound applies to the discrete weights. Fitting a Gaussian and drawing a new population can change the distribution further.

A full generation with constant scores provides no ranking information. `step_batch` advances the random stream and keeps the current center and deviations. It still reports a sampled winner. Direct `distill` fits the supplied policy even when its weights are uniform. See the [differential tests](../../src/rl/evolution/_tests/_differential.rs) and [worked example](../../src/rl/evolution/_proposal.rs).

### Compare Candidates on the Same Scenarios

Set [`TreeConfig::schedule`](../../src/sampled/_tree.rs) to a [`RootSchedule`](../../src/sampled/_schedule.rs) before searching. This also affects `SampledPlanner` acting, batch evaluation, and pooling. Existing full `TreeConfig` literals need `schedule: Default::default()`. Constructors and literals ending in `..Default::default()` preserve their original streams.

```rust
use arbolearn::sampled::{RootSchedule, Scenarios, TreeConfig, Widening};
use std::num::NonZeroU32;

let config = TreeConfig {
    simulations: 192,
    actions: Widening::Fixed(NonZeroU32::new(48).unwrap()),
    outcomes: Widening::Always,
    schedule: RootSchedule { initial_rounds: 2, scenarios: Scenarios::Shared },
    ..TreeConfig::default()
};
```

Here the tree visits each of 48 root slots twice in slot order. UCT allocates the other 96 visits. Four initial rounds spend the whole budget on equal coverage. A partial round resumes when you extend the tree. These are **visits**. With stored outcomes a visit can reuse a transition. Choose `Always` on outcomes for a new simulator call each time.

- `Sequential` assigns simulator seeds in request order, as before.
- `BySlot` pairs draw `k` of a root slot across different schedules given the same tree seed. Check that both runs proposed the same candidates.
- `Shared` also pairs this draw across slots. For example, compare every controller on the same initial states. This can reduce variance when difficult starts tend to hurt all candidates. Measure its effect on the actual simulator. Action-dependent random draws may lose the pairing.

For equal coverage, `SampledPlanner::repeated_sweep(step, model, 48, schedule)?` sets the budget to `48 * schedule.initial_rounds` and samples a fresh outcome on each visit. Like `sweep` it plays and teaches a greedy choice by mean return with uniform ties. This choice matters because all visit counts agree after a complete round. A regular tree using `Play::Recommended` compares visits first, mean return second, and proposal order third. This replaces the old last-slot tie break. `Target::Recommended` uses the same order.

With fresh outcomes and no adaptive visits, the planner batches live successors across roots and actions once per round, subject to the batch limit. It uses the same corrected returns and running means as [`Tree`](../../src/sampled/_tree.rs). Increasing `config.simulations` past the planned rounds sends the remaining visits through UCT and keeps the chosen play and teaching rules.

### Batch the First Visits

With `actions = Fixed(n)` and `simulations <= n`, every visit opens a slot. With the default `Sqrt` action rule this holds for the first two visits. Each rule starts with at least one action and adds at most one slot per visit. Comparing the last available width with the budget is enough to check the whole prefix.

[Batch these successors](../../src/rl/planning/proposals/_sweep/first.rs) even when the depth limit allows more steps. No visit can reach an earlier slot. Keep the count of child decisions the tree would have stored. For example, at depth two a live step counts as another decision only if the planner caches its outcome and the corrected discount stays positive. A truncation can still use its final value but adds no decision. Terminal steps and steps with zero discount skip prediction. The play and training rules stay unchanged.

Revisiting a slot can still draw a fresh outcome. With fixed slots and ordinary allocation, the [planner](../../src/sampled/_tree/_plan.rs) checks the maximum visits per slot, `ceil(simulations / slots)`. This must fit both `initial_rounds` and the number of fresh draws per slot. That number is two for `Sqrt`, k for `Fixed(k)`, and unlimited for `Always`. If even one visit could replay an outcome or require UCT, the whole search uses the full tree, even at depth one.

When both widening rules allow caching, the default limit per successor batch is `max(roots, slots)`. Count the slots opened per root before any elimination. With only first visits this gives `max(roots, simulations)`. Use `with_batch_limit` to replace the default.

For a single pass with caching enabled, count only successor predictions. If root `i` has `Lᵢ` live successors, the full tree takes `max(Lᵢ)` calls. The first round now takes `ceil(sum(Lᵢ) / max(roots, simulations))` by default. This never increases the call count because `sum(Lᵢ) <= roots * max(Lᵢ)`. With three roots and seven live visits per root, the count falls from seven to three. With seven roots and three live visits each, both paths need three calls. Runtime also depends on the model and memory traffic.

Keep predictions independent across rows and use the supplied random streams. Grouping can change callback order and which error surfaces first. A failed search returns no partial results. Any side effects in user callbacks remain.

The [equivalence tests](../../src/rl/planning/proposals/_sweep/repeated.rs) cover partial rounds, ties in visit counts, and mixed terminal and truncated responses. Numerical order matters even for one step. With reward −1, discount `1 − 2⁻²⁷`, and predicted value `1 + 2⁻²⁷`, rounding the product first loses the entire return. Both the sweep and the full tree retain `−2⁻⁵⁴`.

Cached replays consume no draw. Descendants use the ordinary stream. The [controller experiment](../performance/budget/continuous.md#allocate-episodes-to-controller-proposals) uses one [Gaussian proposal](../../src/rl/evolution/_proposal.rs) for every method and fits it from the visited slots.

The [frontier benchmark](../../crates/bench/examples/frontier.rs) checks every returned move, visit, probability, mean, and node count against independent `Tree` runs. It measures planning with a cheap scalar critic and varies early termination. Each batch has one output row per input. The call counts in [the table](../../crates/bench/measurements/samples.md) (`../performance/generalization/frontier.csv`) include root inference. Smaller ratios favor batching.

| Action Rule | Depth Limit | Cases | Range of Paired Median Time Ratios |
| --- | ---: | ---: | ---: |
| Fixed, first visits | 1 | 14 | 0.421--0.565 |
| Fixed, first visits | 12 | 14 | 0.367--0.513 |
| `Sqrt` with one or two visits | 1 | 6 | 0.396--0.678 |
| `Sqrt` with one or two visits | 12 | 6 | 0.329--0.546 |
| `Sqrt` with three visits | 1 or 12 | 6 | 0.972--1.022 |

The third visit under square root widening needs UCT. Both sides ran the same full tree there. At one visit the two sides even make the same number of calls. The faster path avoids allocating and walking a tree that will never be reused.

Run `cargo run --locked --release -p arbolearn-bench --example frontier -- 49152`. The argument sets a floor on simulations per timed block. Each block measures repeated searches on the same states with fixed seeds. It includes output disposal and excludes the scalar check. To reproduce the paired comparison on the current [planner](../../src/rl/planning/proposals/_search.rs), insert the following lines immediately after `let sweep = prepared.sweep_width();` in the test build.

```rust
static CONTROL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
let sweep = if *CONTROL.get_or_init(|| std::env::var_os("MCTS_TREE_CONTROL").is_some()) {
    None
} else {
    sweep
};
```

On one AArch64 CPU, run this binary with and without `MCTS_TREE_CONTROL` in 14 process pairs, alternating which runs first. The check initializes the flag before timing. The `ns` columns report median nanoseconds per search over all roots together. The `ratio` column takes the median of the 14 ratios of block averages. The `lo` and `hi` columns give the third and twelfth ordered ratios. The benchmark does not estimate neural inference or simulator costs.

### Eliminate Candidates between Rounds

Use [`SampledPlanner::search_halving`](../../src/rl/planning/proposals/_search.rs) for a known simulation budget and a fixed set of proposals. Alternatively, drive [`Tree::new_halving`](../../src/sampled/_tree.rs) one request at a time. Both use the [phase budget](../../src/alloc/_halving.rs) of finite sequential halving. They rank surviving slots by mean return and break cutoff ties with a separate seeded shuffle. This preserves the proposal and simulator streams. Use `Shared` or `BySlot` to pair each fresh outcome across schedules. Interior choices still use UCT.

With the default `Widening::Sqrt`, a planner created by `SampledPlanner::new(step, model, 64)` starts with eight proposals when you call `planner.halving(2)?`. For a budget of `b` visits and `r` initial rounds, the menu contains `min(ceil(sqrt(b)), floor(b / r))` slots. This uses the final width of ordinary square-root widening when affordable, opening all slots in the first round so each can compete before any cut. Setting the survivor floor above that width returns an error. Extending the tree preserves the original slots and any eliminations.

For ordinary UCT, [`Widening::draws(visits)`](../../src/sampled/_tree.rs) gives the number of samples at one decision or one action's outcomes. Two draws of the same action still count twice. For halving, the last round determines how many slots can enter an elite target. The survivor floor alone cannot answer that question.

With 16 visits and square-root widening, four slots enter the first round. If the floor is two, `Rule::Elite(3)` fails before prediction when one initial round leaves enough visits to cut the menu to two. With four initial rounds all four slots survive. Both acting and replay check this bound. Merging repeated actions can reduce support further, so the planner checks the result again. [The tests](../../src/rl/planning/proposals/_tests.rs) also exercise a raw search that needs no training target.

A [batch](../../src/rl/planning/proposals/_sweep/first.rs) shares the initial schedule. Each root has its own proposals, random streams, and eliminations. At depth one, setting `Fixed` to the same width gives the same search with the same seeds. At greater depths the schedules can diverge. `Sqrt` freezes only the root menu and widens each interior node according to its own visits. `Fixed` applies the same cap throughout the tree.

The [paired comparison](../performance/budget/sampled-width.md) shows why this option has no general performance guarantee. At low budgets the menu missed strong contracts. At higher budgets repeated proposals sometimes took both remaining places. On Pendulum ordinary UCT earned more on average at all three budgets.

For fixed actions evaluated by independent rollouts, use [`HalvingRoot`](../../src/sampled/_schedule/halving/batch.rs). Collect `requests()` for one phase and evaluate these batches in any order. Each request gives the original action slot, a common seed, and its episode count. Submit one slice of returns in scenario order with `submit(request, &rewards)`. A rejected slice leaves the request pending. Wait for every pending slot before evaluating the next phase. When no requests remain, `finish()` gives both the root and its surviving slots.

If you only need the selected action, `sole_survivor_slot()` gives its original index as soon as one candidate remains. A one-action menu qualifies before the first draw. A single pending request can still belong to a round with several survivors. The check leaves all requests and random streams untouched. Continue to completion for scores, training targets or error checks. Skipping simulator calls can affect future decisions if they share state or randomness. The [depth selection study](../performance/budget/calibration.md#choose-a-depth-with-a-sampled-root) uses a separate seed per trial and needs only the winning depth.

Choose how to pair simulations before running a comparison.

- For one vectorized evaluation per request, seed the batch with `request.seed`. The first phase of `HalvingRoot::new` uses the supplied seed. `HalvingRoot::try_draw` draws the first phase seed from the simulator stream. Restarting from the proposal seed could replay a candidate's own random draws during evaluation. Both constructors advance the phase seed by one with wrapping addition. All candidates share the same starts in a phase. Changing the phase boundaries can change the scenarios.
- To pair across budgets and with a serial tree, iterate over `request.scenario_seeds()`. Give the simulator a fresh `Rng::new(seed)` for each element. The first draw has index `request.first`. Use `HalvingRoot::try_draw` with the same search seed and proposal function to reproduce the tree's slot streams as well.

The indexed route agrees with a shared-scenario tree when each rollout is fresh and ends after one selected action. Both halving implementations accumulate exact root sums and round means for comparison. The [serial and batch checks](../../src/sampled/_schedule/halving/batch/tests.rs) compare the proposals, scenario seeds, and eliminations.

For a Gaussian proposal, [`CrossEntropy::step_halving`](../../src/rl/evolution/_halving.rs) supplies the same population and initial seed as an equal-cost `step_batch` from the same optimizer state. Return one reward per episode. Its batched variant accepts a custom teaching rule and one row per request, in request order. Both update the moments from the paired survivors. They preserve all the raw visits for auditing and roll back the random stream and the distribution on error. A tie across all paired comparisons advances the stream and leaves the moments unchanged.

For example, draw 48 controllers once, start with one shared scenario, set `planner.config.simulations = 192` and call `planner.search_halving(&roots, 12)`. Each proposal gets one visit. The best 24 get two more and the last 12 get another eight. The last phase absorbs the unused budget. When a round is partial, a shuffle assigns the extra samples independently of rank. An extension keeps the previous eliminations. Starting over with a larger budget can make different eliminations.

The [result](../../src/sampled/_schedule/halving.rs) keeps the original slot order. Use `root()` to audit every count and mean, `slots()` for survivor indices or `retained()` for the conditional visit distribution. For an elite update, leave more survivors than elites so the final scores can change who gets selected. [`CrossEntropy::fit_finalists`](../../src/rl/evolution/_outcome.rs) excludes eliminated slots and skips the update if the entire population tied.

For collection, borrow `planner.halving(12)?`. This [policy](../../src/rl/planning/proposals/_policy.rs) supports scalar and batched actions and reanalysis. Set the training target and play rule first. Use `.pooled_by(mode, key)` on this policy to combine equivalent survivors. A prior update starts from the conditional visit masses. Actions with no mass can still have a Q from all their measured visits, including slots eliminated earlier. An action absent even from the original search has no estimate. Reanalysis uses the same seed, distribution, and policy cost as collection.

Halving needs full initial coverage. To apply the [fresh draw check](#batch-the-first-visits), sum `ceil(phase visits / active slots)` across phases. Only the last round can be partial. [With eight slots and 13 visits](../../src/rl/planning/proposals/_sweep/repeated.rs), a survivor floor of five gives at most two visits per slot. A floor of two can give a survivor three visits. With `Sqrt` outcomes the first schedule batches each round and the second uses the full tree.

Paired estimates require both `Shared` scenarios and `Always` outcomes. Sharing scenarios pairs fresh outcomes by draw index across all survivors. Different numbers of replays need not yield the same number of fresh outcomes.

### Compare a Partial Last Round

A shared start can make the whole round easier. Suppose the first four returns are `[0, 1, 2, 3]`. If the budget permits two more visits and the next start adds 100 to both returns, the sample means become `[50, 51, 2, 3]`. Greedy selection now picks the second action even though its advantage over the fourth has never been observed.

Call [`finalists.paired_estimates()?`](../../src/sampled/_schedule/halving/paired.rs) for fresh outcomes under `Scenarios::Shared`. With `n` complete rounds, let `m[i]` be each survivor's current mean. A subset `S` sees the next scenario and receives `y[i]`. Adjust only its members.

```text
shift = mean over S of (y[i] - m[i])
paired[i] = m[i] + (y[i] - m[i] - shift) / (n + 1)
```

This is the least squares comparison for a common additive scenario effect on the surviving set. Center the last round by its mean and the earlier predictions by their mean on the same subset. Fitting those differences together with the `n` complete rounds gives the update above. It retains differences between the newly observed actions. An extra visit to just one action offers no information about differences. When the round completes, return to the ordinary mean across all visits. This is a special case of [adjustment for incomplete blocks](https://www.stat.purdue.edu/~zhanghao/STAT514/Lecture_Notes/LectureNotes16-Analysis-of-ICBD-.html). For background on sharing random draws in tree search, see [Variance Reduction in Monte-Carlo Tree Search](https://proceedings.neurips.cc/paper_files/paper/2011/file/d736bb10d83a904aefc1d6ce93dc54b8-Paper.pdf).

In `planner.halving(k)?` and `planner.paired_halving(k)?` both `Play::Recommended` and `Target::Recommended` use the **first maximum by mean** among surviving slots, after any pooling. For example, if a third draw goes to the first of two deterministic proposals with rewards 0 and 1, the second still wins. The empirical distribution remains (2/3, 1/3). To read the count leader explicitly, use `Target::Weighted(Rule::Visits)` with `Play::Mode`. When reading `retained()` or `paired_estimates()` directly, `best_mean_slot()` gives the first maximum by mean and `best_slot()` compares counts first.

The paired policy reads this estimate for acting, training, and reanalysis. For example, set `planner.target = Rule::GREEDY.into()` and `planner.play = Play::Mode`, then use `planner.paired_halving(12)?`. The Q for a surviving action uses the paired estimates even if the policy gives it zero probability. An eliminated action with no surviving slot keeps its raw Q. Counts, visit probabilities, elimination, and the original evidence are unchanged. This lets a later budget extension complete the round without carrying a correction into future visits.

The update cancels the common change before rounding the final estimate. Earlier complete rounds still use the ordinary online means. A difference lost to rounding in those means cannot be recovered. The estimate can fall outside the range of observed returns. A scenario that helps one controller and hurts another can make the correction worse. Earlier selection can also bias the survivors' means. Measure the [held-out controller scores](../performance/budget/continuous.md#finish-part-of-the-last-round) on your own simulator before choosing this readout.

## Widen Actions and Outcomes Independently

At a decision visited `t` times including this visit, `Sqrt` admits `ceil(sqrt(t))` action slots. Below each slot the same calculation uses the visit count of that action alone. `Fixed(n)` caps the number of draws. `ONE` stores one deterministic outcome per action. `Always` on outcomes requests a fresh one-step estimate on every visit. With a fresh outcome each time a continuous simulator can spend its entire budget sampling the first transition and never learn about delayed rewards.

Reuse draws uniformly among the stored **samples**. Two equal samples still have twice the mass of one. A first visit backs up the new leaf prediction. A later visit can extend the same outcome deeper. This follows the [double progressive widening design in MCTS.jl](https://juliapomdp.github.io/MCTS.jl/latest/dpw/). See the [matched implementation and timing comparison](../performance/budget/continuous.md#compare-with-mctsjl) for the exact schedule.

For a custom scheduler, `sampled::Tree::new(state, config, seed)` owns the states. It needs neither a state key nor `Clone`. Repeatedly call `request` to run cached visits and obtain a borrowed state, an action, a depth, and a seed. Resolve that request with a `Backup<f64>`, the predicted value, and an optional owned child. A zero discount cuts the path. A truncation can supply its final prediction with no child. A rejected response leaves the request pending. `extend_to` raises the total budget without replaying completed visits. Use `samples()` to report simulator work separately from `completed()`.

For independent roots, `SampledPlanner::search` accepts explicit tree seeds. The full tree clones its initial state. `with_batch_limit(n)` bounds live trees per group and predictions per call, including the larger batches of a sweep. The model must produce the same prediction for a state regardless of batch composition. `predict_root` can skip a costly root critic when only the parameters are needed. A fixed menu always uses `predict` at the root. In both planners `gamma` multiplies the task discount and `lambda` mixes a live prediction with later returns as in the [shared backup](equivalence.md#use-lambda-returns-in-a-tree).

### Stop When the Visit Winner Is Fixed

For batched play, [`SampledPlanner::recommend`](../../src/rl/planning/proposals/_search.rs) accepts the same `(seed, &state)` rows as `search`. Like [stopping on a fixed decision](root.md#stopping) in discrete search, this can save visits when only the move matters. It returns the physical action of each most visited slot, breaking ties by mean and then slot order. Duplicate proposals keep separate votes. This readout ignores `play` and `target`. Keep using `act` or `search` for labels, and the corresponding adapters for pooling or sequential halving.

A settled tree leaves the prediction batch while the other trees continue. To reproduce the winner of a successful full search, each prediction must be independent of batch size and order. Simulations and draws must depend only on their inputs and supplied random streams. Skipped work can hide simulator errors. With one candidate and 64 fresh, positive-discount truncated outcomes, the [batch test](../../src/rl/planning/proposals/_search/tests.rs) needs one simulator call and one successor prediction per root for play. Teaching still needs all 64. Both paths request the root policy once.

When driving the tree yourself, use [`Tree::try_recommend`](../../src/sampled/_tree/_settled.rs). Like `try_request`, it can pause for a batch of model predictions. Supply the same proposal and respond to each `Continue(request)` with `resolve`. A `Break((slot, action))` identifies the visit winner and its action. In sequential halving, each cut follows a complete pass. A sole survivor still ties the last eliminated slots on visits until it gets one more vote. After that first successful backup it must stay ahead. For example, with four slots, a floor of one and 16 visits, the phases cost 4, 4, and 8 visits. The ninth backup settles the winner. Continue with `try_request` for full evidence or training labels.

The check runs inside the loop over cached transitions. If the leader has a large advantage this can avoid [many repeated visits](../performance/budget/settled/results.md) while saving very few new predictions. Close races can take longer because the check scans the root. To test a tree at a checkpoint of your choice, `settled_slot` reads the current proof without changing the random stream.

**Check who got the extra visit.** With eight proposals and at least five fixed rounds, a budget of 33 gives slot zero five visits and every other slot four. For this budget, `try_recommend` and `recommend` can stop after the first successful backup. The same remainder after UCT takes over offers no such guarantee. At visit 36 only the first four slots can win. To keep all eight in contention, complete the round or use `search` and read `Outcome::best_mean_slot`. On [two control tasks](../performance/budget/settled/sweeps/partial/README.md) this removed most of the loss from partial coverage. Noisy samples can still change the best mean.

An early winner says nothing about the final score or visit probabilities. To collect labels or estimate values, continue with `try_request` to the full budget. Increasing the budget can change the winner, so request a new recommendation after `extend_to`.

### Skip Losing Slots in a Repeated Sweep

A fixed sweep determines the final count of every slot, even if the budget ends during a round. When every scheduled transition is fresh, [`SampledPlanner::recommend_bounded`](../../src/rl/planning/proposals/_sweep/bounded.rs) can exploit hard bounds on the simulated return. It accepts the same roots as `recommend` and a function of the state and physical action. Include rewards, discounts, bootstrap values, and rounding in the interval. A confidence interval estimated from prior episodes cannot establish this guarantee.

This readout returns the physical action at `Outcome::best_mean_slot`. For example, with four slots and eleven visits it compares three means from three draws each and one from two. Slot four can win. On complete rounds this agrees with `recommend`, since every slot has the same number of visits.

The [shared sweep](../../src/rl/planning/proposals/_sweep.rs) draws every proposal and resolves the first round. At the end of each round, [`BoundedReturns`](../../src/root/_samples/bounded.rs) considers the smallest and largest possible **final** mean of every slot. A later challenger must strictly beat the best lower endpoint. An earlier challenger can tie. Once a slot cannot win, its future draws can be skipped. The remaining slots retain their original seeds, including when the simulator stream is sequential. This matters even when two slots propose the same physical action.

Choose this readout when each simulation is expensive. [Paired sweeps](../performance/budget/settled/sweeps/README.md) include both saved rollouts and a counterexample to compressing the random stream. Keep `recommend` for inexpensive steps or unknown bounds. Use `search` for labels. The decision proof certifies a fixed budget and seeds. It cannot show that a larger budget improves control.

The same primitive compares complete policies under a fixed reset schedule. [Validation on three tasks](../performance/learning/replay/screen/README.md) shows how to stop an evaluation and why changing inference batch width can violate the fixed-stream assumption.

## Train an Actor from the Root

The [Burn example](../../crates/burn/examples/reach/search.rs) collects observations, runs a frozen actor in search, and trains the next actor from the resulting slots. `Ppo::distill` and `CategoricalPpo::distill` accept pairs of state and `TrainingTargets`. They use the learner's optimizer, shuffling, batches, and critic weight. A supervised update invalidates earlier on-policy data. Collect fresh behavior rows before the next PPO update.

- For categorical actions the loss is the cross entropy over the legal distribution. Sum target masses for duplicate slots. The normalization includes legal actions with no target mass.
- For a Gaussian with fixed deviation σ, save `LatentAction` before the bounded transform. The negative log likelihood has the same gradient in the location μ as `||μ − E[z]||² / (2σ²)`. The target variance and the change of variables through the transform are independent of μ. Keeping z avoids inverting a rounded or saturated action.
- The critic learns the supplied value by squared error. Choosing `Rule::Visits` or `Rule::Elite(k)` can change both the policy and the scalar it predicts. An ordinary PPO update still uses behavior likelihoods and advantages. The two losses answer different questions.

## Preserve a Known Path

A higher score for the first action assumes a particular continuation. Planning again at the next state can change that continuation. In a deterministic task with exact states, call [`RolloutPlan::new`](../../src/rl/planning/proposals/_rollout.rs) with the real remaining horizon and discount. Seed a complete baseline with `rollout` or `try_rollout`. Add proposals from search, keep the better complete path, and call `advance` once. The stored suffix is still available at the next state.

For a partial search line call `plan.try_prefix(actions, tail)`. The supplied actions run first. The fallback receives the index and current state for any remaining moves. The [scheduling audit](../performance/budget/dispatch.md#keep-a-verified-schedule) passes each root variation to this method and counts all extra steps.

For the chosen first edge let `b(v) = r + d v`. The stored path has value `b(v_old)`. Replacing its suffix with value `v_new ≥ v_old` preserves or improves that value since `d ≥ 0`. Induction gives the guarantee up to rounding. By default the return ends at termination, truncation, or the original deadline.

Use `RolloutPlan::new_with_tail(root, step, value, horizon, gamma)?` to bootstrap from the final observation with the same discounted backup as a tree. The plan calls `value` once at truncation or the horizon when the last effective discount is positive. A terminal step always cuts the return. An earlier zero discount cuts the prefix but leaves the later suffix available after `advance`. A non-finite estimate rejects the trial and preserves the incumbent.

Keep the evaluator deterministic and fixed while the plan holds a path. The guarantee covers its estimated return. A biased evaluator may still lower the reward you collect. Changing the objective, resetting the horizon, or observing a different successor breaks the argument.

If the next real observation differs, call `try_rebase` to replay the remaining **actions**. The simulator and tail estimator see the new states. The callback can check legality, replace a move, or complete a short plan. A successful replay starts the comparison over, even if the new score is worse. An error preserves the previous path, which may still be unsuitable for the real system.

```rust
let checked = plan.try_rebase(observed, steps_left, |_, state, previous| {
    if let Some(&action) = previous.filter(|&&a| legal(state, a)) {
        Ok(action)
    } else {
        fallback(state)
    }
})?;
```

[The CartPole experiment](../../examples/cart_pole_model/fortify.rs) looks up the replayed actions in the new tree, follows simulated dynamics beyond its last stored state, and stops at the remaining real episode length. A successful trial only establishes survival under this fitted model.

This is [fortified rollout](https://www.mit.edu/~jnt/Papers/J066-97-rollout.pdf) with a saved sequence as in [nested Monte Carlo search](https://ijcai.org/proceedings/2009/0083.pdf). Keeping the luckiest random path would bias the result. For uncertain dynamics measure the distribution of returns. See the [paired control study](../performance/budget/continuous.md) for failures, costs, and the role of state information.
