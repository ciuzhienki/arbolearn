# Root

This document covers the decisions that belong to the root alone: how the budget is spent among the candidate actions, which action is played, when the search stops, what it returns to a learner, and what survives to the next move. The budget counts visits below the root, including those that end at terminals or catch up with transpositions, which is the role of `num_simulations` in `mctx`, although `mctx` has no terminal absorption or catch-up and spends one model call per simulation; the evaluation of the root is not part of it.

## Cumulative Versus Simple Regret

**Convention.** The root uses the same index rule as every other node, PUCT or UCT, plus noise for exploration in self-play [@silver2018general].

**Critique.** UCT minimizes cumulative regret, which charges every simulation as if it were a move played. At the root only the final recommendation counts, so the right objective is simple regret, and the two objectives conflict: a cumulative-regret rule gives the runner-up only a logarithmic share of visits, too few to tell whether it is better [@tolpin2012mcts; @feldman2014simple]. With few simulations, PUCT can even fail to improve on the prior policy [@danihelka2022policy].

**Alternatives.** A simple-regret rule at the root and UCT below [@tolpin2012mcts]; BRUE, which separates exploration from estimation by depth [@feldman2014simple]; sequential halving applied recursively [@cazenave2015sequential] or only at the root [@pepels2014minimizing]; Gumbel sampling with sequential halving [@danihelka2022policy]; best-arm identification with confidence bounds propagated through the tree [@kaufmann2017monte].

**Decision.** With a known budget, the root runs sequential halving over candidates sampled with the Gumbel top-`k` trick [@kool2019stochastic], as in Gumbel MuZero. Without a known budget, the root runs sequential halving on a first budget, and a caller that extends it continues with the rule of interior nodes ([anytime search](#anytime-search)).

## Sequential Halving at the Root

The root draws one Gumbel variable `g(a)` per legal action and takes the `m' = min(m, b)` actions with the largest `g(a) + logits(a)` as candidates, where `b` counts the support actions with a positive prior. With path rules, the root first steps every candidate action on the real history of the game and removes the illegal ones from the support, so they enter neither the candidates nor the improved policy. It splits the budget into phases; in each phase every surviving candidate is brought to the same number of visits, after which the half with the lowest `g(a) + logits(a) + sigma(q(a))` is eliminated, down to two survivors [@karnin2013almost; @danihelka2022policy]. The visits per phase follow the schedule of `mctx` ([water-filling](details/water-filling.md#sequential-halving)). By default the search ranks once at the phase boundary. One visit can reorder the other candidates after the shortlist is fixed.

Set `planner.config.reconsider = true` to keep the previous list open during the first round of a narrower phase. With `k` places and all candidates at `n` new visits, choose among the candidates still at `n`. After `k` choices, exactly the newly chosen actions have `n + 1` visits. Only these can meet the next round's target. This recovers the [Mctx order](https://github.com/google-deepmind/mctx/blob/main/mctx/_src/action_selection.py) with one visit at a time, the same scores and tie order, and no pruning or saturation. See the [independent visit count reference](../../src/search/_reference.rs) and the [comparison on endgames](../performance/residual.md#account-for-mctx).

The [allocator](../../src/search/_root/_quota.rs) scores once per packet. A larger packet can take several places at once. For sequential decisions with batched inference, keep one outstanding visit per tree and batch across trees. `HalvingView::pending_cut()` reports the intended width while the previous list is open. Canceling a request frees its place. Only visits from the current search qualify, including under `Statistics::Keep`. The shortened list becomes visible the next time routing crosses the drained barrier.

Elimination needs the results of the whole phase, so each elimination waits for them; with `m = 16` there are three eliminations, and repeated phases with two survivors need no barrier. A driver that batches within one tree idles the device at every barrier, whereas a driver that batches across trees keeps it busy, because trees reach their barriers at different times ([runtime](runtime.md#drivers)).

With the standardized transform, the [ranker](../../src/search/_root/_ranking.rs) compares `base + scale × Q` at a fixed scale for each round. It uses a fused multiply-add and resolves a rounded tie between distinct finite terms with the exact sign of their difference. This keeps two actions in the same relative order when an unrelated leader leaves the shortlist. Only the displayed scores may subtract a common offset. Displayed values can still round to a tie.

The Gumbel transform rounds the product before adding the base, as in its stopping bound. Both transforms break any remaining tie by edge order. Unselected moves still contribute to value completion and the training target.

When the rules supply bounds, [pruning](bounds.md#pruning-and-stopping) removes refuted candidates before the next packet. Other survivors keep their Gumbel draws and quotas. When every survivor is exact or pruned and the root decision is still open, the configured interior rule spends the remaining budget on unresolved alternatives. This can reach actions outside the original top set, including actions with zero prior when all positive priors have been blocked. No new random draw or parameter is needed. The [paired check](../design-evidence.md#halving-with-proofs) compares this rule with the original schedule.

At 16 visits, capping the root at five candidates lost optimal moves on the [paired Othello set](../design-evidence.md#root-decisions-and-packets). At wide roots the cap can limit accuracy even with perfect information after the first visit. Suppose the sole best action is uniformly distributed over 64 slots. Its location is independent of both the prior and the tie order. Selecting 16 candidates includes the best action with probability 16/64. Spending more visits on those candidates cannot raise this ceiling. With a payoff gap of 0.25 the expected simple regret is at least 0.1875. This argument does not apply to an informative prior correlated with the best action. The [bandit comparison](../verification.md#root-experiments) separates candidate coverage from estimation error.

When all survivors can accept the same positive number of complete rounds from equal counts, the allocator skips scoring. The least-visited rule must give every survivor one visit before any gets a second. Repeating this argument fixes the entire packet, regardless of the score order. The allocator still sorts the result by edge. Uneven counts, saturation, partial rounds and packets crossing a quota use the general rule. Elimination still waits for all outstanding results.

**Candidate count.** `Spec::halving` caps the candidate count at 16. `Spec::adaptive` uses the [largest affordable cap](../../src/alloc/_halving.rs), the largest positive integer `m` with `m ceil(log2 m) ≤ budget`. For 16, 64, 128, 256, and 800 visits this yields 5, 16, 25, 42, and 114. At zero visits a cap of one preserves the prior choice. The root still respects its actual support. A broad first phase may give each action just one visit. See [when the prior matters](../design-evidence.md#when-to-adapt-the-candidate-count).

## Anytime Search

Sequential halving needs the budget in advance. Tracking the improved policy at the root as at any other node needs none, but with random playouts it won only 15.5 % of its games against halving at equal visits in the [experiments of the fifth stage](../../archives/research/experiments-stage-5.md), because the target turns greedy on noisy values. The root therefore starts with halving on a first budget, and a caller that extends the search begins again with the interior rule at the root and the statistics kept. Whether that extension loses nothing against halving with the whole budget known is [open](../open-questions.md#halving-to-tracking): halving over 400 visits extended by 400 won 47.0 % of its games against halving over 800, with an interval from 41.9 to 52.1 %. Restarting with doubling budgets is the standard way to make a fixed-budget method anytime and is untested here. Evaluation play turns the Gumbel draws off in the final choice. With uniform priors it must then break the ties among candidates at random, as jittered priors do, or halving considers the same first actions in every move.

## Root Noise and Temperature

**Convention.** Self-play mixes Dirichlet noise into the root prior, with a concentration tuned to the branching factor, and samples the played move from visit counts raised to the power `1 / tau`, with `tau = 1` for the first thirty moves and then zero [@silver2017mastering; @silver2018general].

**Critique.** The concentration depends on the game and the phase of the game; uniform noise boosts absurd moves as much as plausible ones; and a visit-count temperature samples a move that loses badly as readily as one that loses slightly, which corrupts the outcome that trains every earlier position of the game. The thirty-move rule is specific to Go and chess.

**Decision.** The Gumbel variables are the only noise. @danihelka2022policy prove that the played action `argmax(g + logits + sigma(q))` over the surviving candidates, with the same draw `g` that selected the candidates, has an expected value at least that of the prior policy when the values `q` are correct and `sigma` is monotone. The played action is random because `g` is, and it is not a sample from the softmax over the candidates, because the candidates are selected by the same draw. No concentration, epsilon, or temperature remains. Whether a search draws `g` or sets it to zero is an input of the caller: zero gives deterministic play for evaluation but forgoes the guarantee whenever `m'` is smaller than `b`.

**Parameters.** Removed: the Dirichlet concentration and weight, the temperature, and the move threshold.

## Calibrate the Final Scores

With the standardized transform, a repeated visit can raise the weight of Q even if there is no new prediction. Set `Config::root_scale_limit` to `NonZeroU32::new(k)` in the graph or device engine. Python accepts `root_scale_limit=k` on a native search. The final standardized score uses `sqrt(min(max_visits, k)) / sigma`. The default has no cap. For example, use four to retain the weight reached with eight visits split equally over two moves.

The scale affects the improved policy, its value, the tracking recommendation and comparisons between halving finalists tied on visits. UCT and PUCT visit leaders, proofs and the Gumbel transform keep their own rules. The tracker still allocates at the original scale. Halving uses the original scale at every cut, including the allocation of the last visit. Early stopping can follow a different final decision. Disable it when comparing equal amounts of work.

This keeps real visit counts and Q available for diagnosis. Choose a cap on separate validation data. A cap can suppress useful evidence as well as repeated predictions. See the [results at several depths](../performance/latent.md#limit-the-visit-factor).

### Fit an Update to Held-Out Roots

[`PriorUpdate::fit_temperature`](../../src/root/_prior/fit.rs) finds a common inverse temperature for a set of exponential updates. Supply action scores, priors, and teacher weights for each root. For example, estimate the coefficient of Q that predicts the visit distribution of a stronger search. Each root receives equal weight even with different budgets. A target on an action excluded by its prior has infinite loss for every coefficient.

The gradient of cross entropy is the predicted mean score minus the teacher mean. Its derivative is the predicted variance. A [bounded fit](../performance/priors.md) uses these moments and returns an ordinary `PriorUpdate`. Apply it to new roots or to decisions inside a retained tree. This operation leaves the visit allocation unchanged when reading an existing tree. [Fitting the model heads](../performance/ranking.md#calibrate-the-model-before-search) can also change which branches a new search explores.

For a network that exposes action probabilities, use [`LogPolicy`](../../src/root/_prior/logits.rs). It stores the log weights with a uniform reference on positive entries. The fitted update raises those weights to its learned power and normalizes over that same support. Give `example` a target distribution or optimal action mask for each calibration root. At prediction time `record` accepts a new row, even with a different number of legal actions. Then `write` applies the fitted update. Keep zeros for impossible actions. If an action with a zero prediction can receive teacher mass, smooth the input deliberately before fitting.

## The Played Action

- In Gumbel mode, compare the original candidates that survive proof pruning by completed new visits, then by `g + logits + sigma(q)`. Use the original draw `g` even when a candidate has left the allocation schedule. If proofs rule out all the candidates, choose among the remaining actions by the interior decision rule. An explicit candidate count of zero retains the first eligible action.
- Tracking mode: The played action is the argmax of the target over actions with at least one completed visit, because the completed value of an unvisited action estimates the prior policy, not the action. `[hypothesis]`
- Under `RootPolicy::Interior` with PUCT or UCT, the played action has the most completed visits. Ties favor the higher prior and then the earlier action. `Config::lower_bound` optionally compares lower confidence bounds instead. With UCT the improved policy and missing Q use a uniform reference over the eligible actions. This lets the training target learn an overlooked move even if the model gave it zero weight. Explicit prior updates and root halving keep the model weights.
- Bounds: A proven decision overrides both modes. The action that bounds keep when they prune all others is played, among proven wins the one with the shortest proof, and among exactly lost actions the one with the longest ([bounds](bounds.md#proof-length)). In a lost position the search usually stops before every action is exact, and plays an action not yet proven lost.

The most-visited action, the default of AlphaZero, is degenerate under sequential halving, where survivors have equal visits, and it lags behind a late refutation under PUCT [@chaslot2008progressive]. A lower confidence bound fixes the lag but adds a confidence level; a caller can play by one with the error that the optional variance statistics report ([estimation](estimation.md#variance-and-uncertainty)).

### Audit a Recommendation

Use `Outcome::audit_action(action, is_optimal)` to diagnose a completed search with independent labels. The [root audit](../../src/root/_audit.rs) also accepts a stream of `Branch` values. Preserve their order. For repeated samples of the same move, identify proposals by slot. The callback supplies `Some(true)` or `Some(false)` per visited eligible branch. A missing label is an error. Apply these labels after making the decision.

`DecisionGrade::Hit` records a correct choice. `Unseen` means no eligible optimum has a completed visit. For `Seen(order)`, compare the highest Q of any visited optimal action to the selected Q in the mover's coordinates. Include retained visits. Omit masked actions, unvisited edges, and pending work.

For example, suppose the chosen action has Q of 0.1, the only optimal action has 0.5 and a third action has 0.6. The audit returns `Seen(Greater)`. Switching to greedy still fails. Check `can_hit()` for at least one optimal maximum and `must_hit()` for an optimum under any tie break. `first_is_optimal` uses the earliest maximum in input order. `greedy_probability()` gives each tied maximum one vote. Count correct decisions that a new rule would lose along with the errors that it could fix.

When a larger budget changes the result, inspect the tree that made the mistake. For a recovery this is the smaller tree. For a regression it is the larger tree. This [comparison on solved positions](../performance/outcomes.md#which-estimates-change-the-move) holds each tree fixed. A change to the allocation rule needs a fresh search.

## Stopping

**Convention.** Every move receives the same number of simulations [@silver2018general].

**Critique.** A forced move gets as much search as a turning point, and a proven position keeps being searched. Time-management rules exist, but most add constants [@huang2010time; @baier2016time]; playout cap randomization trades policy quality against game count with three constants [@wu2019accelerating].

**Decision.** The budget is an input. The search stops early in the following cases:

1. One supported decision action fixes the move. With a finite budget, `Config::search_single_action` optionally continues below that move to refine its [training value](planning.md#value-targets-at-forced-moves). A chance root still needs to estimate the return of a single outcome.

2. Bounds prove the decision or the exact expectation at a chance root, with the stop reason `Solved` ([bounds](bounds.md#pruning-and-stopping)).

3. Empty support: Every action is excluded on this path, which a well-formed environment reports as terminal instead.

4. **Invariant decision.** Enable `Config::stop_when_decided` for play when only the action matters. With a known budget and proof bounds off, the engine may return `StopReason::Decided`. At UCT and PUCT roots the leader must beat every rival even if that rival takes the whole remainder, counting placed visits in flight and applying the usual tie order [@huang2010time]. Proofs could still prune such a leader.

   With `Config::lower_bound`, only UCT and PUCT roots can stop this way. Let `L` be the leader's count, `C` the highest count among rivals and `R` the visits left to place. The search also requires `C + R < share * L`, using the same floating-point comparison as the final readout. For a positive share, the threshold never falls as visits accumulate. Equality lets a rival compete. In a [tic-tac-toe test](../../src/search/_stop_tests.rs), the first eight visits find a draw and the ninth finds a win. At `share = 1/8` that last visit qualifies the winning move. A leader without a comparable standard error keeps its place.

   Bounding votes this way requires a keyless root or [`Game::ACYCLIC_KEYS = true`](search-parameters.md#discrete-roots-and-trees). In a [two-action example](../../src/search/_route/_cycle_tests.rs), the first path votes for action 0, which also wins ties. The last path takes action 1, returns to the root, and takes action 1 again. Two paths give counts `[1, 2]`. Only the first crossing spends budget and counts toward a halving quota.

   Under halving, the [certificate](../../src/search/_root/_stop.rs) waits for requests to drain and at least one completed visit. Two cases work even when keys can recur. A sole original candidate fixes the move. For two eligible terminal finalists, the search computes the exact common quota and checks the ranking there. Every eliminated action must have fewer new visits. The winner of the tie at that quota takes any last odd visit. The [frozen-score counterexample](../design-evidence.md#a-counterexample-to-stopping-on-a-frozen-score) shows why a check at the current multiplier would fail.

   The Gumbel bonus bound needs the same guarantee against root revisits as the vote bound. Given the current maximum count M and remaining visits R, all future bonuses lie in `[0, sigma.scale(M+R)]` for nonnegative scale parameters and finite normalized values. We require a surviving leader whose base score strictly exceeds every other original candidate's base plus this upper bound. Its new count must already lead or tie. If even R visits cannot put a rival ahead, the decision is fixed. Otherwise the leader must accept every assignment, as a terminal or a fully expanded decision with only terminal replies can. Winning every score tie at equal counts keeps it ahead through each allocation and elimination. Other cases keep searching. [Tests](../design-evidence.md#algorithm-catalogue-checks) include unresolved rivals and a misleading early lead.

5. An expansion would exceed the optional [node limit](graph.md#node-limit). The search keeps earlier visits and waits for pending requests to drain.

With at least two actions, PUCT or UCT continues if the remaining budget exceeds the total number of completed and pending visits. Otherwise it finds the leader and strongest rival in one pass over the touched root edges. Only requests that started on an edge count as pending for that edge. When every rival has zero visits and can only tie, the check also considers untouched actions ahead of the leader in prior order.

A search that stops early still returns a record, and the record says why it stopped.

## Training Targets

**Convention.** The policy target is the visit distribution, optionally sharpened by a temperature [@silver2017mastering].

**Critique.** Visit counts mix exploration with preference; they assign zero to plausible moves when visits are fewer than actions; they lag behind a late refutation; and early stopping, reuse, and solving all distort them. KataGo prunes forced exploration visits from the target with an extra constant [@wu2019accelerating].

**Decision.** The default policy target is the improved policy `pi'` over legal actions, as in @danihelka2022policy. Its scale grows with the largest visit count. In Rust, `Interior::Regularized` returns [the reverse-KL target](details/water-filling.md#regularized-policy) for learning and uses it at tracking roots. Under halving this option leaves candidate ranking with the configured transform. Both targets respect proof constraints.

- An action that bounds remove from the support gets zero probability.
- In a solved root, the target is the prior renormalized over the proven-optimal actions with the preferred proof length, and uniform over them if their prior mass is zero.

The record is a view over the root. It computes each field on request. The raw estimate is `evaluation()`, the backed-up estimate is `value()`, and the policy target in utility units is `policy_value()`. Unvisited decision edges without a proof take the mixed value in each player's coordinates. At a chance root the policy value averages the known outcomes by probability, with the afterstate estimate as a fallback. If a root mask removes every positive prior, the remaining decision actions start with equal weights. A terminal has utilities but no evaluation.

| Field | Use |
|---|---|
| Played action and stop reason | Acting, filtering forced moves from training |
| Improved policy | Policy target |
| Per-action value, when visited or proven | Alternative targets such as maximum a posteriori policy optimization [@abdolmaleki2018maximum] |
| Raw evaluation of the root, if any | Value surprise |
| Policy-weighted value `sum_a pi'(a) Q(root, a)`, a vector of utilities from completed edge values, not normalized ones | Value target that sequential halving does not bias toward eliminated candidates `[hypothesis]` |
| Visit-weighted value of the root | The classic value estimate |
| Bounds and proof lengths of the root and of each action | Exact targets in solved positions |
| Completed and new visits per action; new visits need the counts at the start of the search, which the root keeps when statistics are reused | Diagnostics and visit-based targets |

**Parameters.** Removed from training code: the target temperature and target pruning. The record adds no constant.

### Reuse One Decision

An action query needs three quantities from the same decision. It needs the probability of that action under the target, its Q and the expected value of the target. [`Outcome::evaluate_tree`](../../src/search/_outcome/_revalue.rs) keeps the branches in search order so several queries share the work.

```rust
use arbolearn::root::Target;

let row = search.outcome().evaluate_tree(Target::Improved)?;
let labels = row.targets();
let logged = row.estimate(Some(action))?;
let baseline = row.value();
```

Choose a [target](../../src/root/_tree/target.rs) according to the evidence to reuse.

| Reader | Slots | Probability |
| --- | --- | --- |
| `Target::Improved` | All stored moves, with the search completion for missing Q | Improved distribution, zero on exclusions |
| `Target::Recommended` | Available moves, with the same completion | One on the search recommendation |
| `Target::Weighted(rule)` | Available moves with Q, including proven moves | Recomputed from Q or visits |
| `Target::Prior(update)` | Same valued moves | Updated search prior |
| `TreeReadout` or `TreeSelector` | Visited, available moves | Recomputed after interior backups |

A bootstrap can use `row.estimate(None)`. The baseline already includes `row.cost()`. A query for an action outside the reader's slots fails. An action with probability zero inside those slots still has a Q. The [sampled API](sampled.md#what-a-game-supplies) uses the same queries for repeated proposals.

## Reuse of Statistics

**Convention.** Engines keep the subtree of the played move with all its statistics `[engine]`.

**Critique.** Reused visits bias policy targets toward the line searched for the previous move, and they break sequential halving: a candidate with hundreds of inherited visits inflates `max N` in the transform `sigma` and starts a phase far ahead of its rivals.

**Decision.** Whether search statistics survive a move is an input of the caller, separate from the choice of root noise. A search that produces training targets resets them, so the search behaves like a fresh one with a cache of evaluations and proofs ([graph](graph.md#reuse-across-moves)); its targets stay clean and it pays no evaluation twice. A search for play may keep them. In play, retained statistics inform the values of the candidates. The new schedule and the final visit ranking both start their counts at zero.

A search for play that keeps statistics can also count them toward its budget, `Extend`, as engines count visits for play `[engine]`: the budget is the total of visits below the root, so the search adds only what it did not inherit, and reuse saves evaluations. The search turns that total into new visits when it begins, so the rest of it counts new visits as before.

With kept statistics, quotas count new visits. [Crediting inherited visits](../design-evidence.md#restarting-a-search) had mixed results on the same position. [After an actual move](../design-evidence.md#halving-after-a-move), using inherited visits in the schedule and ranking hurt all eight short-budget comparisons. The effect in [equal-time play](../open-questions.md#halving-with-reuse) remains open.

**Parameters.** None. Both choices are inputs of the call.

## State of the Root

The root keeps the Gumbel draws, candidates, phase and survivors, visit counts, and stop reason between steps. The phase schedule stores a quota per elimination and combines repeated rounds ([water-filling](details/water-filling.md#sequential-halving)). The budget check reads the running total of placed visits. Cancellation deducts each outstanding request once. The outcome is available mid-search and bases its choice on completed visits.

The root partitions actions at the candidate cutoff once, breaking ties by stored index. Each allocation then scores the survivors and touched edges. All eligible values still contribute to completion and scaling. The [played action](../../src/search/_root/_play.rs) can come from any original candidate, including one eliminated in an earlier phase. Once a candidate has a completed new visit, only touched edges can tie or beat it. Before then, the search also compares untouched candidates at their shared value. Neither case needs a full table of scores.

## Outside the Search

Resignation, draw offers, and contempt are decisions of the caller, not of the search. The record gives the caller the searched values and the bounds it needs to resign or offer a draw, and an environment that wants contempt expresses it in its utilities.
