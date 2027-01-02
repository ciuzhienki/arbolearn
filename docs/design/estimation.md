# Estimation

This document defines how the search turns evaluations into value estimates: the backup at decision nodes, the expectation at chance nodes, the values of edges that no visit has reached, and the scale on which allocators compare values.

## Notation

`V(n)` is the value of node `n`, a vector over players. `Q(n, a) = r(n, a) + g(n, a) * V(c_a)` is the value of edge `a`, where `r` is the reward vector, `g` the discount, and `c_a` the child. `U(n)` is the evaluation of the node by the network or another evaluator. `N(n, a)` counts completed visits of an edge, and `n(n, a)` adds the visits in flight; estimates use only `N`, and allocation uses `n` for its deficits and for the parent count of index rules, while `sigma` uses `N`.

## Values from Children

**Convention.** The value of a node is the running mean of the returns of all simulations that passed through it [@kocsis2006bandit].

**Critique.** The running mean has three defects that matter here.

1. On a graph it is unsound. If a child is updated through another parent, the mean of this parent does not change; if updates are pushed to every parent instead, one heavily visited child distorts all of them [@childs2008transpositions; @czech2021improving; @katago-graphsearch].
2. It forgets nothing. Early exploratory returns through a refuted line stay in the mean and fade only as `1 / N`, which is slow when a neural evaluator gives low-noise values after a few hundred visits.
3. It mixes provenance. A proven terminal and a noisy estimate enter with the same weight, so a solver must override the mean rather than inform it.

**Alternatives.** Replace the mean with a maximum or a mix of mean and maximum [@baier2015mcts; @khandelwal2016analysis]; a power mean that interpolates between the two [@dam2020generalized]; softmax backups from entropy regularization [@xiao2019maximum; @dam2021convex]; Gaussian belief propagation [@tesauro2010bayesian]; recompute the value from the current values of the children, weighted by edge visits [@childs2008transpositions; @katago-graphsearch].

**Decision.** A node keeps its evaluation, and its value is recomputed from its children:

`V(n) = (U(n) + sum_a N(n, a) * Q(n, a)) / (1 + sum_a N(n, a))`.

A [paired test of visit weights](../../crates/bench/compare/compute/width/agreement/README.md) kept the one prediction vote and gave frequently visited children more influence. Squaring counts left the average Othello score unchanged across two budgets. A small storage gain fell short of the registered threshold. Concentration can reverse the ranking of two branches even when both favor the correct local action.

On a tree, where edge visits equal child visits, this equals the running mean. On a graph it reads the values of the children and stays sound, provided those values are current. A backup recomputes every node on its path from the current values of all its visited children and caches them ([routing](details/routing.md#backup)), so only nodes off the path can hold stale caches. `[engine]` KataGo derives the formula with the evaluation as a regularizing prior for `Q` and recomputes it the same way [@katago-graphsearch]. An update by the difference on the path edge with a refresh at powers of two costs less, but it played no better and once significantly worse in the [experiment](../../archives/research/experiments-stage-2.md#refresh-schedule) of the second stage. The weight of one visit for `U(n)` is part of the formula; the [ledger](../parameters.md#structural-constants) lists it.

The [backup code](../../src/search/_backup/_mean.rs) caches the mean after summing in touch order. The sum of finite returns can overflow. In that case a second pass combines the values by their relative weights in each player coordinate. A chance node first combines the outcomes by probability and then includes its afterstate estimate. The [training target](../../src/search/_outcome/_target.rs) uses the same fallback if the rounded probabilities sum to slightly more than one. This assumes each return after rewards and discounts fits the utility type.

**Parameters.** None tuned. The other operators add a mixing weight, an exponent, or a temperature, and none of them is sound on a graph without the same recomputation; they remain [open questions](../open-questions.md#backup-operators).

## Chance Nodes

**Convention.** Chance nodes sample an outcome per visit and average the returns.

**Critique.** When the distribution `p` is known, sampling adds variance that the search does not need: the visit frequencies of the outcomes are noisy estimates of numbers that the environment already gave.

**Decision.** A chance node weights its visited children by their probabilities, renormalized over the visited mass:

`m(n) = (sum_{k visited} p_k * Q(n, k)) / (sum_{k visited} p_k)`.

If the evaluator provides an afterstate value `z(n)`, as Stochastic MuZero does [@antonoglou2022planning], the node blends it in with the weight of one visit, as `v_mix` does for decision nodes:

`V(n) = (z(n) + N * m(n)) / (1 + N)`, where `N = sum_k N(n, k)`,

and otherwise `V(n) = m(n)`. Once every outcome has been visited, `m(n)` is the exact expectation over the children, and the weight of `z(n)` fades with visits. A chance node of a learned model is evaluated like any node: its evaluation supplies `z(n)` and `p`, counts as its first visit, and gives `V(n) = z(n)` until an outcome returns. A chance node of a rules engine without afterstate values needs no evaluation: it is created already visited, its first visit routes straight into an outcome, and it has no value before that outcome returns, which no one reads because its parent uses only edges with completed visits. The allocator of a chance node tracks `p` ([allocation](allocation.md#target-trackers)), and its bounds follow the convex combination of the children ([bounds](bounds.md#the-interval-algebra)). An exact outcome takes no more visits and counts in `m(n)` with its proven value even without visits, as after statistics are reset. The probabilities are kept in double precision beside the single-precision priors, so that `m(n)` and the bounds of a chance node become exact once its outcomes are.

The [live search](../../src/search/_chance.rs) and [retained tree](../../src/search/_outcome/_revalue.rs) use the same conditional expectation. Counts affect the weight of the initial estimate. They do not replace the probabilities at a chance node, even when a visit rule controls the decisions. With four equal probabilities, one visit per outcome and [payoffs that nearly cancel](equivalence.md#separate-selection-and-evaluation), `m = 0.25`. The original search with `z = 0` reports `4 × 0.25 / 5 = 0.20`. Reading the covered outcomes again gives 0.25. The [batch implementation](../../crates/device/src/kernel/expectation.rs) uses the same distinction.

At a chance root, `Spec::exclude` conditions the training policy on the outcomes that remain. The graph still stores the bounds and proof for the original distribution. Excluding positive mass makes that proof insufficient for the conditional value. Search can certify the restricted distribution once every remaining positive-probability edge has an exact return. See the [lottery tests](../../src/search/_chance/_lotteries.rs).

Before certification, `policy_value()` averages known returns in the support and normalizes their probabilities over the covered mass. With no covered mass, it returns `None` if an outcome of positive probability was excluded. An unfiltered root can fall back to its afterstate estimate. For example, with equal probabilities and returns 0, 1, and 3, excluding 0 leaves a conditional mean of 2. Seeing just the return 1 gives a provisional estimate of 1. A reset preserves proven outcomes, so even a zero-visit target can include a previously solved branch. Check the stop reason and outcome coverage before treating this estimate as exact.

**Note.** Filling the unvisited mass with `z(n)` directly would count visited outcomes twice. Suppose two equally likely outcomes pay 1 and 0. Even a perfect estimate `z(n) = 0.5` gives `0.5 × 1 + 0.5 × 0.5 = 0.75` if only the first outcome has been visited and the estimate fills the remaining mass. Correcting `z(n)` by the improvement that search found on the visited outcomes, `z(n) + sum_{k visited} p_k (Q(n, k) - U(c_k))`, lost to the blend on 1000 states of a dice game at every budget, with a noisy evaluator and with a biased one, because it keeps the noise of the single evaluations `z(n)` and `U(c_k)` however many visits the outcomes get ([results](../../archives/research/experiments-stage-7.md#control-variate)).

**Parameters.** None tuned.

### Explain a Finished Model Tree

Use [`ModelOutcome::explain`](../../src/search/_outcome/_explain.rs) to follow each visited edge with a reference state, including chance outcomes. Given a parent state and an edge, the callback returns the successor state and a reference value `B` in fixed player coordinates. A [finite model](planning.md#compare-a-tree-with-a-reference) can supply these directly. The traversal needs a stack proportional to depth and skips untouched slots. It runs only when called.

For a visited root action, take its immediate reward plus discounted reference successor value as `reference`. Decompose the remaining difference into three signed terms.

- `predictions` accumulates `evaluation − B`, including the prediction at each expansion and the payoff or bootstrap at a terminal.
- `choices` accumulates `reward + discount × B(child) − B(parent)` on later decision edges. In single-agent control with an optimal reference under the same transitions these differences are at most zero.
- `chance` accumulates the same difference at chance nodes. It vanishes locally when the covered outcomes reproduce the reference expectation. [Partial coverage](../performance/budget/chance.md) can change the sign of a root comparison even with exact predictions.

At each live node give the expansion weight `1 / (N + 1)`. For each child at a decision use `visits / (N + 1)`. At chance use `N / (N + 1)` times the outcome probability divided by the covered mass. Multiply a child's terms by the discount as they cross its incoming edge. Summing cancels the intermediate references. The check `max_residual` records the largest reconstruction error across nodes, edges, and players.

Call `with_reference_values()` on each row to replace the predictions throughout the fixed tree. It adds `reference`, `choices`, and `chance`. For a second value head on the same latent states, pass each successor to [`ModelSearch::node_handle`](../../src/search/model.rs) inside the callback. A view from a different tree cannot supply a handle, even if the two node IDs coincide. Terminal and horizon handles are unavailable. Use the stored successor value to keep those boundaries unchanged. The [CartPole replay](../../examples/cart_pole_model/diagnosis.rs) uses this method to isolate changes in value estimates from changes in the visited states.

The alternative `greedy` backup evaluates the same visited support, choosing the best visited continuation for each acting player and integrating the covered probability mass at chance nodes. It omits predictions at internal nodes. It can amplify optimistic errors. Neither this alternative nor removing a term from Q simulates a new allocation. [Compare the two interventions](../performance/budget/chance.md#hold-the-allocation-fixed) when diagnosing a drop.

### Hold Visits Fixed and Change the Horizon

Use [`Outcome::replay_horizon`](../../src/search/_outcome/_revalue/_horizon.rs) to ask how much the deeper returns affected each root action. At depth one the first edge still pays its reward. Further transitions are replaced with the evaluation at its child. A chance node without an evaluation continues until a prediction or exact result is available. Terminal payoffs and proofs stay exact.

Use [`TreeRule::empirical(depth)`](../../src/root/_tree/interior.rs) for the same visit weighting in a policy or a `TreeSelector` column. This rule requires the same positive depth for both players, `Rule::Visits`, observed chance frequencies, and no extra decay or prediction weight. The ordinary action readout still applies value bounds. Use the replay methods to inspect the underlying returns. The device tree and the optional Python binding support the same rule. For instance, `tree.targets(interior={"empirical_horizon": 16})` changes only how to read the finished tree.

Use `TreeRule::with_horizon(depth)` to ask the same question with a different policy. The first decision above the cutoff can combine the estimated branches using a prior, a greedy reply, a visit distribution, or another rule. A partial decision may still apply prior coverage and trace decay. The root policy stays independent. For example, use `tree.targets(interior={"horizon": 2, "argmax": True})` for one best reply at a decision. Setting both Python horizon options is an error.

```rust
use arbolearn::root::{Rule, TreeRule};
use std::num::NonZeroU32;

let two = NonZeroU32::new(2).unwrap();
let rule = TreeRule::from(Rule::GREEDY).with_prior_coverage();
let comparison = out.revalue_many([
    rule.with_horizon(two),
    rule,
    TreeRule::empirical(two),
])?;
```

The boundary reads the original prediction before subsequent tightening of value bounds. A proof still takes precedence. If a chance node there lacks an afterstate prediction, follow its outcomes to the next estimates and normalize the covered probability, even for predicted completion. An incomplete node strictly above the boundary still needs the prediction for that rule. A policy read includes a proven outcome retained after a statistics reset. An empirical replay needs the original transition and reports `NoDecision` if it was cleared.

The three columns share one traversal. A shorter rule never has to assign weights to actions hidden by its own cutoff, even when another column visits those actions. Both roles in a profile use the same horizon and backup type. Limit the **read** to separate the effect of backing up deeper estimates from changes to search allocation. Rerunning with `max_depth` may change both. In a Rust struct literal, replace `empirical_horizon: None` with `..TreeRule::default()` when the remaining settings use their defaults. Use the constructors above for a finite horizon.

`Outcome::replay_horizons` shares the traversal across columns. Depths can repeat and come in any order. The following read includes the full stored tree and uses the same visits and probabilities as the shorter columns.

```rust
use std::num::NonZeroU32;

let middle = NonZeroU32::new(16).unwrap();
let rows = out.replay_horizons([NonZeroU32::MIN, middle, NonZeroU32::MAX])?;
for row in rows {
    let [first, short, full] = row.value;
    println!("{} visits, {first:?} {short:?} {full:?}", row.visits);
}
```

The first prediction at each expanded decision still has weight one. This reconstructs the empirical average. A [narrower bound](bounds.md) can clamp the Q exposed by the live edge. A depth beyond the available predictions cannot extend an earlier cutoff. The traversal rejects shared nodes and mixed path endings within the requested prefix.

A fresh depth limit also changes which children get visited. To isolate this effect, [compare both interventions](../performance/budget.md#replay-the-same-512-visit-tree) on the same observations. To measure control, run a new episode for each readout.

### Change Predictions While Holding Visits Fixed

A value model changes both the leaf estimates and which paths the allocation rule expands. To separate the effects, [revalue the same paths](../../src/search/_outcome/_revalue/_many.rs) with a second value function. Return the value **at** the node, in fixed player coordinates. The backup supplies the entering reward and discount.

```rust
let root = tree.outcome();
let fixed = root.revalue_with_predictions(profiles, |node, stored| {
    let Some(state) = tree.node_handle(node) else {
        return Ok(stored);
    };
    Ok(second_head(state))
})?;
```

The traversal calls the function once per eligible node below the root in the requested prefix. Every profile shares the result. Terminal payoffs, solved nodes, priors, visits, and chance predictions stay fixed. A correction around a predicted chance mean still subtracts the original estimate. A model may already have released the handle for a cutoff. The example above keeps its stored value. Return an error there if the comparison requires complete coverage.

The `estimate` column keeps its original meaning. Only `values` reflect the intervention. Run a second search with the new evaluator and cross the two trees with both heads to measure the effect on allocation. The [control experiment](../performance/budget.md#separate-leaf-values-from-allocation) includes a case where both actions keep the same root counts but the changed interior visits determine the move.

### Compare Regret Across Several Reads

An action can look poor under every short read if the long read has a larger common reward. Use [`TreeSelector::relative_to_best`](../../src/search/_outcome/_revalue/_reader.rs) to score differences from the best visited action in **each** column. Write `q(a,j)` for the root player's payoff under read `j`. In the callback `values[j]` becomes `q(a,j) − max_b q(b,j)`. This includes visited actions with zero prior. The final root rule still determines which actions may receive weight.

```rust
use arbolearn::{
    root::{Rule, TreeRule},
    search::TreeSelector,
};
use std::num::NonZeroU32;

let deep = TreeRule::from(Rule::GREEDY);
let short = deep.with_horizon(NonZeroU32::MIN);
let reader = TreeSelector::new([deep, short], Rule::Argmax, |e| {
    let [a, b] = e.values;
    a.min(b)
}).relative_to_best();
let result = out.evaluate_tree(reader)?;
```

Maximizing this minimum selects a pure action with the smallest worst regret over the supplied reads. With payoff rows `[100, 0]`, `[98, 7]`, and `[91, 9]`, the worst regrets are 9, 2, and 9. The chosen action returns 98 from the first read. The old estimate, action Q values, and training value retain their original scales and player coordinates. A prior update can trade off regret and the prior.

This operation buffers one evidence row per visited root action. It makes one traversal over the tree and requires finite differences. Adding a constant to an entire column preserves the preferences in exact arithmetic. The columns should still use the same payoff units. They describe an explicit set of scenarios and give no statistical bound on error outside that set.

### Try a Custom Backup

Use [`Outcome::try_fold_branches`](../../src/search/_outcome/_revalue.rs) to compute a statistic once per visited edge of a game or a model. It processes children before their incoming edge. For example, count the observed leaves below each available root move.

```rust
use arbolearn::root::{Branch, Error};

let counts = out.try_fold_branches(|_edge, _node, children: &[Branch<_, usize>]| {
    let n = children.iter().map(|b| b.value).sum::<usize>();
    Ok::<_, Error>(n.max(1))
})?;
```

The result keeps root actions and visit counts. At a decision, the callback can use the acting player's coordinate. At a chance node, pair the summaries with `node.touched_edges().filter(|e| e.visits > 0)` to recover their probabilities. A proof closes the subtree. To compute a return, apply the incoming edge's reward and discount explicitly. The traversal rejects shared nodes and path-specific returns because they can give the same position different meanings.

[The critical tree experiment](../performance/budget/critical.md) uses this interface for a likelihood calculation. Use `revalue` for the built-in rules. Both use the same iterative walk.

## Unvisited Edges

**Convention.** An edge without visits gets a first-play value: a constant [@gelly2006exploration; @wang2007modifications], zero as in AlphaZero, or the parent value minus a reduction proportional to the square root of the visited prior mass, as in Leela Chess Zero and KataGo `[engine]`.

**Critique.** A constant ignores the position; zero means a draw, which is optimistic when losing and pessimistic when winning; the reduction adds a constant whose best value depends on the network and the game.

**Decision.** An unvisited edge takes the mixed value of @danihelka2022policy as its edge value:

`v_mix(n) = (U(n) + (sum_b N(b)) * (sum_{b visited} pi(b) Q(b)) / (sum_{b visited} pi(b))) / (1 + sum_b N(b))`,

which blends the evaluation of the node with the prior-weighted mean of the visited edges, and equals `U(n)` when no edge with a positive prior has been visited. It needs no tuned constant. The allocator computes it only for the player to move; the record of the root computes the whole vector. Like `mctx`, the design completes the edge value, reward included, so an unvisited edge whose reward is known in advance still takes `v_mix`.

**Note.** The mixed value is neutral, not pessimistic: it equals the estimated value of the prior policy. Under a tracker this does not widen the search, because a neutral unvisited edge receives visits only in proportion to its prior. Under the PUCT baseline it may explore wider than a reduction does; a pessimistic variant without a constant, from the conditional expectation of the unvisited mass, is an [open question](../open-questions.md#conditional-first-play-value).

## Normalization

**Convention.** PUCT adds a raw value to an exploration term, which assumes utilities in `[-1, 1]`; MuZero normalizes by the minimum and maximum over the whole tree [@schrittwieser2020mastering]; `mctx` rescales the completed values of each node to `[0, 1]` by their own minimum and maximum [@danihelka2022policy].

**Critique.** Every allocator that compares values with log-priors needs values on a known scale, and every normalization ties that scale to the prior-strength constant. Tree-wide bounds let one outlier compress all differences. Per-node rescaling amplifies noise when all children are nearly equal. Declared bounds of the utility are exact for win-loss games but shrink the differences of score utilities such as the disc difference in Othello, so that the transform nearly vanishes.

**Decision.** By default no node rescales its completed values. The transform `Transform::Standardized` divides them by an estimate `s` of the noise of one evaluation and multiplies them by the square root of the largest count of completed visits among the support edges, `sigma(q) = sqrt(max_b N(b)) * q / s`, which measures a value in standard errors of a mean of that many evaluations. `s` is the root mean square, over the search, of the difference between the evaluation of a node and that of the nearest decision node above it, for the player of that node, divided by the square root of 2, since two noisy evaluations differ by twice the variance of one. Decision and afterstate evaluations supply samples. Terminal utilities, including predicted ones, contribute none. A statistics reset clears the estimate. The first visit to a cached evaluation then contributes a sample through the same rewards and discounts as fresh inference. The estimate is floored at `10^-8`, which it keeps before the first difference, when the completed values come from terminals and exact children. When every edge of the support has a value, the prior mass that rounding may leave on untouched edges takes the lowest of them, so that it cannot outweigh a real edge. The transform is invariant to the scale of the utilities, needs no declared range, and stays monotone in `q` within a node, as the guarantee of the played action requires. On Othello endgames it played 17 points more optimal moves than per-node rescaling under single random playouts and matched it under a sharp static evaluator, and with a network in Go it won 63.5 % of 200 games against it ([tracking under noisy values](../open-questions.md#tracking-under-noisy-values)). Two limits are known. The difference between a node and the decision node above it also holds the true change of value along a move, which makes `s` too large where values move much, and an evaluator whose values never differ along a move, as a constant one does, leaves `s` at its floor, so that the tracker follows the completed values greedily.

A finite prediction difference can have an infinite square. A single large difference switches the [accumulator](../../src/alloc/_noise.rs) to smaller units. The same factor applies to earlier samples, future differences, and the noise floor. When subtraction itself would overflow, the search scales both endpoints first. The [tests](../../src/search/model/_tests/_means.rs) also cover a constant near the upper limit of the utility type with a much smaller second coordinate.

The [score experiment](../design-evidence.md#score-utilities-and-training-targets) found that standardization also improved fixed-visit accuracy under raw Othello disc margins with single playouts. Its advantage came with more evaluations.

The tracker and root ranking subtract a common value before scaling. This preserves the prior and any Gumbel draw when equal returns have a large magnitude. An edge without path-specific results uses its child's value directly before applying rewards and discounts, so repeated visits cannot introduce a difference just by multiplying and dividing by the visit count.

The option `Transform::Gumbel` rescales completed values per node, as in `mctx`, by the minimum and maximum of the completed values of that node: the values of edges with completed visits, plus `v_mix` if some edge of the support has none. The range is floored at `10^-8`, as in `mctx`, so values that differ only by rounding are not stretched to the whole interval, and a node whose completed values are all equal gets zeros. Under single random playouts this stretches noise to the whole interval, and the target sharpens on luck. Under either transform the declared utility range serves bounds only, so enabling bounds does not change what the prior strength means. The choice of normalization belongs to the [prior strength](../parameters.md#prior-strength) in the ledger, and a normalization by the standard error of each estimate rather than of one evaluation is an [open question](../open-questions.md#dimensionless-transform).

## Variance and Uncertainty

**Convention.** An engine keeps the sum of the squared returns of a node beside their sum, takes the mean square less the squared mean as the variance of one return, and divides it by the visits for the squared standard error of the value. Lower confidence bounds for the played action [@wu2019accelerating] and indices that adapt to the variance [@audibert2009exploration] read it.

**Critique.** A running sum of squares is as unsound on a graph as a running mean. A single visit has no variance, which reads as certainty. And in a game of chance, the variance of a return holds two things that a search must keep apart. The evaluations and the moves tried below a node scatter its value, and more visits average that away. The dice scatter it too, but the value of a chance node already weights its outcomes by their known probabilities, so their scatter is no error of the value, and no search removes it. The final score of optimal Solitaire Yahtzee has a standard deviation of 59.6 points, while its moves often differ by less than one, so a bound that counts luck as error could not tell any two of them apart.

**Decision.** A search that asks for it, `Config::variance`, keeps two numbers per node and player, recomputed from the children in the same backup as the value: the noise `D(n)`, the part of the variance of one visit that visits average away, and the luck `L(n)`, the part that nature adds. Write a value as the mean of parts `j` with weights `w_j`, values `x_j`, noise `D_j`, and luck `L_j`. Then

`D = sum_j w_j (D_j + (x_j - V)^2) / sum_j w_j` and `L = sum_j w_j L_j / sum_j w_j`.

- A terminal and a fresh evaluation have `D = L = 0`.
- An edge with discount `g` has `g^2 D(c)` and `g^2 L(c)`, since its reward moves every return alike. Path-dependent terminals that it reached are one more part, of the weight of their visits, at their mean.
- A decision node has the parts `U(n)`, with weight 1 and no variance, and each visited edge, with weight `N(n, a)`.
- A chance node first merges its outcomes with a value into one part of value `m(n)`. Let `mu` be the share of probability that they hold and `B` the variance of their values under `p`, renormalized over them. Nature will draw among them, but until every outcome has a value, a share `1 - mu` of the expectation rests on which ones were visited. The part therefore has the noise `sum_k p_k D_k / mu + (1 - mu) B` and the luck `sum_k p_k L_k / mu + mu B`. With an afterstate value, `z(n)` with weight 1 and this part with weight `N` merge as at a decision node.
- A node whose value is proven has `D = 0`. Its luck is that of the edge that proves it, or at a chance node that of all its outcomes, which is the variance of the result when both sides follow the proof. Even an outcome too rare to change the rounded expectation can contribute to the variance. When merging two groups of weights `a` and `b`, the search adds `a b / (a + b)` times the squared difference between their means to the weighted scatter. This preserves the smaller contribution even if the larger group was visited last. The [chance bounds](details/bounds-algebra.md#chance-nodes) keep such outcomes in the search.

The [variance calculation](../../src/search/_spread/_mix.rs) changes units independently for the three weighted sums of noise, luck and scatter if an intermediate total would overflow. An individual variance beyond the floating point range can still read as positive infinity. A zero share of that variance or a zero discount contributes exactly zero.

However nature and noise share it, `D + L + V^2` is the second moment of the returns, with the visits of decision nodes and the probabilities of chance nodes as weights, so a test can enumerate the returns of a tree and compare. For a decision, the squared standard error of `V(n)` is `D(n) / (N(n) - 1)`. Here `N(n)` includes the evaluation. The error is unknown below two observations and zero for a proven value.

**Chance errors at readout.** Consider two equally likely outcomes with one prediction each, `0.25` and `0.75`. Their scatter, `0.0625`, is entirely luck. There is no observation of the variation inside either outcome. Using the total number of visits as the sample size would give a misleading standard error of zero.

At a chance root or an action leading directly to chance, first check each observed outcome with positive mass. A proven return or zero discount needs no replication. An uncertain outcome needs at least two observations at its child, including any path terminals. An unknown conditional error leaves the overall error unknown. With complete coverage and no afterstate prediction, the [readout](../../src/search/_spread.rs) uses the [stratified sampling](https://ai.stanford.edu/~bangpeng/download/book/Monte_Carlo_Methods_in_Financial_Engineering__--_by_Paul_Glasserman.pdf#page=229) estimate `sqrt(sum_k (p_k e_k)^2)` for probabilities `p_k` and conditional errors `e_k`. The [test](../../src/search/_spread/_strata.rs) gives `0.25 / sqrt(2)` when a second evaluation of each outcome reverses the two values. The same observations still give the original second moments and visit allocation.

With partial coverage, at least two distinct outcomes are needed to estimate scatter. The partial estimate and mixtures with an afterstate prediction retain the pooled formula once the observations suffice. A path terminal mixed into the incoming action also uses its pooled error. This check looks one chance layer deep at readout. It does not recursively count observations in a cyclic graph.

**Limits.** The error is that of the mean over the visits, not of the minimax value: it cannot see that the moves tried so far are poor. Evaluations of nearby positions err alike, which makes it too small, and on a graph a shared child counts as independent evidence in each of its parents. On chance states of Yahtzee the true error of the root was 2 times the reported one at 16 visits and 9 times at 1024, because the error there is mostly the bias of the mean ([results](../../archives/research/experiments-stage-7.md#how-well-the-error-covers-the-error)). The error compares the actions of one search; it is no interval for the exact value.

**Use.** `ActionStats` reports the error and the luck of every root action for the player to move, so a caller can weigh risk or play by a lower confidence bound. When proof bounds are active, the confidence calculation uses the same constrained action value as the report. The option `Config::lower_bound` plays the action with the best bound `Q(a) - z * e(a)` among those with at least a share of the visits of the most visited, where the root plays the most visited action, under `Interior::Puct` or `Interior::Uct`. If the visit leader has no comparable error estimate, it remains the choice. With the numbers of KataGo, `z = 5` and a share of 0.15, it played more optimal moves than the most visited action under PUCT on Othello endgames ([open question](../open-questions.md#lower-confidence-bound-for-the-played-action)). Weighting of evaluations by their predicted uncertainty, as KataGo does with an auxiliary head of the network `[engine]`, stays outside; replacing its three constants with inverse-variance weights from a calibrated error head is an [open question](../open-questions.md#inverse-variance-backup).

**Parameters.** For a fixed visit budget, [`LowerBound::adaptive`](../design-evidence.md#confidence-penalties-and-index-rules) derives the confidence level and minimum visit share from the budget. `LowerBound::default()` retains the KataGo values in the [ledger](../parameters.md#constants-of-optional-features). The statistics cost two numbers per player and node and one pass over the children per backup while enabled, and one branch per backup otherwise.

## Parameters

| Constant | Status |
|---|---|
| First-play value or reduction | Removed by `v_mix` |
| Mixing weight, exponent, or temperature of other backups | Not introduced |
| Weight of one visit for `U(n)` and `z(n)` | Structural, from the formulas ([ledger](../parameters.md#structural-constants)) |
| Normalization | By the noise of the evaluator by default, per-node rescaling under `Transform::Gumbel`; coupled with the prior strength |
