# Read a Tree across Backends

The [`TreeSearch` interface](../../src/rl/planning/_tree.rs) separates how a planner builds a tree from how it reads one. The search budget, priors, root noise, and allocation rule determine the visited support. `TreePolicy::new(interior, root)` specifies how to back up that support. Changing this pair on a frozen tree needs no new model calls.

## Choose a Planner

| Source | Construct the Policy | Order of the Returned Slots |
| --- | --- | --- |
| Rules | `planner.with_tree_policy(rules)` | Search order |
| Live model | `planner.recurrent().with_tree_policy(rules)` | Search order |
| Fixed-width model or latent network | `planner.with_tree_policy(rules)` | Numerical slot order |
| CPU table or recurrent batch | `batch.tree_planner::<U>(config, rules, workers)` | Numerical slot order |
| CUDA table or recurrent batch | `batch.tree_planner::<U>(config, rules)` | Numerical slot order |

Choose `U` to represent all player coordinates. Set `policy.inner.play` to select how to play. Each policy works with `Policy`, `BatchPolicy`, `ActionProbability`, and `ActionEvaluator`. The wrapper stages each random stream until the complete decision batch succeeds. Model state and external side effects still belong to the backend. Tie breaking depends on the order above.

For a row with visited actions, the policy includes each visited slot, even one with probability zero. Reanalysis returns its probability and backed-up action value, plus the same baseline used for training. The baseline uses the target policy, including any configured KL price, even when the agent played a different recommendation. Unvisited actions have no evidence for that backup. Use a [separate critic](planning.md#evaluate-the-same-tree-again) for queries outside the visited support. Search forced moves when those rows need labels.

A [retained forest](../../crates/device/src/forest/estimates.rs) takes one `Option<usize>` per root. Call `forest.tree_estimates::<U>(rules, &slots, workers)?` on CPU. Omit `workers` for CUDA. `None` supplies only the bootstrap baseline. The CUDA path returns one probability, two payoff vectors, and one status word per row, independent of the action count. [Collection](../../crates/device/src/planner/tree.rs) also needs all policy weights and the original recommendation. The CUDA kernel marks missing slots and sends the recommendation in the success word. The original Q and visit planes stay on the device.

See the [mixed-player tests](../../crates/device/tests/forest/estimates.rs), [model and table comparison](../../crates/device/tests/model/tree.rs), and [changing latent states](../../crates/device/tests/latent/live.rs). A complete tree with exact payoffs can reproduce finite lookahead. A partial tree with noisy predictions can still rank actions incorrectly. [Exact leaves on two endgames](../performance/training.md#isolate-two-losses-with-exact-leaves) isolate the effect of the backup from that of estimation error.

## Give Other Players a Different Rule

A best response to known opponents keeps their behavior fixed and improves the responding player's decisions. For example, this reader chooses a greedy action for the original player and weights other players' replies by visits.

```rust
use arbolearn::root::{Rule, TreeProfile};
use arbolearn::search::TreeReader;

let replies = TreeProfile::new(Rule::GREEDY, Rule::Visits);
let reader = replies.with_root(Rule::GREEDY);
reader.check_reader()?;
# Ok::<(), arbolearn::root::Error>(())
```

Pass `reader` in place of `rules` in the [planner table](#choose-a-planner). The visit frequencies describe exploration on the retained tree. They represent an opponent model only when that opponent actually plays in those proportions. A missing response or inaccurate leaf can still bias the result. To model the original prior conditioned on visited support use `PriorUpdate::new(0.)` for the replies. For a complete finite tree, exact leaf payoffs and fixed reply probabilities, the greedy recursion gives the best response on that horizon.

The role depends on who actually acts. [Extra turns in Kalah](../../src/search/_outcome/_revalue/_many/tests.rs) keep the same role. All other players share a rule but each uses their own payoff coordinate. The same chance rule must apply to both roles. A proof or terminal still supplies its exact value. The [mixed forest test](../../crates/device/tests/forest/ranked/mixed.rs) checks alternating root actors against independent one-step calculations for both storage precisions.

Use `outcome.profile_targets_many` to compare several (profile, root rule) pairs on one tree. To fit an action scorer, feed `outcome.tree_evidence_profiles` or the forest's `revalue_profiles` to the [ranking procedure](../performance/ranking.md). [`TreeSelector::from_profiles`](../../src/search/_outcome/_revalue/_reader.rs) uses the first column for the return and makes all columns available for scoring. Identical profiles share an interior pass. Use `selector.profiles()` in a custom backend to retain both roles. Code that only needs the rules for the root player can project them with `selector.profiles().map(|p| p.root_player)`.

## Weight the Evidence on a Partial Decision

Choose `with_prior_coverage()` on either role to reduce the influence of deeper results while plausible replies remain unseen. For example, use `TreeProfile::new(Rule::GREEDY, TreeRule::from(Rule::Visits).with_prior_coverage())` to apply this only on opponents' turns. A repeated turn by the root player keeps its own rule.

Let `P` be the mass on actions with completed visits, `M` the remaining mass, and `λ` the trace weight. The deeper return receives `λ P / (P + M)`. The initial prediction receives the remainder. The traversal sums `P` and `M` separately from the stored search priors. This happens before conditioning on visits or updating the policy. When `M` is tiny, the prediction weight uses `(M + (1 − λ) P) / (P + M)` directly. At full prior coverage this gives the usual trace. A decision with no children retains its estimate.

The actor can still keep a higher prediction via `keep_prediction` when any legal move is missing, including a move with zero prior. Both rules use a single mixture for the whole payoff vector. A prior that overlooks a strong reply can give a false sense of coverage. [Compare several rules](planning.md#evaluate-the-same-tree-again) before choosing one.
