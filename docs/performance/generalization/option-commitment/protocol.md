# What changes when MCTS can use a learned skill?

## Frozen before the first test

The existing skill transfer comparison starts with uniform fallback. Here a primitive search already supplies a recommendation. Measure how adding a slot, predicting the whole option and committing to it in the environment affect that recommendation. This is a mechanism experiment. It chooses no default, threshold or hyperparameter. The second panel repeats the first without changes.

Use the same source on all targets. Run `examples/common/transfer.rs` once to discover the navigation skill on a one-row lake from 16 MCTS episodes. Record the source fit once. Use the existing ten target definitions with a 64-primitive horizon and per-primitive discount 0.97. Each deterministic and stochastic variant includes four two-row lakes (open, near, middle and far hole) and CliffWalking. Preserve the existing Cliff coordinate map. These tasks are familiar. Only the seed blocks are new.

Use blocks 201 through 208 and 209 through 216 in separate panels. Within each block set the base seed to 100,000 times its number. Each task collects the same 4,096 episode seeds from the base using the existing uniform collector and `Empirical`. Require complete actions wherever the logs identify a menu. Record missing coverage or another protocol violation and stop for diagnosis. Never replace a block. A separate smoke run uses block 219 on dry-near and slippery-cliff only. No smoke cases enter the reports.

## Freeze the searches

Train one model per fit and share its primitive law. Compute a common state-value prediction from the *learned primitive model* under uniform play for 64 steps. Every arm uses `Planner::recurrent` with `FiniteModel`, 16 visits, zero root noise, uniform priors on the legal menu and one deterministic root per observed nonterminal state. Use seed base + 50,000 + state, identically across arms. Cache the complete policy at deployment. Keep action order and primitive laws fixed, including at interior nodes. At a legal initiation state append one option ID after all primitives when the arm allows it.

- **P** uses only primitives.
- **X** offers the extra ID. Its predicted law duplicates the first primitive of the skill at this state. If selected, execute that primitive and return control.
- **F** replaces the extra slot's law with a learned multi-step prediction. At execution still take only the first primitive and return control.
- **A** uses exactly F's recommendations from the same trees. At execution follow the selected skill until it relinquishes control or the episode ends.

Build the multi-step prediction by following the frozen controller in the empirical model for at most 64 primitive steps per invocation. A state can continue a skill without being an allowed start. At the endpoint retain probability and the conditional means of cumulative discounted reward and remaining discount. For adjacent edges with rewards r and R, task factors d and D, the merged reward is r + 0.97 d R and the returned task discount is 0.97 d D. A further 0.97 is applied once by the outer planner. Do not raise the discount to the mean duration. Aggregation preserves the expected bootstrap at each endpoint. The MCTS chance representation, visits, depth and policy may all change. The planner is stationary. The actual deployment horizon shortens the last invocation at 64 elapsed primitives.

## Evaluation and interpretation

Construct the target scoring model only after recommendations are frozen. Propagate exact primitive occupancy from reset for 64 steps, carrying a running bit for A. A terminated episode has no more actions. An interrupted option returns to the current decision without an extra step. Score the final actual reward once with no bootstrap at the fixed horizon. Record expected discounted and raw return, primitive steps, outer decisions and visits to the option slot. Verify the collapsed-edge law against primitive calculations on small instances, including random duration, termination, continuation without initiation and a forced cutoff. Check actual execution with `Options` on a separate deterministic stream per fit and keep these audit steps out of selection.

Within every task and panel report the signed contrasts X − P (menu), F − X (prediction, including resulting tree changes), A − F (commitment), and A − P overall. The first three telescope in that order. F is a counterfactual readout and replans after one physical step, even though its tree predicts the whole skill. The decomposition is order dependent. Record paired means and sample standard errors over the eight blocks per task, counts of improvements and losses, and the worst cases. Count events only beyond 1e−10 × (1 + |J of the comparator|). Preserve all scores, ties, policies, roots and actual recurrent row counts. Do not pool reward magnitudes across environments or treat ten tasks from one block as independent runs.

Compare equal root visits. Report primitive observations, model composition work, model rows and expected deployment decisions separately. F and A share search work. An extra model slot or conditional outcome requires computation. With cached policies, fewer outer decisions need not save model evaluations. No wall-time or equal-cost claim follows.
