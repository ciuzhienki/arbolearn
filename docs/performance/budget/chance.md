# When a Partial Expectation Reverses a Decision

An exact value at a chance node can get worse when the first outcome arrives. The [example](../../../examples/stochastic.rs) isolates the effect and checks a correction for known outcome distributions. It also shows why the correction is optional.

```sh
cargo run --release --example stochastic
cargo run --release --example stochastic -- --study
cargo run --release --example stochastic -- --validation
cargo run --release --example stochastic -- --diagnose
cargo run --release --example stochastic -- --diagnose-validation
cargo run --release --example stochastic -- --complete
cargo run --release --example stochastic -- --complete-validation
```

## An Exact Counterexample

A sure move pays 1. The other move pays −1 with probability 3/4 and 11 with probability 1/4. Its mean is 2. All outcomes end the episode. A finite model computes the exact mean before expanding any outcome. The two root actions have equal priors and no noise.

| Total Visits | Visits to Random Move | Its Q | Contribution from Chance | Recommended Payoff in Expectation | Centered Q |
|---:|---:|---:|---:|---:|---:|
| 2 | 1 | 2 | 0 | 2 | 2 |
| 4 | 2 | 0.5 | −1.5 | 1 | 2 |
| 6 | 3 | 0 | −2 | 1 | 2 |
| 8 | 4 | 2 | 0 | 2 | 2 |
| 16 | 8 | 2 | 0 | 2 | 2 |

The [allocator](../../../src/search/_chance.rs) follows probability deficits. At four total visits the random move has one afterstate evaluation and one observation of the more probable outcome. Its value is `(2 + (−1)) / 2`. At six visits it has seen that same outcome twice. At eight visits it has covered both outcomes. The [backup](../../design/estimation.md#chance-nodes) now uses their correct probability ratio even though their visit ratio is 2 to 1. All critic and downstream choice contributions are zero throughout. The CPU and CUDA table tests also check this reversal.

## Center Only the Known Part

For outcome `i`, fix the successor estimate `v_i` used when constructing the model. Define `u_i = r_i + d_i v_i` and `z = sum_i p_i u_i` over **all** outcomes. The [finite model](../../../src/rl/planning/finite.rs) has already computed `z`. Use `model.center_chance()?` before planning. The [dense table](../../../crates/device/src/table/chance.rs) can also do this for each player. A general table may have a separate prediction for its afterstate, so it computes `z` from its outgoing edges and keeps the supplied prediction in the usual blend.

```text
corrected reward = r_i + z − u_i = z − d_i v_i
corrected Q      = z + d_i (V_i − v_i)
```

For any fixed later continuation `V_i`, summing the corrected Q under the original probabilities gives the original expectation. This holds because the correction has mean zero. Each first visit with `V_i = v_i` now gives the same value `z`. Later visits still learn changes in the continuation. A partial set of those changes can be unrepresentative.

The control variate is related to [MIVAT as described by Burch et al.](https://arxiv.org/pdf/1612.06915#page=2). Here a finite model transforms edges before planning. The [earlier control variate experiment](../../../archives/research/experiments-stage-7.md#control-variate) kept an independently noisy afterstate prediction at full weight. The present correction uses the expectation of the same successor predictions that it subtracts. The normal weight of the afterstate prediction still falls as visits accumulate.

Use this transformation only when optimizing expected return with known probabilities and fixed estimates. It changes individual outcome rewards and can change search allocation. Unlike [potential shaping](../../design/equivalence.md#change-the-baseline), it need not preserve an individual path's return. Keep the original model for real rewards, risk measures, and comparisons of complete paths. The [tests](../../../src/rl/planning/finite/_tests.rs) compare several other continuation values after the transformation.

## Compare Complete Policies on Cyclic Tasks

Each instance has 16 states, three actions per state, and four or sixteen outcomes per action. The generator independently draws each successor uniformly, each weight uniformly between zero and one, and each reward uniformly between −2 and 2. It normalizes the weights for each action. Outcomes may share a successor. The discount is 0.9. The first run uses seeds 5200 through 5263. Validation uses 7300 through 7363. Both use Rust 1.100.1 on a CPU worker. An independent ARM64 run reproduced all 42 first-run summaries and ranking checks at the printed precision.

Value iteration runs until the maximum Bellman residual is at most `1e-12`. **Zero** starts with zero at every decision. **Noisy** adds independent uniform errors between −1 and 1 to the converged values using a stream seeded 10,000 higher. **Exact** uses the converged values as a diagnostic. Every afterstate starts at the corresponding one-step expectation. Both planners use uniform decision priors, sequential halving, tracking below the root, seed 123, a packet of one, and zero root noise.

At each budget, search all 16 states from scratch. Freeze the recommended move in each state. Evaluate this stationary policy on the original MDP by summing over **all** outcomes for 256 transitions. Average over uniform starting states. The omitted tail has absolute value below `4e-11`. Loss is the optimal value minus this policy value. Improvement is unmodified loss minus centered loss. Positive numbers favor centering. The uncertainty is one standard error of paired differences across 64 tasks. The final column counts validation instances with a change larger than `1e-10` in either direction. The program also reports budgets 3, 12, 24, and 48.

| Outcomes | Estimate | Visits | First Run Improvement | Validation Loss | Centered Loss | Validation Improvement | Better / Worse |
|---:|---|---:|---:|---:|---:|---:|---:|
| 4 | Zero | 6 | 0.41977 | 0.91520 | 0.51105 | 0.40415 ± 0.08424 | 47 / 14 |
| 4 | Zero | 96 | −0.01837 | 0.07708 | 0.09591 | −0.01883 ± 0.01740 | 15 / 19 |
| 4 | Zero | 384 | −0.03238 | 0.03618 | 0.06214 | −0.02595 ± 0.00868 | 6 / 21 |
| 4 | Noisy | 6 | 0.41871 | 0.95224 | 0.44166 | 0.51058 ± 0.08441 | 52 / 11 |
| 4 | Noisy | 96 | 0.00649 | 0.03705 | 0.05765 | −0.02060 ± 0.00922 | 8 / 17 |
| 4 | Noisy | 384 | −0.00369 | 0.01436 | 0.01031 | 0.00405 ± 0.00243 | 10 / 7 |
| 4 | Exact | 6 | 0.54264 | 0.50230 | 0.00000 | 0.50230 ± 0.05242 | 62 / 0 |
| 4 | Exact | 96 | 0.00992 | 0.01711 | 0.02522 | −0.00811 ± 0.00607 | 9 / 12 |
| 4 | Exact | 384 | −0.00473 | 0.00559 | 0.00805 | −0.00246 ± 0.00264 | 5 / 7 |
| 16 | Zero | 6 | 0.68593 | 0.77338 | 0.04587 | 0.72751 ± 0.05005 | 62 / 1 |
| 16 | Zero | 96 | 0.01440 | 0.04611 | 0.02522 | 0.02088 ± 0.00639 | 24 / 11 |
| 16 | Zero | 384 | 0.02378 | 0.02917 | 0.00703 | 0.02214 ± 0.00446 | 33 / 5 |
| 16 | Noisy | 6 | 0.63176 | 0.90517 | 0.23391 | 0.67126 ± 0.05681 | 62 / 2 |
| 16 | Noisy | 96 | 0.02318 | 0.07844 | 0.06133 | 0.01711 ± 0.00625 | 19 / 10 |
| 16 | Noisy | 384 | 0.02830 | 0.04932 | 0.01262 | 0.03671 ± 0.00611 | 43 / 7 |
| 16 | Exact | 6 | 0.73137 | 0.73579 | 0.00000 | 0.73579 ± 0.04155 | 62 / 0 |
| 16 | Exact | 96 | 0.00945 | 0.02928 | 0.01306 | 0.01622 ± 0.00524 | 27 / 11 |
| 16 | Exact | 384 | 0.02200 | 0.02896 | 0.00239 | 0.02657 ± 0.00440 | 38 / 2 |

With sixteen outcomes and the exact critic, three visits cover the actions once and produce an optimal policy. At six visits loss rises to 0.73579 on validation. Centering restores the original performance at this budget. With noisy estimates the validation loss drops from 0.90517 to 0.23391. At four outcomes and 384 visits with zero initial values, centering **increases** the loss on both sets of tasks.

## Hold the Allocation Fixed

[`ModelOutcome::explain`](../../../src/search/_outcome/_explain.rs) traverses the completed tree using a caller-supplied reference. The [finite adapter](../../../src/rl/planning/finite.rs) follows action and chance indices. Each backup is reconstructed in player coordinates. The example checks that the largest residual is at most `1e-10`. It evaluates two references on the same visited edges.

1. With the optimal values, subtract one of `predictions`, `choices`, and `chance` at a time to diagnose the Q ranking. Correcting one term can expose a different error. These are diagnostics using the known solution.
2. With the original frozen critic, the predictions term vanishes. On the original tree, subtracting the chance contribution from each Q now gives exactly the centered Q **for those same visits**, up to rounding. This calculation requires no optimal values. Repeating it on an already centered tree must leave Q unchanged.

The table reports mean first-move regret on validation tasks. For each ranking, play the highest Q with uniform ties, then follow the optimal policy. The policy table above instead follows the search recommendation in every state. Halving can make those actions differ.

| Outcomes | Estimate | Visits | Original Q | Centered on Original Visits | New Centered Search |
|---:|---|---:|---:|---:|---:|
| 16 | Noisy | 6 | 0.100337 | 0.023592 | 0.023592 |
| 16 | Noisy | 384 | 0.005143 | 0.001818 | 0.001284 |
| 4 | Zero | 384 | 0.003749 | 0.004384 | 0.006546 |

In the last row, changing the backup alone costs 0.000635. The remaining 0.002162 comes from changing which edges received visits. On the centered trees, subtracting the contribution of subsequent choices reduces regret to 0.002989. Removing only the remaining chance contribution leaves 0.006465. This is a second effect of the [cost of exploration below an action](dispatch.md#attribute-the-budget-loss). Lower error from missing outcomes alone cannot guarantee better control. Keep both approaches available and compare them at the intended budget.

## Trace a Loss Back to a Decision

The [diagnostic](../../../examples/stochastic/_diagnose.rs) keeps the two sets of 64 tasks above, with four outcomes and the converged critic. It uses state zero as the starting point for each task. It compares 12 and 48 visits over 256 real transitions. The threshold for a change is `1e-10`. These results come from the ARM64 run. Each detailed example is the largest loss in its group.

| First Seed | Better | Worse | Tied | Mean Change | Largest Loss | Seed of Largest Loss |
|---:|---:|---:|---:|---:|---:|---:|
| 5200 | 33 | 23 | 8 | +0.05877 | 0.52007 | 5224 |
| 7300 | 37 | 16 | 11 | +0.12663 | 0.35564 | 7332 |

On seed 7332 the expected start value fell from 10.29648 to 9.94083. Only three recommendations changed. The [policy comparison](../../design/equivalence.md#explain-a-policy-change) evaluates each change after following the 48-visit policy to that decision and then using the 12-visit continuation. The residual after summing all states was below `1e-14` for both examples.

| State | Action at 12 | Action at 48 | Discounted Visits | Contribution |
|---:|---:|---:|---:|---:|
| 0 | 2 | 0 | 1.99425 | −0.00056 |
| 2 | 0 | 1 | 0.67846 | +0.06694 |
| 9 | 0 | 1 | 0.95035 | −0.42202 |

State 9 accounts for more than the total loss. At 12 visits the estimates for actions 0 and 1 were 9.68603 and 9.40308. Both received five visits. At 48 visits they received 20 each. The [tree decomposition](../../design/estimation.md) then gives these estimates against the converged critic.

| Action | Reference | Prediction Error | Later Decisions | Chance | Q at 48 |
|---:|---:|---:|---:|---:|---:|
| 0 | 9.80533 | 0 | −0.78976 | +0.10445 | 9.12002 |
| 1 | 9.40308 | 0 | −0.18809 | +0.01439 | 9.22938 |

The reference favors action 0 by 0.40224. Exploration below that action costs 0.60167 more than below action 1. Chance offsets 0.09006 of this difference. Removing chance alone on this tree still leaves the wrong ranking. Rerunning the whole search with centered outcomes leaves the wrong move at state 9 and costs another 0.05542 in start value. Restoring only action 0 at that state on every visit instead gains 0.38227. This intervention changes the distribution of future visits, so its gain differs from 0.42202.

On seed 5224 the largest contribution came from state zero at −0.56986. Restoring just that recommendation gained 0.58205. Here a fresh centered search also recovered the move, gaining 0.58219 from the whole policy. The two cases show why measuring a fresh allocation and a fixed tree separately matters.

### Preserve Both Proposals

For each task, [retain the union of recommended actions](../../design/equivalence.md#retain-moves-from-several-searches) and compute its best 256-step return by exact expectation. This takes extra work and uses the transition model. In the first group 19 of 64 tasks beat the better complete policy, with a mean gain of 0.01432 over all 64. In validation 22 of 64 beat it and the mean gain was 0.01893. No task lost more than `1e-10`. The script checks this bound even for tasks where both budgets made the same recommendations. It does not imply monotonic performance from simply increasing a simulation budget.

## Preserve Predictions in a Partial Tree

Can we recover a good value without calling the model again? [Revalue](../../design/planning.md#evaluate-the-same-tree-again) each saved tree under four rules. All use greedy interior decisions with uniform ties. They differ only when coverage is incomplete.

- **Observed** uses visited actions and the conditional mean over visited outcomes.
- **Chance** retains the predicted contribution of unseen outcomes. For an afterstate with initial value `Z`, give each visited outcome its original probability `p`. Add `p * (new Q - initial Q)` to `Z`. This requires a consistent afterstate prediction for an exact expectation.
- **Decision** lets the acting player keep the original value vector if its own coordinate exceeds the expected return of the visited policy and some actions remain unseen.
- **Both** uses the two corrections together. At full coverage both revert to the direct backup. Neither changes root eligibility.

[The experiment](../../../examples/stochastic/_completion.rs) repeats the same two sets of 64 cyclic tasks. It builds a fresh tree at each state and budget. **Played** follows the original recommendation. The other policies take the greedy root action after revaluation. Freeze all five policies, use uniform starts over the 16 states, and integrate the original transitions for 256 steps. The table gives mean loss relative to 256 optimal sweeps, in return units. Lower is better. Wins and losses compare Both with Played on validation seeds 7300 through 7363, ignoring absolute differences up to `1e-10`.

| Outcomes | Critic | Visits | Played | Observed | Chance | Decision | Both | Wins / Losses |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 4 | Zero | 48 | 0.16862 | 0.26922 | 0.15375 | 0.23306 | 0.14121 | 22 / 18 |
| 4 | Noisy | 6 | 0.95224 | 1.48364 | 0.50484 | 1.40740 | 0.44507 | 52 / 11 |
| 4 | Noisy | 48 | 0.11544 | 0.33970 | 0.18336 | 0.27428 | 0.13024 | 26 / 26 |
| 4 | Noisy | 384 | 0.01436 | 0.05541 | 0.02354 | 0.02716 | 0.01619 | 14 / 13 |
| 4 | Exact | 6 | 0.50230 | 1.01011 | 0.04909 | 0.99353 | 0.00000 | 62 / 0 |
| 4 | Exact | 12 | 0.15739 | 0.82788 | 0.47995 | 0.26959 | 0.00000 | 48 / 0 |
| 4 | Exact | 48 | 0.05149 | 0.23280 | 0.09604 | 0.13087 | 0.00000 | 40 / 0 |
| 16 | Zero | 384 | 0.02917 | 0.14248 | 0.00314 | 0.14760 | 0.00318 | 33 / 3 |
| 16 | Noisy | 384 | 0.04932 | 0.22424 | 0.01350 | 0.24872 | 0.01635 | 41 / 5 |
| 16 | Exact | 48 | 0.05716 | 0.17632 | 0.13969 | 0.03852 | 0.00000 | 47 / 0 |

With four outcomes and an exact critic, increasing the budget from 6 to 12 hurt 53 of 64 validation tasks under Chance. A visited outcome now leads to a decision with only a few explored moves. Greedy selection among these moves can be worse than the original estimate. Both avoided all these drops. With an exact critic it matched the optimal return to `1e-10` at all seven budgets for both widths on both seed sets.

### Why Exact Predictions Survive

Consider a single player with correct transition probabilities and rewards. Each real transition has an effective discount in `[0, gamma]`. Here `gamma <= 1`. Every live leaf and incomplete decision starts with an estimate within `epsilon` of the optimal value. Each afterstate starts with the expectation of a one-step backup against those same estimates. Every legal root action has a visit.

Work back from the leaves. The chance correction replaces exactly the visited terms in that expectation. The error of each action is at most `gamma * epsilon`, since every successor has error at most `epsilon`. At a fully explored decision the maximum preserves that bound. At a partial decision the retained prediction gives a lower bound of `V* - epsilon`. Neither the prediction nor a visited action can exceed `V* + epsilon`. This proves the induction on a finite search tree even when the underlying task has cycles.

A greedy root choice therefore loses at most `2 * gamma * epsilon` against the best action **with optimal continuation**, up to rounding. At zero error every root score is exact. The [tests](../../../examples/stochastic/_completion.rs) check the score bound per action. This reasoning requires greedy choices in one payoff coordinate, consistent expectations, and a value for the correct remaining horizon. It does not bound total loss after repeatedly acting on a noisy critic.

### When Preserving Predictions Hurts

With four outcomes, a noisy critic, and 48 visits, Both lost an extra 0.01480 on average relative to Played. The largest loss was 0.744706 on seed 7359. [Attributing the change](../../design/equivalence.md#explain-a-policy-change) over the same uniform starts assigns the entire loss to state 10. Its discounted visit count was 1.950823. The following margins are the revalued Q of action 0 minus that of action 2.

| Observed | Chance | Decision | Both | Optimal Continuation |
|---:|---:|---:|---:|---:|
| −0.479874 | −0.209412 | −0.239923 | +0.030539 | −0.398767 |

Both adjustments moved the margin in the same direction. Each alone left action 2 ahead. Their sum crossed zero and selected action 0. The noisy one-step margin was −1.047379, so even that estimate ranked the moves correctly before deeper backups. Keep the default readout for comparison and validate each change on held-out starts.

## Check a Batch on CPU and CUDA

[`completion.py`](../../../crates/device/bench/completion.py) constructs a separate cyclic model with 1,024 states and three legal choices at each one. Draw the desired Q values first and set `V` to the best action value at each state. A transition pays its action's Q plus a random term of zero conditional mean, less `0.875 * V(next)`. The Bellman backup against `V` therefore gives exactly the chosen Q in expectation. Each group of four outcomes has relative weights 4, 1, 2, 1. Shuffle all outcomes before assigning the weights.

Perturb the decision predictions by at most `epsilon` and compute the corresponding expectations at the afterstates. The [bound above](#why-exact-predictions-survive) applies to the greedy interior rule with both corrections. To check **all** root scores from the public API, use root temperature one. If the returned probabilities are `p` and their expected return is `v`, then `Q_i = log(p_i) + v - sum(p_j * log(p_j))` over the visited actions. A second call checks regret with a greedy root. In both cases the test requires a visit to every legal root action.

Install the [native wheel](../../design/device.md#call-rust-from-python) and NumPy. For the GPU build the wheel with the `cuda` feature. Add `--jax` with JAX installed to compare the six fields of the original search report. The four revaluations run in Rust. The timings include reading the policy and value arrays on the host. Adjust CPU affinity to the available cores.

```sh
export PYTHONPATH=research/jax:crates/bench/compare/python
JAX_PLATFORMS=cpu taskset -c 0-3 python crates/device/bench/completion.py --jax
JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false python crates/device/bench/completion.py --jax --cuda 0
```

The table gives medians in milliseconds over 12 rounds with 48 visits per root. JAX and Rust each start a new search on a ready model and return six arrays. JAX has the root predictions ready. Observed and Both measure separate Rust calls on a saved tree. They return policy and value targets with the default backups or both corrections. The order rotates between rounds. The [model preparation benchmark](../tables.md#rebuild-a-model-on-each-call) includes packing and transfer.

| Backend | Outcomes | Error Limit | JAX | Rust | Observed | Both |
|---|---:|---:|---:|---:|---:|---:|
| CPU | 4 | 0 | 77.323 | 5.920 | 0.6219 | 0.6729 |
| CPU | 4 | 0.25 | 73.504 | 6.170 | 0.5758 | 0.5898 |
| CPU | 16 | 0 | 136.281 | 9.010 | 0.7204 | 0.6557 |
| CPU | 16 | 0.25 | 117.198 | 8.967 | 0.6502 | 0.6296 |
| [HW6](../../../crates/bench/measurements/hardware.md) | 4 | 0 | 16.317 | 2.168 | 0.3663 | 0.3853 |
| HW6 | 4 | 0.25 | 16.312 | 2.178 | 0.3756 | 0.3911 |
| HW6 | 16 | 0 | 13.498 | 3.386 | 0.3434 | 0.3586 |
| HW6 | 16 | 0.25 | 13.724 | 3.421 | 0.3531 | 0.3800 |

Across six and 48 visits, the largest error in any recovered Q with both corrections was `6.66e-16` for exact predictions and 0.196 for perturbed predictions. The latter falls below the bound of 0.21875. With 16 outcomes and exact predictions, the mean regret at 48 visits fell from 0.014035 to zero. With perturbed predictions it fell from 0.016459 to 0.001184 for four outcomes and from 0.014398 to 0.000809 for 16 outcomes. These losses score the first move with optimal play thereafter. The earlier trajectory experiment also counts the cost of subsequent mistakes.
