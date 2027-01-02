# When More Visits Delay Braking

The [cart](../../../crates/burn/examples/braking.rs) can push left, coast, or push right. It stops within 0.13 of the origin at speed at most 0.12. Each step pays the reduction in distance less 0.04. Stopping adds 1.2. Crossing 1.6 in either direction costs 1 and ends the run. Evaluation stops after 24 steps. The simulator and controller see the same two single-precision inputs. The real cart keeps double-precision state between actions.

## Hold the Model Fixed

Train the [double estimator](../learning.md#separate-the-selector-and-critic) on seeds 4901 through 4932. Give each fit the same 128 unseen starts from seed 77331. The direct greedy controller averaged **125.656 stops** and **1.709735** undiscounted return. [Finishing immediately](../../../crates/burn/examples/braking/offline.rs) whenever possible raised these to **127.031** and **1.743001**. With seed 934 on a separate set of starts from 94213 the corresponding counts were only 63 and 87. Looking ahead one step stopped all 128 carts with either a learned or a zero continuation on both sets of starts.

The [planner](../../../crates/burn/examples/braking/offline/planning.rs) uses the same motion function, discount 0.95, uniform action priors, sequential halving, a packet size of one, and zero noise. **Fitted** uses the maximum online Q for a live state. **Zero** gives no credit until a visit observes the reward. The zero column uses a single evaluation on the 128 starts, since it does not depend on training. Entries are mean undiscounted returns.

| Visits per Decision | Fitted | Zero |
|---|---:|---:|
| One step each | 1.757260 | 1.760478 |
| 3 | 1.757260 | 1.760478 |
| 6 | 1.774390 | 1.778670 |
| 12 | 1.783384 | 1.775972 |
| 24 | 1.782790 | 1.769174 |
| 48 | 1.778612 | 1.778085 |
| 96 | 1.780391 | 1.778039 |

Three visits give each action its one-step return. Additional visits change which rewards have been observed, which actions are sampled below the root, and how much each prediction contributes. All settings here reached the goal except six visits with fitted leaves, which had four timeouts in 4,096 runs.

## Find the First Changed Decision

The [audit](../../../crates/burn/examples/braking/offline/budget.rs) replays each pair from the same start. At their first disagreement, solve the actual remaining task for each of the two actions. The discounted difference between these optimal continuations measures the cost of that first change if both policies were perfect afterwards. Subtract this difference from the observed change to measure the effect of their later mistakes. Include unchanged episodes as zeros.

The solver explores actions in order of immediate reward. At position `x` the remaining improvement in absolute distance is at most `abs(x)`, even under discounting. The cart earns at most one bonus and must pay at least one step cost if any steps remain. This bounds its future return by `abs(x) + 1.16`. Tests compare pruning against exhaustive enumeration through seven steps, including timeouts.

For zero leaves, raising the budget from 12 to 24 lowered the mean return on all three sets of starts. The standard errors over 128 paired episodes for the undiscounted change were 0.002217, 0.002367, and 0.001781 in table order.

| Starts | Discount | Changed | First Change Worse | Total Change | First | Later |
|---|---:|---:|---:|---:|---:|---:|
| 94213 | 1 | 30 | 20 | −0.003711 | −0.002747 | −0.000965 |
| 94213 | 0.95 | 30 | 21 | −0.008098 | −0.009785 | +0.001687 |
| 77331 | 1 | 32 | 25 | −0.006798 | −0.005946 | −0.000852 |
| 77331 | 0.95 | 32 | 29 | −0.011091 | −0.014940 | +0.003849 |
| 32145 | 1 | 31 | 28 | −0.007099 | −0.006618 | −0.000481 |
| 32145 | 0.95 | 31 | 29 | −0.010753 | −0.016740 | +0.005988 |

### A Reversal with Equal Visits

Take episode 12, turn 2 on starts 94213, counting from zero. The cart was at 0.66356545 moving left at 0.18738483. With 22 steps left, pushing left was worth **1.582043** and coasting **1.427708** at discount 0.95. Without discounting the gap was still 0.076882 in favor of pushing left.

Both contenders received five visits and then ten. [Tree inspection](../../design/planning.md#compare-a-tree-with-a-reference) uses a fresh exact continuation at each simulated successor, starting from its rounded observation. The program checks each stored transition and requires an absolute reconstruction error below `1e-10`. The two error terms measure the effect of frontier predictions and the choices made below the root relative to this reference.

| Budget | Action | Q | Prediction Error | Choice Error | Greedy Backup |
|---|---|---:|---:|---:|---:|
| 12 | Push left | 0.321500 | −1.108547 | −0.151996 | 0.368172 |
| 12 | Coast | 0.218000 | −1.165286 | −0.044422 | 0.501443 |
| 24 | Push left | 0.344257 | −1.025169 | −0.212617 | 0.464337 |
| 24 | Coast | 0.414119 | −0.934039 | −0.079550 | 1.393519 |

Coasting found a path to the stopping bonus. Its prediction penalty shrank by 0.23125, compared with only 0.08338 for pushing left. The extra simulations also made worse choices after pushing left. Together these effects raised the coasting estimate by 0.19612 and its rival by only 0.02276. Even taking the best visited continuation would prefer coasting. The unvisited continuations matter.

## Change the Readout Only

Keep search allocation fixed. **Search** plays its recommendation. **Root** chooses a maximum among the original root Q values. **Visits** and **Greedy** also choose a maximum at the root, after [recomputing the visited subtree](../../design/planning.md#evaluate-the-same-tree-again) under the named interior rule. Both discard the initial estimate at each expanded decision. The policies plan again at every real move. Each entry is the mean return followed by the total timeouts in 32 fits × 128 starts.

| Budget | Search | Root | Visits | Greedy |
|---|---:|---:|---:|---:|
| 6 | 1.77439 / 4 | 1.77697 / 2 | 1.76855 / 1 | 1.77384 / 3 |
| 12 | 1.78338 / 0 | 1.78302 / 0 | 1.72663 / 38 | 1.71485 / 89 |
| 24 | 1.78279 / 0 | 1.78276 / 0 | 1.75927 / 20 | 1.75700 / 36 |
| 48 | 1.77861 / 0 | 1.77861 / 0 | 1.77442 / 0 | 1.78133 / 5 |

At 12 visits, changing the root alone left all 4,096 episodes successful. Greedy interior backups lost 0.06853 ± 0.00729 return relative to search across the 32 fits. All 89 timeouts ended with at least eight consecutive coasting steps. With 48 visits the greedy backup gained 0.00272 ± 0.00198 but still missed five stops. Of the 38 timeouts after visit weighting at budget 12, 29 ended in coasting and the other nine in alternating opposite thrusts. The default planner keeps its original recommendation.

A separate check changed **both** the 32 training seeds and the 128 starts. At budget 12 the timeouts were 0, 0, 10, and 25 in table order. The changes in return relative to search were −0.04024 ± 0.00446 for visit weighting and −0.03389 ± 0.00575 for greedy backups. At 48 visits greedy backups gained 0.00336 ± 0.00177 and still timed out four times. These standard errors describe variation over fits for a fixed set of starts.

- **Postponed action.** At budget 12 the greedy readout of fit 4901 pushed left once and coasted 23 times in episode 5. At the last decision the cart was at 0.44860 with speed below 0.000064. Search valued pushing left at 0.93799 and coasting at 0.83380. Greedy backups gave 0.91601 and 1.00338. After coasting the tree expected to push left next. Planning again made the same deferral attractive. With 24 visits at this state the greedy preference reversed.
- **Oscillation.** With fit 4931, visit weighting and budget 12, episode 7 alternated thrusts for the last 21 moves. In the last tree, pushing right had only one visited reply. It received its full value, while the other two actions averaged three different replies. Recomputing the tree raised the rightward action above both alternatives. At 24 visits all three replies were present and this action ranked last.
- **An ordinary search can stall too.** In episode 35 with fit 4911 the cart coasted 20 times and reached position 0.132071 with speed 0.000031. At six visits the planner scored 0.93550 for pushing left and 0.96644 for coasting. Only one reply to a left push had been visited. Both three and twelve visits preferred pushing left from that state.

## Reproduce

Use the default Burn CPU backend. The audit runs the zero predictor once per set of starts. It also compares fitted search at 24 and 48 visits for every training seed. Timings depend on the machine. These commands need no Python, JAX, or GPU.

```sh
cargo test --locked --manifest-path crates/burn/Cargo.toml --features search --example braking
cargo run --locked --manifest-path crates/burn/Cargo.toml --features search --example braking -- \
    --offline-plan --eval 94213 934
cargo run --locked --manifest-path crates/burn/Cargo.toml --features search --example braking -- \
    --offline-plan --eval 77331 $(seq 4901 4932)
cargo run --locked --manifest-path crates/burn/Cargo.toml --features search --example braking -- \
    --offline-plan --eval 32145 $(seq 16741 16772)
```
