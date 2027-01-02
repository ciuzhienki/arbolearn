# When More Search Helps

With the same 32 clusters, increasing MCTS from 32 to 256 visits per root recovered 16.97 points on CartPole with full observations, leaving a 32.34 point deficit against direct decisions. On Pendulum with position history the gain was 158.43 points. Two of its eight training blocks lost return despite improvement inside the model.

## Fixed Data and New Starts

The [protocol](budget-protocol.md) and [checksum](budget-protocol.sha256) predate the new fits. The [experiment](budget.rs) uses the [original procedure](README.md) with fresh training, diagnostic, and test streams. Each task has eight independent training blocks. Each fit supplies all controllers with the same clusters, rewards, and transition counts. Each controller faces the same 32 new starts per block. Each table entry below averages 256 episodes. Parentheses give standard errors across eight paired block differences.

**Direct** and both search budgets start from three maximizing sweeps. **Solved** uses the converged discounted model. Each controller commits one action per cluster before deployment. Read each difference as the later policy minus the earlier one.

| Task | View | Direct | 32 | 256 | Solved | Direct to 32 | 32 to 256 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CartPole | Position | 14.02 | 14.18 | 13.67 | 13.54 | 0.15 (1.95) | −0.51 (0.94) |
| CartPole | History | 28.14 | 23.04 | 23.74 | 33.89 | −5.10 (5.85) | 0.70 (4.49) |
| CartPole | Full | 92.53 | 43.22 | 60.19 | 89.44 | −49.31 (22.03) | 16.97 (7.09) |
| Pendulum | Position | −1,241.27 | −1,262.89 | −1,250.64 | −1,236.11 | −21.62 (21.01) | 12.25 (15.02) |
| Pendulum | History | −1,362.25 | −1,403.18 | −1,244.76 | −1,285.72 | −40.93 (88.40) | 158.43 (58.16) |
| Pendulum | Full | −1,286.16 | −1,386.55 | −1,369.78 | −1,333.68 | −100.39 (58.12) | 16.77 (77.04) |

## Where Return Changes

For each policy the [archive](../../../measurements/index.md#representation-aggregation) records three means from the same reset clusters. A is the discounted model value over 1,024 steps. B uses the same model with unit discount over the task limit. C is the actual undiscounted return at that limit. The [model evaluation](../../../../../src/rl/mdp/_policy.rs) integrates every possible successor. The real evaluation runs the controller in the original environment.

When increasing the budget, the change in C equals **ΔA + Δ(B − A) + Δ(C − B)**. The three terms measure the change under the planning objective, the effect of switching to the task scoring rule, and the change in the discrepancy between observed and predicted return. This identity does not isolate the source of a model error. Unobserved state, aggregation, sample variation, and the states visited by the policy can all matter.

The last four columns count blocks. Among the blocks losing real return, count those with lower A, higher B, and a smaller action gap on the fixed diagnostic stream. These conditions can overlap. Treat changes within ±10⁻⁶ as ties for these counts.

| Task | View | ΔA | Δ(B − A) | Δ(C − B) | Losses | Lower A | Higher B | Smaller Gap |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CartPole | Position | 0.01 (0.10) | −1.64 (1.89) | 1.13 (1.89) | 4 | 2 | 1 | 3 |
| CartPole | History | 0.15 (0.09) | 0.87 (1.83) | −0.32 (5.18) | 4 | 3 | 1 | 2 |
| CartPole | Full | 1.24 (0.78) | 9.57 (5.90) | 6.16 (8.16) | 2 | 1 | 1 | 0 |
| Pendulum | Position | 4.33 (0.73) | 43.64 (10.70) | −35.72 (16.06) | 4 | 0 | 4 | 4 |
| Pendulum | History | 11.20 (2.98) | 100.03 (31.96) | 47.19 (40.22) | 2 | 0 | 2 | 2 |
| Pendulum | Full | 4.97 (2.39) | 44.26 (23.29) | −32.45 (59.86) | 3 | 2 | 1 | 1 |

**Two failures with the same task and view.** On Pendulum with full observations, block 1 gained 8.61 points in A and 59.21 in B. It lost 279.86 in C, losing on all 32 starts. Block 5 lost 6.65 in A, 49.32 in B, and 246.09 in C. The first reversal appears only in the real environment. The second policy already scored worse inside its own model.

## Which Actions and States Get Visits?

A model action gap compares an action with the best one using the solved continuation. Each pair shows 32 → 256 visits. **Optimal share** counts root visits to actions within 10⁻⁶ of the model maximum. **Visit gap** weights the gaps by root visits. Both weight roots by fixed diagnostic frequency. **Fixed** and **Live** measure the gap of the recommended action, weighted respectively by random diagnostic observations and by the controller's real decisions. Live weights each step equally, so longer episodes carry more weight. TV is total variation between the two cluster distributions.

| Task | View | Optimal Share | Visit Gap | Fixed | Live | TV |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| CartPole | Position | 0.500 → 0.500 | 0.147 → 0.147 | 0.056 → 0.047 | 0.057 → 0.048 | 0.273 → 0.236 |
| CartPole | History | 0.501 → 0.501 | 0.165 → 0.165 | 0.057 → 0.043 | 0.070 → 0.046 | 0.400 → 0.410 |
| CartPole | Full | 0.500 → 0.500 | 1.178 → 1.178 | 0.483 → 0.408 | 0.482 → 0.443 | 0.423 → 0.445 |
| Pendulum | Position | 0.409 → 0.405 | 1.384 → 1.340 | 0.270 → 0.120 | 0.260 → 0.122 | 0.186 → 0.177 |
| Pendulum | History | 0.356 → 0.362 | 1.559 → 1.468 | 1.190 → 0.760 | 0.953 → 0.824 | 0.561 → 0.443 |
| Pendulum | Full | 0.368 → 0.360 | 1.441 → 1.440 | 1.148 → 0.841 | 1.061 → 0.925 | 0.576 → 0.521 |

- **CartPole with full observations.** Moving from direct decisions to 32 visits lost real return in seven blocks. All seven had lower discounted model value and larger fixed gaps. The extra budget reduced both mean action gaps relative to 32 visits.
- **Pendulum with position history.** Both adverse blocks at 256 visits had smaller fixed gaps and larger live gaps. In block 2 the fixed gap fell from 1.273 to 1.143 while the live gap rose from 0.861 to 0.997. All 32 starts lost return. The random diagnostic distribution obscured this deterioration.

## Does the Final Choice Matter?

The second readout picks the largest backed-up Q across **all** root actions, including any eliminated during halving. It reuses exactly the same tree. On CartPole, with two actions and equal root quotas, this changed zero decisions for every view and budget. The losses there survive this intervention. On Pendulum, with three actions, the readouts often disagreed. Each count below is out of 256 cluster decisions. Gains compare the alternative readout with the search recommendation at the same budget.

| Pendulum View | Changes at 32 | Gain at 32 | Changes at 256 | Gain at 256 |
| --- | ---: | ---: | ---: | ---: |
| Position | 230 | 1.21 (29.57) | 219 | −20.11 (29.19) |
| History | 197 | 166.25 (115.06) | 199 | 32.42 (113.16) |
| Full | 200 | 151.93 (57.08) | 189 | 156.40 (105.86) |

With full observations at 32 visits, changing the readout increased mean real return by 151.93 while reducing discounted model value by 12.02. There is no consistent advantage across views. More visits can change depth, allocation, and backed-up values together. These runs isolate the final choice only.

## Reproduce

Run from the repository root. Across 1,536 roots per method, direct decisions requested 3,840 recurrent predictions. The two search budgets requested 47,953 and 365,962. The additional readouts used none. The solved policy and the two expected returns use separate dynamic programming sweeps. The [checker](verify_budget.py) reports all paired contrasts. The `changed`, win, loss, and worst-start columns compare 32 visits and the solved policy with direct decisions, 256 visits with 32, and each alternative readout with its corresponding search. The direct row compares with itself. Block and start indices begin at zero.

```sh
d=crates/bench/compare/representation/aggregation
(cd "$d" && sha256sum --check budget-protocol.sha256)
csv=$(mktemp)
cargo run --locked --release -p arbolearn --example aggregation -- --budgets > "$csv"
python3 -BS "$d/verify_budget.py" "$csv"
```
