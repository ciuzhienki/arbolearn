# Do Bellman Errors Reveal Harmful Partitions?

**Bellman errors caught some losses that motion errors missed. They also rose on successful runs.** On Pendulum with full observations, reward error increased in all eight blocks. Six lost return under direct decisions and two gained. The size of the increase also gave inconsistent rankings across tasks and controllers.

This retrospective check reuses the [motion experiment](prediction.md) and its observed returns. It fits no new controller and makes no selection. The [diagnostic](bellman.rs) rebuilds both partitions on the original 4,096 transitions and scores the same 1,024 random transitions per block. Both training tables supported the observed actions for all 8,192 rows per task and view. The one missing pair in CartPole Position never appeared on validation. The [archive](../../../measurements/index.md#representation-aggregation) records coverage and squared error sums by action. Combine actions by row count.

## Shared Targets

For each partition predict a target by its training mean within each cluster and action. Both partitions use the same visible standardized coordinates z and target values on the original observations. Use observed displacement z′ − z as a control. The [Bellman probes](../../../../../docs/design/details/learning-systems.md) use r + 0.97 d V(z′), with d equal to zero at termination and one otherwise in these tasks. A time limit keeps the actual last observation and its continuation.

Test V = 0, V = ±1, and V = ±zⱼ over coordinates with positive training deviation. Average squared errors over both signs, then over active coordinates. For reward error e and discounted continuation error u, the mean of (e + u)² and (e − u)² equals e² + u². This separates the contribution of the continuation from reward. Motion error also averages over active coordinates and includes the observed motion at termination.

The targets use the original next observation. This checks how well the current partition predicts each backup. It omits further error from assigning the successor to another cluster. It also leaves other value functions, longer horizons, and the controller's state distribution untested.

## Error Changes

Each entry gives the mean squared error with predictive clustering minus that with raw clustering. Parentheses show paired standard errors across eight blocks. CartPole pays one per step, so its reward errors tie exactly. Pendulum always continues or reaches a time limit, so its constant probes tie the reward probe exactly. For CartPole the constant probes measure uncertainty about survival. Compare changes within a column and view because targets differ.

| Task | View | Motion | Reward | ±1 | Signed Coordinates |
| --- | --- | ---: | ---: | ---: | ---: |
| CartPole | Position | −0.000101 (0.000181) | 0 (0) | −0.002043 (0.001909) | 0.073456 (0.027980) |
| CartPole | History | −0.000807 (0.000340) | 0 (0) | 0.000932 (0.000946) | 0.086322 (0.026150) |
| CartPole | Full | −0.000693 (0.000062) | 0 (0) | 0.001160 (0.000519) | 0.120649 (0.032451) |
| Pendulum | Position | −0.000080 (0.000092) | 0.017728 (0.014952) | 0.017728 (0.014952) | 0.017848 (0.015184) |
| Pendulum | History | 0.002225 (0.000578) | 3.609569 (0.644364) | 3.609569 (0.644364) | 3.778396 (0.672181) |
| Pendulum | Full | 0.002476 (0.000590) | 3.915360 (0.661714) | 3.915360 (0.661714) | 4.092743 (0.686234) |

An average can hide disagreement across actions. In CartPole History block 2, the constant probe error fell by 0.001324 on the 549 rows with action 0 and rose by 0.005703 on the 475 rows with action 1. The weighted change was +0.001936.

## Which Changes Coincided with Lower Return?

**Losses / Gains** counts blocks with lower or higher observed return under predictive clustering. Each subsequent cell counts those losses and gains where the error also increased. **Motion** compares the two partitions on displacement. **Linear** gives the earlier comparison between the linear predictor and the mean change per action, before clustering. The return comparisons and these four error comparisons had no exact ties.

Parentheses give an exploratory ranking check added after inspecting the signs. The area under the ROC curve (AUC) is the fraction of loss and gain pairs where the loss had the larger increase in error, with half credit for ties. N/A means all blocks lost return. Pairs reuse the same eight blocks.

| Task | View | Policy | Losses / Gains | Linear | Motion | ±1 | Signed Coordinates |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| CartPole | Position | Direct | 5 / 3 | 0 / 0 (0.33) | 1 / 1 (0.40) | 0 / 1 (0.13) | 5 / 3 (0.33) |
| CartPole | Position | MCTS | 2 / 6 | 0 / 0 (0.33) | 0 / 2 (0.25) | 0 / 1 (0.83) | 2 / 6 (0.75) |
| CartPole | History | Direct | 4 / 4 | 0 / 0 (0.19) | 1 / 2 (0.56) | 3 / 2 (0.62) | 4 / 4 (0.50) |
| CartPole | History | MCTS | 6 / 2 | 0 / 0 (0.58) | 2 / 1 (0.58) | 4 / 1 (0.42) | 6 / 2 (0.50) |
| CartPole | Full | Direct | 1 / 7 | 0 / 0 (0.86) | 0 / 0 (1.00) | 1 / 5 (0.71) | 1 / 7 (0.00) |
| CartPole | Full | MCTS | 2 / 6 | 0 / 0 (0.83) | 0 / 0 (0.83) | 2 / 4 (0.67) | 2 / 6 (0.17) |
| Pendulum | Position | Direct | 3 / 5 | 1 / 1 (0.40) | 1 / 1 (0.80) | 2 / 5 (0.53) | 2 / 5 (0.53) |
| Pendulum | Position | MCTS | 4 / 4 | 1 / 1 (0.50) | 1 / 1 (0.44) | 3 / 4 (0.25) | 3 / 4 (0.31) |
| Pendulum | History | Direct | 8 / 0 | 0 / 0 (N/A) | 7 / 0 (N/A) | 8 / 0 (N/A) | 8 / 0 (N/A) |
| Pendulum | History | MCTS | 6 / 2 | 0 / 0 (0.42) | 5 / 2 (0.50) | 6 / 2 (0.50) | 6 / 2 (0.50) |
| Pendulum | Full | Direct | 6 / 2 | 0 / 0 (0.50) | 5 / 2 (0.42) | 6 / 2 (0.58) | 6 / 2 (0.58) |
| Pendulum | Full | MCTS | 7 / 1 | 0 / 0 (0.43) | 6 / 1 (0.00) | 7 / 1 (0.29) | 7 / 1 (0.29) |

- **CartPole History.** For both policies the constant probes caught two more losses than Motion with the same number of false alarms. For MCTS the AUC was only 0.42. Omitting one block at a time gave 0.17 to 0.67.
- **Pendulum History, block 5.** Motion error fell by 0.000075 and reward error rose by 1.11. Direct decisions lost 377.38 points and MCTS lost 393.92. Yet in block 2 reward error rose by 2.54 while MCTS gained 229.61.
- **CartPole Full, block 0.** The same partition change gained 422.19 points under direct decisions and lost 29.41 under MCTS. A score that ignores the chosen controller cannot distinguish these outcomes. The perfect Motion ranking for direct decisions rests on one adverse block.

## Reproduce

The [checker](verify_bellman.py) joins each block to the [original returns](../../../measurements/index.md#representation-aggregation). It preserves missing support and ties and reports the ranking range when omitting one block. This replay needs no search or new evaluation starts.

```sh
d=crates/bench/compare/representation/aggregation
cargo test --locked -p arbolearn --example aggregation
csv=$(mktemp)
cargo run --locked --release -p arbolearn --example aggregation -- --bellman > "$csv"
python3 -BS "$d/verify_bellman.py" "$csv"
```
