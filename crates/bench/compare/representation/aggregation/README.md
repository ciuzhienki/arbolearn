# Does Search Help after State Aggregation?

MCTS lowered mean return relative to direct decisions in **10 of 12 comparisons** on CartPole and Pendulum. Neither positive difference exceeded its standard error. The [experiment](aggregation.rs) learns a partition from unlabeled observations, then uses the recorded rewards and transitions to plan on that partition. Its conclusions apply to this model, search budget, and task distribution.

Three follow-ups vary the [search budget and final action](budgets.md), [check decisions on separate episodes](crossfit.md), and [cluster predicted motion](prediction.md). Each uses fresh training data and evaluation starts.

## What the Agents See

The [protocol](protocol.md) and its [checksum](protocol.sha256) predate the first fit. Each of eight blocks per task supplies 4,096 random training transitions, 1,024 independent random diagnostic transitions, and 32 fresh starts shared by all controllers. Each fit standardizes current observations on training data alone. [K-means](../../../../../src/learning/_kmeans.rs) sees only these vectors. Actions, rewards, boundaries, and next observations enter [model estimation](../../../../../src/rl/mdp/_empirical.rs) after the centers freeze.

- **Position** uses cart location and pole tilt or the cosine and sine of the pendulum angle.
- **History** adds displacement since the previous observation. Pendulum uses the signed angle between successive unit vectors. At reset every displacement is zero.
- **Full** adds the current velocities to position using the public observation.

A true terminal leads to a separate absorbing state with zero continuation. At a time limit the model retains the final cluster and its continuation. The model has no clock and plans with discount 0.97. The real score sums undiscounted rewards up to 500 steps on CartPole and 200 on Pendulum. All controllers use the same action set per task, including the three torques −2, 0, and 2 on Pendulum.

## Returns on Fresh Starts

Three maximizing sweeps from zero supply the same initial estimates to [direct one-step decisions](../../../../../src/rl/planning/_one_step.rs) and [MCTS](../../../../../src/rl/planning/finite.rs). Each computes one action per cluster offline. During evaluation each step requires just a nearest-center query and a table lookup. The **Solved** column uses value iteration on the same estimated model to residual at most 10⁻⁹. A uniform policy averaged 22.16 on CartPole and −1,209.54 on Pendulum.

Each row averages 256 starts. Gain is MCTS minus direct return. SE is the standard error of eight paired block means. Distance is the mean squared distance to the closest center on the random diagnostic stream. Compare distances only within a task and view.

| Task | View | Centers | Distance | Direct | MCTS | Solved | Gain | SE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CartPole | Position | 8 | 0.3851 | 15.55 | 13.14 | 13.77 | −2.41 | 1.52 |
| CartPole | Position | 32 | 0.1298 | 17.86 | 16.12 | 20.10 | −1.75 | 1.78 |
| CartPole | History | 8 | 0.9975 | 23.23 | 24.27 | 27.00 | 1.04 | 9.84 |
| CartPole | History | 32 | 0.4772 | 30.35 | 22.85 | 31.66 | −7.50 | 8.52 |
| CartPole | Full | 8 | 1.0210 | 74.21 | 22.94 | 62.98 | −51.27 | 20.36 |
| CartPole | Full | 32 | 0.4915 | 89.45 | 52.77 | 94.30 | −36.68 | 14.66 |
| Pendulum | Position | 8 | 0.1184 | −1,276.78 | −1,291.52 | −1,289.48 | −14.74 | 27.66 |
| Pendulum | Position | 32 | 0.0079 | −1,216.01 | −1,204.27 | −1,223.64 | 11.75 | 19.80 |
| Pendulum | History | 8 | 0.7704 | −1,378.51 | −1,420.83 | −1,347.46 | −42.31 | 27.48 |
| Pendulum | History | 32 | 0.1823 | −1,272.96 | −1,441.55 | −1,040.36 | −168.59 | 55.81 |
| Pendulum | Full | 8 | 0.7697 | −1,408.10 | −1,470.13 | −1,415.80 | −62.03 | 45.05 |
| Pendulum | Full | 32 | 0.1830 | −1,314.94 | −1,451.89 | −1,292.37 | −136.95 | 117.14 |

**History carries different information on the two tasks.** In the [environment](../../../../envs/src/classic.rs), CartPole updates position with the previous velocity. Displacement therefore misses the most recent acceleration. With 32 centers, history raised MCTS return by 6.73 points relative to position alone (SE 4.07) but trailed full observation by 29.92 points (SE 9.20). Pendulum updates the angle with the new angular velocity. The physical angle change is at most 0.4 radians per step. After the first step dividing the signed angle change by 0.05 recovers current angular velocity up to rounding. The initial speed remains hidden at reset. Separate fits can assign different actions even when the two views carry nearly the same information. With 32 centers Pendulum history beat full observation by 10.33 points under MCTS, with SE 83.41.

**Identical visible inputs can require opposite actions.** A separate CartPole test resets the cart at rest with zero tilt and angular velocities of ±5.2. Both positions and initial displacement histories match exactly. Across all eight three-action sequences for each start, only the correct first push earns a third reward. The two correct pushes are opposite. These constructed starts lie outside the default reset distribution.

## Where the Proxies Fail

- **Distance.** Moving from 8 to 32 centers reduced distance in all 48 paired fits. Real return fell in 16 for direct decisions, 17 for MCTS, and 8 for the solved policy. On CartPole with full observations in block 4, distance fell from 0.758 to 0.336 and direct return fell from 191.56 to 88.41.
- **Model value.** The [archive](../../../measurements/index.md#representation-aggregation) averages action gaps over the random diagnostic stream in each block. The gap is the best action value minus the chosen action value with the solved model continuation. MCTS reduced this gap in 25 fits, yet in 10 of those it also reduced real return. On Pendulum with full observations and 32 centers in block 1, the gap fell from 1.397 to 1.220 while MCTS lost on all 32 starts. The largest loss was 913.44 points on start 6, counting from zero. Diagnostic states follow random actions and can differ from the states a controller visits.
- **Cost.** Every fit allocates 1,024 MCTS visits, giving 128 per cluster at 8 centers and 32 at 32 centers. Across the panel each planner initialized 1,920 roots. Direct decisions requested 4,800 recurrent rows and MCTS requested 93,968. Every cluster had at least one example of each action. The smallest count per pair fell from 7 to 1 on CartPole and from 54 to 8 on Pendulum. More centers reduce average support and visits per root while increasing the cost of each assignment. The controllers share training data and physical limits. Their computational costs differ.

## Reproduce

Run from the repository root. The [checker](verify.py) reconstructs the comparisons from all 96 block rows, checks coverage and work, and accepts an optional replay for byte comparison. The `limit` columns count time limits, excluding natural termination even on the final step. Only one CartPole evaluation of a fitted controller survived to truncation. Pendulum always runs to its limit.

```sh
d=crates/bench/compare/representation/aggregation
(cd "$d" && sha256sum --check protocol.sha256)
cargo test --locked -p arbolearn --example aggregation
csv=$(mktemp)
cargo run --locked --release -p arbolearn --example aggregation > "$csv"
python3 -BS "$d/verify.py" "$csv"
```
