# When More Search Chooses a Worse Job

The [dispatch example](../../../crates/burn/examples/dispatch.rs) schedules four jobs on one machine. Shorter jobs should run first. This gives an exact check on each move, each backed-up value, and each complete plan. The simulator uses the same code as the real task. The reference order plays no role in learning or allocating visits.

After 20 rounds, teaching from the largest Q in a 16-visit tree gave an average cost **0.438% above optimum** on new queues. PPO alone gave 3.354%. Yet on frozen actors the same rule chose worse jobs at 16 visits than at eight. The tree sometimes stops exploring a job while its estimate is still too high. A second effect persists at much larger budgets, even after removing all errors in leaf predictions.

## Train and Then Discard the Tree

```sh
cargo run --manifest-path crates/burn/Cargo.toml --example dispatch -- --compare 20 47
cargo run --manifest-path crates/burn/Cargo.toml --example dispatch -- --audit 20 47
cargo run --manifest-path crates/burn/Cargo.toml --example dispatch -- --budget 20 47
```

Durations are independent uniform draws between 0.1 and 1. Serving job `a` costs its duration times the number of jobs still present. The episode cost sums completion times. The greedy trained actor alone schedules 512 new queues with evaluation seed 3753. Report `100 × (mean cost / mean optimal cost − 1)`. Lower is better.

Each round collects four real steps from each of 64 runners with the stochastic actor. All methods perform 16 optimizer updates. The networks have 48 hidden units, learning rate 0.0025, and unit discount. PPO uses lambda one. The other four methods [reanalyze the collected states](../../../crates/burn/examples/dispatch/search.rs) with the current actor and critic, then fit policy and value targets. They share starting weights and queues. Actions and later observations can diverge during training.

A [separate 80-round experiment](ppo/README.md) changes how PPO chooses its return horizon. On 32 fresh seeds, fixing the first action during calibration reduced scheduling costs on 29 seeds. Full returns still gave lower average costs at both training budgets.

| Teacher | Evidence | Label |
|---|---|---|
| PPO | Actual actions and rewards | On-policy update |
| OneStep | Try every pending job once, then use the critic | Highest Q |
| Sampled | Four draws with replacement from the actor at each node | Highest Q among evaluated slots |
| Tree | Enumerate pending jobs, using the actor as the prior | Highest Q among evaluated slots |
| Recommended | Same enumeration and search as Tree | Job recommended by the search |

The three trees use 16 visits, sequential halving at the root, tracking below it, and zero root noise. Enumerated trees search forced moves too. A sampled menu can contain several copies of one job. The [shared target code](../../design/equivalence.md#choose-one-rule-for-the-root) preserves those slots and shares mass across tied maxima. `Target::Recommended` puts all mass on the recommended action and uses its value.

Mean percentage above optimum ± one standard error across training seeds 47, 98, 171, 241, 308, 412, 535, and 622. Each column of results uses the same evaluation set. The last two columns count extra simulator transitions and seconds of training at 20 rounds, with 5,120 real steps and 320 optimizer updates. Times come from debug builds on a CPU worker with Rust 1.100.1. They exclude scoring.

| Teacher | 10 Rounds | 20 Rounds | 40 Rounds | Model Steps | Seconds |
|---|---:|---:|---:|---:|---:|
| PPO | 12.198 ± 0.941 | 3.354 ± 0.475 | 0.661 ± 0.111 | 0 | 0.837 |
| OneStep | 12.088 ± 1.113 | 12.504 ± 0.888 | 8.519 ± 0.884 | 12,800 | 0.913 |
| Sampled | 8.439 ± 1.182 | 2.768 ± 0.719 | 0.263 ± 0.047 | 62,133 | 1.909 |
| Tree | 1.874 ± 0.300 | 0.438 ± 0.063 | 0.109 ± 0.014 | 39,824 | 1.634 |
| Recommended | 2.336 ± 0.287 | 0.528 ± 0.090 | 0.120 ± 0.015 | 39,645 | 1.637 |

At 20 rounds Tree beat PPO and Sampled on all eight seeds. It needed about twice the training time of PPO. In a separate paired run alternating the order of Tree and Recommended, the Tree means reproduced at all three budgets. Recommended won two of eight pairs at 20 rounds. Its mean excess over Tree was 0.090 ± 0.114 percentage points. The experiment gives little evidence to choose between the two labels for training. Both the policy and the critic change when switching labels.

## Separate Missing Actions from Wrong Rankings

`--audit` freezes each trained model. From 128 new queues with seed 872119 it creates every subset with at least two pending jobs, or 1,408 roots. The planner seed is 98131. Moving a job of duration `t` ahead of a shorter job of duration `u` adds `t − u` to the cost. Summing these increases gives the exact **first-move regret** when subsequent choices are optimal. This is in units of time, separate from the percentages above.

Average regret under the target distribution splits into the smallest regret among returned slots and the excess over that minimum. The first term measures the cost of missing a better job. The second measures how well the teacher used the available jobs. Zero-probability slots count toward coverage.

With the OneStep actor from seed 47 after 20 rounds the greedy actor lost 0.213242 per root. OneStep lost 0.198573 despite seeing every action. With those same weights Sampled lost 0.189955, including 0.182349 from missing actions. Tree lost 0.018104. A poor proposal can keep a better move out of a small menu. For a small enumerable action set, use [`Enumerated`](../../../src/rl/planning/proposals/_enumerated.rs) to test this directly.

## Attribute the Budget Loss

`--budget` trains Tree and keeps the model fixed. At each budget it starts a fresh tree with the same root seeds. Halving can change the allocation schedule from the first round. The [audit](../../../crates/burn/examples/dispatch/budget.rs) checks that every root action received a visit and accounts for every visited edge. Means below use three separately trained actors per row group, seeds 47, 98, and 171. The related subsets within each queue share durations.

| Training Rounds | Visits | Highest Q | Recommended | From Eliminated Jobs | Exact Predictions | Optimal Choices Below Root |
|---:|---:|---:|---:|---:|---:|---:|
| 20 | 8 | 0.002968 | 0.001857 | 0.001699 | 0.000636 | 0.002168 |
| 20 | 16 | 0.012743 | 0.000685 | 0.012282 | 0.000331 | 0.007867 |
| 20 | 32 | 0.002782 | 0.000214 | 0.002700 | 0.000284 | 0.002736 |
| 40 | 8 | 0.001740 | 0.000669 | 0.001057 | 0.000693 | 0.000835 |
| 40 | 16 | 0.005422 | 0.000261 | 0.005214 | 0.000078 | 0.003372 |
| 10 | 32 | 0.001926 | 0.001390 | 0.000595 | 0.001389 | 0.000522 |
| 10 | 64 | 0.002225 | 0.001841 | 0.000041 | 0.002125 | 0.000177 |
| 10 | 128 | 0.002611 | 0.002130 | 0.000477 | 0.002436 | 0.000060 |

The exact predictions column removes critic errors from the observed backups. The last removes the cost of suboptimal actions below the root. Both keep the observed visit counts. They diagnose ranking errors on the existing tree. Running a different critic during search could also change allocation.

For this deterministic task write `V*` for negative optimal cost and `g(a)` for first-move regret. Let `B` be signed prediction error propagated through the visits and `L` be loss from choices below a node. Write `b(a)` and `l(a)` for the corresponding child terms multiplied by the transition discount. Both are zero at terminals. The tree includes the prediction once when expanding a node.

```text
N = 1 + sum_a n(a)
B = (prediction − V* + sum_a n(a) b(a)) / N
L = sum_a n(a) (g(a) + l(a)) / N
V = V* + B − L
Q(a) = V* − g(a) + b(a) − l(a)
```

The [shared model diagnostic](../../design/estimation.md#explain-a-finished-model-tree) reports `predictions = b` and `choices = −l` here. The audit checks rewards and discounts against `EdgeView::backup` and reconstructs node values and Q within `1e-9`. It then ranks by `Q − b` or `Q + l`. The effects on the chosen job need not add up because the winner can change.

1. **An eliminated job can retain an optimistic Q.** At 20 rounds, 96.4% of the 16-visit loss came from jobs outside the final halving survivors. For seed 47 at zero-based root 575, eight visits gave job 1 three visits and Q −1.39094. Job 2 received one visit and Q −1.47698. At 16 visits job 1 had seven visits and Q −1.45289. Job 2 had only two, yet its Q was −1.44324. Its true cost penalty of 0.83074 was hidden by a positive critic error of 0.89804 and a loss below it of only 0.01119. The recommendation retains the effect of elimination. A new ranking by Q alone restores that job to contention.
2. **The better branch can pay more for exploration.** At ten rounds, seed 47, root 712, raising the budget from 32 to 64 switched from job 3 to job 2. Both received 27 visits. Job 3 was better by 0.22623 but lost 0.25302 to choices below it, against 0.01850 for job 2. Their critic errors were −0.06704 and −0.05567. At 128 visits across three models, replacing the predictions still left regret of 0.002436. Removing losses below the root left 0.000060. The recommendation also declined over this range.

## Keep a Verified Schedule

A deterministic task with an exact simulator offers a stronger option. Start a [`RolloutPlan`](../../design/continuous.md#preserve-a-known-path) with the greedy actor's complete schedule. Try each first job and finish with that actor. After each budget, try one line per root job following the most visited continuation in the tree. `try_prefix` fills any missing tail with the actor. Only the simulated total return decides whether to replace the saved schedule. The optimum is used afterwards to check the result.

Over the three 20-round fits, mean **whole schedule** regret fell from 0.006872 to 0.002398 after trying each first job and to 0.000658 after all six budgets from 4 through 128. The audit checks every root for a decrease in saved return. It spent 71,680 extra transitions across 1,408 roots per fit in addition to the six searches. The guarantee applies to executing the saved sequence under the same deterministic dynamics and objective. First-move regret can still rise. For random dynamics, hidden state, or a learned simulator, evaluate on independent episodes. The [Pendulum experiment](continuous.md#attribute-each-lost-point) shows how much a change of continuation alone can cost.
