# How Much Search to Use When Replaying a Trajectory

In [offline braking](learning.md#offline-return-targets), keep the 4,096 recorded transitions and change the evaluator at the end of a real step. The [training example](../../crates/burn/examples/braking/offline/priority/windows.rs) passes sampled windows to [`reanalyze_starts`](../../src/rl/returns/_reanalyze/_windows.rs). It merges overlapping successor requests before computing each return. A minibatch still updates only the recorded first actions, including repeated draws with their importance weights. All reported test episodes play the greedy network without search.

## Compare Three Successor Evaluators

- `Double` selects by online Q and evaluates with the target network.
- `Root` expands every legal action once and evaluates the simulated children with the same Double DQN snapshot. The simulator sees the same rounded state as the network. In this deterministic task the labels agree within `1e-5` with a three-visit tree limited to one transition. All three children can share a batch.
- `Search` uses six visits and the same leaf evaluator. It can go deeper at the cost of further calls to the model.

The suffix `Retrace` uses up to four recorded transitions with λ = 0.8. `Retrace` alone uses the network evaluator. Ratios use the recorded behavior probability on the real path. Imagined transitions never supply those ratios. `TreeBackup` omits the behavior denominator. Before softening, a deterministic greedy target makes the two trace rules agree on this data.

Use a batch of 64, γ = 0.95, a target refresh every 64 updates, linear priorities with a floor, and full importance correction. After 256 updates anneal the learning rate and set the backup to 10% epsilon-greedy as in the [schedule experiment](learning.md#separate-the-rate-from-the-root-rule). Changing teachers leaves the optimizer, data, and random streams intact. Changing targets can change later priority draws.

On 128 development fits (96400 through 96527), `RootRetrace` reached 119.25 stops out of 128 after 64 updates, compared with 95.03 for `Double`. At 256 updates `Root` reached 127.28 stops against 123.15 for `Double` and 122.83 for `Search`. Use this panel to choose a fixed checkpoint at 256 updates for a new comparison.

## Check New Fits

Use 256 training seeds, each with its own set of 128 evaluation starts. Entries are mean successful stops per fit. Times are median cumulative training milliseconds on one Arm core, including replay and teacher calls but excluding data collection and evaluation. Methods are rotated across seeds.

| Evaluator | Stops at 64 | Stops at 256 | Stops at 1,024 | Reward at 256 | Reward at 1,024 | Milliseconds at 256 / 1,024 |
|---|---:|---:|---:|---:|---:|---:|
| Double | 91.65 | 124.96 | 125.25 | 1.6599 | 1.6797 | 45.49 / 177.32 |
| Retrace | 99.89 | 126.02 | 124.11 | 1.6850 | 1.6545 | 70.57 / 262.47 |
| Root | 116.24 | 126.83 | 123.40 | 1.6981 | 1.6378 | 73.08 / 269.50 |
| Search | 117.55 | 123.52 | 122.76 | 1.6263 | 1.6282 | 214.63 / 789.36 |
| Root for 64 updates then Double | 116.24 | 126.34 | 125.25 | 1.6894 | 1.6787 | 53.89 / 185.85 |
| Root for 256 updates then Double | 116.24 | 126.83 | 122.13 | 1.6981 | 1.6151 | 73.20 / 205.12 |
| Double, keep greedy | 91.65 | 124.96 | 122.94 | 1.6599 | 1.6310 | 45.15 / 176.02 |
| Root, keep greedy | 116.24 | 126.83 | 122.73 | 1.6981 | 1.6222 | 73.18 / 264.69 |

At the chosen checkpoint `Root` gained 1.86 ± 0.47 stops over `Double` at equal updates. Against `Double` trained for 1,024 steps it gained 1.58 ± 0.53 stops and 0.0184 ± 0.0095 reward. At 256 updates the gain over six visits was 3.31 ± 0.55 stops and 0.0717 ± 0.0098 reward. Standard errors use one paired difference per fit.

Continuing `Root` from 256 to 1,024 updates lost 3.43 ± 0.70 stops. The count rose on 32 fits and fell on 104. Keeping the original greedy rule throughout lost a further 0.67 ± 0.42 stops against the softened rule. Switching back to the network after 256 updates lost 1.27 ± 0.84. Neither intervention explained away the late drop. The number of learner updates and the number of visits per backup are separate budgets.

## Spend an Episode Budget on Checkpoints

Use 256 new seeds (98000 through 98255). Keep policies at 32, 64, 128, 192, 256, 384, 512 and 1,024 updates. Select by the mean validation reward from the simulator. Uniform allocation uses the same starts for all eight policies. [Sequential halving](../design/learning.md#divide-a-validation-budget-among-checkpoints) begins with at least two visits per policy, aims to retain two finalists and uses new common starts in each phase. Start validation at the test seed plus 1,009. After all choices, score each policy on the 128 reserved test starts. No validation transitions enter replay.

| Trainer | Validation Episodes | Equal Reward | Halving Reward | Paired Gain ± SE | Mean Timeouts, Equal / Halving |
|---|---:|---:|---:|---:|---:|
| Double | 16 | 1.61670 | 1.61670 | 0 | 5.086 / 5.086 |
| Double | 64 | 1.70889 | 1.71796 | +0.00906 ± 0.00478 | 1.348 / 0.883 |
| Double | 256 | 1.72575 | 1.72863 | +0.00288 ± 0.00152 | 0.496 / 0.367 |
| Root | 16 | 1.69449 | 1.69449 | 0 | 1.625 / 1.625 |
| Root | 64 | 1.72767 | 1.73357 | +0.00590 ± 0.00222 | 0.445 / 0.184 |
| Root | 256 | 1.73726 | 1.73776 | +0.00050 ± 0.00072 | 0.074 / 0.086 |

The 16-episode row checks consistency. The schedule exhausts its budget on coverage. Both methods chose the same checkpoint for every fit. At 64 episodes the `Root` choice from halving gained 0.03709 ± 0.00471 reward over always using the 256-update checkpoint and 0.07743 ± 0.00890 over always taking the last one. Uniform validation recovered much of this too. At 256 episodes halving had slightly more timeouts for `Root` despite a higher mean reward. The selection objective rewards fast stops as well as success.

This comparison measures a decision after training. It pays for the entire 1,024 updates and for simulator access during validation. With neither resource available the fixed 256-update result answers a different question.

## Reproduce

Use the CPU backend with one worker. Run from the repository root.

```sh
export RAYON_NUM_THREADS=1
cargo build --locked --release --manifest-path crates/burn/Cargo.toml --features cpu-fast --example braking
brake=${CARGO_TARGET_DIR:-burn/target}/release/examples/braking
for seed in $(seq 96400 96527); do
    "$brake" --priority-windows --eval "$((11813351 + 10061 * (seed - 96400)))" "$seed"
done
for seed in $(seq 97000 97255); do
    "$brake" --priority-depth --eval "$((13977389 + 12251 * (seed - 97000)))" "$seed"
done
for seed in $(seq 98000 98255); do
    "$brake" --priority-select --eval "$((15746639 + 17359 * (seed - 98000)))" "$seed"
done
```
