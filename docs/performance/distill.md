# What Changes When the Teacher Searches Longer?

On a fixed set of 128 Othello positions, a student trained on visit counts chose **78.8** optimal moves on average with eight visits in both training and evaluation. With 32 visits in both places this fell to **75.8**. Keeping the student fixed and increasing its evaluation budget actually helped. The loss came from changing the teacher's labels.

## Separate the Two Budgets

The [Rust experiment](../../crates/burn/examples/othello/decisions/distill.rs) uses the [six- and seven-empty positions](residual.md#which-values-to-teach) from seed 2718. Solve the 512 training and 128 test positions. Train a teacher from seed 2026 on optimal moves and one uniformly sampled child value per position per epoch. Use a width of 16, one block, four epochs, batches of 32, and Adam at 0.002. Seeds 731 and 1231 choose batch order and child examples.

For each training root, add Gumbel noise with seed 2026 plus its index. Use the same draw across budgets and transforms. Read `training_targets()` and `targets_with(Rule::Visits)` from **one tree**. The former uses the improved policy. The latter divides the visits by the budget. Keep the same solved child values for the teacher and every student. The only teaching signal that changes is the policy.

Fit each student from scratch with seeds 2026 through 2030. Evaluate the same student at every budget using the standardized transform, the Pgx terminal rules, and zero noise. Budget zero here means the first legal maximum of the network policy. This matches `Selection::Mode` and changes the old example's last-maximum tie break. Positive budgets use the search recommendation.

Each entry gives mean optimal moves out of 128 on four CPU workers. Each row uses the same five students for all four evaluations. The teacher is a single fit. The [test positions](../../crates/burn/examples/othello/diagnosis.rs) and their children are disjoint from the training positions and their children.

| Training Policy | Teacher Visits | Direct | 8 Visits | 32 Visits | 128 Visits |
|---|---:|---:|---:|---:|---:|
| Teacher | n/a | 75 | 78 | 82 | 93 |
| Standardized improved | 8 | 74.0 | 75.2 | 77.8 | 91.2 |
| Standardized improved | 32 | 72.8 | 76.0 | 79.0 | 92.4 |
| Standardized improved | 128 | 73.0 | 77.8 | 79.0 | 93.8 |
| Standardized visits | 8 | 67.0 | 78.8 | 78.6 | 88.0 |
| Standardized visits | 32 | 63.2 | 73.2 | 75.8 | 90.8 |
| Standardized visits | 128 | 68.2 | 75.2 | 77.4 | 93.6 |
| Gumbel improved | 8 | 75.4 | 77.2 | 79.4 | 90.8 |
| Gumbel improved | 32 | 74.2 | 75.6 | 78.6 | 95.2 |
| Gumbel improved | 128 | 73.6 | 78.8 | 79.2 | 91.6 |
| Gumbel visits | 8 | 71.4 | 76.2 | 78.2 | 92.0 |
| Gumbel visits | 32 | 68.6 | 74.8 | 79.2 | 91.0 |
| Gumbel visits | 128 | 69.2 | 77.2 | 75.4 | 90.2 |

The standardized visit student lost 5.6 moves when its teacher went from 8 to 32 visits with evaluation held at 8. The new student then gained 2.6 moves when its own budget rose to 32. Net change −3.0. The reverse order gives −0.2 and −2.8. At 128 evaluation visits the larger teacher budget gained 2.8 moves. GPU training on [HW6](../../crates/bench/measurements/hardware.md) with cuDNN inference also lost ground at matched budgets, from 78.8 to 76.8, then reached 92.8 at 128. The GPU fits used their own weights.

## Exchange the Policy and Value Heads

The [paired experiment](../../crates/burn/examples/othello/decisions/distill/swap.rs) calls [`ActorCritic`](../../src/driver/_actor_critic.rs) at every expansion. It takes action order and priors from one student and the fixed-coordinate value from another. Each head keeps its own encoder. This avoids assuming that hidden features are interchangeable.

| Evaluation Visits | Both from 8 | Policy from 32 | Value from 32 | Both from 32 |
|---:|---:|---:|---:|---:|
| 0 | 67.0 | 63.2 | 67.0 | 63.2 |
| 8 | 78.8 | 74.0 | 76.6 | 73.2 |
| 32 | 78.6 | 77.0 | 76.6 | 75.8 |
| 128 | 88.0 | 91.2 | 89.8 | 90.8 |

At eight visits, changing the policy costs 4.1 moves averaged over both orders of substitution. Changing the value costs 1.5. The teacher's visit mass on optimal actions actually rose from 0.5437 to 0.5843. The new student's mean optimal mass also rose slightly from 0.45576 to 0.46243. But its most likely action was optimal less often. Its mean sum of squared probabilities rose from 0.23204 to 0.26230. The mean squared error over all legal test children rose from 0.89598 to 0.92003. Both heads train the shared encoder, so fixed critic labels do not fix the fitted critic.

Repeat with eight fresh pairs of dataset and teacher seeds, 9200 through 9207, and 7220 through 7227. Each pair uses five matched student starts. At eight evaluation visits the changes by split were +1.8, +3.0, −1.8, −0.4, −2.8, +0.2, +4.0, and +0.6 moves. The mean rose from 80.275 to 80.850. At 32 it rose from 83.825 to 85.175 and at 128 from 98.500 to 99.325. The original loss depends on the sample and teacher. Repeated fits on one split share the same test positions.

## Check the Teacher Itself

The [teacher audit](../../crates/burn/examples/othello/decisions/distill/audit.rs) measures probability on optimal actions under the standardized transform. The training and test rows below use **noisy teacher labels**. Student evaluation above uses no noise.

| Target or Intervention | 8 Visits | 32 Visits | 128 Visits |
|---|---:|---:|---:|
| Improved, train | 0.81422 | 0.75388 | 0.82148 |
| Improved, test | 0.53759 | 0.61352 | 0.69055 |
| Greedy Q, train | 0.68359 | 0.56250 | 0.74609 |
| Remove prediction errors | 0.99609 | 0.94434 | 0.88672 |
| Remove own decision errors | 0.69141 | 0.72656 | 0.76367 |
| Remove opponent decision errors | 0.79492 | 0.79883 | 0.89648 |
| New search with exact values | 0.97439 | 0.99220 | 0.99803 |
| New search with lambda 0.5 | 0.80789 | 0.78136 | 0.75395 |
| New search with lambda 0 | 0.78666 | 0.76827 | 0.73315 |

The three removal rows use [`value_breakdown`](../../src/search/_outcome/_breakdown.rs) on **unchanged visits**. Subtract one signed contribution from each visited Q, then apply the same greedy rule with fractional ties. Every edge must reconstruct the original Q to within `1e-11`. A missed reply by the opponent overstates a line. An inferior move by the root player understates it. Removing either contribution helps at 32, and the largest recovery here comes from removing prediction errors. These interventions can interact.

The last three rows start fresh searches on training positions and measure improved targets. Replacing the critic everywhere with the solver while preserving the learned priors changes subsequent allocation too. With `GameModel` and `LambdaModel`, lambda one reproduces the original labels exactly. Lower values limit how far later decisions affect the backup. They help at 32 and hurt at 128. Neither this control nor the split replication supports a universal budget cap.

## Reproduce

```sh
export RAYON_NUM_THREADS=4
cargo build --release --manifest-path crates/burn/Cargo.toml --features cpu-fast --example othello
crates/burn/target/release/examples/othello --distill-grid
crates/burn/target/release/examples/othello --distill-audit
crates/burn/target/release/examples/othello --distill-swap
crates/burn/target/release/examples/othello --distill-swap-confirm
```

Adjust the binary path if `CARGO_TARGET_DIR` is set. Use `--distill 32` for the four targets at one teacher budget. For HW6 with cuDNN 9, replace `--features cpu-fast` with `--no-default-features --features cuda-fast,search`. The runs above use Rust 1.100.1 and Burn 0.22.1 without Python. See the [longer endgame comparison](training.md) for a different corpus and a paired replay with JAX.
