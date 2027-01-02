# Distill Search with a Second Prediction

A student can agree with its teacher on most random transitions and still lose control. On CartPole with all sensors, the policy agreed with MCTS on 95.46% of decisions. It averaged 17.72 steps on new starts, against 22.08 for random actions and 86.86 for MCTS. Adding motion prediction reduced this student's return in all eight blocks. Keep the second objective optional. The [next study](collection/README.md) holds the objective fixed and changes which states receive labels.

[UNREAL](https://arxiv.org/abs/1611.05397) shares representations with auxiliary objectives. [Lyle et al.](https://proceedings.mlr.press/v130/lyle21a.html) relate the learned features to the transition operator for temporal difference methods. [Work on auxiliary target policies](https://arxiv.org/abs/2204.00565) motivates specifying the behavior behind a forecast. Our [experiment](../../../../burn/bench/auxiliary.rs) trains a supervised student on discrete search recommendations and uses the next observation as a second label. There is no temporal difference update.

## Real Returns

The [protocol](protocol.md) and [checksum](protocol.sha256) predate training. Each block shares teacher labels and initial policy weights across views and students. The Position view omits velocity. History adds the last displacement and Full supplies velocity. Students with the Position objective reconstruct the current position in any view.

Policy uses only cross entropy. Longer continues the same fit up to a similar matrix multiplication budget. Motion predicts two standardized changes. Shuffled permutes the pairs of changes before fitting. All joint fits add one mean squared error to cross entropy. The [shared learner](../../../../burn/src/supervised.rs) takes one Adam step per batch. A [frozen root policy](../../../../burn/src/_inference/policy.rs) selects actions from the class head.

The effect is Motion minus Policy in undiscounted reward. Standard errors use eight independent block differences. Blocks and Starts count wins and losses out of eight blocks and 256 starts respectively. Ties count toward neither. Worst is the most adverse change on one paired start.

| Task and View | Policy | Longer | Motion | Shuffled | Position | Effect ± SE | Blocks | Starts | Worst |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cart Position | 9.75 | 9.73 | 9.72 | 9.73 | 9.71 | -0.035 ± 0.011 | 0/5 | 0/9 | -1.00 |
| Cart History | 16.98 | 17.04 | 16.09 | 16.43 | 16.52 | -0.891 ± 0.141 | 0/8 | 11/86 | -9.00 |
| Cart Full | 17.72 | 17.80 | 17.06 | 17.23 | 17.17 | -0.660 ± 0.117 | 0/8 | 8/107 | -6.00 |
| Pendulum Position | -1233.49 | -1238.56 | -1233.48 | -1244.17 | -1234.86 | +0.007 ± 4.327 | 4/3 | 41/30 | -539.42 |
| Pendulum History | -1258.97 | -1252.57 | -1305.48 | -1274.20 | -1271.46 | -46.510 ± 20.425 | 2/6 | 35/108 | -1327.67 |
| Pendulum Full | -1258.97 | -1252.58 | -1296.12 | -1268.69 | -1268.24 | -37.148 ± 21.917 | 2/6 | 35/108 | -1304.65 |

All first comparisons use the same 32 starts per block. The 448 adverse pairs remain in the [archive](../../../measurements/index.md#representation-auxiliary). Pendulum with position alone gained 0.007 on average. The standard error was 4.327. The sample provides little evidence of an improvement. With histories or full sensors, both auxiliary controls also lost mean return. Shuffling keeps the target distribution, and reconstruction keeps a predictable target. Neither guarantees matched gradient magnitudes.

## Prediction on Unseen Random Trajectories

Accuracy gives the percentage matching the MCTS recommendation. CE gives cross entropy in natural units. Both compare Policy with Motion after 12 epochs. Motion and Shuffled report mean squared error against the true next displacement. Position reports a different target. The [reader](review.py) averages over independent fits. The archive also retains epochs 4 and 8 and the extended policy fit.

| Task and View | Accuracy | Joint Accuracy | CE | Joint CE | Motion MSE | Shuffled MSE | Position MSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cart Position | 87.40 | 86.96 | 0.2861 | 0.2972 | 0.6243 | 0.9446 | 0.0079 |
| Cart History | 92.11 | 91.58 | 0.1787 | 0.2032 | 0.1400 | 0.9466 | 0.0142 |
| Cart Full | 95.46 | 94.24 | 0.1344 | 0.1653 | 0.0114 | 0.9479 | 0.0147 |
| Pendulum Position | 72.53 | 72.36 | 0.7582 | 0.7609 | 0.7754 | 0.7757 | 0.0007 |
| Pendulum History | 86.33 | 85.30 | 0.4011 | 0.4227 | 0.0277 | 0.7751 | 0.0048 |
| Pendulum Full | 86.35 | 85.30 | 0.4011 | 0.4228 | 0.0276 | 0.7749 | 0.0048 |

CartPole advances each position by 0.02 times its incoming velocity. With all sensors the auxiliary task largely reconstructs information already present. On Pendulum the new angular speed depends on torque. The behavior action stays hidden, so the student can only learn the conditional mean of the displacement under the random policy. See the [simulators](../../../../envs/src/classic.rs) and [tests](../../../../burn/bench/auxiliary/teacher.rs). Pendulum history and full sensors give nearly identical diagnostics. The history is incomplete at reset.

## Which Actions Did the Teacher Recommend?

The first two columns come from deployment. The other columns describe 4,096 separate diagnostic roots per task. Switches count changes after reversing only the legal order at the root. Equal Q counts exact ties among all actions. Below Max Q counts recommendations with some higher empirical Q. Shorter counts recommendations with a smaller discounted path length than the mean of their alternatives. The last two columns subtract that unweighted mean from the selected action at each root.

| Task | Random | Teacher | Switches | Equal Q | Below Max Q | Shorter | Q Gap | Length Gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cart | 22.08 | 86.86 | 511 | 511 | 0 | 0 | +1.0822 | +1.0822 |
| Pendulum | -1246.03 | -1139.79 | 0 | 0 | 3905 | 0 | -1.7672 | +0.3662 |

[Sequential halving](../../../../../src/search/_root/_play.rs) prioritizes completed visits among eligible candidates. A previously eliminated action can keep a higher raw Q when further visits expose the survivor to more costs. Selection, depth, and returns are coupled. On Pendulum the recommended action has greater average exposure to negative rewards. CartPole rewards every step with one, so its estimated return equals the discounted length. This statistic combines actual survival with the extent of simulation before the zero bootstrap.

The [path calculation](../../../../burn/bench/auxiliary/paths.rs) uses [one traversal](../../../../../src/search/_outcome/_revalue/_backups.rs) with four reward columns. Let Q(r) be the value on the frozen tree. For an additive change c, linearity of the empirical backup gives Q(r + c) − Q(r) = cL where L = Q(1) − Q(0). The zero column removes contributions from unchanged leaf predictions. The largest reconstruction residual was below 3 × 10⁻¹⁴ for both the original Q and the shift by one. A [follow-up](horizon/README.md) compares these frozen rankings with new searches and real scores at three budgets. Dividing returns by length would remove the survival objective on CartPole.

## Work

Train, Check, and Reverse count simulated transitions consumed for 16,384 training roots, 4,096 diagnostic roots, and 4,096 reversed roots per task. These roots are shared. Teacher Steps and Teacher Simulations charge for closed-loop evaluation. Each student column totals real decisions across all three views. Each decision needs one prediction row. The model still computes any auxiliary head during deployment.

| Task | Train | Check | Reverse | Teacher Steps | Teacher Simulations | Policy | Longer | Motion | Shuffled | Position |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cart | 567484 | 140248 | 140248 | 22235 | 877844 | 11382 | 11412 | 10976 | 11111 | 11110 |
| Pendulum | 2097152 | 524288 | 524288 | 51200 | 6553600 | 153600 | 153600 | 153600 | 153600 | 153600 |

A 12-epoch fit sees 24,576 examples in 768 batches and scores 1,536 diagnostic rows. Longer continues to 16 epochs for CartPole and 15 for Pendulum, with one extra check. Forward matrix multiply-adds per example equal 32 times the sum of input and output widths. This count excludes losses, gradient computation, and Adam. The two joint controls match Motion in network size and updates. No timing or backend comparison follows from this study.

## Repeat

Run from the repository root. The learner and the experiment use Rust. The independent report reader uses the Python standard library. Omit `--raw` to review only the checked archive. A new machine or math backend can change individual actions and break byte equality.

```sh
d=crates/bench/compare/representation/auxiliary
(cd "$d" && sha256sum -c protocol.sha256 blocks.sha256)
export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cargo run --release --locked --manifest-path crates/burn/Cargo.toml \
  --no-default-features --features cpu-fast,search --example auxiliary > results.jsonl
python3 -BS "$d/review.py" --readme --raw results.jsonl
python3 -BS "$d/review.py" --losses
```
