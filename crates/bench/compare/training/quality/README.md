# Longer Training on Fixed Control Replays

After 1,024 updates, Rust and both JAX variants chose the same greedy actions in all 24 FrozenLake and inventory trials. **CliffWalking remained unreliable on all three implementations.** Rust reached the goal in 3 of 12 trials, native JAX in 4, and JAX with matching optimizer controls in 3. The controls reduced the number of trials with a numerical failure from 20 to 13 across all tasks. They did not eliminate differences in policy quality.

## What Changed

The [protocol](protocol.md) extends the [64-update comparison](../supervised/controls/guard/control/README.md) to 1,024 updates. Each run starts from the original initialization. The [controller](run.py) generates fresh samples from the same deterministic stream, so the extension adds data and updates together. The experiment cannot separate those two effects.

We used the same Rust executable, GPU model, and driver. For all 36 cases the initial weight digest, legal action order, features, and replay prefix digest matched the earlier candidate. The prefix covers the first 64 batches, including rewards, discounts, successor states, and targets. All 2,304 Rust losses in those batches matched bit for bit. DQN and Double DQN share the data and starting parameters for each task and seed. Seeds run from 8501 to 8506. Batch size and hidden width are 17 and 31 for FrozenLake, 1 and 33 for inventory, and 128 and 127 for CliffWalking.

The [Rust worker](../../../../burn/bench/q_control.rs) and [JAX worker](../control_jax.py) use resident f32 inputs, checked gradients, [Huber loss](../../../../burn/src/dqn.rs) with threshold one, Adam at 0.004, and a target refresh every seven updates. The last refresh occurs at update 1,022. Rust replays a CUDA graph and JAX runs a compiled scan. Each submits 128 groups of eight updates before collecting losses at the end of the fit.

**Native** uses JAX powers for the Adam corrections and a step counter for target refresh. **Controls** uses a [resident schedule](../control_groups.py) of learning rates, f32 corrections from integer powers, scaled epsilon, and refresh flags. The controller runs Native first. Both use JIT and the highest matrix multiplication precision. Changing these controls can also change compiler choices. This experiment cannot isolate one instruction or measure speed.

An [independent repeat](repeat/README.md) of all 12 CliffWalking cases reproduced Rust's losses, final Q values, and network digests bit for bit. Each JAX mode changed one start from success to a loop. Native's 4 successes fell to 3 and Controls went from 3 to 2. These first-run differences cannot rank implementations or isolate the effect of matching Adam controls. The worker obtains Q values and weight digests from separate training requests.

## Policy Quality

Each cell gives **start return / mean return / Q RMSE**, averaged over six seeds. The [Rust evaluator](../../../../burn/bench/q_control/problem.rs) chooses the first maximum in each legal order. It computes expected discounted return on the exact transition model for 256 decisions at discount 0.95. Mean return starts uniformly across states with legal actions. Q RMSE compares all legal action values to f64 value iteration. Initial uses untrained Rust predictions. Optimal uses the greedy policy from the rounded f32 targets. Its small Q error reflects rounding. The 64 Steps column comes from the earlier archive.

| Task | Method | Initial | 64 Steps | Rust | Native | Controls | Optimal |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lake | DQN | 0.00962784 / 0.047078 / 0.335336 | 0.0600354 / 0.192461 / 0.140562 | 0.088766 / 0.242781 / 0.0604113 | 0.088766 / 0.242781 / 0.0604113 | 0.088766 / 0.242781 / 0.0604113 | 0.180472 / 0.298917 / 6.37245e-09 |
| lake | Double DQN | 0.00962784 / 0.047078 / 0.335336 | 0.0600354 / 0.192461 / 0.136967 | 0.0827786 / 0.237588 / 0.0570994 | 0.0827786 / 0.237588 / 0.0571646 | 0.0827786 / 0.237588 / 0.0570988 | 0.180472 / 0.298917 / 6.37245e-09 |
| inventory | DQN | -1.25998 / -1.38645 / 10.4599 | 2.2672 / 1.60815 / 10.3644 | 10.4107 / 9.83974 / 6.12472 | 10.4107 / 9.83974 / 6.12476 | 10.4107 / 9.83974 / 6.12472 | 11.7934 / 11.2115 / 2.59711e-07 |
| inventory | Double DQN | -1.25998 / -1.38645 / 10.4599 | 2.2672 / 1.60815 / 10.3648 | 10.4107 / 9.83974 / 5.93091 | 10.4107 / 9.83974 / 5.93094 | 10.4107 / 9.83974 / 5.93091 | 11.7934 / 11.2115 / 2.59711e-07 |
| cliff | DQN | -679.999 / -224.15 / 30.6078 | -20 / -18.5785 / 27.2626 | -18.4557 / -10.3798 / 0.9651 | -18.2888 / -11.2669 / 1.05366 | -18.4557 / -10.7143 / 0.927494 | -9.73316 / -6.25693 / 6.74233e-07 |
| cliff | Double DQN | -679.999 / -224.15 / 30.6078 | -20 / -18.5785 / 27.26 | -16.7445 / -8.6446 / 0.740199 | -15.3508 / -8.30717 / 0.642322 | -16.7445 / -9.77493 / 0.736147 | -9.73316 / -6.25693 / 6.74233e-07 |

For [CliffWalking](../../../../envs/src/grid.rs), each count is the number of seeds reaching the goal from the start within 256 decisions. The reviewer independently traces the deterministic paths from all 37 live states, applies the reset and penalty after a fall, and checks both returns against the evaluator.

| Task | Method | Initial | 64 Steps | Rust | Native | Controls | Optimal |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cliff | DQN | 0 | 0 | 1 | 1 | 1 | 6 |
| cliff | Double DQN | 0 | 0 | 2 | 3 | 2 | 6 |

All 12 longer Rust runs improved the mean return on CliffWalking. Nine still entered a loop from the start. The optimal targets reached the goal on every seed. The task therefore has a successful greedy policy with this legal action order. The two estimators differ in how they choose the next action for the bootstrap. DQN uses the target network and Double DQN uses the online network. Both evaluate that action with the target network. Neither estimator consistently found a successful policy.

Batch size and hidden width also vary across tasks. The results cannot identify a cause specific to the environment or to the implementation. All learners here update their bootstrap targets. The [target experiment](targets/README.md) separately tests the effect of changing those targets on the same data.

## Paired Changes

For each seed subtract the named comparison from Rust at 1,024 updates. Higher returns and lower Q RMSE are better. Entries show the median paired change and a two-sided sign interval for the population median. With six independent pairs the interval spans the observed extremes with at least 96.875% marginal coverage under the sign model. It has no adjustment for multiple comparisons. Worse / Better counts losses and wins on mean return and omits ties. Each estimator reuses the same six seeds, so the 36 trials do not give 36 independent replications.

| Task | Method | Against | Start | Mean | Q RMSE | Worse / Better |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| lake | DQN | 64 steps | 0.0308 [-0.09104, 0.1269] | 0.04985 [-0.04241, 0.1974] | -0.07187 [-0.1322, -0.05509] | 2 / 4 |
| lake | DQN | Native | 0 [0, 0] | 0 [0, 0] | 3.854e-09 [-7.295e-09, 3.773e-08] | 0 / 0 |
| lake | DQN | Controls | 0 [0, 0] | 0 [0, 0] | -4.798e-09 [-1.383e-08, 9.76e-09] | 0 / 0 |
| lake | Double DQN | 64 steps | 0.01284 [-0.09104, 0.1269] | 0.03426 [-0.04241, 0.1974] | -0.07585 [-0.1339, -0.05117] | 2 / 3 |
| lake | Double DQN | Native | 0 [0, 0] | 0 [0, 0] | -1.943e-08 [-0.0004022, 1.102e-05] | 0 / 0 |
| lake | Double DQN | Controls | 0 [0, 0] | 0 [0, 0] | -6.221e-09 [-3.081e-08, 4.038e-06] | 0 / 0 |
| inventory | DQN | 64 steps | 7.371 [1.528, 16.27] | 7.134 [1.217, 16.85] | -4.264 [-7.848, 0.3067] | 0 / 6 |
| inventory | DQN | Native | 0 [0, 0] | 0 [0, 0] | -3.486e-05 [-7.762e-05, -2.088e-05] | 0 / 0 |
| inventory | DQN | Controls | 0 [0, 0] | 0 [0, 0] | 3.1e-06 [2.675e-07, 8.738e-06] | 0 / 0 |
| inventory | Double DQN | 64 steps | 7.371 [1.528, 16.27] | 7.134 [1.217, 16.85] | -4.377 [-7.844, -0.3197] | 0 / 6 |
| inventory | Double DQN | Native | 0 [0, 0] | 0 [0, 0] | -3.617e-05 [-4.976e-05, -2.125e-05] | 0 / 0 |
| inventory | Double DQN | Controls | 0 [0, 0] | 0 [0, 0] | 2.928e-06 [1.494e-08, 6.944e-06] | 0 / 0 |
| cliff | DQN | 64 steps | 0 [0, 9.266] | 7.695 [5.745, 12.23] | -26.41 [-26.72, -25.75] | 0 / 6 |
| cliff | DQN | Native | 0 [-10.27, 9.266] | -0.01937 [-3.611, 5.382] | -0.07753 [-0.9773, 0.6819] | 3 / 3 |
| cliff | DQN | Controls | 0 [0, 0] | 0 [-1.55, 3.087] | -0.0337 [-0.2809, 0.7036] | 1 / 2 |
| cliff | Double DQN | 64 steps | 0 [0, 10.27] | 9.765 [8.266, 12.16] | -26.48 [-26.7, -26.39] | 0 / 6 |
| cliff | Double DQN | Native | -0.5005 [-9.266, 10.27] | -0.7838 [-2.056, 2.041] | 0.1062 [-0.1123, 0.3222] | 4 / 2 |
| cliff | Double DQN | Controls | 0 [-10.27, 9.266] | 0.8585 [-3.131, 5.95] | 0.03378 [-0.1726, 0.1487] | 1 / 5 |

## Numerical Agreement

An element falls outside tolerance when the absolute gap exceeds `5e-6 + 5e-5 * abs(JAX)`. The first table compares the first 64 losses with the short Rust candidate across all 36 cases. Maximum gives the largest absolute gap. Rust contributes the exact prefix checks above.

| Model | Losses at 1 to 64 | Bit Differences | Outside | Maximum |
| --- | --- | ---: | ---: | ---: |
| Rust | 2304 | 0 | 0 | 0 |
| Native | 2304 | 2027 | 0 | 3.7193e-05 |
| Controls | 2304 | 1495 | 0 | 4.7684e-06 |

First Loss gives the earliest f32 bit difference and the earliest difference outside tolerance across the six seeds. Loss numbers start at one and each loss precedes its update. `none` marks an empty set. Losses, Q, Online, and Target give **number of elements outside tolerance / maximum absolute gap**. They cover the full loss trace, final legal Q values, and the two final parameter vectors. Actions gives the number of changed state decisions across seeds and the number of seeds with any action change.

| Task | Method | JAX | First Loss | Losses | Q | Online | Target | Actions |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| lake | DQN | Native | 1 / none | 0 / 1.12e-07 | 0 / 2.38e-07 | 0 / 1.76e-06 | 0 / 1.76e-06 | 0 / 0 |
| lake | DQN | Controls | 1 / none | 0 / 1.49e-08 | 0 / 1.19e-07 | 0 / 3.87e-07 | 0 / 3.87e-07 | 0 / 0 |
| lake | Double DQN | Native | 1 / 181 | 203 / 7.96e-05 | 76 / 0.0018 | 729 / 0.0104 | 704 / 0.00894 | 0 / 0 |
| lake | Double DQN | Controls | 1 / 525 | 6 / 2.99e-05 | 16 / 7.09e-05 | 246 / 0.00164 | 245 / 0.00164 | 0 / 0 |
| inventory | DQN | Native | 1 / 496 | 4 / 4.43e-05 | 0 / 9.54e-05 | 0 / 4.71e-06 | 0 / 4.68e-06 | 0 / 0 |
| inventory | DQN | Controls | 1 / none | 0 / 1.57e-05 | 0 / 1.72e-05 | 0 / 1.43e-06 | 0 / 1.43e-06 | 0 / 0 |
| inventory | Double DQN | Native | 1 / 501 | 18 / 4.96e-05 | 0 / 6.87e-05 | 0 / 4.77e-06 | 0 / 4.77e-06 | 0 / 0 |
| inventory | Double DQN | Controls | 1 / none | 0 / 1.53e-05 | 0 / 1.34e-05 | 0 / 1.43e-06 | 0 / 1.43e-06 | 0 / 0 |
| cliff | DQN | Native | 1 / 152 | 5024 / 0.22 | 888 / 3.69 | 37562 / 1.37 | 37568 / 1.38 | 93 / 6 |
| cliff | DQN | Controls | 1 / 164 | 3746 / 0.188 | 868 / 1.85 | 36795 / 0.811 | 36736 / 0.815 | 49 / 5 |
| cliff | Double DQN | Native | 1 / 143 | 5042 / 0.35 | 888 / 2.64 | 37620 / 1.59 | 37610 / 1.6 | 91 / 6 |
| cliff | Double DQN | Controls | 1 / 188 | 4423 / 0.274 | 886 / 2.27 | 37551 / 0.794 | 37551 / 0.796 | 94 / 6 |

For each measure, count trials where only Native differs from Rust, only Controls differs, both differ, or neither differs. Numerical differences require at least one element outside tolerance. Policy compares all greedy actions. Start and Mean compare the evaluator outputs.

| Measure | Native Only | Controls Only | Both | Neither |
| --- | --- | ---: | ---: | ---: |
| Losses | 8 | 1 | 12 | 15 |
| Q | 2 | 1 | 12 | 21 |
| Online | 2 | 1 | 12 | 21 |
| Target | 2 | 1 | 12 | 21 |
| Any numerical failure | 8 | 1 | 12 | 15 |
| Policy | 1 | 0 | 11 | 24 |
| Start | 3 | 0 | 3 | 30 |
| Mean | 3 | 0 | 9 | 24 |

Some losses differed before the first Adam update. All losses through step 64 stayed within tolerance. The first failure with Native came at step 143 on CliffWalking, Double DQN, seed 8503. Rust gave 4.7180543 and Native gave 4.7183752. With Controls the first failure came at step 164 on CliffWalking, DQN, seed 8505. Rust gave 6.2858181 and Controls gave 6.2854362.

Eight trials passed all numerical checks with Controls after failing with Native. One changed in the other direction. On FrozenLake, Double DQN, seed 8502, the first loss outside tolerance came at step 525 with Controls. The final greedy actions still matched. On CliffWalking, switching between the two JAX variants changed at least one greedy action in all 12 cases and changed whether the policy reached the goal in five.

## Adverse Cases

For each task and comparison, the table keeps the largest negative change in each return over both estimators. Ties use DQN before Double DQN and then the lowest seed. The table omits measures without a decline.

| Against | Measure | Task | Method | Seed | Change |
| --- | --- | ---: | ---: | ---: | ---: |
| 64 steps | start | lake | DQN | 8506 | -0.09103891 |
| 64 steps | mean | lake | DQN | 8501 | -0.04240883 |
| Native | start | cliff | DQN | 8506 | -10.2668 |
| Native | mean | cliff | DQN | 8504 | -3.610584 |
| Controls | start | cliff | Double DQN | 8506 | -10.2668 |
| Controls | mean | cliff | Double DQN | 8504 | -3.130968 |

On FrozenLake, both estimators had the same worst declines. With seed 8506, the start return fell from 0.09104 to zero despite lower Q RMSE. The three long runs agreed on actions. More updates on the extended replay did not guarantee a better policy.

On CliffWalking, DQN, seed 8506, Rust had **lower Q RMSE** than Native (0.7724 versus 0.8296). Native took the shortest path to the goal in 13 steps. Rust went from state 36 to 24, then alternated between 12 and 24. At state 24 Rust preferred up over right by 0.1062 and Native preferred right over up by 1.5340. On the same seed with Double DQN, Rust stayed at the starting boundary and Controls reached the goal in 13 steps.

The worst mean return against Native was on CliffWalking, DQN, seed 8504. Both start paths looped. The Rust policy alternated between states 28 and 29, where it chose left at 29 instead of right. The contribution of state 29 was −6.6816, partly offset by changes elsewhere for a total of −3.6106. For Double DQN on that seed, state 3 contributed −3.1289 of the −3.1310 change against Controls.

The [policy decomposition](../../../../../src/rl/mdp/_policy/_comparison.rs) explains the change in **mean** return from each JAX policy to Rust. It weights the decision changes by discounted visits under Rust, with the remaining horizon evaluated under the JAX policy. The reviewer checks the legal decisions and verifies that the contributions and residual sum to the measured change. A Q margin in the diagnostic output compares the two chosen actions. Another action can be closer to the maximum.

## Check the Evidence

The [archive](../../../measurements/index.md#q-learning) stores the original JSONL with SHA-256 `f3e10cb3324ed25f0c0449808912b5a24562643b6f0106cd72ba29e9f360680a` before lossless compression. The first line identifies the device, Rust binary, scripts, and tolerances. Each of the next 36 lines holds a trial. The [reviewer](review.py) verifies the [earlier archive](../../../measurements/index.md#supervised-controls), recomputes loss and Q differences, checks the Q errors against the rounded reference, and reproduces all tables.

A separate `verify` request reruns each fit to export both networks. The archive retains parameter digests and the measured gap summaries. The reviewer can check their sizes, indices, counts, and consistency with matching digests. Recomputing parameter gaps requires a fresh run. Intermediate weights, Adam moments, and gradients are unavailable. Matching actions alone cannot establish agreement on those quantities.

Run the following offline from the repository root with Python 3.11 or later. The last command shows the first different loss, the first loss outside tolerance, gap summaries, and state contributions for one trial. It traces each CliffWalking path through the first repeated state or the goal. The `first` indices in raw gap summaries are zero-based.

```sh
study=crates/bench/compare/training/quality
(cd "$study" && sha256sum -c protocol.sha256)
python3 -BS "$study/review.py"
python3 -BS "$study/test_review.py"
python3 -BS "$study/review.py" --witness cliff dqn 8506
python3 -BS "$study/review.py" --witness cliff dqn 8504
python3 -BS "$study/review.py" --witness cliff double 8504
```

## Repeat on an A16

Use an idle NVIDIA A16 with CUDA 13, Rust 1.100.1, and the [JAX 0.12.2 environment](../supervised/archive/gpu/versions.txt). The original driver was 580.178.04. Run from the repository root in Bash. The raw output path must be new. A rebuild can change the binary digest. Add `--readme` to the last command to require the original bytes, executable identity, and tables.

```bash
set -euo pipefail
study=crates/bench/compare/training/quality
out=$(mktemp -d)
echo "$out"
unset XLA_FLAGS MCTS_BENCH_PROFILE CUBECL_ENVIRONMENT
export JAX_ENABLE_X64=false JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=2 OMP_NUM_THREADS=1
export CUDARC_CUDA_VERSION=13000 CARGO_INCREMENTAL=0
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/crates/burn/target}"
cargo build --locked --release --manifest-path crates/burn/Cargo.toml \
    --no-default-features --features profile-rolling,cube-blas --example q_control
python3 -B "$study/run.py" "$CARGO_TARGET_DIR/release/examples/q_control" "$out/run.jsonl"
python3 -BS "$study/review.py" --raw "$out/run.jsonl"
```
