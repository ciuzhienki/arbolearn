# Standard Reinforcement Learning Benchmarks

These checks exercise the [standard tasks](../design/environments.md), [parallel collector](../design/distributed.md), and [device search](../design/device.md). They use Rust 1.100.1 in temporary containers. Reproduce them from the repository root.

| Command | Checks | Additional Requirements |
|---|---|---|
| `scripts/check/learning native` | Workspace tests, example tests, and four-process training | Rust |
| `scripts/check/learning crates` | Formatting and static analysis for all five Cargo workspaces, including standalone features | `rustfmt`, `clippy`, and the dependencies of each workspace |
| `scripts/check/learning coverage` | At least 90% line coverage of `arbolearn-envs` | An instrumented `mise run test:rust` or `cargo llvm-cov --workspace --no-report` run |
| `scripts/check/learning gym` | Reference dynamics, real Python workers, and training | Gymnasium 1.2.3 and NumPy 2.3.4 |
| `scripts/check/learning cpu` | CPU search oracle, Burn training, distillation, and model export | Dependencies of the two optional crates and comparison harness |
| `scripts/check/learning fast` | Packed snapshots and inference for grids | The optional `cpu-fast` feature |
| `scripts/check/learning cudnn` | Frozen float32 inference on CUDA | cuBLAS, cuDNN 9 and the `cuda-fast` feature |
| `scripts/check/learning cuda` | The same checks on a GPU | A compatible CUDA installation |
| `scripts/check/learning pair` | Compare one GPU and two GPUs | Two visible CUDA devices |
| `scripts/check/learning bindings` | Native Python API and 5,760 searches against the Rust reference | Installed [release extension](../design/device.md#call-rust-from-python), optionally `ARBOLEARN_TEST_CUDA=1` |

## Check on a Smaller Machine

Use `scripts/check/learning --low-memory native` for the Rust workspace or `scripts/check/learning --low-memory cpu` for the search and training checks. The flag works before any check name. It limits Cargo, the Rust test harness, Rayon, OpenBLAS, and OpenMP to one worker each. It disables incremental compilation and debug information in development and test builds. Existing build artifacts for other settings may need recompilation.

The CPU and CUDA checks normally pipe examples from one Cargo workspace to another. Two builds can overlap even with `CARGO_BUILD_JOBS=1`. In this mode the first example finishes before the second starts. The script saves the intermediate data under `CARGO_TARGET_DIR` or `target` and removes it after each check. Tests that explicitly start multiple actors or devices still do so. For the size of a CUDA search, [limit the number of trees](../design/cuda.md#limit-the-number-of-trees-on-cuda) separately.

## Control Tasks

```sh
cargo run --release -p arbolearn-envs --example standard
```

The [suite](../../crates/envs/examples/standard.rs) scores every policy on the same 100 evaluation starts from seed 27182. Each cell reports the mean undiscounted episode return. A lake score is the fraction of episodes that reached the goal. The three training seeds share the evaluation starts. The standard error printed by the program describes paired differences across episodes for a single training run.

| Task | Before | Seed 37 | Seed 83 | Seed 191 |
|---|---:|---:|---:|---:|
| `FrozenLake-v1` | 0.00 | 0.70 | 0.65 | 0.64 |
| `FrozenLake8x8-v1` | 0.00 | 0.73 | 0.72 | 0.77 |
| `CliffWalking-v1` | −2176.52 | −13.00 | −13.00 | −13.00 |
| `CartPole-v1` | 9.43 | 500.00 | 500.00 | 500.00 |
| `MountainCar-v0` | −200.00 | −132.65 | −118.87 | −118.89 |
| `MountainCarContinuous-v0` | 0.00 | 92.15 | 89.31 | 94.07 |
| `Acrobot-v1` | −500.00 | −80.47 | −83.07 | −87.44 |
| `Pendulum-v1` | −1261.25 | −190.52 | −188.39 | −188.40 |

The grid tasks use tabular Q-learning with exploration 0.15, discount 0.98, and learning rate `0.35 / (1 + 20 i / N)` on step `i` of `N`. The two lakes use 120,000 and 1,000,000 steps. The cliff uses 60,000 steps with a 200-step cutoff. Evaluation uses the greedy policy with uniform tie breaking.

The five physical tasks use cross-entropy policy search. Each of 12 generations evaluates 48 candidates on four starts and fits the next population to six elites. The feature maps and control transformations are task specific. For example, the pendulum policy uses angular velocity and trigonometric products. A good CartPole controller reaches its time limit, while in MountainCar that same boundary means the car failed to reach the flag.

## Check the Dynamics

```sh
python3 -m pip install gymnasium==1.2.3 numpy==2.3.4
cargo run --quiet -p arbolearn-envs --example trace | python3 crates/envs/tests/compare_gym.py
```

[Trace generation](../../crates/envs/examples/trace.rs) records controls, physical states, observations, rewards, and episode boundaries. The [comparison](../../crates/envs/tests/compare_gym.py) injects the same physical states into Gymnasium and replays actions. It repeats 6,752 steps with synchronization intervals of one, 16, and 1,000 steps. The long interval covers complete episodes. All boundaries matched. Observation tolerances are `rtol=2e-5` and `atol=3e-6`. Reward tolerances are `rtol=2e-5` and `atol=2e-6`.

The trace covers 2,037 CartPole, 1,279 MountainCar, 850 continuous MountainCar, 960 `Acrobot`, 1,600 Pendulum, 16 cliff, and ten dry lake steps. It checks the dynamics independently of the reset distribution and the choice of random generator. Separate [tests](../../crates/envs/tests/native.rs) compare slippery grid simulations with their enumerated Rust models. The [Python session checks](../../crates/envs/tests/gym.rs) cover all eight standard identifiers and the changing legal actions in `Taxi-v3`.

## Parallel Training

The [table example](../../crates/envs/examples/collect.rs) collected 32,000 decisions from four subprocesses and updated a single table in batches of 32. Both the Rust workers and the Python bridge reached −13.00 over 100 new episodes with no timeouts. The timed collection and training loop took 1.85 seconds with Rust and 2.88 seconds with Gymnasium in separate runs. This excludes startup and evaluation.

A separate run put the four native worker processes and the collector in two distinct containers on a private network. Each worker communicated through a dedicated TCP connection. The loop took 5.24 seconds, with the same −13.00 mean and zero timeouts. This measures one private network path. It says little about the cost of an internet round trip for each environment step.

```sh
export CARGO_PROFILE_DEV_DEBUG=0
cargo run --manifest-path crates/burn/Cargo.toml --example distributed -- 1 40
cargo run --manifest-path crates/burn/Cargo.toml --no-default-features --features cuda --example distributed -- 1 40
cargo run --manifest-path crates/burn/Cargo.toml --no-default-features --features cuda --example distributed -- 2 40
```

The [CartPole PPO example](../../crates/burn/examples/distributed.rs) uses a 64-unit hidden layer, eight child processes, 128 steps per lane, and 40 rollouts. Four passes over each rollout with batches of 256 give 640 Adam steps from 40,960 interactions. The model seed is 37. The collection and shuffle streams start from seed 101. Validation runs every ten rollouts on 64 starts from seed 193. Restore the best validation checkpoint before the final 64 starts from seed 27182.

| Backend | Sampling and Inference | Learning | Selected Rollout | Validation | Final Return |
|---|---:|---:|---:|---:|---:|
| Burn Flex on CPU | 4.65 s | 4.47 s | 20 | 451.14 | 460.48 |
| Burn CUDA on [HW6](../../crates/bench/measurements/hardware.md) | 14.28 s | 19.59 s | 30 | 477.55 | 470.80 |
| Burn CUDA on two HW6 GPUs | 14.04 s | 24.16 s | 10 | 472.16 | 468.86 |

The untrained return was 9.84. Timers include the first training step and exclude validation, checkpointing, and initial process creation. These single runs use Burn 0.22.1 with the development profile and debug symbols disabled. Both GPU runs used the same machine. The first used one device and the second used both. These small batches took longer to train on two GPUs. The CPU completed the combined sampling and learning loop fastest. The scores come from independently trained models. Use the [matched gradient checks](../../crates/burn/tests/parallel.rs) to compare one-device and two-device updates with the same inputs.

A separate check with the same 40,960 samples reproduced all three selected rounds and final returns. The learning times on CPU, HW6, and two HW6 GPUs were 4.38 s, 20.27 s, and 25.04 s respectively. These checks ran in separate containers. The [example](../../crates/burn/examples/distributed.rs) also rejects device counts above the visible count before starting workers.

## Distillation

The [slippery lake example](../../crates/burn/examples/distill.rs) collects 1,024 decisions across eight processes. Its teacher uses a known transition model, converged estimates at discount 0.97, 32 visits, and a horizon of one edge. One batch supplies an action and training target for each of 11 live states. The trajectories determine which targets enter the first audit fit. The student uses a one-hot input, a hidden layer of width 32, and 160 Adam updates. Run the [audit](../../crates/burn/examples/distill/audit.rs) with the CPU backend.

```sh
cargo run --manifest-path crates/burn/Cargo.toml --example distill -- --audit
```

### A Missing Successor

The original ten distinct training states omit square 3, the upper right corner of the zero-indexed map. The student's estimate there was 0.412069 against the teacher's reference of 0.207963. The issue matters even if real trajectories never reached that square. The planner compares moves that can slip into it.

- At square 2 the prior assigned 96.06% to left and 1.96% to down. With the student's values, the one-step returns were 0.226740 and 0.286509. Using the reference values gave 0.227258 and 0.221019. The model's large error at the corner enters down with weight `0.97 / 3`. Left cannot slip right.
- At 8 visits, the planner chose left. At 16 through 64 it chose down. The [weight on Q](../design/equivalence.md#control-the-prior-and-measure-the-work) rises with visits. The horizon stays at one. All visited action values agree with a separate Bellman calculation using the supplied estimates within `1e-10`.
- Replacing **only** the estimate of square 3 restored left and the full reference success rate at 32 visits. Replacing any one of the other ten estimates alone left the policy unchanged. Replacing all the values while retaining learned priors restored the reference return at every tested budget.

The table uses the [full transition distribution](../design/equivalence.md#evaluate-a-policy-without-sampling) over 100 steps. A success yields the only nonzero reward. Each recommendation defines a stationary deterministic policy. The last column instead draws from the improved probabilities on every visit. All three columns use the original ten labels.

| Visits | Success | Return at 0.97 | Success Sampling the Target |
|---:|---:|---:|---:|
| 4 | 0.729766 | 0.291031 | 0.689383 |
| 8 | 0.729766 | 0.291031 | 0.705832 |
| 16 | 0.728104 | 0.290096 | 0.713845 |
| 32 | 0.728104 | 0.290096 | 0.722058 |
| 64 | 0.728104 | 0.290096 | 0.728524 |
| 128 | 0.740165 | 0.288708 | 0.731494 |
| 256 | 0.740165 | 0.288708 | 0.732401 |
| 512 | 0.740165 | 0.288708 | 0.732610 |

At 128 visits, square 2 changes to up. This increases the chance of reaching the goal within 100 steps while decreasing the return at the training discount. Restoring the discounted policy need not maximize the undiscounted event rate.

### Complete the Labels

The example now queries the teacher once for the missing state. This costs 32 additional visits and no real steps. With all eleven labels, CPU loss decreased from 1.6596 to 0.2153 and the new estimate at square 3 was 0.207396. The greedy network and every tested budget reached the same 0.729766 success and 0.291031 discounted return as value iteration. Enumerating the unvisited states is practical here. Larger domains can [sample successors for the value loss](residual.md#which-values-to-teach).

On 512 episodes from seed 27182, value iteration succeeded in 69.9%, the greedy network in 69.5%, and the 32-visit planner in 69.1% before completion and 69.5% after. The discrepancy between the measured and expected differences has a concrete source. At square 6, left and right both send the agent to squares 2 and 10 or into a hole with equal probability. They assign different random draws to these outcomes. The same seed can give different paths even with identical chances of success. See the [training recipe](../design/device.md#learn-from-search).

For experiments with a fitted transition model or a refreshed teacher on a fixed replay, see [planning from experience](planning.md).

## Device Search

The [Python interface comparison](tables.md) measures fixed tables with all six outputs on the host. The following runs use the Rust executable directly.

The [Rust oracle reader](../../crates/device/examples/oracle.rs) checks 120 configurations of 48 three-player positions against [`ModelSearch`](../../crates/bench/compare/examples/device_oracle.rs). All 5,760 searches agreed on CPU and CUDA. The checks include chance afterstates, cycles, masks, unequal budgets, and discounted rewards.

The [paired comparison](../../crates/device/bench/compare.py) runs the same take-away positions and model weights through Rust and JAX. Use a Python environment with JAX for the target device. These commands assume Cargo's default target directory for each workspace.

```sh
export CARGO_PROFILE_DEV_DEBUG=0
cargo build --manifest-path crates/device/Cargo.toml --features cuda --example take_away
cargo run --quiet --manifest-path crates/burn/Cargo.toml --no-default-features --features cuda \
  --example train_take_away > crates/device/target/weights.json
export PYTHONPATH=research/jax:examples/accelerator
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_PLATFORMS=cuda
python3 crates/device/bench/compare.py crates/device/target/debug/examples/take_away --cuda 0
python3 crates/device/bench/compare.py crates/device/target/debug/examples/take_away --cuda 0 --weights crates/device/target/weights.json
```

### What the Comparison Measures

Each row starts with eight through 15 stones, cycling through the eight positions. Each tree receives 128 visits, two actions, fixed player coordinates, and no random perturbation. The Rust table caches predictions for every possible state. The Rust recurrent model and JAX compute a prediction at each expansion. All three use double precision for search.

The [training program](../../crates/burn/examples/train_take_away.rs) fits a ReLU network with two inputs, 32 hidden units, and four outputs. It trains on 14 solved positions with one through seven stones, for 100 Adam steps from seed 73. Burn exports its single-precision parameters. The [Rust model](../../crates/device/examples/take_away/model.rs) and Python program load the same file. On CUDA the largest absolute difference across all 120 raw scores between Burn inference and the exported double-precision model was 0.001302.

The two evaluators passed every comparison at batch sizes of 32, 256, and 1,024. The checker requires exact action and visit counts and absolute error at most `2e-6` for value, improved policy, policy value, and completed action values. Five distinct positions have a winning move. The uniform model found four. The trained model found three. Agreement between backends does not guarantee a good move.

### Check the Trained Network on One Arm Core

Generate the weights and build the planner in Rust. Only the comparison step loads Python or JAX. Pick an allowed CPU and keep both runtimes on that core. The example below uses Linux CPU 2.

```sh
cargo build --release --locked --manifest-path crates/device/Cargo.toml --example take_away
cargo run --release --locked --quiet --manifest-path crates/burn/Cargo.toml --features cpu-fast \
  --example train_take_away > crates/device/target/weights.json
export PYTHONPATH=research/jax:examples/accelerator
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for visits in 8 32 128; do
    taskset -c 2 python3 crates/device/bench/compare.py crates/device/target/release/examples/take_away \
        --weights crates/device/target/weights.json --workers 1 --repeat 73 --budget "$visits" \
        --batches 1 16 128 512 2048 --require-no-slower
done
```

The [host ReLU layer](../../crates/device/src/nn/relu/host.rs) reads a contiguous tile of hidden weights and applies the finite checks before the activation. Small output heads accumulate together. The order of additions within each neuron stays fixed. On AArch64, 512 trees with eight visits went from 2.698 ms in the scalar recurrent version to 1.817 ms with tiling, then 1.634 ms with the separate activation pass. At 2,048 trees the corresponding medians were 10.790, 7.261 and 6.553 ms.

The table shows selected warm medians and p95s in milliseconds from the final sweep with JAX 0.12.2. Each of the 15 configurations passed for both Rust engines. The comparison checks all six outputs, charges the call through to host results, verifies repeatability, and reads nanosecond durations from the binary. The CPU comparison uses the JAX inputs already on the device. CUDA adds a separate check against JAX with fresh uploads.

| Trees | Visits | Rust Table | Rust Recurrent | JAX |
|---:|---:|---:|---:|---:|
| 1 | 8 | 0.002 / 0.002 | 0.003 / 0.003 | 0.311 / 0.358 |
| 512 | 8 | 0.974 / 0.997 | 1.634 / 1.654 | 1.804 / 1.871 |
| 2,048 | 8 | 3.932 / 4.001 | 6.553 / 6.597 | 7.697 / 7.997 |
| 512 | 32 | 6.668 / 6.712 | 9.098 / 9.133 | 14.259 / 14.542 |
| 2,048 | 32 | 26.738 / 26.983 | 36.892 / 36.984 | 80.387 / 81.844 |
| 512 | 128 | 33.813 / 34.178 | 40.724 / 40.881 | 92.042 / 93.647 |
| 2,048 | 128 | 150.907 / 161.570 | 182.015 / 190.903 | 594.200 / 684.533 |

### Synchronized Latency

HW6, JAX 0.12.1, CubeCL 0.11.4, and a Rust development build with debug symbols disabled. Each entry is the median of seven calls in milliseconds. Each call returns the root results to the host. The prepared measurements reuse resident model data and root inputs. The second group rebuilds the Rust plan and uploads the root data or calls `jax.device_put` on the host predictions. The two representations transfer different amounts of data.

| Evaluator | Trees | Rust Table | Rust Recurrent | JAX | Table with Upload | Recurrent with Upload | JAX with Upload |
|---|---:|---:|---:|---:|---:|---:|---:|
| Uniform | 32 | 7.083 | 7.437 | 45.317 | 7.321 | 7.817 | 46.448 |
| Uniform | 256 | 8.091 | 8.445 | 53.118 | 8.781 | 9.221 | 53.486 |
| Uniform | 1,024 | 9.815 | 10.218 | 51.924 | 11.914 | 12.381 | 52.990 |
| Learned | 32 | 11.605 | 14.097 | 79.191 | 11.842 | 14.477 | 80.667 |
| Learned | 256 | 12.729 | 15.679 | 96.994 | 13.455 | 16.408 | 98.620 |
| Learned | 1,024 | 14.558 | 17.461 | 93.341 | 16.837 | 19.580 | 94.571 |

At 256 trees with the learned evaluator, the first synchronized calls took 1.78 seconds for the table, 1.85 seconds for Rust recurrent, and 2.09 seconds for JAX. First calls include kernel setup and compilation. The Rust tree buffers used 3,434,496 bytes for the table and 3,962,880 bytes for the recurrent model. These figures exclude the model, scratch space, and runtime caches.

This workload has two actions and a small evaluator. The measurements do not establish a general speed ratio for large networks, wide action spaces, or other accelerators. Compare those workloads separately before moving an existing JAX model. See [backend selection](../design/device.md#choose-a-backend).
