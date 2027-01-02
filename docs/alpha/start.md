# Arbolearn Quick Start

A Rust framework combining machine learning and generalized Monte Carlo tree search to make decisions on CPUs and GPUs.

Here, *generalized* means that fixed scores, one-step lookahead, and deeper Monte Carlo tree search (MCTS) share a way to evaluate actions. A fixed score ends the branch immediately. Each additional step combines a reward with the discounted value of what follows. The core has no external dependencies. You can run its planner without a neural model and fit a model without a planner.

## First Run

From the source root with Rust 1.91 or newer, run a custom delivery environment.

```sh
cargo run --locked --example delivery
```

The one-step policy finishes with a return of 1. MCTS chooses to load the van for −1 and then delivers the shipment for +4. Both use the same [transition function](../../examples/delivery.rs). Replace it and the legal actions to try a different task.

## Learn and plan on a CPU

Each command uses its own generated data and starts independently. No Python or GPU is needed.

```sh
cargo run --locked --no-default-features --features learning --example regression
cargo run --locked --no-default-features --features learning --example classification
cargo run --locked --no-default-features --features learning --example clustering
cargo run --locked --no-default-features --features rl --example bandit
cargo run --locked --no-default-features --features search --example take_away
```

- [Regression](../../examples/regression.rs) predicts trip times. The three test trips give a mean absolute error of about 0.21 minutes.
- [Classification](../../examples/classification.rs) fits three demand classes. Check how a larger shortage cost changes the order even with the same probabilities.
- [Clustering](../../examples/clustering.rs) fits two groups of unlabeled readings, evaluates new data, then incorporates it in short batches.
- [Bandit](../../examples/bandit.rs) increases mean reward from about 0.49 to 0.90 on fresh draws.
- [Take-away](../../examples/take_away.rs) uses [custom game rules](../../examples/common/mod.rs) and an endgame evaluator to find the winning move.

### Request a Batch of Scored Actions

If you need several independent actions with probability proportional to a count times a positive integer multiplier, start with the [sampler example](../../crates/sampling/src/posterior.rs). Supply the bounds before seeing the replies. The following tests show the plan, the model call on selected slots, and how to recover the original action indices. The final command runs a separate [training example](../../examples/posterior/main.rs) that also estimates the payoff and the gain over the prior.

```sh
cargo test --locked --doc posterior
cargo test --locked --doc values_at
cargo run --locked --example posterior
```

Keep ordinary play for a deterministic move. With inexpensive lookups or a teacher that many requests can share, score the complete menu once.

### Add a Neural Model

Use Rust 1.95 or newer for the separate Burn workspace. Cargo needs the Rust dependencies on the first build. If memory is limited, use `CARGO_BUILD_JOBS=1`, `CARGO_INCREMENTAL=0` and `CARGO_PROFILE_DEV_DEBUG=0`.

```sh
cargo run --locked --manifest-path crates/burn/Cargo.toml --example fit
cargo run --locked --manifest-path crates/burn/Cargo.toml --example braking
cargo run --locked --manifest-path crates/burn/Cargo.toml --example distill -- --local
```

[Fit](../../crates/burn/examples/fit.rs) learns kinetic energy from velocity. It writes a temporary checkpoint, restores both model and optimizer, runs 32 more steps, and compares with uninterrupted training. The example removes the file when it finishes. To keep a checkpoint, choose a persistent path for `reference.checkpoint()?.save(path)?` and reload it with `resumed.restore(&Checkpoint::load(path)?)?`. Save your data and sampling state separately.

Recreate the same model architecture and frozen layers before restoring. New checkpoints check which parameters train. Older ones rely on your model's settings. Burn reconstructs Adam on its default device. Configure that device before training and restoring. Creating or restoring a checkpoint fails if the stored moments would change precision. The default CPU examples use f32.

The [DQN and Double DQN recovery test](../../crates/burn/tests/resume.rs) takes an in-memory snapshot of the learner, replay schedule, and retained rows at the same update. Switching the update rule causes the learner to reject the checkpoint before changing the networks. With the original rule, the test restores a full buffer from oldest to newest and checks the next four updates, including two target synchronizations. Run `cargo test --locked --manifest-path crates/burn/Cargo.toml --test resume` from the source root. Save `replay.state()` and the rows from `replay.replay().iter()` together with the learner checkpoint. After loading the learner, call `ReplayTrainer::from_state(state, rows)` to recover the sampler and pending updates.

The same test resumes collection inside an episode, after termination, and at the time limit. Save the simulator's state together with `runner.state()` at the same boundary. The runner holds the pending observation, the time limit, and separate random streams for resets, dynamics, and actions. Restore the simulator first, then use `Runner::from_state(env, state)`. A noisy observation alone cannot recover the hidden wind in this example. The test checks every subsequent transition, update, and target copy through step 120. The application owns the encoding of the simulator, runner, and replay.

The [CPU restart test](../../crates/burn/tests/resume/process.rs) saves the six snapshots from the two rules and three boundaries. The writer exits before the reader opens the file. It uses a test-specific JSON envelope with exact float bits and the learner's checkpoint bytes. It checks the observations, replay rows, random streams and continued training against an uninterrupted run. A truncated envelope fails to load. This checks a clean process restart on the same build.

The [four-lane test](../../crates/burn/tests/resume/parallel.rs) also saves collected rows awaiting training. A writer exits halfway through the next file. Three new processes recover in turn and publish fresh generations, preserving the earlier snapshots and the partial file. This example uses same-directory hard links and checks a process exit at a collection barrier. It assumes one writer and a file system that supports hard links.

The test rejects a stale schedule by checking `agent.updates() == schedule.completed`. Both counters start at zero and each successful replay call makes one optimizer step. The counters alone cannot distinguish different snapshots taken between updates.

For each snapshot, save the replay rows, schedule, and learner checkpoint in a fresh directory. Keep the previous snapshot until the new one is complete. To recover after power loss, sync the new files and directories first. Write and sync a temporary manifest beside the current one, replace the current manifest with an atomic rename, then sync the parent directory. Check which guarantees your file system provides.

[Braking](../../crates/burn/examples/braking.rs) trains Double DQN and reports the number of controlled stops on 128 starts. [Distillation](../../crates/burn/examples/distill.rs) learns from a search teacher. Evaluation compares value iteration, the neural policy alone, and the neural policy with search. The `--local` flag runs all eight environments in one process. Omit it to run the same seeds in eight worker processes. Check the exact success probability as well as the sampled scores. The example results are checks on small tasks, not expected performance on new data.

## Use the Library in Another Project

Adjust the paths to your local source directory. The first dependency gives you the core on Rust 1.91 or newer. Adding `arbolearn-burn` requires Rust 1.95 or newer, even for CPU models.

```toml
[dependencies]
arbolearn = { path = "../arbolearn" }
arbolearn-burn = { path = "../arbolearn/crates/burn" }
```

For data alone, keep only `arbolearn` and set `default-features = false, features = ["learning"]`. The default features are `rl` and `search`. Adding `arbolearn-burn` enables `rl` even with its defaults disabled. By default it also enables `search` and its CPU backend. With both enabled, `rl::planning` connects an environment to search.

```rust
use arbolearn::learning::{FitError, linear::Linear};

fn main() -> Result<(), FitError> {
    let train = [([1., 0.], [2.]), ([1., 1.], [5.]), ([1., 2.], [8.])];
    let model = Linear::fit(train, 0.001)?;
    let [y] = model.predict([1., 3.]);
    println!("Next prediction {y:.2}");
    Ok(())
}
```

With `arbolearn-burn`, select `cpu` or `cuda` to use `default_device()`. If both are active the network defaults to the CPU. In `distill`, enabling `cuda` uses GPU 0 for search even with a CPU network. The `--local` flag only changes how the environments run. To run the neural examples on GPU zero, replace the default features with `--no-default-features --features cuda,search`. The optional `mlp-plan` requires `cpu-fast` or `cuda-fast`. Fusion and automatic tuning do not select a backend.

### Copy the Neural Examples

To adapt the three neural examples together, copy `fit.rs`, `braking.rs`, `distill.rs`, and the adjacent `braking/` and `distill/` directories from the `crates/burn/examples/` directory into your crate's `examples/` directory. Include the [audit module](../../crates/burn/examples/distill/audit.rs) even for single-process collection.

Use these sections for an examples-only consumer. Development dependencies keep the examples out of your normal library build. Cargo resolves features in an example against its own package, so forward them explicitly. The device planner needs both `rl` and `search`. A CPU learner on its own can use just `arbolearn-burn` with `default-features = false, features = ["cpu"]`.

```toml
[dev-dependencies]
arbolearn = { path = "../arbolearn" }
arbolearn-burn = { path = "../arbolearn/crates/burn", default-features = false }
arbolearn-device = { path = "../arbolearn/crates/device" }
arbolearn-envs = { path = "../arbolearn/crates/envs" }

[features]
default = ["cpu", "search"]
cpu = ["arbolearn-burn/cpu"]
search = ["arbolearn-burn/search"]
cuda = ["arbolearn-burn/cuda", "arbolearn-device/cuda"]
```

Run `cargo run --example distill -- --local` from your crate. All three copied examples need Rust 1.95 or newer. For the [recovery test](../../crates/burn/tests/resume.rs), copy `resume.rs` and its adjacent `resume/` directory into `tests/`. Add the following entries to `[dev-dependencies]` for the custom model and the CPU snapshot format, then run `cargo test --test resume`.

```toml
burn = { version = "0.22.1", default-features = false, features = ["std"] }
serde = { version = "1", features = ["derive"] }
serde_json = "1"
```

When used on its own, `arbolearn-device` supports Rust 1.91 on CPU and Rust 1.95 or newer on CUDA. `arbolearn-device` defaults to `vector-tanh` on CPU. Select `pool` for the thread pool or `cuda` for GPU search. For a normal dependency on `arbolearn-burn`, `resident` activates both the device library and its CUDA support.

Cargo uses the build profiles in your workspace root. The [Burn manifest](../../crates/burn/Cargo.toml) documents two dependency overrides for debug builds. Copy the applicable entry if compilation fails in `gemm-f16` on AArch64 or a CUDA startup overflow in `buildid`.

From the source root, build the API documentation with `cargo doc --locked --no-deps -p arbolearn`. Run `cargo test --locked -p arbolearn --lib` for core tests and `cargo test --locked --manifest-path crates/burn/Cargo.toml --lib` for the default neural backend. Some research examples use external fixtures. The nine commands above require none.

## Scope

The stable paths for this preview are CPU learning, interaction, root decisions, search, and the examples above. CUDA, device-specific optimizations, adaptive procedures, option learning and meta-search remain experimental. The complete repository contains optional Python integrations, comparison programs, and research archives. Independent JAX comparisons still find latency and long-run numerical differences.
