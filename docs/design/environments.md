# Standard Environments

Use [`arbolearn-envs`](../../crates/envs/src/lib.rs) for a first experiment or to test a learner against known dynamics. The eight tasks run in Rust using only the core library. The optional [Gymnasium worker](#gymnasium) can run other tasks behind the same interface.

```sh
cargo run --release -p arbolearn-envs --example standard
```

The [suite](../../crates/envs/examples/standard.rs) prints training steps, mean return before and after training, the standard error of the paired difference, and the number of timeouts. Compare your output with the [three training seeds](../performance/standard.md).

## Pick a Task

For a discrete action space the observation is `Discrete<S, usize>`. The state `S` appears below. Legal action indices travel with each observation. For continuous controls the observation is just `S` and the action is an array of `f32`.

| Identifier | Native Constructor | State | Actions | Step Limit |
|---|---|---|---|---:|
| [`FrozenLake-v1`](https://gymnasium.farama.org/environments/toy_text/frozen_lake/) | `FrozenLake::default()` | `usize`, 16 cells | 4 directions | 100 |
| `FrozenLake8x8-v1` | `FrozenLake::large()` | `usize`, 64 cells | 4 directions | 200 |
| [`CliffWalking-v1`](https://gymnasium.farama.org/environments/toy_text/cliff_walking/) | `CliffWalking::default()` | `usize`, 48 cells | 4 directions | None |
| [`CartPole-v1`](https://gymnasium.farama.org/environments/classic_control/cart_pole/) | `CartPole::default()` | `[f32; 4]` | 2 pushes | 500 |
| [`MountainCar-v0`](https://gymnasium.farama.org/environments/classic_control/mountain_car/) | `MountainCar::default()` | `[f32; 2]` | 3 settings | 200 |
| [`MountainCarContinuous-v0`](https://gymnasium.farama.org/environments/classic_control/mountain_car_continuous/) | `MountainCarContinuous::default()` | `[f32; 2]` | One force in `[-1, 1]` | 999 |
| [`Pendulum-v1`](https://gymnasium.farama.org/environments/classic_control/pendulum/) | `Pendulum::default()` | `[f32; 3]` | One torque in `[-2, 2]` | 200 |
| [`Acrobot-v1`](https://gymnasium.farama.org/environments/classic_control/acrobot/) | `Acrobot::default()` | `[f32; 6]` | 3 torques | 500 |

The [grid tasks](../../crates/envs/src/grid.rs) use row-major cell indices. The lake orders actions left, down, right, up. The cliff orders them up, right, down, left. A move into a wall stays legal. A fall from the cliff costs 100 and returns to the start within the episode. Use `FrozenLake::dry()` to disable slips, `FrozenLake::new` for a custom board, or `CliffWalking::slippery()` to add slips.

The [control tasks](../../crates/envs/src/classic.rs) expose the physical state while an episode is open. For example, the pendulum stores angle and velocity and presents the cosine, sine, and velocity to the policy. [`Acrobot`](../../crates/envs/src/classic/acrobot.rs) integrates the coupled equations with fourth-order Runge--Kutta.

## Train on a Native Task

Add `arbolearn-envs = { git = "https://github.com/ciuzhienki/arbolearn.git" }` next to `arbolearn` in your `Cargo.toml`. Use a concrete task when its identity is known at compile time.

```rust
use arbolearn::rl::control::{EpsilonGreedy, QTable};
use arbolearn_envs::{FrozenLake, Task};

let mut runner = FrozenLake::dry().runner(37);
let mut table = QTable::default();
let explore = EpsilonGreedy::new(0.2)?;
for _ in 0..10_000 {
    let row = runner.step(&mut table.policy(explore))?;
    table.q_learning(&row, 0.2, 0.97)?;
}
```

`Task::runner` applies the declared time limit. Direct calls to the native `Env::step` perform just the dynamics. A time limit leaves an actionable final observation for the [bootstrap](learning.md#define-one-real-step). A terminal has no available actions. Set and report an evaluation cutoff for unbounded tasks.

For a task selected at run time, inspect `IDS` or use [`make`](../../crates/envs/src/catalog.rs). Each `Spec` describes the observation space, action space, and optional step limit. Check dimensions before constructing a model.

```rust
use arbolearn::rl::Discrete;
use arbolearn_envs::{Task, make};

let env = make("CartPole-v1")?;
let spec = env.spec();
let runner = env.typed::<Discrete<[f32; 4], usize>, usize>()?.runner(37);
```

For variable lengths across tasks, `Vec<f32>` accepts any box width. The raw `Frame` holds a `Value::Index` or `Value::Vector` and the ordered legal slots. Implement `Task` and wrap it with `catalog::Erased` to [serve a custom environment](distributed.md). Policy inputs and controls still come through the same Rust types.

## Plan with a Finite Model

[`Mdp`](../../src/rl/mdp.rs) stores the outcomes of every state and action. An empty list masks an action. A state with no actions is terminal. Supply normalized probabilities and put the payoff on the transition. The learner's discount multiplies the branch discount once. Cloning an MDP shares its immutable data while each copy keeps its own simulation state.

```rust
use arbolearn::rl::evaluate;
use arbolearn_envs::FrozenLake;

let task = FrozenLake::large();
let model = task.model()?;
let mut policy = model.value_iteration(0.97, 1e-10, 4_000)?;
assert!(policy.residual <= 1e-10);
let report = evaluate(task, &mut policy, 27182, 100, 200)?;
```

Both grid tasks expose `model()`. The solver does synchronous Bellman updates from zero and returns values, a greedy policy, the sweep count, and the maximum residual of the returned values. Equal scores favor the lower slot. Check the residual when the sweep limit is reached, especially with an undiscounted objective. Episode cutoffs live outside the model. A discounted optimum can differ from the policy that maximizes success before a fixed deadline.

Use [`Table::from_mdp`](../../crates/device/src/mdp.rs) to search from partial estimates. [Search and distillation](device.md#learn-from-search) also accepts a learned policy and value in every state.

## Gymnasium

Only the optional Python worker and the comparison need Python. In a separate Python environment, use the versions from the [reference check](../performance/standard.md#check-the-dynamics).

```sh
python3 -m pip install gymnasium==1.2.3 numpy==2.3.4
scripts/check/learning gym
```

[`gym_worker.py`](../../crates/envs/python/gym_worker.py) accepts a registered task ID. It preserves discrete states as indices, flattens other fixed-size numeric observations, supports discrete and floating-point box actions, and restores nonzero discrete offsets at the Python boundary. A binary `info["action_mask"]` restricts the available slots. Truncation retains the last frame and mask. Gymnasium owns its random generator after reset. A Rust runner supplies a fresh episode seed on each reset. When calling `Env::reset` directly on the Python adapter, use `rng.fork()` to draw a fresh stream or reuse the same state to replay the reset.

The [integration tests](../../crates/envs/tests/gym.rs) also exercise a changing mask on `Taxi-v3`. The [collection example](../../crates/envs/examples/collect.rs) starts four workers with `--gym`. Install any additional task dependencies in the environment that supplies `python3`. Use a custom adapter for structured actions, variable-size data, or tasks that reset automatically before returning their final frame.
