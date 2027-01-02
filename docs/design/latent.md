# Learn a State for Planning

Use this path for discrete actions and vector observations, including partially observed games with a known actor at each turn. A recurrent encoder reads real history. A separate function predicts what could follow a proposed action. The policy, value, reward, and continuation heads read either state.

- [`arbolearn::rl::latent`](../../src/rl/latent.rs) provides shape checks, frozen weights, inference, and an environment wrapper in Rust. The `rl` feature is sufficient for acting directly.
- [`arbolearn_burn::latent`](../../crates/burn/src/latent.rs) trains all three layers together. The default backend runs on CPU. The CUDA backend supports several devices.
- With `rl` and `search` enabled, compare the same snapshot under a direct policy, [one-step evaluation](equivalence.md), and MCTS.
- [`arbolearn_device`](device.md) and the optional Python extension run batches of independent trees.

## From an Observation to a Choice

`Discrete<F, usize>` contains features and available action indices. Each `F` implements `AsRef<[f32]>`. The first frame of an episode starts from zero memory with no previous action or reward. Every later frame includes the previous action and its observed reward. Keep one memory per environment. `weights.environment(env)` manages this across resets. An encoding error after stepping the real task requires a reset.

```rust
use arbolearn::rl::{Discrete, Policy, latent::Greedy, planning::{OneStep, Planner}};
use arbolearn::rng::Rng;
use arbolearn::search::Noise;
use arbolearn_burn::{default_device, latent::{Shape, Trainer, Units}};
use std::num::NonZeroU32;

let units = Units { reward: 1., value: 25. };
let shape = Shape::gated(2, 24, 2)?;
let learner = Trainer::new_with_units(shape, &default_device(), 0.007, 17, units)?;
// This example uses the initial weights to demonstrate the interface.
let weights = learner.snapshot()?;
let initial = weights.encode(&[0., 0.1], None)?;
let state = weights.encode(&[0.1, 0.2], Some((&initial, 0, 1.)))?;
let obs = Discrete::new(state, [0, 1]);
let mut rng = Rng::new(7);
let direct = Greedy.act(&obs, &mut rng)?;
let mut model = weights.model(0.99)?;
let backed_up = OneStep::new(&mut model).act(&obs, &mut rng)?;
let mut planner = Planner::new(model, 8);
planner.spec.noise = Noise::Zero;
let depth = NonZeroU32::new(3).unwrap();
let planned = planner.recurrent().with_horizon(depth).act(&obs, &mut rng)?;
println!("{:?}", (direct.action, backed_up.info.values, planned.action));
```

The real observation mask excludes unavailable actions before softmax. The single-agent model makes all action slots available in simulated states. A predicted continuation is a multiplier on bootstrap value. It cannot express an action mask. Use a one-step horizon when only the first action set is known, or implement [`Model`](planning.md#supply-a-different-model) with the correct simulated masks. A model with a fixed action set still needs validation at each depth.

Use [`latent::Prior`](../../src/rl/latent/_policy.rs) to sample the legal root distribution before search. Its decision records the value and the probability of the action that was drawn. `Greedy` compares the original legal logits and assigns the first maximum probability one in replay. The same rule guides leaf evaluation. Two distinct float32 logits such as 0 and `1e-8` can both round to a probability of 0.5. The second wins under `Greedy` and either can be sampled under `Prior`. Both implement `PolicyEvaluator` for [V-trace](equivalence.md#correct-the-current-decision) and independent bootstraps. Use the behavior probability saved at collection. The critic can answer a bootstrap without legal actions. For a search teacher implementing `ActionEvaluator`, the same calls also work through [`ModelPlanner`](device.md#use-an-existing-rust-model).

A snapshot is immutable. Clones share its identity. A new snapshot requires re-encoding real histories, even when dimensions agree. This prevents a state from an earlier model from silently entering a new tree. Retaining the original observations also allows a different policy to [refresh the labels](planning.md#refresh-replay-labels).

## Model Several Players with One MCTS Tree

[`Shape::with_utility`](../../src/rl/latent/_shape.rs) keeps the observation and hidden dimensions, and changes the feedback and prediction layers. Use `ZeroSum` for two opposed players and `GeneralSum<N>` for independent returns. The planner maximizes the value of the acting player. Rewards and values always use the original player coordinates.

```rust
use arbolearn::{
    rl::{Discrete, Policy, latent::{Shape, Turn, Weights}, planning::Planner},
    rng::Rng,
    utility::ZeroSum,
};
use std::num::NonZeroU32;

let shape = Shape::gated(3, 16, 4)?.with_utility::<ZeroSum>()?;
// Supply a trained snapshot in an application.
let weights = Weights::new(shape, vec![0.; shape.parameters()])?;
let state = weights.encode_turn(Turn { player: 1, features: &[1., 0., -1.] }, None)?;
let observation = Discrete::new(state, [0, 3]);
let mut planner = Planner::new(weights.model(0.97)?, 32);
let action = planner.recurrent()
    .with_horizon(NonZeroU32::new(3).unwrap())
    .act(&observation, &mut Rng::new(781))?.action;
assert!(matches!(action, 0 | 3));
```

At a real observation, the actor and legal actions come from the environment. At an imagined node the largest actor logit selects the player. Nonnegative legality logits select moves. If none qualify the model keeps the highest-scoring slot, breaking ties by index. A learned mask can discard a necessary response. Use a bounded depth and check predictions on held-out episodes. For exact future rules or chance outcomes supply an explicit recurrent [model](planning.md).

Use `turn_environment` for one observation history, or `encode_turns` to process several unrelated histories. The encoder appends all previous reward coordinates and a one-hot actor. The output order is policy logits, values, action-major rewards, continuation logits, actor logits, then legality logits. [`Shape::heads`](../../src/rl/latent/_shape.rs) supplies the ranges. A fixed-sum utility projects independent estimates onto the required sum before converting them to their compact representation.

For Burn, store `TurnSample<F, U>` transitions with `Turn<F>` observations and `Target<U>` labels. Call `Trainer::update_turns` on replay sequences. Value and reward losses average over players. Actor cross entropy and a binary loss over legal actions train the two new heads. The [training test](../../crates/burn/src/latent/_turn_tests.rs) covers unequal sequence lengths, scaling in reward units, a changed actor at a step boundary and saving and resuming Adam. A multiplayer checkpoint records the number of players and any fixed sum. Existing scalar checkpoints retain their original layout.

## Reuse One Network across Decisions

[`LatentNetwork<U>`](../../crates/device/src/nn/_latent/network.rs) and [`CudaLatentNetwork<U>`](../../crates/device/src/cuda/latent.rs) use the same typed snapshot as the core planner. The default utility is `f64`. Both packed paths can search a `ZeroSum` or `GeneralSum<N>` model. The [turn predictor](../../crates/device/src/nn/_latent/turns.rs) reads rewards and values in fixed player order, projects fixed sums, then uses the predicted actor and legal actions at each imagined node. The real root still supplies both. The optional Python wrapper currently accepts scalar weights.

The [two-player example](../../crates/burn/examples/latent_turns.rs) uses a rules search as its teacher, explores both legal actions, trains from replay and compares direct decisions with the core and packed planners. It checks every legal history of a small game. See [training and timing results](../performance/turns.md).

```sh
cargo run --release --manifest-path crates/burn/Cargo.toml --example latent_turns -- 71 224
```

For a teacher that needs returns on forced moves, enable `planner.config.search_single_action` and leave `stop_when_decided` off. With a finite budget this can also spend visits after bounds have established a best move. The return of that move may still change. A budget or node limit can leave an estimate. Look for an exact value in the root or chosen edge proof, taking excluded moves into account.

Use [`LatentNetwork`](../../crates/device/src/nn/_latent/network.rs) to pack the dynamics and prediction head once. An online [`LatentPlanner`](../../crates/device/src/planner/latent.rs) accepts the encoded observations from `weights.environment(env)` directly. Its `Policy` and `BatchPolicy` calls start a new tree at the current observation. The action mask can change and each lane can reset independently.

For example, using the snapshot and observation above, add `arbolearn-device` and run the same observation with a fixed depth and a visits target.

```rust
use arbolearn::root::Rule;
use arbolearn_device::{Config, nn::LatentNetwork};
use std::num::NonZeroUsize;

let net = LatentNetwork::new(&weights, 0.99)?;
let config = Config { budget: 8, max_depth: Some(3), ..Config::default() };
let mut policy = net.planner_parallel(config, NonZeroUsize::new(3).unwrap())
    .with_rule(Rule::Visits);
let decision = policy.act(&obs, &mut rng)?;
println!("{:?}", decision.info.improved);
```

With the `cuda` feature, `let gpu = net.into_cuda(0);` uploads the packed layers once. Use `gpu.planner(config)` for changing observations. Use `net.prepare(&observations)` or `gpu.prepare(&observations)` when the same batch needs multiple budgets, different search rules, or a retained tree. Prepared batches can outlive the network. A clone of the original weights accepts previous states. A different snapshot requires encoding the history again, even at the same widths.

The [batch encoder](../../src/rl/latent/_batch.rs) accepts a `Frame` per lane and updates real observations without simulating an action. Supply `previous: None` on reset. Otherwise include the old state, played action, and observed reward. For CPU parallelism, [`Latent::encode_frames`](../../crates/device/src/nn/_latent/encode.rs) shares the tree scheduler. `Latent::encode_histories` also accepts variable lengths, storing only the current states and a bounded amount of scratch space per worker.

Search uses the same action selection, [training targets](device.md#use-the-same-root-rule), and [behavior probabilities](equivalence.md#record-the-behavior-probability) as an indexed planner. Use `ActionEvaluator` to re-evaluate a recorded action with a fixed seed. The [integration tests](../../crates/device/tests/latent/live.rs) compare the full outcomes and remaining random streams against prepared models.

## Learn from Search

1. Collect real transitions in chronological order, one [replay buffer](../../src/rl/_replay.rs) per environment stream. Store the chosen action, observed reward, successor, episode end, and discount. Preserve the actual outcome even when the teacher prefers a different action.
2. Attach `Target { policy, value }` at each decision. [`Target::from_search`](../../crates/burn/src/latent.rs) expands `arbolearn::root::TrainingTargets` into action order even when the `search` feature is off. Supply each slot at most once. Give unavailable slots zero mass. Value estimates and rewards must use consistent physical units.
3. Borrow windows with `Replay::sequence(start, history, length)` or sample starts uniformly with `sample_sequence`. A terminal or truncated episode bounds both the history and future steps. Short tails are usable. An ordinary zero discount cuts the return without ending a history.
4. Pass references to those windows to `Trainer::update`. The encoder processes the prefix through the root. The imagined state then follows only the recorded actions. Future observations check continuity but never enter a simulated prediction. A long episode with a short prefix starts with zero memory at the left edge of that prefix.
5. Compare frozen policies on independent validation starts before choosing the visit budget and depth. Count those interactions. Test the selected policy on a separate stream.

`ReplayTrainer::update_sequences` draws starting rows and reconstructs up to `history` preceding steps. Pass `&mut trainer` for one player or `&mut trainer.turn_learner()` for recorded turns. Episodes end on termination or truncation. A zero discount alone keeps the history. A short tail contributes one window, with its own mean loss. A failed update preserves the sampling stream and pending count.

`PrioritizedTrainer::update_sequences` samples the same windows by the mass of their starting row. The closure receives the sampled windows and a slice of replacement masses. Use `sample.row` and `sample.uniform_weight` with `update_weighted` or `update_weighted_turns` to estimate the uniform mean over starts. Each step receives its window weight divided by the window length. The optimizer divides by the number of draws. Overlapping windows can share transitions while carrying different context.

### Refresh the Teacher on Sampled Windows

Both replay trainers expose [`update_reanalyzed_sequences`](../../src/rl/training/_reanalysis/_windows.rs). Supply a batch policy and a function that selects a seed and observation from a recorded transition. Include the context the teacher needs at that decision. The teacher treats each root as independent. The learner still reconstructs the recurrent state from the original history.

For each update the sampler joins overlapping windows in chronological order and searches each selected replay row once. A context-only step costs no search. Two equal observations at different times can have different seeds or histories and receive separate decisions. Use `SequenceLabels::try_map` to convert the distinct decisions to targets, then `labels.get(draw, window)` to read a slice in step order. Repeated draws can share storage. They keep separate losses and priorities.

For Burn, `Sample<F, U, I>` and `TurnSample<F, U, I>` accept arbitrary behavior metadata `I`. Use `update_reanalyzed` or `update_reanalyzed_turns` with the corresponding windows, fresh targets, and optional importance weights. [The two-player example](../../crates/burn/examples/latent_turns.rs) records the simulator position and a per-row seed. Its reanalysis mode runs batched MCTS during each update. The search targets replace only the policy and value. Actions, rewards, continuations, observed actors and legal moves still come from the trajectory.

```sh
cargo run --release --manifest-path crates/burn/Cargo.toml --example latent_turns -- 71 224 --reanalyze
```

If the teacher or learner rejects the batch, both replay trainers preserve their pending counts and sampling streams. The priority trainer also discards proposed mass changes. Restore any stateful teacher separately before retrying.

The [training objective](../../crates/burn/src/latent/_batch.rs) adds masked policy cross entropy, squared value and reward errors, and binary cross entropy for task continuation. Only the executed action contributes a reward and continuation label. A terminal has continuation zero. A time limit retains the task discount. The planner multiplies by gamma once. Each window contributes its mean over real decisions. Padding contributes nothing. Gradients include the encoded history and the simulated path.

Use `Units` to report typical magnitudes. A reward of one and a value of 25 can both have regression targets near one. Units scale regression targets only. The exported head converts predictions back, so an application supplies real rewards to the encoder and backs up real units. A [checkpoint](learning.md#neural-networks) checks the shape, gate, rate, and units on restore. Save the original feature transformation and replay separately.

## What a Snapshot Contains

Three dense layers appear in order. Each stores its input-by-output matrix in row order, followed by one bias per output. Let `F` count features, `H` hidden coordinates, and `A` action slots.

| Layer | Inputs | Outputs |
|---|---|---|
| Encoder | Previous state, features, previous action as a one-hot vector, previous reward | `H` tanh candidates, optionally `H` gate logits |
| Dynamics | State and proposed action as a one-hot vector | `H` next coordinates through tanh |
| Prediction | State | `A` policy logits, one value, `A` rewards, `A` continuation logits |

With a gate, `g = sigmoid(logit - 1)` and the new state is `old + g * (candidate - old)`. Without it, the candidate replaces the old state. The dynamics layer does not see the next real observation. This follows the separation of representation, dynamics, and prediction in [MuZero](https://arxiv.org/abs/1911.08265). The examples train from logged actions with explicit labels and a small scalar network. They make no claim to reproduce the paper's training system.

## Call from Python

Install [the optional wheel](device.md#call-rust-from-python) and export a frozen model. Only training needs Burn. The JSON contains the four shape settings and a flat vector of parameters. The full optimizer checkpoint stays in Rust.

```sh
cargo run --quiet --manifest-path crates/burn/Cargo.toml --example latent -- --export > target/cue.json
```

```python
import json
from pathlib import Path
from arbolearn_native import Latent

weights = json.loads(Path("target/cue.json").read_text())
rows = [
    {
        "initial": [cue, 0, 0],
        "history": [(0, 0, [0, 1, 0])] * 7 + [(0, 0, [0, 0, 1])],
        "actions": [1, 2],
    }
    for cue in (-1, 1)
]
model = Latent(rows, weights=weights, gamma=1.0)
print(model.search([0, 1], budget=8, max_depth=1).action)
```

Each history starts at reset. Each triple holds the executed action, reward, and next features. `Latent.predict` returns hidden coordinates, value, and probabilities in the supplied legal order. `search` accepts indices into the prepared histories. Set `workers` for parallel CPU search or `cuda=0` for a resident GPU model. The default result needs no NumPy. Use `arrays=True` to request read-only NumPy views. The [benchmarks](../performance/latent.md) compare frozen decisions, search quality, and CPU and GPU timing.

### Advance One Observation per Lane

The [streaming interface](../../crates/device/python/python/arbolearn_native/_latent.py) accepts the same weights and histories as `Latent`. `prepare` returns a searchable `LatentBatch`. The next batch shares parameters and owns its current states. It keeps no chain of past batches. Drop old batches once their results are no longer needed.

```python
from arbolearn_native import LatentNetwork

net = LatentNetwork(weights=weights, gamma=1.0, workers=3)
start = net.prepare([
    {"initial": [1, 0, 0], "actions": [0]},
    {"initial": [-1, 0, 0], "actions": [0]},
])
batch = start.advance([
    {"step": (0, 0.0, [0, 1, 0]), "actions": [0]},
    {"initial": [1, 0, 0], "actions": [0]},
])
print(batch.predictions())
print(batch.search([0, 1], budget=8, search_single_action=True).visits)
```

Specify `cuda=0` in place of `workers=3` for GPU search. Every call to `advance` supplies exactly one update per lane. A step must use a previously legal action. A reset supplies new initial features. This is also how a lane resumes after an empty mask. Errors leave the previous batch available. See the [online timings](../performance/latent.md#time-a-new-observation) for how much history replay costs.
