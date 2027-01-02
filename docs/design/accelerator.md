# Search on an Accelerator

Choose where the search tree lives. The backends use player coordinates, the same reward and discount convention, and the [root policies](root.md). Select a backend at the application boundary.

| Workload | Use | Who Owns the Search |
| --- | --- | --- |
| Rust rules, graph search, proof, or reuse | Rust `Search` or `ModelSearch` | The CPU owns the graph. A [driver](runtime.md) can send batches of leaves to any evaluator, including a device. |
| Fixed-width tables or Rust transition functions | [`arbolearn-device`](device.md) | A CUDA thread can own one tree. For a wide learned state a warp can collaborate on its predictions. The same model can run on the CPU. |
| A custom CUDA inference pipeline | [`BatchedModel::cuda`](#batch-the-predictions-on-cuda) | The GPU keeps the trees. A Rust callback submits work on one fixed block of requests per round. |
| Python callers with tables, [affine dynamics](device.md#run-an-affine-model), or [recurrent snapshots](latent.md#call-from-python) and either [tree precision](#choose-recurrent-tree-precision) | [`arbolearn_native`](device.md#call-rust-from-python) | Rust runs the CPU or CUDA trees and returns all six outputs to Python. |
| Python simulators with opaque state or fallible predictions | [`arbolearn_native.Recurrent`](device.md#expand-python-states-on-demand) | Rust owns the CPU trees. Python evaluates batches of missing edges. |
| Fixed batches of independent trees with JAX rules or learned transitions | [`arbolearn_jax`](../../research/jax/arbolearn_jax/__init__.py) | The device owns selection, expansion, evaluation, backup and root reporting for the whole call. |

The [JAX research reference](../../research/jax/README.md) implements the search policies and storage over JAX arrays. JAX handles compilation, random numbers, and device execution. Rust has no Python dependency and no implicit device dispatch. A Rust callback that mutates a game cannot run inside the compiled loop. [`mctx`](https://github.com/google-deepmind/mctx) provides a comparison, Pgx supplies a game and Modal can run the benchmark. None is a runtime dependency of either search.

See the [paired measurements](../performance/standard.md#device-search) for a table and a recurrent model on the same inputs.

The [finite table comparison](../performance/tables.md) gives timings for both Python interfaces. The default in `take_away.py` is the Rust extension in double precision. A missing extension or unsupported device produces an error. Select `--backend jax` for the independent JAX reference or `--backend auto` for the earlier automatic fallback. The [comparison](../performance/rust-jax.md) explains the scope of the Rust recommendation. Both accept `--precision f32`. For learned weights Rust rounds the frozen table after double-precision inference. JAX evaluates the network in the requested precision. Use `--backend materialized` to convert finite Python rules once. The live callback stays in double precision. See the [precision study](../performance/planners.md#precision-and-ties) for differences in both values and choices.

## Choose Which Operations to Move

Measure from the arrays your application already has to the result it actually consumes. Keep the model, precision, legal actions, root schedule, and budget fixed. Compare move quality separately. Record startup and steady-state costs.

- **Finite model.** Reuse a [Rust table](device.md#search-a-table) for repeated decisions. A fixed network can run once per decision state. When the critic changes on a fixed graph, [replace just the values](../performance/tables.md#update-only-the-critic) with `table.with_values(value)`. When priors change too, [refresh the two heads](../performance/tables.md#update-the-actor-and-critic) on the same graph. Include [table preparation](../performance/tables.md#rebuild-a-model-on-each-call) when the dynamics change. For short searches on CUDA, compare against a JAX function that compiles root lookup and search together. For Python callers, [returning arrays](../performance/planners.md#when-jax-wins) avoids building a Python number for every visit count and score.
- **On-demand predictions.** The [Python callback comparison](../performance/recurrent.md) separates callback overhead from duplicate work. Choose a deterministic state key when multiple trees share transitions. Independent draws from a simulator must retain their randomness.
- **Structured state.** For a model over NumPy arrays, `Recurrent.from_columns(..., structured=True)` preserves [nested state fields](device.md#expand-python-states-on-demand). Use `ArrayPrediction.from_logits` for masked policy outputs. The Rust driver sends only the rows that need new predictions. A JAX function that depends on padding or a fixed shape needs adaptation.
- **Affine dynamics.** [Compile one predictor per action](device.md#fit-affine-dynamics) into the Rust CPU or CUDA tree. The [paired comparison](../performance/recurrent.md#distinct-continuous-states) uses distinct states so a cache cannot reduce the workload.
- **Learned dynamics.** Try the [native snapshot](latent.md#call-from-python) for the supported architecture. A [single CPU worker](../performance/latent.md#cpu-and-prediction-batches) lost to batched JAX across several hidden widths. Grouping predictions and caching parent projections helped. Compare again with the actual worker count. Keep JAX for arbitrary compiled transition functions that use JAX operators.
- **Board positions.** Try [Burn with packed inference](../performance/residual.md#end-to-end-time) when the CPU needs the tree. The CUDA snapshot reuses exact shapes and scratch buffers across calls. Fixed batches can still be useful when many new shapes occur, at the cost of padding. Test both with the same rules and weights.
- **Training a residual network.** Use [the CUDA trainer](../performance/training.md#measure-the-convolution-algorithm-on-hw5) with fixed FMA or opt into non-fused Winograd. Refit a saved record and check decisions at each target budget.
- **Repeated tree evaluation.** Use a [retained forest](device.md#reuse-a-searched-tree) to compare training rules on fixed visits after releasing the model. On CUDA the [additional work](../performance/recurrent.md#reuse-the-visited-branches) can run before the scores return to the host. A [mixed-player comparison](../performance/recurrent.md#mixed-players-at-depth-one) separates the cost of search from producing labels after the search.
- **Root distributions.** Use [`RootBatch`](device.md#use-the-same-root-rule) for repeated calls on fixed Q and visit arrays. A native table or recurrent search can leave these statistics on CUDA. [Compare CPU, CUDA, and JAX](../performance/targets.md) including uploads and downloads. JAX can keep an entire computation on its device.
- **Recorded transitions.** [Tree Backup and Retrace](../performance/returns.md#starting-from-python) and [V-trace and GAE](../performance/vtrace.md#generalized-advantages) can run on CPU arrays or on a batch uploaded once. Uploading fresh data can take longer than the calculation. For a pipeline that already produces JAX arrays, include the transfer out of JAX before switching.

## Run without JAX

The Rust workspaces run independently of Python. For Python callers install `./crates/device/python`. NumPy enables vectorized expansion and independent numerical checks. The [native suite](../../scripts/check/learning) also works with sequences and the standard library. Run `scripts/check/learning bindings` after installing the wheel.

| Task | Entry Point |
| --- | --- |
| Othello midgames with constant values or uniform playouts | [`arbolearn-device` or `device_bench.py --backend native`](../performance/othello.md#run-independent-trees) |
| Train once and search at several depths without writing a record | [`--fit-search` or `neural_bench.py --backend native`](../performance/training.md#fit-once-and-search-in-memory) |
| Trained table, callback, or enumerated model | [`take_away.py --weights`](device.md#call-rust-from-python) |
| Structured callbacks, chance, and variable visit counts | [`horizon_bench.py --native-only --row-budgets --workers 4`](../../crates/bench/compare/python/horizon_bench.py) |
| Tables, affine or learned dynamics, sampled controllers, and retained trees | [Device benchmarks](../../crates/device/bench) with `--native-only` on the paired scripts |
| Recorded actions, baselines, and advantages | [`root_traces.py --native-only`](../performance/vtrace.md#keep-the-root-policy-fixed) |
| Replaying precision differences | [`precision.py --native-only`](../performance/planners.md#precision-and-ties) with NumPy |
| Training students from visits and improved policies | [`othello --distill-grid`](../performance/distill.md) |
| A solved corpus or an imported set of weights | [`--benchmark-training`, `--benchmark-packed`, and `--replay-training`](../performance/training.md) |
| Repeating an entire fit and checking every parameter | [`--refit-training`](../performance/training.md#refit-in-rust) |
| Limit depth while varying search work or training students | [`--sweep-training` and `--distill-training`](../performance/training.md#separate-depth-from-visits) |
| Rust trees and an evaluator in another process | [`host_bench.py --record`](../performance/host.md#serve-a-training-record-with-numpy) |
| Othello rules and learned evaluation | [`--benchmark-recurrent`](../performance/host.md#use-the-same-rust-evaluator) in Rust and [`--backend numpy`](../performance/residual.md#check-exports-with-numpy) for exports |

The horizon benchmark verifies every field against repeated and retained native results, including mixed row budgets. Its retained tree bytes measure storage for later inspection. JAX reports compiler temporary bytes for the compiled call. The two measurements answer different questions. Random streams also differ. Use the [fixed oracle](../verification.md#when-to-reconsider-the-jax-backend) for cross-implementation agreement.

Keep `arbolearn_jax` when the application supplies arbitrary compiled JAX functions, requires the search itself inside a compiled transformation, or uses a device supported only by that stack. A CUDA learner can already consume native policies and values through [DLPack](#pass-search-targets-to-a-cuda-learner). The Pgx, Mctx and cross-library benchmarks intentionally exercise that environment. The native precision probe runs independent single- and double-precision trees before replaying each numerical update on a fixed path. To see the paths taken by JAX itself run the paired probe.

The optional Python code has three roles. [`arbolearn_jax`](../../research/jax/arbolearn_jax) runs compiled transitions. [Examples and tests](../../examples/accelerator) exercise those transitions. The two [search](../../crates/bench/compare/python) and [device](../../crates/device/bench) benchmark suites provide independent comparisons. Their native entry points load the JAX dependencies only when a comparison needs them.

## Keep the Model State in Its Native Type

[`Recurrent<M, F, S>`](../../crates/device/src/recurrent.rs) separates the precision of the tree `F` from the storage of the model `S`. Both default to `f64`. Existing `Dynamics::step` implementations still work. For a new model implement `TypedDynamics<S>::predict` and call `Recurrent::<M, f64, S>::typed(&inputs, parameters)?`. The state vectors and shared parameters have the same scalar type. Use `f32`, `f64`, or signed or unsigned integers of 8, 16, 32, or 64 bits.

| Data | Representation |
| --- | --- |
| Root state, parent and child state, parameters | `S` |
| Model rewards, values, priors, and discount | `f64` |
| Selection scores, estimates, probabilities and backed-up values | `F` |
| Visit counts and tree links | `u32` |

For example, the [Othello transition](../../crates/device/examples/othello/model.rs) uses two `u64` bitboards and one tag for consecutive passes and the side to move. These occupy 24 bytes per retained state, down from 40 bytes for four floating-point halves and a tag. `into_f32()` changes tree precision and keeps every state bit. [Regression tests](../../crates/device/tests/recurrent/typed.rs) distinguish three adjacent values near `u64::MAX`, including after a change of initial states. They also check the distinct rounding of a model that divides in `f32` and supplies a value to a double-precision tree.

The model can feed the same `tree_planner`, policy improvement, forest and action-only APIs on CPU and CUDA. For batched device inference, `gpu.batched()` and `gpu.predict_batch` use the declared state type. A simulation that generates roots on the device can attach the same model to `CudaLiveSearch::<F, S>::new(...)?.with_dynamics::<M>(parameters)?`. Use `submit_sequence` to retain actions in device memory across turns.

## Change the Starting States

Use [`Recurrent::rebind`](../../crates/device/src/recurrent.rs) or [`CudaModel::rebind`](../../crates/device/src/cuda/model.rs) for a new slice of `Prediction` values under the same dynamics. The number of initial states can change. Preserve the encoding, action order, state width, player count, and action count. The new model shares the parameter allocation. The CUDA version uploads the new states and root predictions. Workspaces that refer to the old model can finish independently.

For a new simulation with the same initial predictions, change `Config::rollout_seed` before preparing the workspace. It reaches each `Dynamics::step` through `Request`. Use `rollout::stream(request.rollout_seed, request.row, request.visit)` or call `Expansion::stream()` in the host callback. [The simulation test](../../crates/device/tests/recurrent.rs) checks both drivers against the same sequence. `Config::seed` and `Root::seed` control the separate Gumbel draws.

## Batch the Predictions on CUDA

Use [`BatchedModel::cuda`](../../crates/device/src/cuda/batched.rs) for a model that processes a batch of parent states and actions together. A model with arbitrary Rust state can still use the [host driver](device.md#predict-a-batch-on-the-host). A small transition function compiled with the search can use [`Recurrent`](device.md#supply-recurrent-dynamics) to avoid a launch between visits.

1. Give `BatchedModel::new` finite, fixed-width initial states such as `Vec<f64>`. Set `with_chance` for stochastic outcomes below decision roots. Use `into_f32` for a single-precision tree. Tree precision is independent of state storage. Model values, rewards, discounts and priors cross the callback boundary as `f64`.
2. Call `cuda(0)?` for `f64` state or `cuda_typed::<S>(0)?` to retain the original scalar type. For example, use `f32` for learned features or `u64` to keep every bit of a board. [These tests](../../crates/device/tests/recurrent/cuda/typed.rs) exercise both tree precisions. Use `prepare(&roots, config)?` to reuse the tree storage for repeated searches. For a larger batch, call `search`, `search_columns`, or `search_actions` directly. The driver splits the roots at `with_batch_limit` and preserves their order.
3. Each callback receives a [`CudaExpansion`](../../crates/device/src/cuda/batched/rows.rs). Launch the predictor on the supplied client, with one output row for each active input. Read only the three input planes. Write the next player in `actor`, even for a terminal. A missing live reply is a transition error. The [CubeCL test](../../crates/device/tests/recurrent/cuda.rs) shows a complete predictor with independent rollouts.
4. Read the result, request just actions, or call `into_forest` on the workspace to keep the trees for [another policy](device.md#reuse-a-searched-tree). As with the compiled model, reading a forest also checks for failed transitions.

| Plane | Elements per Row | Meaning at Entry |
|---|---:|---|
| `state` | State width | Parent features or zeros for padding |
| `action` | 1 | Slot index, or the action count for padding |
| `visit` | 1 | Zero-based visit for an active row |
| `actor` | 1 | Invalid until set to the next player or the player count for chance |
| `child` | State width | Zeros |
| `discount` | 1 | Zero |
| `reward` and `value` | Players | Zeros, in fixed player order |
| `prior` | Actions | −1 in each unavailable slot. Set a nonnegative mass for each legal slot |

The `state` and `child` planes have the chosen type `S`. Use `Prediction::map_state` to pack a model's existing starting predictions without changing the legal actions or scores. The [resident network example](cuda.md#expand-a-tree-with-a-resident-network) uses three `u64` words per position and a single-precision tree.

An inactive row needs no inference. Check for the sentinel before indexing a model. Use `offset + local_row` for the global row when drawing a simulation. The callback can reuse its own parameter buffers. It must enqueue all buffer accesses before returning. Later rounds overwrite the same storage.

The [shared selection loop](../../crates/device/src/kernel/model.rs) finishes cached visits locally. Each round can add one new edge per tree. The number of rounds equals the largest bound on new edges in that block. This keeps the request shape fixed and avoids a host read for each active count. Some calls can contain only padding, particularly when the trees reach terminals early. For a one-step horizon the bound also accounts for the limited number of candidate actions.

```sh
cargo test --release --manifest-path crates/device/Cargo.toml --features cuda \
  --test recurrent -- --test-threads=1
```

### Reuse a Compiled Transition

A [`CudaModel`](../../crates/device/src/cuda/batched/dynamics.rs) already owns everything needed to fill the prediction rows. Its `batched()` view shares the root data and initial vectors. Use `predict_batch` for the first stage of an evaluator or to compare an independent kernel with inline search.

```rust
let model = recurrent.cuda(0);
let batch = model.batched();
let mut plan = batch.prepare(&roots, config)?;
let columns = plan.run_columns(|requests| model.predict_batch(requests))?;
```

To bound tree and state storage, set a nonzero limit on this view. A block stays resident until it finishes. The next block starts with a new offset. This also works with `search_actions` and `search`. A single prepared plan rejects batches above the limit.

```rust
let limit = std::num::NonZeroUsize::new(128).unwrap();
let blocks = model.batched().with_batch_limit(limit);
let columns = blocks.search_columns(&roots, config, |requests| model.predict_batch(requests))?;
```

The adapter calls `TypedDynamics::predict` on active requests and skips padding. For existing `Dynamics` models this calls `Dynamics::step`. The number of state elements, players, and actions must match. Each request still receives its global row number and visit index. Only the tree arithmetic changes with the tree precision. The callback uses `S` for state and `f64` for predicted statistics in both modes.

The [take-away example](../../crates/device/examples/take_away.rs) compares the whole result, including every visit count. It also reports how many prediction rounds a separate evaluator needs. Inline predictions save launches when the transition is cheap. A separate kernel permits a different division of work across the batch.

```sh
ARBOLEARN_DEVICE_BATCHED=1 cargo run --release --manifest-path crates/device/Cargo.toml \
  --features cuda --example take_away -- 2048 128 21
```

## Pass Search Targets to a CUDA Learner

Use [`CudaDecisionBatch::copy_matrices`](../../crates/device/src/cuda/targets/export.rs) to give a learner independent row-major `f64` policies and values. The original batch can keep supplying other critics and trajectory targets. For `f32` supervision, `CudaTrainingLabels::into_matrices` transfers both allocations directly. Each `CudaMatrix` has a shape, device ordinal, and device address. Keep it alive until the learner finishes all asynchronous work on it. The allocator owns the memory.

For a fresh decision use `CudaRootBatch::target_matrices` or `CudaForest::target_matrices`. To include the original improved policy's mass on unvisited actions, use `CudaForest::improved_matrices`. These methods can transfer exclusive outputs directly. Shared storage requires a private copy. The scores and trees remain reusable.

The optional Python binding implements the [DLPack protocol](https://dmlc.github.io/dlpack/latest/python_spec.html) for the two decision arrays. Both arrays are ready on the GPU when `cuda_targets()` returns. Only metadata and validation status need to reach host memory. No framework besides the caller's consumer is required.

```python
import torch
from arbolearn_native import RootBatch

roots = RootBatch([[3., 1.], [2., 2.]], cuda=0)
labels = roots.cuda_targets(temperature=0.75)
policy = torch.from_dlpack(labels.policy)
value = torch.from_dlpack(labels.value)
assert policy.shape == (2, 2) and value.shape == (2,)
```

[CuPy](https://docs.cupy.dev/en/stable/reference/generated/cupy.from_dlpack.html) and [JAX](https://docs.jax.dev/en/latest/_autosummary/jax.dlpack.from_dlpack.html) also accept the two fields. Enable double precision before requesting `copy=False` with JAX. An export from a forest has one value column per player, even if there is only one. Both `RootBatch` and `PreparedRoots` export a vector of values. Call `forest.cuda_targets(interior=..., root=...)` for a fresh backup or `forest.cuda_improved_targets()` for the improved policy.

The first successful handoff consumes that field. The [consumer](https://docs.pytorch.org/docs/stable/generated/torch.from_dlpack.html) can then write to its own snapshot. Request a new pair to hand it to another learner. A producer call with `copy=True` makes an extra device copy before handoff and leaves the original available. Cross-device transfers, CPU batches, and attempts to consume a field twice raise `BufferError`. A consumer requesting no synchronization with `stream=-1` can take the completed original but cannot request an extra copy.

Run the [comparison](../../crates/device/bench/cuda_exports.py) on one GPU. The fresh case starts from resident scores and computes the policy. The fixed case starts from saved decisions. Both transfer routes end with ready arrays on the same GPU. A transfer back to the CPU checks every value after the timer.

```sh
python crates/device/bench/cuda_exports.py --cuda 0 --repeat 21
for consumer in torch cupy jax; do
  ARBOLEARN_TEST_CUDA=1 ARBOLEARN_TEST_DLPACK=$consumer \
    python -m unittest discover -s crates/device/python/tests -p test_dlpack.py
done
```

## Choose Recurrent Tree Precision

Use `ModelPlanner::with_precision` or `LatentPlanner::with_precision` with [`TreePrecision`](../../crates/device/src/planner/live.rs). The choices are `F64` (default), `F32`, and `F32Compensated`. This setting follows fresh observations through action selection, policy labels, and retained trees. Enumerating a finite model still uses the precision of the requested table.

- For an existing [`Recurrent`](../../crates/device/src/recurrent.rs) or [`BatchedModel`](../../crates/device/src/recurrent/batch.rs), call `into_f32()?` before searching. This moves the states and weights. It also works with state handles that cannot be cloned. Add `with_compensated_backups()` to keep a rounding residual.
- On a frozen `LatentNetwork` or `CudaLatentNetwork`, call `prepare_f32` to share one network across root batches. A CUDA model already in memory can produce a second tree configuration with `to_f32`.
- The Python `Affine`, `Latent`, and `LatentNetwork` constructors accept `tree_precision="f64"`, `"f32"`, or `"f32-compensated"`. A new observation from `advance` retains that choice. Direct Python callbacks still use double-precision trees.

Model inputs, parameters, and hidden states keep their original precision. A predictor supplies double-precision rewards, discounts, values, and prior weights. Search normalizes the priors before narrowing the tree inputs. A positive prior that would disappear or a finite prediction outside the single-precision range fails the call. A planner commits its action draws only after a successful batch.

Use `--compare-precision --spread` with [`affine.py`](../../crates/device/bench/affine.py) or [`latent.py`](../../crates/device/bench/latent.py) to measure both precisions and count changes in actions and visits. The JAX control also keeps double-precision model arithmetic and uses a single-precision value to choose its tree type. With `--native-only` the comparison runs without JAX.

## Choose Table Precision

To keep only single precision, call `F32Table::new`, `F32Table::from_columns`, `F32Table::from_finite`, or `F32Table::from_mdp` directly in Rust. Both table types accept borrowed `f32` and `f64` numeric columns. They share a [packing loop](../../crates/device/src/table/pack.rs) that handles masks and normalizes one row of priors in double precision. The compact builder needs one extra double per action, independent of the number of states.

In Python, `F32Table(rows, compensated=True)` and `F32Table.from_columns(**data)` accept the same model data, workers, and CUDA index as `Table`. When all four real columns are plain NumPy `float16` or `float32` arrays, the binding stores an immutable `float32` snapshot. Integer or wider real inputs use double precision through normalization. See the [peak memory comparison](../performance/tables.md#build-a-single-precision-table). For a finite callback, use [`materialize_f32`](device.md#enumerate-a-finite-callback). For transformations of an existing model, including potential shaping, build a `Table` first.

In Rust, `let compact = table.to_f32()?;` builds an independent [single-precision snapshot](../../crates/device/src/table/single.rs). It shares the integer graph and ranks rounded priors in a separate cache. From a CUDA table use `gpu.to_f32()?` on the same device. Drop the original snapshot to free its real buffers when you no longer need it. Cloning either table shares every model buffer until a transformation writes to it.

Add `examples/accelerator` to `PYTHONPATH` to compare two adjacent budgets at [nine stones](../../examples/accelerator/test_native.py).

```python
from arbolearn_native import Table
from take_away import states

table = Table(states())
compact = table.to_f32(compensated=True)
result = compact.search([18, 18], budget=63, row_budgets=[62, 63])
assert result.visits == [[31, 31], [32, 31]]
```

Both precisions use the same [tree search](../../crates/device/src/kernel/steps.rs) on CPU and CUDA. The single-precision path rounds inputs once and runs selection, expansion and policy improvement in `f32`. It rejects overflow during conversion and positive priors that would round to zero. It widens the final fields for the usual result interface. Allow rounding error in the sum of the probabilities. In Python, `targets_for` uses the visited scores after widening. Use `search_forest` or `retain_tree=True` for [interior revaluation](device.md#reuse-a-searched-tree) in either precision.

A single-precision forest keeps its original `f32` planes. A reverse pass reads the stored predictions, rewards, discounts, and chance probabilities in double precision. It allocates one temporary double per node and player plus one double per action and active row. The pass reuses each row of weights across that tree. A one-step search keeps just the report and actor metadata. At any depth a root edge without interior evidence keeps its reported Q. A pass cannot recover an action missed during search or distinguish scores that already rounded to a tie.

`forest.improved_decisions()` checks the raw single-precision policy mass to `1e-6`, normalizes in double precision, and evaluates every player under those probabilities. The raw fields in `forest.result()` stay unchanged. Explicit policies from `forest.decisions()` use only visited edges.

Set `compensated=True` or call `with_compensated_backups()` in Rust to reduce [spurious tie breaks](../performance/planners.md#precision-and-ties) in deterministic trees. Each update recovers the previous total from a rounded mean, visit count, and residual. The sum and division use `f64` and the stored mean and residual use `f32`. Chance expectations and one-step searches keep their usual storage. A rounded input or a different search path can still change the result.

## Run a Batch

Use Python 3.12 or later with [JAX for the target device](https://docs.jax.dev/en/latest/installation.html). The [CPU comparison](../../crates/bench/compare/python/requirements/cpu.txt) also supplies JAX. Use the [CUDA requirements](../../crates/bench/compare/python/requirements/cuda.txt) for GPU timing. From the repository root, run the following commands.

```sh
python -m pip install "arbolearn-jax @ git+https://github.com/ciuzhienki/arbolearn.git#subdirectory=research/jax"
python examples/accelerator/take_away.py --backend jax --device cpu
python examples/accelerator/take_away.py --backend jax --device gpu --batch 256 --budget 800
JAX_PLATFORMS=cpu python -m unittest discover -s examples/accelerator
JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 python -m unittest discover -s examples/accelerator
```

For development, use `PYTHONPATH=research/jax` with an existing JAX installation to test source changes. The example also accepts `--device tpu`. Requesting a missing backend fails. The program prints the device, the first action, visits to each of its alternatives and throughput. The first run compiles and warms the search. Timings [wait for the results](https://docs.jax.dev/en/latest/benchmarking.html) of each subsequent run. The tests above select the CPU explicitly. Omit `JAX_PLATFORMS=cpu` to check the default device.

## Supply an Environment

In [take-away](../../examples/accelerator/take_away.py), `predict` builds a batch of roots. `play` advances one action per row. A network can instead carry a batch of latent states, with its weights passed as `params`. Use the same action slots and player coordinates throughout the batch.

| Input | Shape | Meaning |
| --- | --- | --- |
| `state` | Arrays with leading dimension `B` | State or embedding, possibly nested |
| `player` | `[B]` | Integer player in `0..P`, including on terminal rows |
| `value` | `[B, P]` | Estimate or terminal utility in fixed player coordinates |
| `legal`, `priors` | `[B, A]` | Boolean mask and finite weights in action order |
| `chance` | Optional `[B]` | Boolean afterstate marker, with the probabilities in `priors` |
| `reward`, `discount` | `[B, P]`, `[B]` | Edge reward and multiplier for the child's value |

Call `search(root, params, key, recurrent, budget=N)`. The pure function `recurrent(params, key, state, action)` returns a `Transition` with a child `Prediction`, reward, and discount. Preserve shapes and data types across steps. The [input checks](../../research/jax/arbolearn_jax/_inputs.py) report incompatible arrays while tracing, including any change to the structure or leaves of the state. They do not inspect individual device values. Use finite values, discounts in `[0, 1]` and a different key for each independent search. Inactive rows can duplicate a valid expansion from the same batch. Keep predictions independent across rows so padding cannot affect them.

Use `Prediction.from_logits(state, player, value, legal, logits)` for a policy network. It masks illegal slots before subtracting the largest logit. Supply finite legal logits or negative infinity to give a slot zero weight.

An empty mask ends the game. The returned action is `-1` there. A decision root with only one legal move chooses it immediately. By default other rows spend `N` visits below the root. Negative weights count as zero. The fallback when all legal weights vanish is uniform. Ties prefer higher priors, then earlier slots.

When modeling enumerable chance events, set `chance` on **every** prediction, including decisions and terminals. Each chance row predicts an afterstate value. The allocator tracks outcome probabilities and estimates their [expectation](estimation.md#chance-nodes) over the visited mass. The afterstate estimate counts as one visit. A chance root returns action `-1`, preserves its probability distribution and spends the budget even if only one outcome is possible. Leave `chance=None` throughout for smaller deterministic trees.

## Search Options and Results

```python
from arbolearn_jax import search

result = search(root, params, key, recurrent, budget=800, candidates=16)
action = result.action
policy_target, value_target = result.improved, result.policy_value
```

- `rule` selects `"tracking"` (default), `"puct"` or `"uct"`. Set `candidates=0` to use the same rule at the root. Otherwise the root uses sequential halving.
- `candidates=None` computes the cap from the budget exactly as Rust `Spec::adaptive` does. Omitting the argument retains 16. A [comparison with noisy payoffs](../design-evidence.md#when-to-adapt-the-candidate-count) shows where a broader cap helps. Match the noise setting explicitly when comparing backends. Rust draws noise by default and JAX uses zero.
- `reconsider=True` keeps equally visited actions eligible during the first round after reducing the width. This matches the [visit schedule in Mctx](https://github.com/google-deepmind/mctx/blob/main/mctx/_src/seq_halving.py). For that option JAX takes one visit at a time, including at depth one. The default fixes the survivors before starting the round. In Rust set `Config::reconsider` in either the [host allocator](root.md) or the [device kernel](../performance/planners.md#compare-the-visit-schedule-with-unequal-priors). See the [controlled endgame comparison](../performance/residual.md#account-for-mctx).
- `gumbel_scale=0.0` gives deterministic halving for evaluation. Use `1.0` for self-play. One [Gumbel draw](https://docs.jax.dev/en/latest/_autosummary/jax.random.gumbel.html) per action affects candidate selection, elimination, and play. The improved policy excludes that noise. When comparing candidates tied on visits, the search subtracts the best value among those candidates before scaling. An optimistic estimate for a move outside the shortlist cannot round away their draws.
- `transform="standardized"` is the default Q transform. The alternative `"gumbel"` uses the Rust range transform with visit offset 50 and scale 0.1. Both transforms work with either root noise setting.
- `max_depth` caps transitions from the root. Repeat visits reuse the prediction at the horizon. By default there is no extra depth limit. Pass a positive integer for this limit and nonnegative integers for the budget and any explicit candidate count. The budget must leave room for the extra root slot in signed 32-bit indices.

`result.visits` counts visits per slot. `result.value` estimates the root including its initial prediction. `result.qvalues` holds one vector per action with mixed values for unvisited legal slots and zeroes at illegal slots. `result.policy_value` averages the completed values under the improved policy. With UCT at the root (`candidates=0`), the improved policy and missing Q use equal reference weights over legal, unmasked actions. This includes zero-prior moves, even with no visits. Visit ties still favor the model prior. Halving at the root keeps the model prior for both calculations even if descendants use UCT. At a chance root it returns the expectation over visited outcomes, falling back to the afterstate prediction. A terminal returns its utility.

### Vary Visits per Position

A batch can contain both new games and nearly solved positions. Keep `budget` as a fixed ceiling and pass an integer array of shape `[B]` as `row_budgets`. The search clips each count to `[0, budget]`. Zero requests a decision and targets from the initial prediction with no visits. Terminal and forced decision roots still spend zero visits. A chance root with one outcome still uses its assigned count.

```python
import jax.numpy as jnp

counts = jnp.array([0, 8, 64, 32], dtype=jnp.int32)
result = search(root, params, key, recurrent, budget=64,
                row_budgets=counts, candidates=None)
```

For these four roots, each shortlist and elimination schedule depends on its own count. Changing just the counts keeps the same compiled executable. The ceiling still determines storage. The loop stops when all active rows finish, and each prediction still takes a full batch. Grouping positions with similar budgets reduces padding. See [timings at equal total visits](../performance.md#different-visit-counts-in-one-batch). For a single common budget, omitting `row_budgets` avoids the extra scheduling work.

Try `python examples/accelerator/take_away.py --backend jax --budget 64 --row-budgets 0 8 64 32`. The [mixed batch tests](../../examples/accelerator/test_budgets.py) compare actions, visits and all targets with separate fixed-budget runs using the same inputs and random key.

### Exclude Root Actions

Pass a boolean `exclude` array of shape `[B, A]` to skip selected actions for one search. A true slot removes the move at the root only. A later state can still use the same action. The masks and visit counts can both change between calls to a single compiled executable.

```python
# Four roots, each with two action slots.
exclude = jnp.array([[False, False], [True, False],
                     [False, True], [True, True]])
result = search(root, params, key, recurrent, budget=64,
                row_budgets=counts, exclude=exclude)
```

At a decision root, the search normalizes the full legal policy first. PUCT keeps the original prior mass on surviving moves. Changing the legal mask before normalization can therefore change which actions PUCT visits. If all remaining weights are zero, decisions use a uniform prior over the remaining moves. A chance root conditions its probabilities on the remaining outcomes. Removing all positive probability leaves no outcome to visit.

An excluded move receives zero visits, policy mass, and action values. If no move remains, `action` is `-1` and both `value` and `policy_value` return the initial prediction. Rust returns `None` for the policy value when exclusion removes every move. The [exclusion tests](../../examples/accelerator/test_exclude.py) cover forced moves, empty rows, and repeated use of the same action below the root.

## Execution and Limits

In the general case, one compiled loop advances all trees by one visit at a time. Two [device loops](https://docs.jax.dev/en/latest/_autosummary/jax.lax.while_loop.html) follow child links down and parent links back. A positive link leads to another node, a negative link to a terminal or horizon leaf, and zero marks an unexpanded edge. Repeated visits reuse a terminal's stored utility.

Every non-root node has one incoming edge. For deterministic trees, backup carries the discounted returns of all players up the path. For each edge, it stores the visit count and the running mean for the player who made that decision. Selection can read those two numbers without gathering each child's reward and discount. The root keeps a mean per action for all players. With chance enabled, each edge needs all players' means. Backup recomputes parent estimates as outcomes arrive, since a newly observed outcome can change the weights of earlier visits. Both paths return only root results.

Running means preserve identical returns across different visit counts. To complete unvisited actions, the search averages differences from the initial prediction and adds the prediction back. This keeps a constant prediction and matching returns tied even when the value transform would amplify a single rounding error. The calculation reserves two bits of range for differences and rounded probability sums. A convex combination stays within the finite range of the returns. The noise estimate can switch to smaller units separately for each tree. The [scale tests](../../examples/accelerator/test_scale.py) cover wide roots, opposite extremes and large visit counts with single and double precision.

A halving round ranks the survivors with the fewest visits. Under the standardized transform, all tied actions either have visits and known values or share one missing value. Subtracting their best value cancels that common completion. [Ranking](../../research/jax/arbolearn_jax/_policy.py) can therefore read the zero slot for unseen actions and reuse log priors, while computing the scale from the whole root. The range transform and the final policy still use the full completion.

The halving schedule stores only changes in survivor count. For each possible initial width up to the smallest of the action count, cap and budget, it records the visit and new width at each elimination. A table is unnecessary if no row has a cut. A [dense reference](../../examples/accelerator/test_search.py) checks 8,481 combinations of width and budget. At 256 visits and a cap of 42 on a wide root, the old constant held 44,032 bytes. The new constant needs at most 2,064 bytes (43 rows, up to six pairs of 32-bit integers). [Paired HW6 runs](../../archives/research/experiments-adaptive.md#jax-phase-schedule) gave similar runtimes and mixed temporary memory changes. These bytes measure the table alone.

### Tree Storage

Each visit can add one node, so an unrestricted batch reserves `B × (N + 1)` nodes. Each node has a state, two action arrays (priors and child indices), player vectors, and scalar metadata. A negative prior distinguishes an illegal slot from a legal action with zero weight. A long path keeps the batch running until its last row finishes. Changing shapes, the budget, or static options can require recompilation.

A horizon of `D` transitions also bounds the size of the full tree. With `A` action slots and at most `C` children at the root, each row reserves the smaller of these two counts.

- One node per visit plus the root, `N + 1`.
- Every reachable slot down to the horizon, `1 + C × (1 + A + … + A^(D − 1))`.

For deterministic halving, `C` is the candidate cap clipped to the action count. Other policies and batches that allow chance roots use `C = A`. For example, 65 actions, four candidates, 800 visits and two transitions need 265 slots per deterministic tree. The [storage layout](../../research/jax/arbolearn_jax/_tree.py) needs states, prior arrays, and outgoing links only for nodes that can have children. Their bound uses the same formula with depth `D − 1`, giving just five parent slots in this example.

When these bounds differ, each row fills the parent slots from the start and the leaves from the end. An expansion moves exactly one cursor. Since each edge expands at most once and each visit adds at most one node, the cursors cannot meet before the last possible allocation. Repeated visits keep the stored leaf even when another row expands on the same iteration. [Tests](../../examples/accelerator/test_horizon.py) compare this layout to explicit terminal leaves, including sparse action masks and chance nodes.

Two transitions require at most one descent from an existing root child. At this depth the search masks inactive rows and avoids a device loop for descent and deterministic backup. The chance backup uses a counted loop for two or three transitions. Keeping each probability reduction in the same loop body avoids a rounding change seen on the CPU when the first iteration ran separately.

### One Transition

When `max_depth=1` and the budget exceeds one, the [one-step search](../../research/jax/arbolearn_jax/_bandit.py) stores counts and fixed return vectors at the root. It can discard each child's state after computing its return. With chance enabled or an interior root rule, it still selects one action per visit.

With halving and `chance=None`, the search evaluates each candidate once, in the usual visit order with the same random keys. Each subsequent complete round adds one visit to every survivor. The order within that round cannot change the counts or reveal new returns. The search adds these visits in bulk and recomputes the score at each elimination, including its dependence on the current visit count. It assigns any last partial visit by score. See the [paired measurements](../performance.md#short-search-horizons).

Use the Rust core for transpositions, rules without afterstate predictions, proofs, path checks, reuse, cancellation, open budgets, or multiple visits in flight. Single-precision arithmetic, reduction order and close scores can change a later visit. To check sensitive cases, enable JAX double precision and supply double-precision values.

## Check against Rust

The [conformance check](../../crates/bench/compare/python/device_oracle.py) runs [`ModelSearch`](../../crates/bench/compare/examples/device_oracle.rs) with one visit at a time. Rust exports the transition table and reference answers. JAX replays the same 48 starting states in double precision under 24 fixed-budget configurations and 36 configurations with different budgets per row. Each configuration runs with all legal actions and again with root exclusions. The 48 rows cover all 16 ways to mask four actions three times each. The matrix covers three allocation rules, both value transforms, chance nodes, and deterministic games. The variable cases also cover adaptive candidate counts. Use `--backend jax` to require JAX. Without a backend flag the checker prefers the installed Rust extension. Pass `--backend native --cuda 0` to check the CUDA wheel. With a saved `--reference` file the native check runs without Cargo, JAX, or NumPy.

```sh
JAX_PLATFORMS=cpu python crates/bench/compare/python/device_oracle.py --backend jax
```

## Compare with `mctx`

The [paired benchmark](../../crates/bench/compare/python/device_bench.py) uses the [existing Othello adapter](../../crates/bench/compare/python/mctx_bench.py) for both players. With the comparison requirements installed, generate the 20 midgames in a scratch directory. Passing zero skips the endgame solver. Run the benchmark with `cpu` or `gpu`, and add `--rollout` to replace the constant evaluator with one random playout.

```sh
cargo run --release --manifest-path crates/bench/compare/Cargo.toml -- positions target/device-positions 0
python crates/bench/compare/python/device_bench.py timing cpu target/device-positions --batch 20 --budget 800 --memory
```

By default the benchmark runs JAX and `mctx`. Both searches return just the action. The first timer stops when the device finishes. The `to host` timer includes copying those actions to host memory. Both start with the positions and random key on the device. The script checks legality after both timers, alternates run order, and reports median throughput. Both use 16 candidates and zero Gumbel noise. The policies, value transforms, and tree representations differ. Pass `--transform gumbel` to use the Rust range transform on the JAX side while keeping the same `mctx` reference. The test measures end-to-end cost on that workload. It does not establish equal playing strength or predict performance on another device.

Add `--memory` to print the [compiler's estimate](https://docs.jax.dev/en/latest/201/aot.html) of temporary bytes for each compiled search when available. It excludes arguments, outputs, and runtime overhead. Compare estimates on the same backend. Measure peak device usage separately when choosing a batch size.

For an independent Rust implementation of the benchmark, use [the native runner](../performance/othello.md#run-independent-trees). The Rust and Pgx rules agree on early termination by default. Uniform playouts draw from different random streams.

## Compare with a Trained Network

The [neural benchmark](../../crates/bench/compare/python/neural_bench.py) uses the same [Othello network](../../crates/bench/compare/python/othello_net.py) for both searches, including the first prediction. Generate the solved data once. The positions command replaces the two JSON files in its output directory. Use an existing set of 1000 positions if available.

```sh
cargo run --release --manifest-path crates/bench/compare/Cargo.toml -- positions archives/lab/othello/positions 1000
PYTHONPATH=research/jax python crates/bench/compare/python/neural_bench.py cpu archives/lab/othello/positions --batches 32 --repeat 1
PYTHONPATH=research/jax JAX_PLATFORMS=cpu python -m unittest discover -s crates/bench/compare/python -p test_neural_bench.py
```

For a local GPU use `gpu` in place of `cpu`. The last 256 positions are reserved for scoring. The policy head learns to put equal mass on all optimal actions. By default the value head sees children of the training positions, with the solved edge utilities negated for the next player. Use `--value-source roots` to see how the choice of training examples affects search. The [performance report](../performance.md#neural-search-on-hw6) explains the sampling bias.

The benchmark compiles and warms each search for each batch size and budget. Timings include Pgx game transitions, network inference, search, and synchronization. Replay, fitting, compilation, copying out the answers and checking legality are outside the timer. Use `--deep-budget 800` to add a run at the largest batch size. Set `--max-depth 30` to give both implementations the same depth limit. The script checks repeatability and counts optimal actions once per test position.

To compare revisions, point `--paired` at a second copy named `original_jax` on the Python path. Each search gets the same fitted parameters, evaluation rows, and keys. The benchmark checks that both revisions choose the same action on every position, including ties in solved value. Repeat `--max-depth` to reuse the network for several limits, with `0` for unrestricted search.

```sh
python3 -EsB scripts/data fetch --package tests
work=$(mktemp -d)
python3 -EsB scripts/data extract --package tests "$work/inputs"
PYTHONPATH="research/jax:$work/inputs/bench/measurements/history" python crates/bench/compare/python/neural_bench.py gpu archives/lab/othello/positions \
    --paired --batches 128 --budget 128 --repeat 5 --max-depth 1 --max-depth 2 --max-depth 0
```

The [measurements with one fit](../performance.md#using-one-fit-at-three-depths) report synchronized batch times and check the actions at each depth separately. Different training runs can produce different weights even with the same initialization.

## Rust Trees with a Device Evaluator

Use the [host benchmark](../../crates/bench/compare/python/host_bench.py) to measure `ModelSearch` with the same training split and network. Prepare `endgames-14.json` as [above](#compare-with-a-trained-network). Start from the repository root.

```sh
cargo build --release --offline -p arbolearn-bench --bin recurrent
PYTHONPATH=research/jax python crates/bench/compare/python/host_bench.py cpu archives/lab/othello/positions \
    --batches 16 --holdout 32 --width 8 --blocks 1 --epochs 1 \
    --budget 64 --packets 1 2 --rows 9 --repeat 2 --compare
```

The [Rust process](../../crates/bench/runner/src/bin/recurrent.rs) routes a packet per tree with `model::lockstep_bounded`. The [Python evaluator](../../crates/bench/compare/python/host_model.py) stores Pgx positions on the device. The only inputs to recurrent inference are a parent index and an action for each row. The result carries the player to move, a value in player zero's coordinates, and 65 policy weights. An illegal action uses `-1` so a legal action can have zero weight. A terminal has no legal moves and carries the final reward. Othello uses zero edge rewards and unit discounts here.

The [HW6 comparison](../performance.md#rust-trees-with-neural-evaluation) measures the cost of each arrangement. The driver starts each group of `B` trees with state indices `0..B`. Each real inference adds one state. A search with `N` visits needs at most `B × (N + 1)` live slots. For a maximum batch of `R` rows the evaluator keeps another `R - 1` slots so the last padded write fits even when only one slot remains. Padding repeats the first valid request and consumes no handle. The [tests](../../crates/bench/compare/python/test_host_bench.py) reconstruct the state of each slot using individual game steps, including the last write and the first reuse of the pool.

`--rows` limits the recurrent batch, with a default of `B` times the packet size. A low limit splits a packet across calls. A high one can waste inference on padding. The initial prediction always covers all `B` roots. Use `--compare` to alternate each measured search with a complete device search. Both return actions and root visit counts to host memory. The runner checks legal moves, visit totals, and repeatability. It reports differences between implementations separately, since larger packets and different arithmetic can change the search.

## Run on Modal

Both runners require a configured Modal account and request one [GPU](https://modal.com/docs/guide/gpu) with no retries. They require CUDA and reject a CPU fallback. The oracle needs only the Rust export. For timing, prepare the midgames or solved endgames as above before running the corresponding command.

```sh
mkdir -p target
cargo run --quiet --release --manifest-path crates/bench/compare/Cargo.toml --example device_oracle > target/oracle.jsonl
modal run crates/bench/compare/python/modal_bench.py --evaluator oracle --reference target/oracle.jsonl
modal run crates/bench/compare/python/modal_neural.py --distill --batch 128 --budget 128 --repeat 5
modal run crates/bench/compare/python/modal_neural.py --budget 128 --repeat 5 --deep-budget 800
modal run crates/bench/compare/python/modal_neural.py --budget 800 --batch 256 --max-depth 30 --repeat 3
modal run crates/bench/compare/python/modal_bench.py --evaluator rollout --batch 128 --budget 128 --repeat 3
modal run crates/bench/compare/python/modal_bench.py --evaluator constant --batch 256 --budget 800 --repeat 5
```

To build the Rust host in one temporary container, run the [host runner](../../crates/bench/compare/python/modal_host.py) after preparing the solved positions. It sends the Rust and Python sources, Cargo manifests, and endgames. It runs the Rust protocol and neural adapter tests before fitting. The first command stays on the CPU. The second requests [HW6](../../crates/bench/measurements/hardware.md) for up to 540 seconds.

```sh
modal run crates/bench/compare/python/modal_host.py --smoke --batch 16 --budget 64 --packets 1,2 --rows 9 --repeat 2 --compare
modal run crates/bench/compare/python/modal_host.py --gpu --batch 128 --budget 128 --packets 1,4 --repeat 5 --compare
```

Generate the reference file on the CPU host and make it available to the Modal client. The [host check](../../crates/bench/compare/python/oracle_data.py) rejects duplicate or missing cases, invalid transitions and inconsistent visit totals before requesting the GPU. Oracle mode runs the device tests, then checks **5,760 searches**. Of these, 2,304 have a budget of 37 and 3,456 cover every budget from zero to 37. Half use root exclusions. Older exports with 24 fixed configurations or 60 fixed and mixed configurations still work.

The check requires exact actions and visit counts. It allows absolute error up to 0.000002 on policies and values. For unvisited legal actions, it independently computes the [mixed value](estimation.md) from the Rust visits, visited returns, initial value and reference weights (uniform for a UCT root, model priors otherwise). Illegal slots must have zero return vectors.

The `--distill` option runs the neural adapter tests, fits a teacher, then compares four policy targets using five matched student initializations (2026--2030) and the same mini-batches. Both transforms see identical root noise. Each search supplies both the improved policy and visit targets. The [results](../design-evidence.md#training-on-search-policies) separate greedy moves from moves after search. The timed comparison still uses the teacher.

The [neural runner](../../crates/bench/compare/python/modal_neural.py) has a 330-second timeout. It uploads the backend modules, benchmark scripts and generated endgames to the active workspace. It trains from scratch. The [midgame runner](../../crates/bench/compare/python/modal_bench.py) has a 480-second timeout and runs the search tests first. It uploads the backend modules, take-away example, tests, and benchmark scripts. Only the timing modes require the generated midgames. Its default `--evaluator both` runs constant evaluation and rollouts in succession. Time limits apply to each invocation, including compilation. [Usage charges](https://modal.com/pricing) can apply.
