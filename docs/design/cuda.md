# Size a CUDA Search

Start with a [table or recurrent model](device.md) and build `arbolearn-device` with `--features cuda`. The model can stay on the device while the caller changes the roots, visit budgets, and number of trees per launch.

## Reuse an Uploaded Model

Upload an immutable table once. Use `search` for a single call or `prepare` for repeated searches on the same roots.

```rust
let resident = table.cuda(0);
let mut batch = resident.prepare(&roots, config)?;
let bytes = batch.tree_bytes();
let first = batch.run()?;
let second = batch.run()?;
assert_eq!(first, second);
```

The [host](../../crates/device/src/plan.rs) checks dimensions, applies masks, prepares halving phases and noise, and chooses capacity from the budgets and depth. The [CUDA adapter](../../crates/device/src/cuda.rs) uploads batch inputs and allocates buffers. Each call starts fresh trees in those buffers. A thread or, for some recurrent models, a warp executes the visits for one row. The host reads the root reports after the kernel. There is no host round trip per expansion.

A deterministic halving search sends the candidate indices in rank order. For tables with at least 16 slots and no more states than roots, the host [caches the leading candidates](../../crates/device/src/table/order.rs) for each requested state. Larger requests grow the saved prefix up to the number of positive priors. Each index costs four bytes plus bookkeeping per state. An exclusion or Gumbel noise bypasses this cache for the batch. Changing the table predictions starts a new cache.

The [node layout](../../crates/device/src/plan/blocks.rs) reserves the sum of the individual tree capacities. For the common prefix, rows with the same expansion index occupy adjacent slots in each field. After this prefix each root gets one contiguous range for its remaining expansions. Mixed batches need one additional 32-bit offset per row at launch. The tree stores it in the unused parent slot of the root. A latent model can split each private range at the projection limit. Cached parents then precede all uncached nodes across the batch. This uses one more offset per row, stored in the root state slot after the kernel reads the initial state from its inputs. Search and reverse evaluation keep the original row order.

With one budget of 4,096 and 31 budgets of two, the [capacity test](../../crates/device/src/plan/tests.rs) reserves 4,190 nodes in one block. Padding every row to the maximum would need 131,104. This saves memory even if a long-running row determines when the kernel finishes.

A node uses `6 + A` integer fields of four bytes and `1 + 3P + A` real fields for `A` action slots and `P` players. A real field costs eight bytes by default or four with [single-precision tables](accelerator.md#choose-table-precision). Compensated backups add `P` single-precision fields to each node in deterministic searches deeper than one step. `workspace_bytes` includes the chosen precision and these extra fields. At a horizon of one only roots store the `A` outgoing links and priors. Tree space then grows linearly with width even if every action is visited. Recurrent search adds one state vector per node. `tree_bytes()` counts the tree buffers. Model data, input and output buffers, scratch space, and runtime allocations also require memory. Grouping similar budgets can still reduce idle time. Use the [paired measurements](../performance/standard.md#device-search) to choose a starting batch size.

## Limit the Number of Trees on CUDA

Use [`search_bounded`](../../crates/device/src/cuda/bounded.rs) on a resident table or recurrent model when a batch would need too many trees at once. The last argument is the maximum number of rows in one workspace. Use `search_columns_bounded` for a dense result, `search_actions_bounded` for actions alone, `search_roots_bounded` for a resident matrix of visited scores, or `planner_bounded(config, limit)` for a [search policy](device.md#learn-from-search). Zero is an error.

```rust
let gpu = table.cuda(0);
let bytes = gpu.workspace_bytes(&roots, config, 256)?;
let actions = gpu.search_actions_bounded(&roots, config, 256)?;
assert_eq!(actions.len(), roots.len());
// Every root in this batch has a visited action. Read player zero.
let scores = gpu.search_roots_bounded(&roots, config, 256, 0)?;
```

Call [`workspace_bytes`](../../crates/device/src/cuda/workspace.rs) to size the largest block before reserving any trees. It counts the prepared CUDA buffers for the inputs, trees, scratch space, and results. The block with the highest budget can dominate even if it has fewer rows. Pass `usize::MAX` for a single launch. Allow another four bytes per active row for the actions-only transfer. Budget separately for the resident model, runtime, allocator, and host memory.

When keeping [root evidence](../../crates/device/src/cuda/targets/search/snapshot.rs), allow another 12 bytes per slot over **all** input rows for a double and a visit count, plus eight bytes per row for value output. Each block writes its own range in those matrices. It returns four bytes of status per active row to the host. The host keeps four bytes per input row until it can report errors in the original order. Asking for a policy matrix adds one double per slot.

The host checks the whole input and prepares the root noise once. Each block gets the original row numbers for model requests and diagnostics. This keeps a shared random stream and row-dependent predictions intact even when the final block is short. Separate calls on user slices would restart both. The device reuses the model. The host retains the schedule and final result for all rows. Smaller blocks reduce the memory needed for the trees and add kernel launches and transfers. Retaining a forest still requires storage for all trees.

The [workspace benchmark](../../crates/device/src/cuda/tests.rs) checks every action against a single launch. On [HW5](../../crates/bench/measurements/hardware.md) the table of 101 states and 32 action slots stayed resident. All 2,048 roots had 64 visits in the uniform case. In the mixed case the first 256 had 64 visits and the rest had four. Times are median milliseconds over 12 warm calls to `search_actions_bounded` with the order of the limits rotated. Times include setup and action transfer.

| Maximum Active Trees | Prepared Bytes | Uniform Budgets | Mixed Budgets |
|---:|---:|---:|---:|
| 2,048 | 64,757,820 | 30.39 | 21.51 |
| 512 | 16,189,500 | 89.34 | 22.51 |
| 256 | 8,094,780 | 167.83 | 24.50 |

A limit of 256 used about one eighth of the prepared storage in both cases. It also serialized eight blocks of long searches in the uniform case. The mixed batch had only one such block. Select a limit using the expected distribution of budgets and the memory available alongside the model.

```sh
cargo test --manifest-path crates/device/Cargo.toml --release --features cuda --lib \
  compare_bounded_workspaces -- --ignored --nocapture --test-threads=1
```

## Run a Control Loop on the Device

The [control example](../../crates/device/examples/feedback.rs) executes a continuous sequence of decisions. The same Rust functions define the environment and the transitions used in search. Run it on the CPU or [keep the state in CUDA memory](../../crates/device/examples/feedback/device.rs). Arguments are batch size, visits per decision, number of decisions, and warm repetitions.

```sh
cargo run --release --locked --manifest-path crates/device/Cargo.toml --example feedback -- 73 32 11 7
cargo run --release --locked --manifest-path crates/device/Cargo.toml --features cuda --example feedback -- 73 32 11 7
```

A [live search](../../crates/device/src/cuda/batched/live.rs) holds the shape and workspace. Give it a root predictor and either a batched expansion callback or a [compiled transition](../../crates/device/src/cuda/batched/fused.rs). Each call starts fresh trees. Keep the actual environment state outside the tree. A real observation can differ from the one predicted in search.

```rust
use arbolearn_device::cuda::{CudaLiveSearch, CudaLiveShape};

let shape = CudaLiveShape::new(rows, state_width, players, action_slots);
let bytes = CudaLiveSearch::<f64>::workspace_bytes(shape, config)?;
let mut plan = CudaLiveSearch::<f64>::new(0, shape, config)?;
let history = plan.submit_sequence(turns, reset_or_play, predict)?;
let decisions = history.read()?;
```

- `reset_or_play` gets the turn number, the previous action column (`None` on the first turn), and the writable root planes. Submit kernels on the supplied client. Set the actor even on terminal rows. State, values, and exclusions start at zero. Priors start at −1 for unavailable actions. Zero denotes a legal action with no mass. A row can lower its own budget. The allocated capacity covers the full configured budget for every row.
- `predict` receives the [same expansion batch](../../crates/device/src/cuda/batched/rows.rs) as an uploaded model. Test the action before indexing. Inactive rows can still enter a model batch. For small transition functions, use `plan.with_dynamics::<Model>(parameters)?` and omit `predict`. The traversal then invokes the model only at new edges. If the entire prepared plan needs zero expansions, root reporting needs no transition kernel.
- A [decision column](../../crates/device/src/cuda/targets/search/actions.rs) contains unsigned words. Zero means no action. For a word from 1 through the action count, subtract one to obtain a slot. Larger words indicate errors. Preserve failed rows when feeding back actions. The [sequence](../../crates/device/src/cuda/batched/sequence.rs) holds all turns in one allocation of `4 * turns * rows` bytes. Reading it checks errors in time order at index `turn * rows + lane`. Host decisions start at zero and use −1 for no action.
- Use `submit_actions` to retain only a single turn, or `into_forest` to [read one search under other policies](profiles.md). The returned decisions own their buffers. A new search can reuse its workspace immediately.

Prepared plans repeat the same Gumbel draws and simulation seeds by default. Call `plan.sample_from(t)?` for fresh draws starting at decision `t`. The index advances after each successful root callback and wraps after `u32::MAX`. Replay any segment by restoring the environment state and setting the starting index again. The index is independent of the local turn number passed to the callback. To reproduce the random words on a host, set each `Root::seed` with [`rollout::root_seed`](../../crates/device/src/rollout.rs) and set the search's `rollout_seed` with `rollout::turn_seed`. Within each row the slots draw in order, including illegal ones. Device logarithms may round differently near ties.

See [paired action traces and timings](../performance/recurrent.md#close-the-control-loop).

## Return Actions to Python

For a [CUDA table or model](device.md#call-rust-from-python), set `cuda_batch_limit` on the search. This path uses the same root schedule and buffer layout as the Rust call.

```python
actions = model.search(states, budget=64, actions_only=True, cuda_batch_limit=256)
scores = model.search(states, budget=64, targets_for=0, cuda_batch_limit=256)
teacher = scores.targets(use_visits=True)
```

The limit also applies to host reports and arrays. Omit the limit with `retain_tree=True`. A retained forest needs every tree for later passes. For a recurrent snapshot, choose [the kernel and projection cache](device.md#select-a-cuda-kernel) before sizing a workspace.

## Expand a Tree with a Resident Network

Use the [CUDA batch driver](accelerator.md#batch-the-predictions-on-cuda) to call a frozen policy and value network at each expansion. Enable `resident,cuda-fast` in `arbolearn-burn`. The [Othello example](../../crates/burn/examples/othello/training/resident.rs) packs a board into two bitboards and a turn word. Its [predictor](../../crates/burn/examples/othello/training/resident/kernel.rs) applies the selected move, fills the input grid, runs the network, and decodes the scores on CUDA.

```rust
let device = batch.cuda_typed::<u64>(0)?;
let mut search = device.prepare(&roots, config)?;
let input = CudaMatrix::from_rows(width, vec![0.; roots.len() * width], 0)?;
let mut model = net.prepare_resident(input)?;
let actions = model.with_queue(|queue| {
    search.run_actions(|rows| kernel::apply(queue, rows))
})??;
```

The model can also come from a `CudaCheckpoint` that still resides on the GPU. Use the `CudaPredictor` interface to fill `input()?` on its matrix client and call `predict()?` for each expansion. Use the same feature order as `CudaResidual::predict`. The result has one row per position with policy logits followed by bounded values. The callback supplies the legal mask, turn transitions, and terminal outcomes. An infinite or NaN network output marks that row with NaN. Leave a failed active row unanswered so the driver reports a transition error.

[`with_queue`](../../crates/burn/src/_residual/cuda/cache/resident/queue.rs) captures the fixed network, layout conversion, and output checks on first use. It queues that graph between the encoder and decoder on the current CubeCL stream. Keep all three on the same stream and submit the last use of each prediction before overwriting it. The search and board kernels remain separate. No feature or score array passes through the host. The scope waits once at the end. The outer `?` handles setup, launch, and synchronization failures. The inner `?` handles a failed search.

For one prediction, [`CudaResidualBatch::run`](../../crates/burn/src/_residual/cuda/cache/resident.rs) also works without capture. It waits for matrix accesses on CubeCL and synchronizes the network stream at each inference. Use `capture()?` before repeated fixed-shape calls to reuse a CUDA graph. See the [timings for both methods](../performance/host.md#keep-observations-and-predictions-on-the-device).

Both launch modes reuse hidden grids. The [in-place activation](../../crates/burn/src/_residual/cuda/cache/activation.rs) holds one exclusive device access across the call. The input and output descriptors name the same prefix. A residual block preserves the skip input while it writes its first convolution into a second grid. The next convolution adds half its result to the skip input and activates that grid in place. A network with zero blocks skips the second allocation. See the [paired search check](../performance/host.md#alternate-the-engines-on-one-gpu) for agreement on both players and for working buffer sizes.

With the optional Winograd layout, cuDNN handles convolution, residual addition and ReLU in one call with a zero bias per channel. Inference reuses the skip grid for the destination. Training reads a separate skip grid because the backward pass still needs it. Both use the same [forward implementation](../../crates/burn/src/_residual/cuda/cache/activation.rs). The [cuDNN 9 API](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.5.0/api/cudnn-cnn-library.html) permits a shared residual and destination with identical descriptors. The combined call is deprecated and availability depends on the device and shape.

On HW5 with cuDNN 9.14, the standalone `WINOGRAD_NONFUSED` forward algorithm returned a finite grid even when every input was NaN. A separate ReLU could no longer detect the problem. The combined call preserved NaNs with either residual coefficient. If that combination is unavailable for this algorithm, the runner reports an error. The [overflow test](../../crates/burn/src/_residual/cuda/cache/activation.rs) starts from finite inputs and checks a fresh prediction on the same model after failure.

For a single block, add `device.workspace_bytes(&roots, config)?` and `net.resident_workspace_bytes(roots.len())?`. The former includes the state cache, callback planes, and root results. The latter includes the input and output exchange matrices, activation grids, and cuDNN workspace. Reserve another four bytes per row for action-only output. Also allow for model weights, driver allocations, graph metadata, and any separate host inference workspace. The search estimate uses the largest block when `with_batch_limit` is set. Use a network batch with the actual callback row count, including the final short block.

## Train from a CUDA Search

Enable `resident` in [`arbolearn-burn`](../../crates/burn/Cargo.toml) for a single CUDA student with fixed player coordinates. Reuse the same root order, feature rows, and legal slots across batches. Prepare new positions if any of them change. For example, given an indexed policy and value learner and a resident table, use the following loop.

```rust
let positions = learner.prepare_cuda_positions(&observations)?;
let mut search = table.prepare(&roots, config)?;
let labels = learner.prepare_cuda_decisions(&positions, &mut search)?;
let loss = learner.update_prepared(&labels)?;
```

[`prepare_cuda_decisions`](../../crates/burn/src/planning/_resident.rs) accepts four inputs.

| Source | Teaching Policy |
| --- | --- |
| `&mut CudaSearch` | Run a table in single or double precision and take its improved policy |
| `&mut CudaRollout` | Run a recurrent search and take its improved policy |
| `&CudaForest` | Read the original improved policy of a saved tree |
| `&CudaDecisionBatch` | Use an existing set of labels, such as a tree evaluated with a different root rule |

The direct paths keep probabilities on unvisited actions, including forced moves and zero-budget decisions. A [CUDA kernel](../../crates/device/src/cuda/targets/training/kernel.rs) checks search errors, probabilities, forbidden mass, and finite value targets. It sums probabilities in slot order in double precision. A row must sum to one within `1e-6`. Direct double-precision searches and forests also enforce their `1e-10` limit. Labels retain the original probabilities rounded to `f32`.

The kernel writes separate policy and value buffers for Burn. The validation mask uses one bit per slot, packed across row boundaries. Only one status word per row returns to the host during label preparation. The student can reuse the labels after the search workspace, teacher and positions have gone out of scope. Validation happens before an optimizer step. A mask can detect forbidden mass but cannot detect a permutation of roots with the same legal actions.

Run the [comparison](../../crates/burn/examples/resident.rs) on a CUDA host. It compares training losses and exported parameters after the same updates, and measures label preparation both with and without search.

```sh
cargo run --release --manifest-path crates/burn/Cargo.toml --no-default-features \
  --features resident --example resident -- \
  --batch 256 --actions 16 --budget 32 --steps 4 --repeats 11
```

### Time the Transfer to Burn

These HW5 measurements use three players, 32 input features, and a 64-unit hidden layer. Each row reports median milliseconds from 11 warm calls with synchronization and a rotating order. The last three columns include search and batch preparation. Uploading features and the legal mask once costs the time in the fourth column. Add it to either resident time if the positions change on every call.

| Roots | Actions | Visits | Initial Upload | Host Round Trip | Resident Decisions | Direct |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 16 | 32 | 0.0684 | 4.8574 | 4.7644 | 4.6635 |
| 2,048 | 64 | 4 | 1.1612 | 3.3684 | 1.3847 | 1.3488 |
| 4,096 | 32 | 1 | 0.9222 | 2.0053 | 0.5796 | 0.4921 |
| 1,024 | 128 | 16 | 0.6054 | 3.7565 | 2.5509 | 2.4355 |

With fixed positions, the direct path saved 4% at 32 visits and 75% at one visit in these examples. Training took place separately. Starting with identical weights, four optimizer steps produced zero maximum absolute difference in losses and final weights across the three routes for every shape.
