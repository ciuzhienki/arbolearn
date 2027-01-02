# Check an Othello Training Record

Use the [Rust example](../training.md#reproduce-the-experiment) to create `fit.json` and set `runner`. A [Rust refit](../training.md#refit-in-rust) can check the exact update sequence. Use NumPy to check the record independently or JAX to compare another training implementation.

## Validate the Recorded Batches

The [Rust reader](../../../crates/burn/examples/othello/training/replay.rs) infers the epoch count from the number of updates. It [regenerates the schedule](../../../crates/burn/examples/othello/training.rs) from the split, legal actions, labels, sampling method, and shuffle seed. Every index in `policy_batches` and `value_batches` must match. An explicit `--shuffle-seed` gives policy and value shuffles separate random streams. Older records without that field continue the policy stream for the value draws. The `--init-seed` option controls the original weights. A refit loads the weights from the record.

The [NumPy replay](../../../crates/bench/compare/training/replay_numpy.py) reconstructs each position from its move history. The [record checks](../../../crates/bench/compare/training/training_record.py) require a score of −1, 0, or 1 for every legal action in slot order. Each policy root, including each holdout root, needs at least two distinct outcomes. An independent value root can have the same outcome for every move, including a forced loss.

Compare boards under all eight rotations and reflections. Policy roots must be distinct within each partition. No training root or child may appear among the holdout roots or children. Two edges in one partition can lead to the same child. If the record includes `value_positions`, it needs one distinct value root per training root. These value roots must avoid every policy and holdout root and child, including when the value source is `tree`.

The [batch checks](../../../crates/bench/compare/training/training_batches.py) verify the structure of the draws independently of the Rust random generator. Run the Rust check to verify the exact shuffle. A different permutation can satisfy the structural checks.

- Both index matrices must have the same positive number of rows and 32 columns. Each entry must be an integer in its own pool and fit a signed 32-bit index. A Boolean in a row of integers is invalid. Check these bounds before the device gathers any examples.
- Each pass consumes every index once before another pass begins. A batch can cross the boundary. The trainer concatenates whole policy epochs and drops only the final incomplete batch.
- The `roots` and `separate` sources require matching policy and value indices. The latter uses those indices in a separate set of positions. The `children` source draws one example per legal edge. The `tree` pool also includes one root per training position.

For `children`, an optional `value_order` adds a constraint within each pass.

| Order | Check |
|---|---|
| `rounds` | Draw one child from each parent that still has children before starting another round. |
| `stratified` | Allocate each draw to the outcome furthest below its target count for this part of the batch. Restart the counts at a pass boundary. |
| `siblings` | Pair the lowest and highest remaining scores of the same parent. Pair any middle children across parents. A single leftover must come last. If training stops halfway through a pair, a valid partner must remain. |

Only after these checks does the reference reconstruct the [rotations and reflections](../../../crates/bench/compare/training/training_views.py) for the sampled rows. The board, legal mask, and policy target move together. The pass slot stays fixed. The value board follows its own sampled row.

## Check a Record Independently

The following command needs only NumPy. It replays the games and checks the shapes, observations, split, legal masks, labels, and schedule. It recomputes the first two losses where available with an absolute tolerance of 0.002, bounds the first Adam update, and grades the final policy. It does not train a second network or solve the boards. Use `--audit-training` to check each holdout label with the solver. The same record can [serve a Rust search over a pipe](../host.md#serve-a-training-record-with-numpy).

```sh
export PYTHONPATH=crates/bench/compare/python
python3 crates/bench/compare/training/replay.py fit.json --device numpy
```

For an independent fit install JAX and Pgx and run the next pair. This also checks the features against Pgx. Use `gpu` on CUDA. Add `--precision highest` to request high precision for the products or `--adam-default` to compare the default epsilon in JAX. In one width 16 CPU fit, matching epsilon reduced the largest final parameter difference from 0.00590 to 0.000000618.

```sh
python3 crates/bench/compare/training/replay.py fit.json --device cpu --profile --export fitted.json
"$runner" --replay-training fit.json fitted.json
```

The Rust reader buffers 64 KiB at a time. In one container a 30,918,880-byte record and a 9,311,397-byte weight file took 127.82 seconds to parse and replay when the JSON parser read directly from the files. With buffering, the same executable took 2.58, 2.49, and 2.52 seconds for the complete command. The output matched byte for byte. This measures file access and replay together on that filesystem.

The last command evaluates both parameter vectors with the same Rust inference backend, rules, and search. Budget zero uses the first legal maximum. At 8, 32, and 128 visits the trees use standardized scores and zero noise. A tie in the number of optimal moves can hide disagreement on individual positions. Check `agreement`, `better`, and `worse` too.

## Choose a Timing Boundary

The optional [JAX replay](../../../crates/bench/compare/training/replay_jax.py) keeps the recorded Rust checkpoints on the host during training. It starts each fit from the same initial weights. The first fit includes compilation. Use the warm fits to compare training times.

| Option | Start | Stop |
|---|---|---|
| Default | Inputs and initial optimizer state are ready on the device. | Training finishes on the device. Weight and loss transfers follow the timer. |
| `--time-loss` | Same as the default. | The device checks the final weights for finite values and the host receives and checks every batch loss. Weight export follows the timer. |
| `--time-host` | The host sends initial weights and the device initializes Adam. Training data are already on the device. | The host receives the final weights and all losses. |

By default a compiled loop gathers the examples for each update. Use `--stepwise` to dispatch one update at a time. With `--prebatch`, JAX gathers the whole schedule before any fit, then releases the original input arrays and indices. The report gives the preparation time including compilation in `jax_batch_prep_ms` and the size of the prepared arrays in `jax_prepared_bytes`. The first update, gradient checks, and dispatch profile use the same prepared batches.

The [loss report](../../../crates/bench/compare/training/replay_metrics.py) averages the last `min(steps, training_roots // 32)` updates. A refit needs at least one complete batch. The report subtracts `target_entropy` for those same draws to obtain `jax_recent_kl_plus_mse`. With indexed batches, only the policy targets for that window need to reach the host for the entropy calculation.

## Memory for a Training Record

The [writer](../../../crates/burn/examples/othello/training/export.rs) serializes borrowed data directly to a buffered file. The [reader](../../../crates/burn/examples/othello/training/replay.rs) skips unused fields. A [refit](../../../crates/burn/examples/othello/training/refit.rs) checks all 128 binary features and packs them into 16 bytes per position. These changes remove the need to keep a generic JSON tree in memory alongside the training data.

Each entry compares the earlier JSON tree with the typed reader or writer. The numbers are medians of six pairs of release processes, alternating which version ran first. Peak RSS covers the host process. Wall time in milliseconds includes startup, validation, computation, and file I/O. GPU memory is separate.

| Machine | Operation | Peak RSS (MiB) | Wall Time |
|---|---|---:|---:|
| Arm | Fit and write | 61.3 → 19.7 | 339 → 298 |
| Arm | Refit | 47.2 → 19.8 | 357 → 300 |
| Arm | Search | 46.3 → 12.1 | 186 → 114 |
| [HW5](../../../crates/bench/measurements/hardware.md) | Fit and write | 630.4 → 597.1 | 2,165 → 1,752 |
| HW5 | Refit | 557.3 → 546.9 | 1,117 → 1,050 |
| HW5 | Search | 505.8 → 505.1 | 871 → 787 |

Use two Rayon workers and `--benchmark-packed "$cases" 256 16 1 2 children 1` with Winograd on Arm or an extra `fma` on CUDA. For the reader tests use the original file with `--refit-training` and `--require-exact`, then `--sweep-training` with `--budgets 8 --depths 1 --batches 128 --repeat 1`. The two writers agreed on all fields except times. Both readers reproduced all 46 losses and the first and final weights exactly. Both search runs reported the same move counts, regret, and workloads.

Process times varied. The six HW5 writes took 1.83 to 3.96 seconds with a JSON tree and 1.72 to 2.57 seconds with the typed writer. Use the [fit timings](../training.md#time-a-complete-fit) to compare optimizers independently of file handling.
