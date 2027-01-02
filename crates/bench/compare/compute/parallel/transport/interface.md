# Host and Resident Inference

The [worker generator](instrument.py) extends the [resident protocol](../resident/schema.md). All six routes use the same frozen model, T16 configuration, f32 tree statistics, and blocking root prediction through `CudaResidual::predict`. Only the expansion path varies.

| Mode | Tree | Expansion Prediction |
| --- | --- | --- |
| `host` | CPU | Ordinary blocking prediction |
| `bridge` | CPU | Upload, prepared eager batch, download |
| `replay` | CPU | Upload, captured graph, download |
| `eager` | GPU | Same prepared eager batch as `bridge` |
| `capture` | GPU | Same captured graph as `replay`, with a wait per wave |
| `queue` | GPU | Same graph on the tree stream, with a completion check at scope exit |

Compare `replay` with `bridge` to measure graph replay with host transfers held fixed. Compare `capture` with `replay` for the combined effect of tree placement, move application, transfers, and synchronization at fixed graph replay. Comparing `replay` with `host` also changes input layout conversion and transfer code. CPU and GPU reductions and exponentiation can still differ. Check all six columns and the audited expansion events.

## Inputs and Replies

Run `worker winograd WEIGHTS POSITIONS` with the [frozen weights](../endplay/training/README.md) and exactly 128 [positions](positions.md). The alternate `cuda` argument retains the original inference arithmetic option. Each line of the board file has four unsigned decimal fields, `own opp to_move passes`. The bitboards must be disjoint, both players must have discs, the mover must be 0 or 1, and the pass count must be zero. Each root has 4, 8, or 14 empty squares and at least two legal placements.

Send `ID MODE BUDGET START N AUDIT` on each line. Use 32 or 128 visits, a zero-based start, `N` equal to 1 or 32, and lowercase `true` or `false`. Require `START + N <= 128`. For example, these requests select the same final batch.

```text
a bridge 128 96 32 true
b replay 128 96 32 true
c capture 128 96 32 true
```

The [JSON fields](../resident/schema.md#replies) keep their original names. `READY.roots` is 128. For each batch size, `setup_ns` includes one zero-input host transfer through each prepared batch after graph capture. Those transfers fall outside `plans[].capture_ns` and all request times. Each input or output grid is shared by its CPU and GPU routes.

For all three CPU trees, `tree_bytes` and `workspace_bytes` are null. Their [host trace](../resident/trace.rs) retains each active row's original index. All routes evaluate every physical row including terminal children and zero-filled padding. Count `N * (BUDGET + 1)` rows including the root. Any whole waves added after CPU search follow the same transfer route as normal waves. Their `host_tail_ns` is part of `ns`. Audit requests repeat the search outside timing and require equal output columns. The receiver should classify `host`, `bridge`, and `replay` together for storage and padding checks.

## Transfer Implementation

[The adapter](bridge.rs) binds each plan's original input allocation. It checks the device service, CubeCL stream, address, element count, and byte extent. It writes the owned feature vector with the same byte descriptor as CubeCL 0.11.4 `Client::write`. The
[batch](../../../../../burn/src/_residual/cuda/cache/resident.rs)
uses the [device fence](../../../../../device/src/cuda/fence.rs) to wait on the host for the grid writes before submitting work to its private stream. It waits again before the host reads the scores. This requires the creating stream, serial access to the grids, and no enclosing capture. The fence does not coordinate arbitrary concurrent writers. The [matrix read](../../../../../device/src/cuda/targets/export.rs) returns all scores. The host transfer payload per expansion row is 512 bytes up and 264 bytes down. These counts exclude internal copies and protocol overhead. A failed transfer or shape check stops the worker.

## Generation and Checks

From the repository root, choose an unused work directory.

```sh
dir=crates/bench/compare/compute/parallel/transport
python3 -B "$dir/test_instrument.py"
python3 -B "$dir/instrument.py" --work "$work"
```

`instrument.render()` verifies the frozen SHA-256 values and requires a unique match for every edit. `instrument.write(work)` exclusively creates `worker.rs`. Absolute Rust module paths preserve spaces and quotes. The original board, bitboard, expansion kernel, trace, and new bridge load as modules. The generated test module embeds the verified resident tests with updated panel fixtures. Keep those sources in place through compilation. The generated text contains local paths, so generate it again when relocating a build. Use `instrument.inputs()` to inventory the Rust inputs separately from the generator.

The release dependencies match [the original worker](../resident/build.py) with `cubecl_runtime` and `cubecl_environment` added from the same locked build. Use Rust 2024 with `feature="cuda"`. The offline generator tests cover digest changes, missing and redirected files, ambiguous edits, path quoting, output protection, and the panel and timer changes.

The prototype passed 18 CPU tests. A separate CUDA check passed with synthetic Winograd weights. Run it on an idle device outside timing.

```sh
"$work/unit" --ignored --exact bridge::tests::same_graph_after_device_and_host_writes --test-threads=1
```

The CUDA check revisits batch sizes 32, 1, and 32 on both prepared routes. An independent GPU kernel writes patterns with seeds 2, 11, and 2. The host writes zeros between patterns and uploads the matching features. Every one of the 66 f32 scores per row must match by bits. The check also rejects a short upload, NaN input, and a swapped grid. It tests data refresh with synthetic inputs. Actual game decisions and timing require their own paired observations.
