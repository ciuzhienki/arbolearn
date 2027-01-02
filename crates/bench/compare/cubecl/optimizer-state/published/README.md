# Continuing Adam through the Published Burn API

This experiment reuses the [live CUDA replay](../live/README.md) with the registry build of `burn-optim` 0.22.1. [Staging](stage.py) checks the package checksum and leaves `crates/burn/Cargo.lock` intact. [The worker builder](build.py) checks the actual Cargo artifact origin. Use a new directory for each build.

For supervised training and masked policy and value targets, see [continuing a labelled fit](labelled/README.md). It uses the same Adam schema and checks ordinary updates after restoring a checkpoint. The [current Rust interface](../../../../../../docs/design/learning.md#continue-training-on-resident-groups) supports these learners on a local eager CUDA device.

## Check the Transfer on CPU

Use Python 3.11 or later, GNU patch, and the project's Rust toolchain from the repository root. Start both examples with a fresh `base`.

```sh
study=crates/bench/compare/cubecl/optimizer-state/published
base=$(mktemp -d)
python3 -BS "$study/stage.py" "$base/cpu" --cpu --build
```

[The Flex probe](check.rs) executes all rows on a temporary learner, discards its optimizer, and publishes the observed moments. It compares updates, online and target weights, optimizer tensors, and checkpoint metadata against ordinary training. The 48 groups cover DQN and Double DQN, three target periods, direct adoption, and restored checkpoints. [Faults](faults.rs) include wrong IDs, rank, shape, order, device context, clocks, and aborts during publication. [Two residual network groups](policy.rs) also test same-shaped filters, separate policy and value heads, rollback, and checkpoint reuse. Flex supplies the actual gradients and Adam updates in this check. CUDA replay requires the next step.

## Run the CUDA Worker

Stage on the source host. Copy just the generated `gpu` directory to the CUDA host, then run the remaining commands from that directory. See the [GPU setup](../../workspace/README.md) for the toolkit and library requirements. The default projection layout is `separate`.

```sh
study=crates/bench/compare/cubecl/optimizer-state/published
base=$(mktemp -d)
python3 -BS "$study/stage.py" "$base/gpu"
cd "$base/gpu"
export CUDARC_CUDA_VERSION=13000 CARGO_INCREMENTAL=0
export CARGO_TARGET_DIR="$PWD/target"
python3 -BS build.py
for task in lake cliff; do
    export MCTS_LIVE_VALUES_PATH="$PWD/$task.json"
    for mode in timing solo; do
        ./worker --ignored --nocapture --test-threads=1 \
            --exact "dqn::rolling::timing::live_${mode}_${task}" || exit 1
    done
done
```

The builder runs the continuation, rollback, and graph group tests first. `timing` compares against the prepared CUDA gradient path and saves the full trajectory. `solo` checks losses and exported weights bit for bit against that file. Use a separate values path for any existing reference you want to keep. The `MCTS_LIVE_GROUP` and `MCTS_LIVE_SOLO` reports include `arm="published"` and the synchronized one-time `adopt_ns`. Report that cost alongside the 64 measured groups after eight warmups. Each group includes publication and the loss barrier. A successful transfer alone establishes no speedup.

## State and Ownership

[The current adapter](../../../../../burn/src/_adam/bridge.rs) uses one public optimizer group per parameter. On adoption it loads a complete Adam record once. For a bare learner, this step reads the moments into host memory. A private empty template keeps each parameter's ID, rank, and path plus a fresh-state marker. Rebinding loads only this metadata into new slots and attaches the detached moment tensors. Ordinary updates delegate to the project's existing Adam implementation. Only the private optimizer has a live observer. Clones retain immutable state handles.

[A session](session.rs) validates the model, both clocks, and all moments before replacing the learner. A failed group leaves the active session intact. The [CUDA patch](session.patch) retains the live copy, alias checks, and finite-loss checks. This path expects a trained, local, unclipped f32 model with complete non-AMSGrad state and one shared nonzero Adam clock. The target schedule follows the learner's independent update count. Returning the learner preserves the adapter's ordinary-step overhead. The CUDA worker exercises `Dqn<Mlp>`. The residual network check covers CPU state transfer only.

## Audit Balanced GPU Panels

For [the planned comparisons](protocol.md), stage the published worker with `--layout alias` and use the [historical alias worker](../live/layouts/README.md) as the Rust control. The [runner](../live/layouts/run.py) expects `alias-tests` and `published-tests` in its binary directory. Point `--workers` at the three [staged JAX trees](joint/README.md). Use the same Rust anchor for every process.

After measurement, run [the reviewer](review.py) from the repository root. Set `raw` to the panel directory with `orders.jsonl`, `anchor` to the original trajectory, `archive` to a new file outside that directory, and `cpu` to the absolute path of the [CPU scoring program](../live/README.md#audit-the-raw-files). Pass the arms in their original order. For the joint projection panel use `jax4 vjp naive`. Two arms need `--repeats 6` for twelve pairs.

```sh
study=crates/bench/compare/cubecl/optimizer-state/published
python3 -B "$study/review.py" save "$raw" "$anchor" "$archive" \
    alias published jax4 --program "$cpu"
python3 -BS "$study/review.py" summary "$archive"
python3 -B "$study/test_review.py"
```

The export uses CPU JAX and NumPy to check every JAX fit against both Rust trajectories and rescore policies. The compact summary needs only Python. Malformed evidence stops export. A complete panel with a numerical failure is saved and both commands return status 1. Every timing from a failed arm stays in the archive for diagnosis. Ratios need at least twelve paired blocks and use every block from two arms that passed in all processes. P50 and P95 are medians of per-process latency percentiles. Throughput is the median update rate across processes. RSS is peak host memory. The timing panels retain JAX allocator peaks when available and leave `device_peak_mib` null.

## Sample GPU Memory Separately

Use Linux with exactly one GPU visible to NVML, exclusive access to that card and the same CUDA and Python environment as the timing runs. The [sampler](residency.py) launches one worker at a time in each of the six orders per panel. It reads whole-device memory through
[NVML](../../../../../device/bench/_isolated.py).

Run from the repository root. Set `anchors` to the directory containing `alias-lake.json` and `alias-cliff.json`, `binaries` to the directory with `alias-tests` and `published-tests`, and `workers` to the directory containing the staged `control`, `vjp` and `naive` trees. Use a fresh path for `out`.

```sh
study=crates/bench/compare/cubecl/optimizer-state/published
unset XLA_FLAGS
export JAX_PLATFORMS=cuda JAX_ENABLE_X64=false XLA_PYTHON_CLIENT_PREALLOCATE=false
python3 -B "$study/residency.py" sample "$out" "$anchors" "$binaries" "$workers"
python3 -BS "$study/residency.py" summary "$out/samples.jsonl"
```

For a standalone driver, copy `residency.py`, `../live/layouts/run.py`, `../live/layouts/variants.py` and the repository's `crates/device/bench/_isolated.py` into one directory and set `study` to that directory. Keep the worker trees, anchors, and binaries available separately.

Each increase is the highest observed NVML `used` value over the worker's lifetime minus the pre-launch reading. The window includes startup and compilation. The summary reports the minimum, median and maximum increases in MiB, failed run indices, idle range, and largest sampling gap. Polling can miss short peaks. Discard all timing results from these runs. The [archived observations](../../../../measurements/index.md#burn-a16-live-published) can be reviewed with the same `summary` command using only the standard library.
