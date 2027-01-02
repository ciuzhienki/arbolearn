# Public CUDA Window and Checkpoint Replay

The public [CUDA window](../../../../../../../../burn/src/supervised/tests/window.rs) matched the Burn side of the [A16 comparison](../jax/README.md) bit for bit in **36 of 36** runs with separate checks and **36 of 36** with [validation inside Adam](../../../../../../training/supervised/controls/guard/README.md). The second run repeats the same seeds. Each build produced the same 39,240 losses and 144 snapshots. Each run performed one ordinary update and 34 windows of 32 updates. After step 1,089 the test closed the window, serialized the checkpoint to bytes, and restored it into a learner initialized with a different seed. Its ordinary update at step 1,090 also matched the original uninterrupted learner.

The [verifier](verify.py) checks every loss and four snapshots of weights, both Adam moments, and predictions on 512 validation rows. It aligns the slots by shape and compares 576 little-endian f32 SHA-256 digests. The clock must match at steps 33, 129, and 1,089. The ordinary step has no public clock. Validation measures matched exactly at all four checkpoints. Final mean accuracy was 0.812012 on `ce-odd` and 0.514323 on `soft-tiny`. Mean absolute error was 0.066109 on `mse-wide`.

These synthetic runs test numerical continuity on one [toolchain](../jax/versions.txt). The earlier Burn and JAX differences remain. This check collected no timings.

## Verify the Evidence

Run from the repository root with Python 3.11 or later. The first command compares the archived Burn values with the recorded digest of the 144 observations. It needs neither JAX nor a GPU. The second checks acceptance and rejection of damaged records.

```sh
d=crates/bench/compare/cubecl/optimizer-state/published/labelled/timing/current
python3 -BS "$d/verify.py"
python3 -BS "$d/test_verify.py"
```

The digest covers the case, seed, step, clock, validation measure, and four field digests of each observation. The [archive](../../../../../../../measurements/index.md#cubecl-optimizer) already stores the reference field digests. The replay stores only fingerprints. With the original replay files, pass `--raw DIR` to check the worker fingerprint, full report bytes, and observations. Both replays used the reference versions, checked separately on the same A16. The verifier pairs each binary fingerprint with the digest of all its raw reports.

## Repeat on an A16

[Preparation](prepare.py) copies the current Rust sources into a new tree. It shares the [probe](../probe.rs) and [fixture](../../../../../../../../burn/bench/supervised/fixture.rs) and installs only an observation test. Use an idle A16 with [CUDA 13](../../../../../workspace/README.md), jq, and the same Rust toolchain. The new worker may have a different digest. The verifier checks it against the supplied executable and requires the same versions and numerical results.

This check pins the Arbolearn lockfile and fixture. The [historical workers](../../../../../workspace/README.md) restore their original crate names before patching. The shared observer retains its `MCTS_*` variables and its original digest. The production crate reads `ARBOLEARN_TEST_CUDA`.

```sh
set -eu
base=$(mktemp -d)
raw="$base/reports"
mkdir "$raw"
python3 -BS "$d/prepare.py" "$base/gpu"
manifest="$base/gpu/burn/Cargo.toml"
features=profile-rolling,cube-blas
export CUDARC_CUDA_VERSION=13000 CARGO_INCREMENTAL=0 ARBOLEARN_TEST_CUDA=1 MCTS_MODE=window
unset MCTS_EXPORT MCTS_WINDOW_LAYOUT MCTS_WINDOW_PROFILE
cargo fetch --locked --manifest-path "$manifest" --target x86_64-unknown-linux-gnu
cargo test --locked --offline --release --manifest-path "$manifest" \
    --no-default-features --features "$features" --lib --no-run \
    --message-format=json > "$base/build.jsonl"
worker=$(jq -r 'select(.reason == "compiler-artifact" and .profile.test
    and .executable != null) | .executable' "$base/build.jsonl")
test -x "$worker"
sha256sum "$worker" | cut -d' ' -f1 > "$raw/worker.sha256"
{
    nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
    rustc -V
    printf '%s\n' 'burn 0.22.1' "$features"
} > "$raw/versions.txt"
for case in ce-odd mse-wide soft-tiny; do
    for seed in $(seq 8301 8312); do
        MCTS_CASE=$case MCTS_SEED=$seed MCTS_REPORT="$raw/$case-$seed-window.json" \
            "$worker" --ignored --exact supervised::tests::window::timing::publication --test-threads=1
    done
done
python3 -BS "$d/verify.py" --raw "$raw" --worker "$worker"
```
