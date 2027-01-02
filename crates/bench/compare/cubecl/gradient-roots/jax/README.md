# Matching Burn and JAX Training Boundaries

The [A16 results](../../../../../../docs/performance/burn/profiling/a16-gradient-roots/jax/README.md) compare individual gradient calls and replay of full update groups against JAX. The two Rust executables come from the [gradient replay experiment](../README.md). Use the same pinned dependencies, an idle GPU, two available logical CPUs, and an environment containing NumPy 2.5.5 and JAX 0.12.2 for CUDA 13. The profile runs also require Nsight Systems. The core learners have no Python dependency.

## Reproduce the Comparison

Run in Bash from the repository root. The first patch applies during staging. Keep its baseline executable before applying the incremental packed patch. Use the packed executable for both gradient and rolling replay. The JAX worker receives the same Rust replay, weights, and gradient check settings. Leave the independent optimizer, workspace, activation, and stream experiments disabled.

```bash
study=$PWD/crates/bench/compare/cubecl/gradient-roots/jax
out=$(mktemp -d)
python3 -BS "$study/../stage.py" "$out/src"
(
    set -euo pipefail
    cd "$out/src"
    export CARGO_TARGET_DIR="$out/build" CARGO_INCREMENTAL=0 CUDARC_CUDA_VERSION=13000
    export MCTS_TEST_CUDA=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda
    export XLA_FLAGS=--xla_gpu_deterministic_ops=true
    features=$(cat features.txt)
    common=(--release --offline --locked --manifest-path crates/burn/Cargo.toml --no-default-features)
    cargo build "${common[@]}" --features "$features" --example q_control
    cp "$CARGO_TARGET_DIR/release/examples/q_control" "$out/q-roots-off"
    patch --batch --forward --fuzz=0 -p1 -i "$study/../packed.patch"
    cargo build "${common[@]}" --features "$features,profile-root-gradient" --example q_control
    cp "$CARGO_TARGET_DIR/release/examples/q_control" "$out/q-packed-on"

    python3 -B "$study/single.py" crates/bench/compare/training/control.py --help >/dev/null
    results="$out/measurements"
    status=0
    for panel in 'main packed' 'main off' 'dqn off' 'dqn packed' \
                 'rolling-main packed' 'rolling-dqn packed' 'static packed lake' 'step packed lake' \
                 'rolling-unroll packed' 'rolling-static packed'; do
        read -ra args <<<"$panel"
        code=0
        bash "$study/run.sh" "$out" "$results" "${args[@]}" || code=$?
        if ((code > 1)); then exit "$code"; fi
        if ((code)); then status=$code; fi
    done
    for panel in main dqn rolling-main rolling-dqn rolling-unroll rolling-static; do
        bash "$study/profile.sh" "$out" "$results" "$panel"
    done
    python3 -BS "$study/report.py" "$results" --write "$out/tables"
    exit "$status"
)
```

[run.sh](run.sh) launches one timing panel at a time. Keep all results. The original one-sided regression gate can return 1 on a valid measurement. A missing report, failed integrity check, or numerical mismatch needs investigation before interpreting timings. The last line propagates a gate failure after export. [profile.sh](profile.sh) uses separate workers for node traces, allocator snapshots, and JAX compiler logs. Running them outside the paired workers keeps instrumentation out of the time samples.

## Match the Group Boundaries

The main panels give Rust and JAX the same point to expose every loss in each group. The gradient worker replays one graph per update. The rolling worker records all updates in the group, including Adam and target copies. Both rolling cases use the packed binary and the existing rolling code path. The packed gradient patch has no role in that path.

For the extra DQN comparison, JAX unrolls all eight scan iterations in each of four groups. For Double DQN, JAX also supports a single static fit that specializes on live row counts and target copies. The ordinary comparison CLI requires a group width for rolling Rust and rejects it for static JAX. [single.py](single.py) checks four source hashes and applies the [adapter](single.patch) to a temporary copy of the Python drivers. It omits only a redundant full-fit group width from the static worker input. It requires a single resident group with no deferred losses or grouped JAX controls. Neither worker changes. A multi-group static fit would remove host barriers and remains invalid.

## Verify the Evidence

[report.py](report.py) checks replay identities, build flags, the JAX worker hash, and worker order. It checks the retained losses, predictions, and clock comparisons. CUDA, cuBLAS, and `cuBLASLt` library names must agree across workers. The reports omit file paths, so shared names alone cannot prove binary identity. It uses the shared control readers to recompute pooled measurements, paired ratios, and simultaneous intervals. It checks the profile inputs and copy counts against the appropriate timing run. Memory and compiler reports lack an accelerator identifier. The recorded runtime and trace metadata identify the hardware.

With reports matching the original [input hashes](../../../../measurements/samples.md) (`../../../../../docs/performance/burn/profiling/a16-gradient-roots/jax/inputs.csv`), run `python3 -BS "$study/report.py" "$out/measurements"` to compare the published tables byte for byte. The raw JSON, worker logs, binaries, and profiler databases stay outside the repository. Use a new output directory with `--write` for independent runs. A complete replay reads 32 JSON reports and writes eight CSV tables.
