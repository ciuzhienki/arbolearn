# Recording Q Roots With Burn Gradients

The [A16 experiment](../../../../../docs/performance/burn/profiling/a16-gradient-roots/README.md) compares two candidate layouts against one ordinary gradient worker. Both reuse Burn's model, optimizer, and replay state. The [first patch](roots.patch) records the existing DQN or Double DQN objective in a second CUDA graph. The [incremental patch](packed.patch) copies compact successor rows into the front of initialized graph buffers and passes the row mapping to the existing ordered root kernel. Neither change enables a production feature.

For a known replay schedule, the [single-graph experiment](single/) measures the cost of keeping a second graph available for later batches.

## Prepare Three Executables

Run Bash from the repository root with Python 3.11 or later, GNU patch, and the locked Cargo dependencies available offline. The A16 had driver 580.178.04, CUDA 13, cuBLAS 13.11.0.59, cuDNN 9.29.0.40, and Nsight Systems 2026.5.2. Use an idle GPU with two free logical CPUs, a Python environment with NumPy, and `nsys` on the path. The two Rust workers use the same CUDA library paths in each comparison. No JAX installation is required.

[stage.py](stage.py) copies Rust sources and comparison drivers into an empty directory. It checks the [baseline workspace](../../../measurements/samples.md) (`../workspace/sources.csv`), keeps the current scoring interface, and applies the first patch with zero fuzz. Leave the workspace, live Adam, activation, and stream experiments disabled. Newer source revisions can affect measurements.

```bash
study=$PWD/crates/bench/compare/cubecl/gradient-roots
out=$(mktemp -d)
python3 -BS "$study/stage.py" "$out/src"
(
    set -euo pipefail
    cd "$out/src"
    unset CUDA_LAUNCH_BLOCKING CUBECL_TRACE_GUARDS
    export CARGO_TARGET_DIR="$out/build" CARGO_INCREMENTAL=0 CUDARC_CUDA_VERSION=13000
    export MCTS_TEST_CUDA=1 RAYON_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    common=(--release --offline --locked --manifest-path crates/burn/Cargo.toml --no-default-features)
    features=$(cat features.txt)
    python3 -BS -m unittest discover -s crates/bench/compare/tests/q_control -p test_control_dispatch.py
    for arm in off dense packed; do
        if [[ $arm == dense ]]; then
            features+=,profile-root-gradient
            cargo test "${common[@]}" --features "$features" --lib -- \
                dqn::_replay::roots::tests --test-threads=1
            cargo test "${common[@]}" --features "$features" --example q_control -- \
                gradient_session_reuses_the_recording_and_restarts_the_learner --test-threads=1
        elif [[ $arm == packed ]]; then
            patch --batch --forward --fuzz=0 -p1 -i "$study/packed.patch"
            cargo test "${common[@]}" --features "$features" --lib -- \
                dqn::_replay::roots::tests _cube::refresh::tests::prefix_slots --test-threads=1
            cargo test "${common[@]}" --features "$features" --example q_control -- --test-threads=1
        fi
        cargo build "${common[@]}" --features "$features" --example q_control
        cp "$CARGO_TARGET_DIR/release/examples/q_control" "$out/q-$arm"
    done
    sha256sum "$out"/q-{off,dense,packed}
    bash "$study/probe.sh" "$out"
)
```

Check that the two library filters run five and seven tests, respectively. The driver for the final build differs only in a dispatch comment. Both candidates enable `profile-root-gradient`. The layout is fixed at build time. Use the same baseline executable for both comparisons and keep the three program hashes distinct.

## Interpret and Check the Reports

[probe.sh](probe.sh) runs both comparisons sequentially. Each has one memory run per side, five pairs of warm node traces, nine single-row checks against eager Burn, and four independent timing reports. A timing gate failure with a report preserves the data and propagates after export. Keep the profiling, memory, and timing runs separate.

[inspect_trace.py](inspect_trace.py) reads the staged worker header and the Nsight SQLite export. It associates kernel names with graph nodes by start, end, and stream. The product counts use `ampere_sgemm_` and `gemmSN_NN` on the recorded A16. Revisit both the symbols and kernel multiplicity on another BLAS or GPU.

[tables.py](tables.py) joins timing, trace, and build identities, checks the two expected layouts independently, and uses the shared statistics and allocator readers. It requires a mixed batch at every profiled Q update and no live successors for returns. Memory snapshots report the workload and model weights but lack a binary hash. Keep them with the workers that produced them.

The script creates `$out/tables`. To check a supplied capture against the published tables, run `python3 -BS "$study/tables.py" "$out/dense" "$out/packed"`. For a new run, append `--write` and a fresh output directory. The [input digests](../../../measurements/samples.md) (`../../../../docs/performance/burn/profiling/a16-gradient-roots/inputs.csv`) identify the 54 original JSON files. Raw measurements, databases, and executables stay outside the repository.
