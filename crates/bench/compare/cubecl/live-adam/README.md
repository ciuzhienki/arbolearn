# Grouping Adam Updates During Gradient Replay

Read the [A16 results](../../../../../docs/performance/burn/profiling/a16-live-adam/README.md) before repeating this experiment. The [patch](live.patch) adds an opt-in feature, two CUDA tests, a build marker, and a dispatch check. The same source produces both executables. Only the candidate enables `profile-live-adam`. Neither build needs JAX.

## Prepare a Private Copy

Run in Bash from the repository root with Python 3.11 or later and GNU patch. These commands need no GPU. Use a fresh directory outside the checkout.

```bash
study=$PWD/crates/bench/compare/cubecl/live-adam
out=$(mktemp -d)
python3 -BS "$study/stage.py" "$out/src"
(
    cd "$out/src" || exit 1
    python3 -BS -m unittest discover -s crates/bench/compare/tests/q_control -p test_control_dispatch.py
)
```

[stage.py](stage.py) copies the locked Rust sources and Python drivers, checks the [baseline BLAS and workspace files](../../../measurements/samples.md) (`../workspace/sources.csv`) and applies the experiment with zero fuzz. It reuses [score.patch](../workspace/score.patch) on workers with the newer scoring interface. This restores the historical scoring boundary after measurement. The original worker needs no restoration. Changes elsewhere in the checkout can affect new builds. Leave the other workspace, activation, and stream experiments disabled.

## Build and Measure

Use an idle GPU, two available logical CPUs, and a primed Cargo cache. The recorded environment had Rust 1.100.1, Burn 0.22.1, CubeCL 0.11.4, Python 3.12.3, NumPy 2.5.5, CUDA 13, cuBLAS 13.11.0.59, cuDNN 9.29.0.40, and Nsight Systems 2026.5.2. Make the GPU libraries and `nsys` available to both workers. Run the following commands in the same shell as preparation.

```bash
(
    set -euo pipefail
    cd "$out/src"
    unset CUDA_LAUNCH_BLOCKING
    export CARGO_TARGET_DIR="$out/build" CARGO_INCREMENTAL=0 CUDARC_CUDA_VERSION=13000
    export MCTS_TEST_CUDA=1 RAYON_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    common=(--release --offline --locked --manifest-path crates/burn/Cargo.toml --no-default-features)
    for arm in base live; do
        features=$(cat features.txt)
        if [[ $arm == live ]]; then features+=,profile-live-adam; fi
        cargo build "${common[@]}" --features "$features" --example q_control
        cp "$CARGO_TARGET_DIR/release/examples/q_control" "$out/$arm"
    done
    cargo test "${common[@]}" --features "$features" --lib -- \
        _adam::cube::live _adam::cube::tests _adam::cube::adam_fault \
        dqn::_tests::_fits dqn::_tests::_overflow planning::_batch::replay --test-threads=1

    driver=crates/bench/compare/training
    fit=(--workers 2 --boundary fit --inference graph --steps 35 --group-steps 35 \
         --sync 8 --batch 17 --hidden 31 --method double --seed 41)
    for arm in base live; do
        for engine in gradient burn; do
            prefix="$out/$arm-$engine"
            python3 -B "$driver/control_profile.py" --program "$out/$arm" \
                --output "$prefix" --engine "$engine" --task lake --warmup 24 --repeat 3 \
                "${fit[@]}" > "$prefix.json"
        done
    done
    status=0
    python3 -B "$driver/control.py" "$out/live" --reference "$out/base" \
        --cuda --engine gradient "${fit[@]}" --task lake cliff inventory \
        --first-operation train --precondition-with-training --warmup 5 --warmup-ms 2200 \
        --repeat 79 --infer-repeat 151 --blocks 12 --order-seed 238913 --fresh-pairs \
        --max-clock-spread 0.05 --isolate-workers --diagnostics --gate \
        --json "$out/grad-35.json" || status=$?
    python3 -BS "$study/archive.py" "$out" --write "$out/tables"
    exit "$status"
)
```

Check that both `_adam::cube::live::tests` ran. The profiler checks the total Adam count and its grouped subset. Only gradient replay should combine the four parameter updates. Keep the separate timing run, including regressions. The last command preserves the driver's exit status after a successful export.

## Audit a Capture

[archive.py](archive.py) joins the four trace summaries to the timed build and replay identities, checks the workload and process order, and uses the shared control readers to recompute statistics from raw timings. Run `python3 -BS "$study/archive.py" "$out"` to compare a supplied capture with the published tables byte for byte. The [input digests](../../../measurements/samples.md) (`../../../../docs/performance/burn/profiling/a16-live-adam/inputs.csv`) identify the original capture. The five JSON files stay outside the repository. For new experiments use a fresh `--write` directory. The A16 product columns count the `ampere_sgemm_` and `gemmSN_NN` prefixes. Inspect the symbol breakdown when changing hardware or libraries.
