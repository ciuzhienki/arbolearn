# Verify the Optimizer Comparison

Run from the repository root on Linux. An ordinary checkout needs no measurement data. The [graph performance experiment](README.md) uses a separate input inventory and reader.

## Read the Precision Archive

Keep the original `adam` study directory outside Git. Set `archive` to its path. Use Python with NumPy. HW4 used Python 3.15.3 and NumPy 2.5.5 with single-threaded BLAS. No network, CUDA device, build, or random seed files are needed for these checks.

```sh
t=crates/bench/compare/training/turing
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B "$t/precision.py" "$archive"
python3 -B "$t/precision.py" "$archive" --full
python3 -B "$t/independent.py" "$archive" development validation a b
python3 -B "$t/independent.py" "$archive/graphics" development validation a b --gpu
```

The quick check verifies the [CPU receipts](accuracy.py), the [other directories](precision.sha256), all 90 integration cases, and both outputs of the instrumented control. Each receipt hashes the ordered sequence of SHA-256, two spaces, filename, and newline. The CPU manifest ends with `inputs.json`. The full review adds both float64 oracles and the eight counterfactual replays. It took 230 s and 98 MiB peak resident memory. Derived summaries can be regenerated with [accuracy_review.py](accuracy_review.py) and [graphics_review.py](graphics_review.py). Keep them beside the inputs for the independent review.

[An independent implementation](independent.py) incorporates biases as homogeneous coordinates, accumulates gradients from selected outputs, and uses extended precision. In 658 s it reproduced the flags and ratio limits for all 744 CPU and 351 CUDA cases. Maximum differences against the configured float64 replay in losses, scores, online parameters, and target parameters were below 1.34e−13, 1.56e−14, 2.55e−15, and 2.55e−15, respectively. This precision check used an x86-64 host where `longdouble` has a wider mantissa than `double`.

### Reconstruct the Workers

For the original workers, run the commands from a [copy made before the crate split](../../../measurements/README.md#test-data).

Use Rust 1.101.0 and the locked dependencies in a populated Cargo cache. [stage.py](stage.py) reconstructs disposable copies with [the original settings](study/confirmation.md) and [the isolated change](wider.patch). It checks the whole file set before applying the change. The wider inventory SHA-256 is `cafbd235ceab29472e5f1e891be5874d0e41d106ba6518c8702e5e7d658c4e35`. The coefficient checks require only the standard Python library and `rustc`. Use a fresh working directory.

```bash
set -euo pipefail
t=crates/bench/compare/training/turing
work=$(mktemp -d)
python3 -BS "$t/stage.py" "$work/base"
python3 -BS "$t/stage.py" "$work/wider" --wider
src=crates/burn/src/_adam.rs
for check in powers rounding; do
    python3 -BS "$t/$check.py" "$work/$check" "$work/base/$src" "$work/wider/$src"
done
export CARGO_BUILD_JOBS=2
mkdir "$work/build"
build_worker() {
    local tree=$1 target=$2 output=$3
    shift 3
    cargo build --offline --locked --release --target-dir "$work/$target" \
        --manifest-path "$tree/crates/burn/Cargo.toml" --example q_control "$@"
    cp "$work/$target/release/examples/q_control" "$work/build/$output"
}
for arm in base wider; do
    build_worker "$work/$arm" cpu "$arm" --no-default-features --features cpu-fast,mlp-plan,search
done
build_worker "$work/base" cpu stock
```

For HW4 GPU use the eager CUDA and LLVM environment of the [Burn crate](../../../../burn/Cargo.toml), with CUDA 13.4, cuBLAS 13.8.0.4, driver 620.85.02, and the loaded library path recorded alongside each run. Use two host CPUs for the device and one for the CPU learner. Replace the example CPU indices with available CPUs. Avoid concurrent device work.

```bash
gpu=profile-graph,resident,cube-adam,cube-root,cube-loss,cube-lt
for arm in base wider; do
    CUDARC_CUDA_VERSION=12080 CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
        build_worker "$work/$arm" gpu "gpu-$arm" --no-default-features --features "$gpu"
done
```

### New Measurements

Use separate new 32-byte random inputs for every phase and backend. Record their hashes before collecting anything. Use the decision rules in the [CPU](study/accuracy.md) and [GPU](study/graphics.md) plans before opening the next panel. The following commands exercise one new validation panel. Use `a` and `b` for the confirmations and `development` for CPU development. GPU development takes no seed file. The original three retrospective GPU sentinels require `--sentinels "$archive/b.json"` and are only for diagnosis.

```bash
phase=validation
for kind in cpu gpu; do
    head -c 32 /dev/urandom > "$work/$phase-$kind.seed"
    sha256sum "$work/$phase-$kind.seed"
done
seed=$work/$phase-cpu.seed
python3 -B "$t/accuracy.py" "$work/build" "$work/$phase" "$phase" --cpu 4 --fresh --key "$seed"
python3 -B "$t/accuracy_review.py" "$work/$phase" "$phase" --fresh --key "$seed" --save "$work/$phase.json"
mkdir -p "$work/graphics"
seed=$work/$phase-gpu.seed
args=("$work/graphics/$phase" "$phase" --fresh --key "$seed")
taskset -c 4,5 python3 -B "$t/graphics.py" "${args[@]}" --builds "$work/build"
python3 -B "$t/graphics_review.py" "${args[@]}"
```

For another CPU collection on the original inputs replace `--fresh --key "$seed"` with `--archive "$archive/$phase"` on the collector and `--repeat-from "$archive/$phase"` on the reader. The reader requires identical inputs, weights, losses, values, and quality including signed zeros. The read-only review of the original archive uses just `--archive`. The original CPU seed files became inaccessible after a system restart. The measured grids survive inside the original records. New measurements have distinct receipts and cannot replace those records.

For [integration](study/option.md), run the build commands on `.` in a separate working directory, adding `,adam-bias-f64` to the feature list for `wider` only. Compare with `taskset -c 4 python3 -B "$t/option.py" "$archive" "$work/build" "$work/check-cpu"`. For CUDA use `-c 4,5`, a new destination, and `--gpu`. [prefix.py](prefix.py) requires the original workers in `"$archive/build"` and the same affinities. [probe.py](probe.py) takes the archive and a new working path. Its intervention is specific to the [identified host fit](study/branch_results.md).

### Elapsed Costs in Seconds

CPU build times for base, wider, and stock were 484, 93, and 297 with cache reuse. Collection took 117, 163, 478, and 482 over the four phases. A host restart interrupted the first GPU build. The successful build took 1,033 seconds. The device phases took 69, 183, 553, and 580 seconds. Production builds and replay added 367 and 29 on CPU including library tests and 233 and 74 on CUDA. CUDA library tests took 488 separately. All costs include host work. Prefix and intervention costs are [reported separately](study/branch_results.md).
