# Reproduce the Fixed Target Experiments

## Ordinary Test and Archived Checks

From the repository root use `u=crates/bench/compare/training/targets`. Run `python3 -BS "$u/test_intervention.py"` without archives, an accelerator, extra packages, or network access. The following separate audit reads the raw evidence in the original arrangement. The host needs Python 3.11 or later and NumPy for the worker analysis. Set `raw` to the complete raw directory. It has its own three 32-byte `.seed` files and the separate HW5 files under `hw5/`. The commitments are in [plan.md](plan.md) and [transfer.md](transfer.md). These research records are outside the published data groups.

```bash
set -euo pipefail
u="$PWD/crates/bench/compare/training/targets"
: "${raw:?supply both complete raw sessions}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -BS "$u/receipts.py" "$raw"
python3 -BS "$u/independent.py" "$raw" "$raw"
python3 -BS "$u/independent.py" "$raw/hw5/results" "$raw/hw5" --transfer
for dir in "$raw" "$raw/hw5/results"; do
    for arm in narrow slots; do
        python3 -B "$u/review.py" "$dir/$arm-development" development
    done
    python3 -BS "$u/latency.py" "$dir"
done
for phase in validation a b; do
    python3 -B "$u/review.py" "$raw/slots-$phase" "$phase" --seed "$raw/$phase.seed"
    python3 -B "$u/review.py" "$raw/hw5/results/slots-$phase" "$phase" \
        --seed "$raw/hw5/$phase.seed" --fresh
done
python3 -B "$u/interleave.py" "$raw/alternating"
python3 -B "$u/count.py" --read "$raw/count/results"
python3 -B "$u/projected.py" "$raw/projection-records" "$raw/narrow-development"
python3 -B "$u/intervened.py" "$raw/intervention-records" "$raw/narrow-development"
```

[Checksums](records.sha256) cover all files, including standard error. Each entry hashes a sorted list of `SHA256`, two spaces, relative POSIX path, and LF per file. The original compressed HW5 transfer SHA-256 is `258fa422bce315ae0a4ee4edb33d546ff8656883476515588f91c0de8ff1f7fa`. The independent reader uses decimal products and standard Python. An expected failure of a timing or numerical criterion is reported in the status. The archive can still be verified.

### New Measurement

Use Rust 1.101.0 with the locked cache, a dedicated CUDA GPU, `nvidia-smi`, and [the precision study environment](../turing/reproduce.md). The original HW4 collection ran separate [collect](collect.py) and review commands in phase order with two host CPUs and the local CUDA 13 libraries. On HW5 use the [CUDA 12 matrix setup](../turing/libraries.md) and [locked runtime](../turing/runtime.lock). The single-session path below accepts the original transfer seeds without `--new` or new seeds as shown. This command measures new clocks. It does not overwrite the reference. Use two available host logical CPUs.

```bash
set -euo pipefail
u="$PWD/crates/bench/compare/training/targets"
work=$(mktemp -d)
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS=2 CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=2
read -r first second < <(python3 -BS -c 'import os; print(*sorted(os.sched_getaffinity(0))[:2])')
mkdir "$work/seeds"
for phase in validation a b; do
    head -c 32 /dev/urandom > "$work/seeds/$phase.seed"
done
sha256sum "$work"/seeds/*.seed
python3 -B "$u/session.py" "$work/build" "$work/results" "$work/seeds" \
    --cores "$first" "$second" --new
```

[build.py](build.py) reconstructs 1,153 files from the [baseline](../turing/stage.py), checks them, and applies the indicated patch in an isolated copy. The three inventories must hash to

```text
4280b4795736c254e541bfebe0394c8134d94a17b4ded896894ab411db297813  base
c37a8f0d368fab19600091bdc7950f9edaa4add960caac5924125fd734197ffa  narrow
4623c094e678595959d05d3ff2f7bdea609a4546d950c8151b18a0d89a5291a0  slots
```

### Extra Development Controls

Continue in the same shell with the new baseline and both development records. Keep diagnostic binaries out of timing comparisons. Count nodes by providing the Cargo cache archive `cubecl-cuda-0.11.4.crate` to the optional section. It must match the lockfile digest checked by `build.py`.

```bash
features=profile-graph,resident,cube-adam,cube-root,cube-loss,cube-lt
export CARGO_TARGET_DIR="$work/build/target"
taskset -pc "$first,$second" "$$"
compile_control() {
    (cd "$1" && cargo build --offline --locked --release --manifest-path crates/burn/Cargo.toml \
        --no-default-features --features "$features" --example q_control)
    cp "$CARGO_TARGET_DIR/release/examples/q_control" "$2"
}
python3 -B "$u/interleave.py" "$work/alternating" "$work/build/base.bin" "$work/build/slots.bin"
for stage in projection intervention; do
    python3 -BS "$u/$stage.py" "$work/$stage"
    compile_control "$work/$stage" "$work/$stage.bin"
done
python3 -B "$u/projected.py" "$work/projected" "$work/results/narrow-development" \
    --worker "$work/projection.bin"
python3 -B "$u/intervened.py" "$work/intervened" "$work/results/narrow-development" \
    --worker "$work/intervention.bin"
python3 -BS "$u/build.py" "$work/test" slots
cat "$u/fixtures.rs" >> "$work/test/crates/burn/bench/q_control/joint.rs"
(cd "$work/test" && cargo test --offline --release --locked --lib \
    --manifest-path crates/burn/Cargo.toml --no-default-features \
    --features "$features" slot_tests -- --test-threads=1)
if [[ -n ${cube_archive:-} ]]; then
    mkdir "$work/count"
    for arm in base narrow slots; do
        python3 -BS "$u/build.py" "$work/node-$arm" "$arm" --inspect "$cube_archive"
        compile_control "$work/node-$arm" "$work/count/$arm"
    done
    python3 -B "$u/count.py" "$work/count" "$work/graphs"
fi
```
