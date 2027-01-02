# Recheck CUDA Row Scheduling

## No Experimental Data

Run these checks from the repository root with Python 3.11 or newer and cached Cargo dependencies. The Python tests create their own rows. The mapping tests use the same index arithmetic as the device. The forest test checks empty support, numerical failure, and the priority of failing profiles.

```bash
d=crates/bench/compare/compute/parallel/spread
python3 -BS "$d/test_grid.py"
python3 -BS "$d/audit/test_recompute.py"
cargo test --offline --locked --manifest-path crates/device/Cargo.toml --lib kernel::rows
cargo test --offline --locked --manifest-path crates/device/Cargo.toml --test forest ranked::mixed
```

The [control patch](control.patch) gives the original 64-thread traversal the same error handling as the candidate. The [complete patch](../../../../measurements/spread.patch) starts from the earlier, uncorrected files. The [builder](stage.py) checks both hashes and all the Rust inputs. It copies the two versions of each entry point into a temporary comparison program. The installed library has no switch for the experiment.

## Archived Evidence

Use the [measurement catalog](../../../../measurements/README.md) to put `compute-spread` in the cache. A candidate directory with its verified attachment is sufficient. The reader fails if observations are unavailable. CPU review reconstructs the schedules, checks counts and recorded output signatures, verifies the compiler trace, and recomputes every table. It cannot reproduce the actual floating-point values without a device run.

```bash
python3 -EsB scripts/data verify --group compute-spread
scripts/test/compute spread
```

## Collect from Source

The original run used [HW4](../../../../measurements/hardware.md) on Linux x86-64, with its GPU as device zero, driver 620.85.02, NVRTC 12.8, libdevice 12.9, LLVM 23, Rust 1.101.0, and Python 3.11.18. Prepare the locked [CUDA backend](../../../../../device/Cargo.toml) dependencies and LLVM toolchain before using Cargo offline. The monitor reads `/proc/stat` and `nvidia-smi`. Keep the device available and choose two logical CPUs. The original process used CPUs 2 and 3. Use an absolute path to reuse the Cargo target across trials.

```bash
set -euo pipefail
d=bench/compare/compute/parallel/spread
mkdir -p archives/lab
work=$(mktemp -d "$PWD/archives/lab/spread.XXXXXXXX")
echo "$work"
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-"$PWD/archives/lab/device-target"}
export CARGO_BUILD_JOBS=3 CARGO_INCREMENTAL=0 CUDARC_CUDA_VERSION=12080
export CARGO_PROFILE_RELEASE_DEBUG=0 CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
python3 -BS scripts/measurements.py sources --study compute-spread --output "$work/tree"
study=$work/tree/$d
python3 -BS "$study/stage.py" "$work/build"
program=$work/build/spread
records=$work/data
nice -n 15 taskset -c 2,3 python3 -BS "$study/record.py" "$program" "$records" check validation
python3 -BS "$study/review.py" --select --records "$records" >"$work/selected.tsv"
nice -n 15 taskset -c 2,3 python3 -BS "$study/record.py" "$program" "$records" a b trace first
python3 -BS "$study/resolution/run.py" "$work/build" --build
nice -n 15 taskset -c 2,3 python3 -BS "$study/resolution/run.py" "$work/build" --collect "$records"
python3 -BS "$study/review.py" --write "$work/tables" --records "$records"
cmp "$work/selected.tsv" "$work/tables/validation.tsv"
```

The collection uses the [initial keys](../../../../measurements/samples.md) (`reveal.txt`) and the [follow-up keys](../../../../measurements/samples.md) (`resolution/reveal.txt`). It does not use a stored teacher, a trained network, or any downloaded observations. Use `--stage-only` with the builder and a new output path to check the prepared sources without compiling or running CUDA. Keep one executable for the six original sections. The [follow-up](resolution/protocol.md) adds one file to the staged tree and builds a second executable for C and D. To check both trees without CUDA, substitute `--stage-only` for `--build` on that step too. For independent reproduction keep width four as the registered follow-up control even if the new validation result differs. A fresh process with new cache directories measures first use. A separate diagnostic process enables kernel compilation logging. Only kernel identifiers, launch dimensions, and compilation hashes are retained.

For a second device run on the same hardware, continue in the same shell after obtaining the archive. This compares the work counters, dimensions, and output signatures with the original, leaving timing out. A different GPU may have a different number of multiprocessors. Its paired comparison still checks the original and candidate on that GPU.

```bash
python3 -EsB scripts/data extract --group compute-spread "$work/archive"
python3 -BS "$study/review.py" --records "$work/archive/$d/records" --compare "$records"
```
