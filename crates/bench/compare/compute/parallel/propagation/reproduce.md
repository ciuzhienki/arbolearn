# Reproduce Local Repair

Run these commands at the repository root. The [catalog](../../../../measurements/README.md) restores each study at its own source revision. The original collector predates the later change to CPU policy means. No recorded run is needed to generate the synthetic inputs.

## Test the Model Offline

Use Python 3.11 or later and GNU core utilities. These checks cover the commitments, cases, complete record format on synthetic rows, proof by enumeration, and independent statistical reader. The ordinary suite includes them in `scripts/test/parallel`.

```bash
d=crates/bench/compare/compute/parallel/propagation
(
  set -e
  cd "$d"
  for part in . compact accelerator stress check; do
    (cd "$part" && sha256sum --strict --quiet -c sources.sha256)
  done
  for part in . audit oracle; do
    python3 -BS -m unittest discover -s "$part"
  done
)
```

## Review Recorded Results

For the local candidate, import the verified archive into the cache once. Replace `dist/gradients/propagation` with the directory containing the matching attachment if needed.

```bash
python3 -EsB scripts/data fetch --group compute-propagation
python3 -EsB scripts/data verify --group compute-propagation
scripts/test/compute propagation
```

The [reader](review.py) validates both commitments and the full schedule, including startup, work, and telemetry. It verifies all published tables and runs the [independent calculation](audit/recompute.py) for both trials. Missing records fail the review. This takes no accelerator. The raw timings record successful driver checks and compact fingerprints. Repeating the element-wise GPU checks requires a new run.

## Reconstruct the Compared Sources

Export into a new directory. Only the copies change. The builders compare 837 source paths against the base fingerprint, then prepare both schedules in one binary per experiment. A mixed kernel revision or unknown base stops the build.

```bash
set -euo pipefail
d=bench/compare/compute/parallel/propagation
mkdir -p archives/lab
work=$(mktemp -d "$PWD/archives/lab/replay.XXXXXXXX")
echo "$work"
python3 -BS scripts/measurements.py sources --study compute-propagation --output "$work/source"
study=$work/source/$d
python3 -BS "$study/compact/build_scalar.py" "$work/a" --stage-only --original
python3 -BS "$study/compact/build_scalar.py" "$work/b" --stage-only
python3 -BS "$study/stress/compare.py" --build "$work/c" --stage-only
```

## Measure on CUDA

Continue in the same shell. The original setup used Linux x86-64, [HW4](../../../../measurements/hardware.md) with its GPU as device zero, driver 620.85.02, CUDA 12.8 for runtime compilation, CUDA 12.9 for libdevice, Rust 1.101.0, and Python 3.11.18. Prepare the locked dependencies for the [CUDA backend](../../../../../device/Cargo.toml) in advance. Supply a compatible LLVM and CUDA toolchain, `nvidia-smi`, and access to `/proc/stat`. Use an absolute shared Cargo target directory. Keep the device free of other work. The original measurements used logical CPUs 3 through 5.

```bash
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-"$PWD/archives/lab/device-target"}
export CARGO_BUILD_JOBS=3 CUDARC_CUDA_VERSION=12080
nice -n 15 taskset -c 3-5 bash "$study/repeat.sh" "$work/new"
cat "$work/new/summary/compact/tables/decision.tsv"
```

The [script](repeat.sh) checks the inputs, runs the original and scalar schedules with independent keys, then exercises the deterministic stress cases. The records and new summaries stay under `$work/new`. Compare the decisions and the outliers. Fresh timings will differ. For a quicker production check with a CUDA device, run the following in the current checkout.

```bash
MCTS_TEST_CUDA=1 cargo test --locked --offline --release --manifest-path crates/device/Cargo.toml --features cuda --lib -- cuda::returns::tests --test-threads=1
```

## Inspect Cache Words Directly

The [supplemental driver](check/cache.py) uses the source export prepared above. The [input digests](check/sources.sha256) cover this later check separately from the timing study. Run these commands in the original checkout with the same CUDA setup. They use no recorded data and add no timings to either trial.

```bash
python3 -BS "$study/check/cache.py" "$work/source" "$work/words-first" --original
python3 -BS "$study/check/cache.py" "$work/source" "$work/words-last"
```

Each program checks every retained word for each upload, refill, and warm read. The fresh uploads must use the expected shape, signal layout, discount plan, and precision. The two schedules get distinct NaN payloads before rebuilding. Each element of each returned column must still match the serial GPU result. The first program covers 196 cases. The second also includes the 12 deterministic stress cases.

## Optional HW6 Replication

The [registered supplement](accelerator/protocol.md) targets the original staged variant. It did not run. To prepare this binary separately, use another disposable export as above. Reverse only the scalar change in that copy. The [portable builder](accelerator/portable.py) also needs the [cross-linking tools](../waves/build.py) and a CUDA 12.8 compatible runtime. Building locally does not start a remote job.

```bash
python3 -BS scripts/measurements.py sources --study compute-propagation --output "$work/portable-source"
(
  cd "$work/portable-source"
  GIT_CEILING_DIRECTORIES="$work" git apply --reverse bench/measurements/traces.patch
  python3 -BS "$d/accelerator/portable.py" "$work/portable"
)
```

The [optional runner](accelerator/gpu.py) checks the executable digest before collection. Keep any later hardware result in a separate group.
