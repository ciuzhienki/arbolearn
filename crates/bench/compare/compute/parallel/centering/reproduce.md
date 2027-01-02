# Verify or Recollect the Signed Labels

## Ordinary Checks

Use Rust and Python 3.11 or later. The first command checks the example alone. The second also tests exact expectations, behavior probabilities, block accounting, and the output of [two CPU architectures](../../../../measurements/samples.md) (`portable.tsv`). They need no experimental downloads.

```bash
cargo test --offline --locked -p arbolearn --example posterior
scripts/test/parallel
```

## Archived Results

The three [attachments](../../../../measurements/README.md) are `compute-centering`, `compute-conditioning`, and `compute-neural`. The [catalog](../../../../measurements/index.md) identifies the versions and checksums. To populate the local cache, use `python3 -EsB scripts/data fetch --group compute-centering --requires`.

```bash
python3 -EsB scripts/data verify --group compute-centering --requires
scripts/test/compute centering
```

The [reader](review.py) recomputes every published table. It rebuilds the example and checks both projections, the synthetic CPU output, and all recorded non-clock fields against newly generated output. It requires the measured x86-64 floating-point operations, including the model, compiler options, and math library. Changes of processor or software can change the recorded low bits. The check reads measured times without requiring the new clocks to match. The raw summaries include menu counts, block totals, digests, and one complete label comparison per job. They do not store every draw for independent row-by-row inspection.

## New Collection

Use the two earlier groups in the local cache, one available CPU in the affinity mask, and a new output directory. The frozen [schedule](protocol.md) uses CPU 4. Set the compiler flags and numerical environment to match the recorded host for exact checks. The command includes the two-key test run after validation. The third key belongs to validation.

```bash
set -euo pipefail
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/centering.XXXXXXXX")
echo "$w"
p=bench/compare/compute/parallel
python3 -BS scripts/measurements.py sources --study compute-centering --output "$w/source"
python3 -EsB scripts/data extract --group compute-conditioning --group compute-neural "$w/data"
cd "$w/source"
d=$p/centering
sha256sum --strict --quiet -c "$d/sources.sha256" "$p/endpoints/library.sha256"
inputs=(--boards "$w/data/$p/conditioning/records" --weights "$w/data/$p/neural/records/stations.f32")
for part in validation tests; do
  options=()
  if [[ $part == tests ]]; then options+=(--tests); fi
  nice -n 15 taskset -c 4 python3 -BS "$d/capture.py" --records "$w/new" "${inputs[@]}" "${options[@]}"
done
rustc --edition=2024 -Dwarnings -O -Coverflow-checks=yes --crate-type=rlib --crate-name=arbolearn src/lib.rs -o "$w/libarbolearn.rlib"
rustc --edition=2024 -Dwarnings -O -Coverflow-checks=yes --extern "arbolearn=$w/libarbolearn.rlib" "$d/portable.rs" -o "$w/portable"
"$w/portable" > "$w/new/portable.out"
python3 -BS "$d/review.py" --records "$w/new" --output "$w/results"
```

Pass `--boards` and `--weights` directly to [capture.py](capture.py) to use matching prior inputs from a local collection. The [Stations training recipe](../neural/training.md) and [Go collection recipe](../conditioning/reproduce.md) cover rebuilding them. New model weights, boards, or teacher edits require a separate study and inventory.

## CPU Comparison

Run the last two compilation commands on each CPU using the same sources. Compare `portable.out` byte for byte and check it against the published digest. The original cross-build used Rust 1.101.0, release optimization, checked integer arithmetic, symbol stripping, and the GNU Linux targets. It used Zig as the Arm linker. The CPU program generates all synthetic inputs locally. The two executables have distinct digests. New builds need only match the output. These packets exercise signed entries, logit gradients on paid slots, the common scale, the conditional and mixed masses, the scalar, the four draws, and the remaining generator state. They do not exercise the trained network on Arm.

## Compiler Digests

The two blind panels share one worker. The validation run and the test run have the same library digest, flags, and source inventory but different worker digests. The build includes [the original coefficient calculation](../gradients/worker.rs) from a fresh temporary path. A development check varied just that path. It changed the embedded path, constant layout, and 47 address loads in the disassembly. All 47 pairs of references had matching first 16 bytes. This check shows why equivalent builds can have different digests. It cannot establish identity of the original executables. The archive retains their separate digests and verifies the results by replay.
