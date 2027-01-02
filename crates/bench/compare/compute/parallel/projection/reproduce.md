# Reproduce the Two-Stage Comparison

## Ordinary Checks

Use Python 3.11 or later, Git, and the Rust toolchain from the project. The [sampler](../../../../../../examples/posterior/sampler.rs), the CPU receipts, and the exact finite examples use no recorded experimental observations. The wider suite also checks behavior probabilities, sampling laws, support, and rounding.

```bash
cargo test --offline --locked -p arbolearn --example posterior
scripts/test/parallel
```

## Archived Results

Use the [attachments and checksums](../../../../measurements/index.md) for `compute-projection`, `compute-conditioning`, and `compute-neural`. Run `python3 -EsB scripts/data fetch --group compute-projection --requires`.

```bash
python3 -EsB scripts/data verify --group compute-projection --requires
scripts/test/compute projection
```

The [reader](trial.py) verifies the commitments and calibrated anchors. It reconstructs all six tables and checks exact conditional values on the first packet of each block-zero task. It rebuilds the worker on the measured source snapshot and regenerates all 146 jobs. It checks timing order and work counts. It leaves the original wall clocks intact. Floating-point replay requires the measured numerical environment. The records keep individual score estimates and block summaries of the policies, including failure locations. They do not keep every policy vector.

## Fresh Collection

The following commands require the two input groups in the cache. They use the frozen policy example and one logical CPU. Choose an available CPU if number 4 is unavailable. Keep the output directory that the commands print. New measurements cannot recreate the recorded times exactly.

```bash
set -euo pipefail
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/projection.XXXXXXXX")
echo "$w"
p=bench/compare/compute/parallel
python3 -BS scripts/measurements.py sources --study compute-projection --output "$w/source"
python3 -EsB scripts/data extract --group compute-conditioning --group compute-neural "$w/data"
cd "$w/source"
d=$p/projection
sha256sum --strict --quiet -c "$d/sources.sha256" "$p/endpoints/library.sha256"
nice -n 15 taskset -c 4 python3 -BS "$d/trial.py" --records "$w/new" --output "$w/results" --boards "$w/data/$p/conditioning/records" --weights "$w/data/$p/neural/records/stations.f32"
```

To regenerate inputs from scratch see [Stations training](../neural/training.md) and [Go collection](../conditioning/reproduce.md). Different scores or weights require new identities, validation, and measurements. Do not replace the recorded files. The source checkout alone suffices to construct synthetic menus and start a new investigation.

## Report Correction

The [original collection receipt](collector.sha256) has SHA-256 `7684e675e3fbeddf3a054abe5b5e67f4ee9834f995ce339c5982526510f441db`. After all jobs had been written, the reader removed `Live` from `LiveStages` and looked for an error named `Stages`. This stopped table generation. The [timed call](measure/time.rs) uses the two-direction estimate. The [correction](reader.patch) uses `Stages2`, adds a regression check and accepts the original receipt alongside the [corrected one](sources.sha256). The protocol, generator, worker, recorded bytes, anchors and comparison family are unchanged. Fresh collections record the corrected digest.

To verify the exact software used during collection, run the following commands in a **new disposable source snapshot** made by the command above. This reconstructs the failing reader, verifies it, and restores the corrected reader.

```bash
set -euo pipefail
d=bench/compare/compute/parallel/projection
# Do not let Git discover the parent repository and skip snapshot paths.
export GIT_CEILING_DIRECTORIES="$(dirname "$PWD")"
git apply --reverse "$d/reader.patch"
sha256sum --strict --quiet -c "$d/collector.sha256"
git apply "$d/reader.patch"
sha256sum --strict --quiet -c "$d/sources.sha256"
```

## Architecture Check

Compile [the generated CPU menus](portable.rs) with `rustc --edition=2024 -Copt-level=3 -Coverflow-checks=yes`, passing `--extern arbolearn=PATH` for a library built from the same `src/lib.rs` and target. The [two builds](../../../../measurements/samples.md) (`portable.tsv`) used `-Cstrip=symbols` and `--remap-path-prefix "$HOME=local"` on Linux GNU targets with the default target features. The cross-linker used Zig with `cc -target aarch64-linux-gnu.2.31`. Run each binary on its own architecture, then compare the outputs with `cmp`. The reader checks the bytes of the host output against both receipts. These probes cover generated menus only.
