# Reproduce the Four-Draw Study

Work at the repository root. The [original plan](protocol.md), [student plan](student/protocol.md), and [bounded follow-up](bounded/protocol.md) make different claims. Use the first two sections for verification. The remaining sections start new measurements.

## Test without Archives

Use Python 3.11 with its standard library, GNU core utilities, and Rust with the 2024 edition. The wider command `scripts/test/parallel` includes these checks. No Cargo build, model, device or data download is necessary.

```bash
g=crates/bench/compare/compute/parallel/gradients
(
  cd "$g"
  sha256sum --strict --quiet -c collection.sha256 scoring.sha256
  (cd student && sha256sum --strict --quiet -c fit.sha256 holdout.sha256)
  (cd bounded && sha256sum --strict --quiet -c source.sha256 device.sha256 shared.sha256)
  (cd device && sha256sum --strict --quiet -c sources.sha256)
  (cd device/delivery && sha256sum --strict --quiet -c sources.sha256)
  for group in . student bounded device device/delivery orbits; do
    python3 -BS -m unittest discover -s "$group"
  done
  python3 -BS separation.py
  python3 -BS bounded/cross.py
)
```

For an optional CPU simulation of the device sources, use Linux x86-64, GCC with C++17 and OpenMP, and four available logical CPUs. The [launcher](kernels.sh) uses logical CPUs 10 through 13. Adapt the affinity to the host. No GPU drivers are necessary.

```bash
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/gradients.XXXXXXXX")
bash "$g/kernels.sh" cpu "$w"
```

## Review the Saved Measurements

Import the local release candidate if the [cache](../../../../measurements/README.md) lacks this group. The archive contains all seven engine sessions, the 280 fitted models, the device records, and compact receipts for the continuous delivery check. Keep the group intact. No network, training run, or GPU is required.

```bash
python3 -EsB scripts/data fetch --group compute-gradients
python3 -EsB scripts/data verify --group compute-gradients
ARBOLEARN_REVIEW_JOBS=4 scripts/test/compute gradients
```

The [review](recheck.py) regenerates legal histories, checks the two scoring paths, and reconstructs the 240 original packets. It reruns the signed and bounded studies from the paid and full scores and compares the tables. The student audit rebuilds the input to each fit and evaluates the archived weights. The device audit checks stored outputs, timing pairs and receipts. The [continuous run](device/delivery/flow.md) retained all request digests, error maxima, and eight examples. A new hardware run is necessary to compare every coordinate again. The extended checks also include the [scalar oracle floor](bounded/floor.md) on the two opened panels and the [development screens](../conditioning/development.md) on the validation positions. A missing record or changed table fails the review.

## Collect New Menus

See the [network terms and setup](../boards/reproduce.md#collect-a-new-run). Use the public `kata1-b6c96-s115648256-d17228996.txt.gz` checkpoint with KataGo 1.14.1 OpenCL and a single visible NVIDIA GPU. Set `KATAGO_MODEL` to the local file. The [collector](repeat.sh) checks the digest, calibrates in the new working directory and runs at priority 15 on logical CPUs 4 through 6. The service fixes both the batch and thread count at 16. The historical run reused an existing OpenCL tuning file. The new calibration is separate from the measured requests. All random keys are now public. A repeat cannot supply new blind evidence.

```bash
set -euo pipefail
g=bench/compare/compute/parallel/gradients
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/gradients.XXXXXXXX")
echo "$w"
python3 -BS scripts/measurements.py sources --study compute-gradients --output "$w/source"
cd "$w/source"
sha256sum --strict --quiet -c "$g/student/rust.sha256"
export ARBOLEARN_REVIEW_JOBS=4
bash "$g/repeat.sh" menus "$w"
python3 -BS "$g/study.py" --records "$w/records" --jobs 4 --output "$w/replay"
python3 -BS "$g/report.py" --validation "$w/replay" --output "$w/tables"
python3 -BS "$g/bounded/cross.py" --records "$w/records"
python3 -BS "$g/bounded/review.py" --records "$w/records" --jobs 4 --output "$w/bounded"
```

A changed engine, tuning file, or device can change a score and all later histories. The historical reader deliberately rejects a change to the validation table. In that event, preserve the new run. Use `python3 -BS "$g/report.py" --validation "$w/replay" --select "$w/keys/validation.bin"` to inspect the new choices. Keep new results separate.

## Train the Shared Student

Stay in the exported tree from the preceding section. It restores and checks the 496 project files used by the student build, including the original reduction for extreme payoffs. Populate Cargo's local cache for the locked CPU example first. The build reuses the Burn target directory and records the actual project inputs. Check [the original inventory](student/rust.sha256) against the source used for historical training. The [new binding](student/freeze.py) belongs only to the fresh copy. Timings and compressed model bytes generally change even with identical weights.

```bash
export CARGO_BUILD_JOBS=2 RAYON_NUM_THREADS=1
bash "$g/repeat.sh" fit "$w"
diff -u "$g/student/rust.sha256" "$w/build/rust.sha256"
diff -u "$g/student/selection.tsv" "$w/fresh/gradients/student/selection.tsv"
bash "$g/repeat.sh" holdout "$w"
```

Inspect any differences before proceeding with a changed study. The final command serves the two additional groups, verifies their history separation and writes new student tables and a ranking certificate. The archived review never invokes this code path.

## Repeat the Hardware Measurements

Use the same `w` containing the five generated input files. See the [CUDA requirements](device/reproduce.md#repeat-on-a-gpu) and the [request boundaries](device/delivery/README.md). The original machine used `CPython` 3.11.18, GCC 16.2.1, Rust 1.101.0, [HW4](../../../../measurements/hardware.md), driver 620.85.02 and NVRTC 12.8. The launcher also uses NVML, GNU `taskset`, and the driver tools. Put the NVRTC library on the loader path. Use an idle device and preserve the chosen CPU placements for timing.

```bash
bash "$g/kernels.sh" gpu "$w"
```

This runs both ticket layouts, compact and cached delivery, the continuous queue, and both joint kernels. It writes new measurements under `kernels-gpu` and verifies the new tables independently of historical timings. It cannot recreate the historical record of updating the slot layout. The archive preserves the original [compatibility checks](device/review.py).
