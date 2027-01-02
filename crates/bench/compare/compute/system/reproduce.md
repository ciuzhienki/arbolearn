# Replaying the CPU Measurements

Run the commands from the project root. The [protocol](protocol.md) specifies the schedule and the criteria for comparing two runs. The [source list](sources.sha256) covers the generator and the shared averaging code. A separate [fingerprint](build.sha256) covers the complete inputs to the staged study, including library source trees and manifests. It identifies the working files at the time of collection. No source commit or publication is implied.

## Check the Small Fixtures

The Python checks require Python 3.11 or newer. They use the standard library and synthetic data. They exercise invalid readouts, missing panels, a wrong binary, a repeated attempt, and the family of timing comparisons.

```sh
study=crates/bench/compare/compute/system
python3 -BS "$study/test_review.py"
python3 -BS "$study/test_timing.py"
```

## Review the Archive

Use the [measurement tool](../../../../../scripts/measurements.py) with a verified local copy of `compute-system` or an extracted study package. The command requires all eight panels, their eight attempt records, and matching digests. It checks every stored table and prints the main one. Add `--sources` to check the complete source fingerprint as well.

```sh
study=bench/compare/compute/system
python3 -BS scripts/measurements.py run --group compute-system -- \
  python3 -BS "$study/review.py" --records "$study/records"
```

Each compressed file contains one metadata line followed by eight JSON objects per seed. Six describe groups of fits. Two describe collection with a fixed policy. Every line contains its own pairing keys or belongs to the metadata. The checks use the [revealed seeds](../../../measurements/samples.md) (`seeds.txt`) to reconstruct successor and legal output counts in [independent Python code](replay.py). This replays the samplers for inventory and FrozenLake. CliffWalking has one goal transition per sweep, so its counts follow directly. These checks cover counts, checkpoint sizes, the copy boundary, final actions, timing order, and cross-platform digests. Only the Rust runs compare full loss sequences and collection streams. The Python replay cannot verify transition order or every numerical input.

Each file has a separate [attempt record](attempts.sha256). The checks require a one-to-one match on the build, host settings, and panel. Only an uninterrupted series with all eight successful attempts can pass. A separate run in an unrelated directory leaves no evidence in these files.

The [Rust profiler](profile.rs) rejects a mismatch between the cursor, cache, and repeated cursor run before writing a trial. It compares the exact loss bytes, the serialized state, and all exported models. The [restart test](checkpoint.rs) compares the subsequent loss bytes and states. The archive keeps a single agreed result, including the ordered loss digest and the final decisions. The Python checks compare this evidence across hosts. To check each path independently or recover the full model parameters, rerun the Rust tests and collection.

## Check Timing Sensitivity

After the blind results were known, a [separate implementation](timing.py) used exact fractions to check the original speed ratios, panel medians, ranks, and decisions. It requires matching registrations, distinct cores, and stable reported CPU settings in the archived runs. The original collector prefers separate cores where available. It reports an unknown governor when the host does not expose that setting. The check also recomputes [descriptive medians](../../../measurements/samples.md) (`timing.tsv`) without changing any primary comparison.

```sh
study=crates/bench/compare/compute/system
scripts/test/compute system
```

The command compares both outputs to the stored tables. For a restored tree, the extra calculation alone is `python3 -BS "$study/timing.py" --records "$study/records"`. The `one_charged` column adds data and weight generation to fit times or calibration to one collection block. The next two columns split these ratios by order. The `both_blocks` column uses the recorded time for both blocks and adds calibration once. The final column divides cursor time by the third run. A dash means the field concerns the other workload. This calculation is specific to the archived runs.

## Build and Rerun

Fresh runs require Linux, the Rust toolchain for [Burn](../../../../burn/Cargo.toml), GNU `sha256sum`, and the crates in the Cargo registry cache. They use no archived measurements. On each architecture, create a fresh directory. For cross compilation, `--arm` replaces `--build` and invokes `cargo-zigbuild` targeting `aarch64-unknown-linux-gnu`. Run the binary on its target architecture.

```sh
set -eu
study=crates/bench/compare/compute/system
mkdir -p archives/lab
work=$(mktemp -d archives/lab/replay.XXXXXXXX)
export CARGO_INCREMENTAL=0 CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS=2
export CARGO_TARGET_DIR="$PWD/$work/target"
python3 -BS "$study/stage.py" "$work/build" --build > "$work/build.sha256"
diff -u "$study/build.sha256" "$work/build.sha256"
RAYON_NUM_THREADS=1 "$work/build/system-runner" compute:: --test-threads=1
```

The [staging script](stage.py) copies the Burn sources, changes local dependency paths in the copy, exposes the three private optimizer fields inside that copy, and adds a test module under the existing CPU cursor. It uses the original control generator without the separate example driver. Cargo runs in release mode with the locked dependencies and features `cpu-fast,mlp-plan`. The two ignored tests launch the panel and the restart subprocess. The four ordinary Rust checks exercise the distinct feature limit, numerical agreement across target changes, corrupted and mismatched generations, and worker ordering.

Keep `system-runner`, `build.json`, and `collect.py` together in the build directory. Collect the first two panels on each CPU.

```sh
for panel in develop validation
do
  python3 -BS "$work/build/collect.py" "$work/build" "$panel" \
    --seeds "$study/seeds.txt" --records "$work/records"
done
```

The collector chooses two logical CPUs. Use `--cpus I J` to specify an available pair. Keep that pair fixed for every panel. The collector registers the attempt before running, rejects reuse of its name, and checks the preceding panels against the same executable and host settings. On failure it preserves the interrupted run locally. Keep the attempt records, partial rows, temporary state, and process logs outside Git. Further attempts are separate experiments.

Combine the four panels in a fresh directory and their registrations in its sibling. Here `paired` names the directory for panels. After copying both directories from each host, set `x86` and `arm` to the two work directories. Verify the matches before proceeding.

```sh
paired="$work/paired"
mkdir "$paired" "$paired-attempts"
for source in "$x86" "$arm"
do
  cp "$source"/records/*.jsonl.xz "$paired/"
  cp "$source"/records-attempts/*.json "$paired-attempts/"
done
python3 -BS - "$study" "$paired" <<'PY'
from pathlib import Path
import sys

study = Path(sys.argv[1])
sys.path.insert(0, str(study))
import review

review.load(Path(sys.argv[2]), study / "seeds.txt", ("develop", "validation"))
PY
```

Collect `a` and `b` in that order, using the same command and original per-host directory. Stop on a failure. Copy the four new panels and their four new registrations into the same two directories. Run the complete review with a fresh output directory. The resulting times need not equal the original measurements. The seeds are now public, so this reproduces the workload without creating a new blind sample.

```sh
python3 -BS "$study/review.py" --sources --retrained --records "$paired" \
  --export "$work/tables"
```
