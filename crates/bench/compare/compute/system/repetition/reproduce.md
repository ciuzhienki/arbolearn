# Reproduce the FrozenLake Fit Comparison

The [protocol](protocol.md) specifies the comparisons and stopping rules. Use Linux, Python 3.11 or newer and GNU `sha256sum`. The [standalone analysis](review.py) and synthetic checks use only the standard library. Building the Rust tests additionally needs the locked Burn dependencies in the Cargo cache. The release build uses the [same control generator](../../../../../burn/bench/q_control/problem.rs) as the parent study.

## Check the Study

Run the following commands from the repository root.

```sh
study=crates/bench/compare/compute/system/repetition
(cd "$study/.." && sha256sum -c repetition/sources.sha256)
python3 -BS "$study/test_review.py"
```

The checks exercise the sign limits, clock guard, balanced order, duplicate and out-of-order attempts, interrupted runs, synthetic archives, the feature cap, and independent reconstruction of the packed replay. [The source inventory](sources.sha256) includes the [original build identity](../build.sha256). The original digest covers the staged crate inputs including the replay generator, training dependencies, Rust modules, and the historical protocol.

The [measurement catalog](../../../../measurements/README.md#import-and-use-records-offline) explains how to import a local `compute-repetition` archive. Once imported, use the repository entry point.

```sh
scripts/test/compute repetition
```

For an archive restored under the study directory, run the following check. The sibling directories `records` and `records-attempts` must contain exactly the four compressed panels and four corresponding attempts. The verifier checks their digests against the committed identities and rebuilds the tables. Archive processing does not run the learner.

```sh
python3 -BS "$study/review.py" --records "$study/records"
```

Use `--sources` when running in the measured source copy below. The verifier replays the random sampler independently and compares state, loss, and decision evidence across the four paths. The paired Rust checks compare actual bytes before exporting the records. The archive contains hashes of those bytes, the greedy actions, and measured intervals. Recovering the states requires another training run.

## Prepare a Disposable Build

Use an empty work directory. The source command restores the measured project description only in this copy. The Rust staging step adds [the profiler and tests](fit.rs) to the private cursor module. It derives `fresh` from the verified cache step. Neither change affects the library in the working tree. Use an empty Cargo configuration and no compiler wrapper. The private build captures the actual test compiler command in `compiler.json`, records its digest, and checks the optimization flags. The staged program removes the local home prefix from embedded diagnostic paths by equal-length replacement before recording the executable digest. The compiler trace stays in the local build directory.

```sh
set -eu
study=bench/compare/compute/system/repetition
mkdir -p archives/lab
work=$(mktemp -d archives/lab/fit.XXXXXXXX)
python3 -BS scripts/measurements.py sources --output "$work/source"
export CARGO_BUILD_JOBS=1 CARGO_INCREMENTAL=0 CARGO_NET_OFFLINE=true
export CARGO_TARGET_DIR="$PWD/$work/arm-target"
python3 -BS "$work/source/$study/build.py" "$work/arm" --arm
cmp "$work/arm/study.sha256" "$work/source/$study/sources.sha256"
```

The registered cross build uses `cargo-zigbuild`, Zig and the Rust target `aarch64-unknown-linux-gnu`. To test the synthetic Rust cases on a local CPU, run a separate native build.

```sh
export CARGO_TARGET_DIR="$PWD/$work/native-target"
python3 -BS "$work/source/$study/build.py" "$work/native" --build
RAYON_NUM_THREADS=1 "$work/native/system-runner" compute::repetition:: --test-threads=1
```

## Collect a New Series

Place the following files together on a single idle AArch64 host. Copy `system-runner`, `build.json`, `study.sha256`, `runner.py`, `collect.py`, `panel.py` and `replay.py` from the Arm build, plus the revealed `seeds.txt`. Preserve executable permissions. From this directory, set `cpu` to one available logical CPU and `out` to a new private results directory. Run one panel at a time. On failure retain the partial files and stop.

```sh
set -eu
for panel in develop validation a b
do
    python3 -BS runner.py "$panel" --cpu "$cpu" --seeds seeds.txt --records "$out/records"
done
```

Copy the complete `records` and `records-attempts` folders to the local work directory. Check each panel and export fresh summaries into a separate directory. Fresh timings will differ. Repeating revealed seeds verifies the implementation and provides another timing sample. A new blind study requires its own seed commitment.

```sh
python3 -BS "$work/source/$study/review.py" --records "$work/records" \
    --sources --export "$work/summary"
```

The [collector](runner.py) checks build and seed identities, pins one CPU and records load at every process and panel boundary. Each seed gets a fresh process which warms all workloads before measurement. The collector validates previous panels before registering the next. A missing, extra or repeated attempt in the designated directories fails verification. The record format cannot detect an unrelated run in another directory or reconstruct load between boundary samples.
