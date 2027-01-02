# Reproduce the Visit Index and Scored Draws

## No Experiment Data

The ordinary checks use synthetic inputs, the Python standard library, and the local Rust toolchain. The archive and the trained teacher are optional. The [finite oracle](oracle/check.py) and [linear implementation](oracle/portable.py) can run independently.

```bash
p=crates/bench/compare/compute/parallel
python3 -BS "$p/discoveries/oracle/check.py"
python3 -BS "$p/discoveries/oracle/portable.py"
python3 -BS "$p/discoveries/test_trial.py"
cargo test --locked --offline -p arbolearn --lib root::_posterior
cargo test --locked --offline -p arbolearn --lib rl::planning::_one_step::selected
scripts/test/parallel
```

## Full Review

Use [the measurement catalog](../../../../measurements/index.md). Obtain `compute-discoveries`, `compute-conditioning`, and `compute-neural` with `python3 -EsB scripts/data fetch --group NAME`, once per group. Missing records fail review.

```bash
python3 -EsB scripts/data verify --group compute-discoveries --requires
scripts/test/compute discoveries
```

The review checks both sets of CPU records and reconstructs all five tables. It builds the two Rust libraries in a disposable snapshot, replays each paired index job locally, and compares all non-clock fields with both archived architectures. It also runs every scored service job again. This requires a Linux x86-64 CPU with AVX2 and FMA and a compatible Rust toolchain for the floating-point receipts. Replaying work leaves the original timings intact.

## Fresh Clocks on Two Hosts

Use a clean temporary directory on each host. Use Python 3.11 or later, Git, and the Rust toolchain from the project. Select one free logical CPU. Execute this block in the source checkout on **each** host. The AArch64 host needs only the sources. Only the x86-64 host needs the two input groups.

```bash
set -euo pipefail
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/discoveries.XXXXXXXX")
echo "$w"
p=bench/compare/compute/parallel
python3 -BS scripts/measurements.py sources --study compute-discoveries --output "$w/source"
if [[ $(uname -m) == x86_64 ]]; then
  python3 -EsB scripts/data extract --group compute-conditioning --group compute-neural "$w/data"
fi
cd "$w/source"
d=$p/discoveries
sha256sum --strict --quiet -c "$d/sources.sha256" "$d/library.sha256"
cpu=$(python3 -BS -c 'import os; print(min(os.sched_getaffinity(0)))')
nice -n 15 taskset -c "$cpu" python3 -BS "$d/trial.py" --record --records "$w/new" --boards "$w/data/$p/conditioning/records" --weights "$w/data/$p/neural/records/stations.f32"
```

Each host produces `portable.out` and two timing files for its architecture. Bring the Arm outputs to a separate directory for comparison. On x86-64 set `arm` to that directory and continue in the disposable source checkout using the same shell. Compare the two portable outputs before combining the two sets of timing files.

```bash
cmp "$w/new/portable.out" "$arm/portable.out"
cp --no-clobber "$arm"/aarch64-*.json.gz "$w/new/"
python3 -BS "$d/trial.py" --records "$w/new" --output "$w/summary"
```

Compare [the published summaries](../../../../measurements/samples.md) (`tables/comparisons.tsv`) with the new ones. Clock values, binary checksums, and timing claims can vary across builds. To collect the original two phases we used separate, fresh keys with `--keys DIRECTORY --phase validation` and then `--phase paired` and reused one verified build per architecture. The [disclosed keys](../../../../measurements/samples.md) (`reveal.txt`) allow rerunning the same inputs. The [library builder](scope.py) lists native compiler flags. We built both targets on x86-64. The AArch64 binaries used a linker invoking Zig with `cc -target aarch64-linux-gnu.2.31`. Only the standalone Arm tester and synthetic seeds ran on the Arm host.

To replace the input archives with new observations, use [Stations training](../neural/training.md) and [Go collection](../conditioning/reproduce.md). A new model, new positions, or another scoring rule require a new study identity and new commitments.

## Check Standard Release Settings

This [follow-up](release.py) reused the x86-64 inputs after the primary analysis. It compiles each library with the package's default features and `cargo build --offline --release --lib` in a disposable workspace without development dependencies. Only the old library gets an extra metadata tag to distinguish the two linked revisions. The tester uses `rustc -O`. The follow-up checks recorded non-clock fields against the primary records, then reports descriptive ratios. It adds no confirmatory claims.

On the x86-64 host with the same `w`, `cpu`, and `d` variables as above, run the following command once after recording the main experiment.

```bash
nice -n 15 taskset -c "$cpu" python3 -BS "$d/release.py" --record --records "$w/new" --output "$w/release.tsv"
```
