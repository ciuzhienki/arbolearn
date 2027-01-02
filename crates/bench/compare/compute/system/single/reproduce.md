# Checking Recovery on a Single Row

Start at the repository root. The [test code](single.rs) trains on generated Inventory data. The [protocol](protocol.md) describes all branches and the selection rule. This study needs no earlier experiment outputs.

## Ordinary Tests

The Python tests use only the standard library. The 433-byte [regression sample](../../../../measurements/samples.md) (`example.json`) contains the first differing online column from the first single-row case in the Arm record. It stores the operands and both expected binary32 words, so the arithmetic regression works even without a Rust toolchain.

```sh
study=crates/bench/compare/compute/system/single
python3 -BS "$study/test_review.py"
python3 -BS "$study/arithmetic.py"
sha256sum -c "$study/source.sha256"
sha256sum -c "$study/analysis.sha256"
```

## Complete Evidence

Import the CPU attachment as described in the [measurement guide](../../../../measurements/README.md). Use the repository entry point for a full source and observation check.

```sh
scripts/test/compute single
```

For an already restored directory run `python3 -BS "$study/review.py" --records DIR`. Add `--sources` in a tree with the measured source versions. The reviewer requires exactly four [record files](records.sha256). Each processor supplied one environment description and 16 compressed JSON lines. The reviewer verifies the [analysis code](analysis.sha256), repeats the full [input search](screen.py), and reconstructs the replay digests, original span lengths, and table sizes. It verifies the loss words and state changes against the component counts. It checks the frozen tables and the minimal regression sample. It reports mismatches between starting states or ordinary restored cursors before interpreting the update.

The instrumented Rust code compares the gradient, moments, and model words in memory. The archive retains the changed counts, state digests, prediction and target difference counts, loss words, and actions. It also retains the raw and activated first-row outputs at all tested sizes. The exact scalar calculation checks one saved column per input and network. It cannot establish the choice of the first differing column from unsaved weights. Recreating all array comparisons requires the locked training code.

## Fresh Diagnosis

The [source commitment](source.sha256) covers the builder, tests, input generator, [seed commitment](seeds.sha256), earlier harnesses, and original [base fingerprint](../window/base.sha256). The [analysis commitment](analysis.sha256) binds the verifier and its tests to that study. Both preceded the numerical observations.

Use a Linux build host with Python 3.11 through 3.15, Rust for both GNU Linux targets, cargo-zigbuild, Zig, and the locked dependencies already cached. Use an empty Cargo configuration. The [builder](build.py) prepares a private test copy, imports the existing cursor and projection code, opens the table constructor to the test module, and embeds the verified seeds. It checks the optimized compiler invocation and sanitizes diagnostic home paths using equal-length replacements. The compiler trace stays local.

```sh
set -eu
study=crates/bench/compare/compute/system/single
mkdir -p archives/lab
work=$(mktemp -d archives/lab/single.XXXXXXXX)
export CARGO_NET_OFFLINE=true CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=2
export CARGO_TARGET_DIR="$PWD/$work/target"
python3 -BS "$study/screen.py" > "$work/cases.txt"
cmp "$work/cases.txt" "$study/seeds.txt"
for arch in x86_64 aarch64
do
  python3 -BS "$study/build.py" "$work/build-$arch" --arch "$arch"
  mkdir "$work/$arch"
  for name in system-runner study.sha256 diagnose.py single.json
  do
    cp "$work/build-$arch/$name" "$work/$arch/"
  done
  (cd "$work/$arch" && sha256sum * > transfer.sha256)
done
```

Use each minimal directory on the corresponding processor with GNU Linux, `sha256sum`, and Python with `lzma`. Run once per deployment. The runner checks the program and sources, creates an exclusive record directory and start marker, runs the separate development test, then collects all cases.

```sh
set -eu
sha256sum -c transfer.sha256
python3 -BS diagnose.py
sha256sum records/* > saved.sha256
```

Preserve failures separately. Verify the saved checksums on receipt. Back up the records and gather both pairs of files in a new directory such as `"$work/records"`. To generate a separate set of tables, run the following command. Build and environment hashes can vary.

```sh
python3 -BS "$study/review.py" --sources --records "$work/records" \
  --export "$work/summary"
```
