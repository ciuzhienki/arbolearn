# Reproduce the Inventory Restart Diagnosis

This diagnosis replays a previously observed failure. Leave the [original study](../window/README.md) stopped. It needs neither the original large records nor a fresh training panel.

## Ordinary Checks

Run these commands at the repository root using Python 3.11 or newer. They require no build, remote processor, or archive. The generated tests check inventory order, the three cut points, changes in numerical values independent of table layout, missing input, and the reconstruction of exported parameters.

```sh
study=crates/bench/compare/compute/system/trace
python3 -BS "$study/test_review.py"
sha256sum -c "$study/source.sha256"
sha256sum -c "$study/analysis.sha256"
```

## Check a Completed Run

Restore the [compressed record](records.sha256) according to the [measurement guide](../../../../measurements/README.md). Set `records` to the directory containing just that file. The command below verifies the study code, processor class, expected replay, historical endpoint pairs, and detailed observations. It reconstructs each table's input order and offsets, the saved states at the end, and the rounding comparisons at update 32. In the measured source tree, add `--sources` to check the full base source fingerprint.

```sh
python3 -BS "$study/review.py" --records "$records"
```

## Make a Separate Reproduction

Prepare a new source directory from the catalog. The measured tree uses the revised project description and the earlier halving implementation. The source export also keeps the seven examples that Cargo looks up in the validation manifest. This step leaves the working sources untouched and requires no data attachment.

```sh
mkdir -p archives/lab
copy=$(mktemp -d "$PWD/archives/lab/trace-source.XXXXXXXX")
python3 -BS scripts/measurements.py sources --study compute-trace --output "$copy/source"
cd "$copy/source"
```

Use Linux, cached locked dependencies, the GNU Linux AArch64 Rust target, Cargo, cargo-zigbuild, and Zig. Use an empty Cargo configuration and the measured project sources. The [builder](build.py) copies the Burn crate, uses the [original staging procedure](../window/build.py), and adds two observed functions and a private test. The original functions remain callable in the same executable. No library interface changes. The private input and compiler manifests stay on the build machine. The existing build helper replaces embedded home directory prefixes with placeholders of equal length before hashing.

```sh
set -eu
study=crates/bench/compare/compute/system/trace
mkdir -p archives/lab
work=$(mktemp -d "$PWD/archives/lab/trace.XXXXXXXX")
export CARGO_NET_OFFLINE=true CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=2
export CARGO_TARGET_DIR="$work/target"
python3 -BS "$study/build.py" "$work/arm" --arm
mkdir "$work/run"
cp "$work/arm/system-runner" "$work/arm/study.sha256" "$work/arm/trace.json" "$work/run/"
cp "$study/runner.py" "$work/run/"
(cd "$work/run" && sha256sum system-runner study.sha256 trace.json runner.py > transfer.sha256)
```

On a matching GNU Linux Arm host with Python 3.11 or newer, `sha256sum`, and a readable CPU description, run the following from a new copy of the run directory. The collector requires one test and an empty error stream. It writes `started.json` before launching the executable and refuses to reuse the output folder. A separate `progress.jsonl` saves the header and each completed trace as they arrive. Keep the marker and partial file on failure. The local pipe carries 202,752,000 bytes of step frames plus headers and footers. Only the compact record goes into the output folder.

```sh
set -eu
sha256sum -c transfer.sha256
python3 -BS runner.py
sha256sum records/aarch64.json.xz
```

After checking the transfer digest, place the returned file in `$work/fresh` on the build machine. Keep it separate from all earlier evidence. The reader exports independently reconstructed tables and a new record manifest. Different build and environment metadata can change the compressed hash. A mismatch with the original numerical endpoints stops attribution.

```sh
python3 -BS "$study/review.py" --sources --records "$work/fresh" --export "$work/tables"
for table in cases changes rounding readout checks
do
  diff -u "$study/$table.tsv" "$work/tables/$table.tsv"
done
```
