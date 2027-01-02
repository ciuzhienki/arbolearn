# Build and Check the Prefix Workers

Use the restored study tree and run from its root. The [protocol](protocol.md) defines the screen. The [checklist](prepare.md) covers the patch and probe. Use Python 3.11 or newer, Git, GNU patch, a C linker, and the [project Rust toolchain](../../../../../../CONTRIBUTING.md#development-setup). The synthetic tests need only Python.

```sh
p=crates/bench/compare/compute/parallel
r=$p/prefix
mkdir -p archives/lab
w=$(mktemp -d archives/lab/prefix.XXXXXXXX)
python3 -BS "$r/test_prefix.py"
```

## Host Check

The [builder](build.py) takes a trusted [Tracking control pair](../tracking/build.md). It verifies both original libraries, their shared core, the argument list, and the original device tree. It applies [one patch](prefix.patch) with zero fuzz to a private copy, verifies the resulting digest, and compiles the candidate once per crate name. The first position imports `device_control` as `arbolearn_device`. The second imports `arbolearn_device` as `device_variant`. A and B in directory names denote original and candidate. The clock letters A and B always denote the first and second physical positions X and Y.

```sh
python3 -BS "$p/tracking/build.py" --control-pair --work "$w/aa-host"
python3 -BS "$r/build.py" --cpu --identical-rsp "$w/aa-host/identical.rsp" --work "$w/host"
cat > "$w/cells" <<'END'
main 4 32 1 817 T16 0
cap 32 128 1 817 T4 0
two 4 128 1 817 T2 0
delay 32 128 1 817 D16 0
scale 32 128 1 817 G16 0
END
for pair in ab ba aa bb; do
    "$w/host/$pair/worker" --check < "$w/cells"
done
for pair in ab ba; do
    "$w/host/$pair/probe" --check
done
```

These commands run the CPU searches only. The private [worker](../tracking/worker.rs) adds three case labels and their configuration settings. Its timing loop stays unchanged. After each timed case it compares two more complete device reports with the initial one outside the clocks. The original [input and output formats](../tracking/build.md) still apply.

## CUDA Build

Use the [offline CUDA environment](../tracking/build.md) and the locked dependency cache. Executing the programs requires the driver, device zero, and `libdevice`. If a verified CUDA control pair already exists, pass its `identical.rsp` directly and skip the first two commands. Keep the original libraries in place. Use a new output directory. Only the Tracking control build calls Cargo.

```sh
export CARGO_TARGET_DIR="$PWD/$w/target"
python3 -BS "$p/tracking/build.py" --control-pair --cuda --work "$w/aa-cuda"
python3 -BS "$r/build.py" --identical-rsp "$w/aa-cuda/identical.rsp" --work "$w/build"
```

All four pairs reuse the appropriate two libraries and the same compiler options for the timed workers. Both mixed pairs also build the probe. Keep the compiler responses and absolute paths private. `toolchain.json` describes the new compilations. The library digests bind the earlier control build.

## Capture and Replay

On a new study copy before registration, use the commands below once. Keep the key file private until completion. The first command registers the binaries, source files, and commitments without a device call. The second checks both probe transcripts before starting the clocks. Capture stops on worker errors or changed reports. Retain partial output separately and record the failure. Do not substitute a new key or rerun a failed group.

```sh
python3 -BS "$r/capture.py" freeze "$w/keys" --work "$w/build"
python3 -BS "$r/capture.py" run "$w/build" "$w/records" --record --keys "$w/keys"
python3 -BS "$r/review.py" --records "$w/records" --out "$w/tables"
```

To check an existing archive offline, set `records` to its extracted directory. This recomputes all eight tables and compares every byte with the registered summaries.

```sh
python3 -BS "$r/review.py" --records "$records"
```

To measure the revealed cases again, use a new build and separate output directories. The review checks the new worker identities and schedule. It does not require those binaries or timings to match the original measurements.

```sh
python3 -BS "$r/capture.py" run "$w/build" "$w/replay"
python3 -BS "$r/review.py" --records "$w/replay" --fresh --out "$w/new-tables"
```

`process.tsv` gives the sums over 32 measured calls to X and 32 to Y per case and process. The ratio uses X over Y for BA and Y over X otherwise. `probe.tsv` counts differences across backends separately for each field and precision in one matched transcript. It excludes the extra row permutations. In `checks.tsv`, `attributable` marks a clear control for comparing binaries and `qualified` also requires eligibility, safety, and speed. `local.tsv` pairs both budgets. The `matched` count in `decision.tsv` uses only shared T16 batch sizes. `advance` selects candidates for another experiment.
