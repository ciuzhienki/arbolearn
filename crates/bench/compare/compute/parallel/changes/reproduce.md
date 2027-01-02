# Reproducing the Snapshot Screen

## Ordinary Offline Checks

Start from the repository root. Use a Rust compiler supporting edition 2024 and Python 3.11 or later. The tests need neither downloaded records nor Cargo. They cover all widths from 2 to 257, invalid calls and recovery, exact ties, score bounds, cross-row changes, priority of failed comparisons, interrupted workers, and missing observations.

```sh
set -eu
d=crates/bench/compare/compute/parallel/changes
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/changes.XXXXXXXX")
(cd "$d" && sha256sum -c design.sha256 && sha256sum -c source.sha256)
rustc --edition=2024 --test -Dwarnings -O -Coverflow-checks=yes \
  "$d/test_changes.rs" -o "$w/tests"
"$w/tests" --test-threads=1
python3 -BS "$d/test_audit.py"
```

## Review of Recorded Data

Use `python3 -BS "$d/review.py" --records DIR --check` for the registered [lock](../../../../measurements/samples.md) (`lock.json`). Add `--out "$w/tables"` to write a fresh copy of the two compact tables and the full process matrix. The reader launches no workers. The archive contains a header, a journal, and a footer at the top level for the campaign. The subdirectories `native` and `guest` contain the same three files for development on x86-64 and Arm. A missing item or disagreement fails review. A new run needs its own `--lock FILE` and omits `--check`.

The reader checks both development logs, every process, service clock resolution, evidence digests, row counts, and stage decisions. It uses the [recorded oracle projections](audit.py). Complete generated vectors are temporary. The [worker](worker.rs) can reconstruct them in an empty working directory. Give it the seven fields in one journal entry's `job` array as arguments. Compare the resulting `stream.bin` digest with the entry's `hash`. This reconstructs decisions and inputs. New timings differ.

Each stream begins with all targets then all prior weights, one byte per field. Each of eleven snapshots begins with the current array of observations in the same order. Replies follow in order, little-endian without padding. The projection for max keeps the first two bytes per reply. The three-rule reply has four 16-bit fields for the best rank, prior loss sum, prior mass, and prior mode index. Three 32-bit fields hold the forward loss sum, mass, and modal rank. The full projection includes the same targets, priors, and observations. The [contract](protocol.md#decision-contract) defines the ranks and normalization.

The process matrix uses nanoseconds for time, bytes for logical payload, and KiB for child RSS. Each entry retains setup, the first three service clocks, steady medians, validation totals, ten-call totals, processing overhead, and four counts of row paths over ten calls. The raw journal also retains every timed interval. The column `outside` is process duration less the worker's measured sections. The column `audit` covers checking the output files and extracting evidence. The supervision loop, journal writes, and cleanup also take time. All fit within the campaign wall clock.

## New Measurements

Use fresh directories and a quiet CPU. The [registration](protocol.md#measurement-and-audit) requires an x86-64 development machine and a Linux Arm machine with [HW1](../../../../measurements/hardware.md). Both need `setpriv`, `taskset`, and a starting nice value of zero. Set `CPU` to the chosen logical CPU on each host. The registered build used a cross compiler on x86-64 with the Rust standard library for AArch64 and Zig. It used Rust 1.101.0 and Zig 0.17.1. The utility [chooses the flags](../pricing/plan.py), remaps local paths, and builds in private directories.

On x86-64, continue in the shell from the ordinary checks.

```sh
python3 -BS "$d/measure.py" build --arch x86_64 --work "$w/host"
python3 -BS "$d/measure.py" build --arch aarch64 --work "$w/arm"
taskset -c "$CPU" nice -n 15 python3 -BS "$d/measure.py" smoke \
  --work "$w/host" --records "$w/native"

export ZIG_GLOBAL_CACHE_DIR="$w/arm/bin/zig" ZIG_LOCAL_CACHE_DIR="$w/arm/bin/local"
study=$(realpath "$d")
arm_build() {
  rustc --edition=2024 --target=aarch64-unknown-linux-gnu -Dwarnings \
    -Ctarget-cpu=neoverse-n1 -Copt-level=3 -Ccodegen-units=1 -Clto=off \
    -Cstrip=symbols "--remap-path-prefix=$study=changes" \
    "--remap-path-prefix=$(rustc --print sysroot)=rust" "$@"
}
arm_build --test -Coverflow-checks=yes "-Clinker=$w/arm/bin/cross-cc" \
  "$study/test_changes.rs" -o "$w/arm-tests"
arm_build -Coverflow-checks=no --emit=asm "$study/worker.rs" -o "$w/worker.s"
```

Inspect the assembly before freezing. For both tasks check the three-rule vector shift and multiply loop and the max horizontal minimum with early return. The registered build used `ushl` and `mla` for the reduction and `uminv` after `uabd` or `umax` for max. The [builder](schedule.py) checks the expected symbols and instructions during registration. Compiler changes can alter the emitted symbols. Inspect the loops and register any changes separately.

Prepare a private directory on the Arm host with the following layout. Keep paths relative to that directory and verify file digests on transfer.

- Copy `arm-tests`, `arm/identity.json`, and `arm/bin/worker` from the build directory.
- Copy `measure.py`, `schedule.py`, `audit.py`, and `source.sha256` from the study to `changes/`.
- Copy `plan.py`, `capture.py`, `ledger.py`, and `review.py` from the adjacent pricing study to `pricing/`.

Run the Arm development check in that directory.

```sh
taskset -c "$CPU" nice -n 15 ./arm-tests --test-threads=1
taskset -c "$CPU" nice -n 15 python3 -BS changes/measure.py smoke \
  --portable --work arm --records guest
```

Return the verified `guest` directory to `$w/guest` on the build host. Register both preflight journals, the source hashes, assembly identity, executable, and the two ordered schedules there.

```sh
python3 -BS "$d/measure.py" freeze --work "$w/arm" \
  --native "$w/native" --guest "$w/guest" --assembly "$w/worker.s" --lock "$w/run.json"
```

Place the new `run.json` at the root of the Arm staging directory. The following command measures A once. It starts B only if A meets the [stopping rule](protocol.md#decision-rule).

```sh
taskset -c "$CPU" nice -n 15 python3 -BS changes/measure.py run \
  --record --portable --lock run.json --work arm --records records
```

Return `records` to `$w/records` on the build host. Preserve any failed case and local diagnostics privately if the run stops with an error. Check all digests and verify a backup before clearing the staging directory. For a completed run, bring the preflight and campaign records together on the build host.

```sh
cp -R "$w/native" "$w/guest" "$w/records/"
python3 -BS "$d/review.py" --records "$w/records" --lock "$w/run.json" --out "$w/tables"
```
