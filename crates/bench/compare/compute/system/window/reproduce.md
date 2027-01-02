# Reproduce the Inventory Timing Study

Start at the repository root. The [protocol](protocol.md) fixes the workloads, numerical checks, clocks, and rules for interpreting the two processors.

## Ordinary Tests

The Python tests use the standard library with small generated examples. They check the demand process, packed replay digest, cost model, balanced order, static tuning, restart counts, timing guards, and missing records. These checks work offline without any experimental records.

```sh
study=crates/bench/compare/compute/system/window
python3 -BS "$study/test_review.py"
python3 -BS "$study/test_failure.py"
sha256sum -c "$study/diagnosis.sha256"
sha256sum -c "$study/source.sha256"
```

## Verify the Failed Run

Import the CPU attachment using the [measurement guide](../../../../measurements/README.md). The following command verifies the retained observations, each attempted panel, the numerical failure, and the separate arithmetic example. The final message confirms that the original experiment failed and its timing review remains incomplete.

```sh
scripts/test/compute window
```

Use `python3 -BS "$study/failure.py" --records DIR` for an already restored directory. Add `--sources` in the measured source tree to check the base inputs. This procedure requires exactly the [18 recorded files](records.sha256). The nine x86-64 files include all four panels. The six Arm files include calibration, its selection, and the attempt for blind A. A separate compressed archive holds the start marker, panel conditions, all four child requests and their CPU observations, the partial rows, and the mismatch. These 19 files preserve the numerical evidence byte for byte. The packet uses relative paths and omits local execution logs and temporary directory names. Two text files contain the arithmetic results. A changed or missing file fails verification.

The [complete reviewer](review.py) still requires eight completed panels. It rejects this attachment because Arm stopped in blind A. No further Arm panel was attempted. The failure verifier treats missing data from an attempted and completed workload as an error. It leaves the unfinished panel clock unknown.

## Rebuild the Arithmetic Test

Use the measured sources with locally cached locked dependencies. The [builder](build.py) requires Linux, Python 3.11 through 3.15, Rust, the AArch64 and x86-64 GNU Linux Rust targets, cargo-zigbuild, Zig, and an empty Cargo configuration. The build needs no previous training records. The [manifest](source.sha256) covers the [base source digest](base.sha256), study code, protocol, and seed commitment. The [staging tool](../stage.py) records the complete base file list with hashes in `inputs.sha256` inside each private build.

```sh
set -eu
study=crates/bench/compare/compute/system/window
mkdir -p archives/lab
work=$(mktemp -d archives/lab/window.XXXXXXXX)
export CARGO_NET_OFFLINE=true CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=2
export CARGO_TARGET_DIR="$PWD/$work/target"
for arch in x86_64 aarch64
do
  python3 -BS "$study/build.py" "$work/build-$arch" --arch "$arch"
  python3 -BS "$study/row.py" "$work/build-$arch" "$work/row-$arch"
done
```

The [arithmetic builder](row.py) compiles [the example](row.rs) with the exact project matrix function and the local build's locked matrix dependency. Give it only a trusted build produced by the preceding commands. It reads compiler and linker paths from the local trace. The output binary has embedded home prefixes replaced with equal-length placeholders. Run the matching binary on each processor. Compare its output to the recorded text file on the review machine.

```sh
arch=$(uname -m)
"$work/row-$arch" > "$work/row-$arch.txt"
cmp "$work/row-$arch.txt" "$study/records/row-$arch.txt"
```

## Independent Training Reproduction

The original registration stopped on numerical failure. Do not retry that registration. For a separate reproduction with the original inputs, keep all outputs separate from the original evidence and label them as reproduction attempts. For the revised algorithm and fresh registration, see the [guarded study](../guarded/reproduce.md). Starting from the private builds above, assemble each run directory as follows.

```sh
for arch in x86_64 aarch64
do
  mkdir "$work/$arch"
  for name in system-runner build.json study.sha256 base.sha256 seeds.sha256 \
    seeds.txt runner.py panel.py model.py replay.py collect.py
  do
    cp "$work/build-$arch/$name" "$work/$arch/"
  done
  (cd "$work/$arch" && sha256sum * > transfer.sha256)
done
```

The builder adds a private test module to a copy of the Burn crate. It lets the module inspect the Inventory generator and replay digest. The projection table uses local offsets in the [existing kernel](../cache.rs). Export, greedy scoring, and clock checks come from the [repetition harness](../repetition/fit.rs). The compiler trace stays local. Before hashing the executable the [build helper](../repetition/build.py) replaces embedded home prefixes with equal-length placeholders in diagnostic strings.

Use only the corresponding minimal directory on each processor. The host needs GNU Linux, `sha256sum`, Python with `lzma`, a readable processor description, and permission to pin a process. Choose one idle logical CPU per host. Run the commands below from the matching directory. The check runs four tests. It excludes the actual experiment.

```sh
set -eu
sha256sum -c transfer.sha256
cpu=$(python3 -BS -c 'import os; print(min(os.sched_getaffinity(0)))')
python3 -BS runner.py --cpu "$cpu" --check
python3 -BS runner.py --cpu "$cpu"
sha256sum records/* > saved.sha256
```

Preserve any failed attempt, including the start marker, partial work directory, and recorded conditions. Follow the stopping rules in the protocol. After successful runs verify the checksums on receipt. Place the nine records from each CPU together in a fresh local directory like `"$work/records"`. Back up those records separately. Once both runs finish, generate new tables in a separate directory. Process identities, clocks, and attachment hashes will vary.

```sh
python3 -BS "$study/review.py" --records "$work/records" --sources \
  --export "$work/summary"
```
