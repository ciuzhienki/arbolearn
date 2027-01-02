# Reproduce the Guarded Inventory Study

Start at the repository root. The [protocol](protocol.md) fixes the workloads, numerical checks, clocks, and rules for interpreting the two processors.

## Ordinary Tests

The Python tests use the standard library with small generated examples. They check the demand process, packed replay digest, cost model, balanced order, static tuning, restart counts, timing guards, and missing records. These checks work offline without any experimental records.

```sh
study=crates/bench/compare/compute/system/guarded
python3 -BS "$study/../window/test_review.py"
python3 -BS "$study/test_review.py"
sha256sum -c "$study/source.sha256"
```

## Review a Complete Run

Follow the [measurement guide](../../../../measurements/README.md) to import the CPU attachment. For the complete archived review use the repository entry point. It accounts for the measured project descriptions and runs the checks with `--sources`.

```sh
scripts/test/compute guarded
```

To review an already restored directory, use the [reviewer](review.py) with `--records DIR`. The reviewer expects exactly 20 files covering eight panel attempts, eight sets of observations, two locked selections, and two receipts for the offline tests. It reconstructs the replay inputs and projection counts, compares both machines, and checks every reported table. Missing files, unexpected files, a change in order or selection, and summary differences fail this review.

The Rust harness compares every arm directly with the cursor on the same machine. It checks finite numbers and compares the entire loss trace and final state in memory. One agreed pair of digests and the two greedy policies remain for each workload and seed. Rechecking the individual loss bytes and the shared gradient code requires new training. A local marker binds each deployed build to one start, even if the record directory changes. Someone with a new copy of the build could start a new run. The commitment has no independent custodian.

## Fresh Training

Use the measured sources with locally cached locked dependencies. The [builder](build.py) requires Linux, Python 3.11 through 3.15, Rust, the AArch64 and x86-64 GNU Linux Rust targets, cargo-zigbuild, Zig, and an empty Cargo configuration. The build needs no previous training records. Use the same Rust and Zig versions on both targets. The [manifest](source.sha256) covers the [base source digest](../window/base.sha256), study code, protocol, and seed commitment. The [staging tool](../stage.py) records the complete base file list with hashes in `inputs.sha256` inside each private build.

```sh
set -eu
study=crates/bench/compare/compute/system/guarded
mkdir -p archives/lab
work=$(mktemp -d archives/lab/guarded.XXXXXXXX)
export CARGO_NET_OFFLINE=true CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=2
export CARGO_TARGET_DIR="$PWD/$work/target"
for arch in x86_64 aarch64
do
  python3 -BS "$study/build.py" "$work/build-$arch" --arch "$arch"
  mkdir "$work/$arch"
  for name in system-runner build.json study.sha256 base.sha256 seeds.sha256 \
    seeds.txt runner.py engine.py panel.py model.py model_base.py replay.py collect.py
  do
    cp "$work/build-$arch/$name" "$work/$arch/"
  done
  (cd "$work/$arch" && sha256sum * > transfer.sha256)
done
```

The builder reuses the [original builder](../window/build.py) and adds a private test module to a copy of the Burn crate. It lets the module inspect the Inventory generator and replay digest. The projection table uses local offsets in the [existing kernel](../cache.rs). Export, greedy scoring, and clock checks come from the [repetition harness](../repetition/fit.rs). The compiler trace stays local. Before hashing the executable the [build helper](../repetition/build.py) replaces embedded home prefixes with equal-length placeholders in diagnostic strings.

Use only the corresponding minimal directory on each processor. The host needs GNU Linux, `sha256sum`, Python with `lzma`, a readable processor description, and permission to pin a process. Choose one idle logical CPU per host. Run the commands below from the matching directory. The check runs six tests, including two tests for the table guard. It excludes the actual experiment. This step creates a receipt in the current deployment. Run each command once.

```sh
set -eu
sha256sum -c transfer.sha256
cpu=$(python3 -BS -c 'import os; print(min(os.sched_getaffinity(0)))')
python3 -BS runner.py --cpu "$cpu" --check
python3 -BS runner.py --cpu "$cpu"
sha256sum records/* > saved.sha256
```

Preserve any failed attempt, including the start marker, partial work directory, and recorded conditions. Follow the stopping rules in the protocol. After successful runs verify the checksums on receipt. Place the ten records from each CPU together in a fresh local directory like `"$work/records"`. Back up those records separately. Once both runs finish, generate new tables in a separate directory. Process identities, clocks, and attachment hashes will vary.

```sh
python3 -BS "$study/review.py" --records "$work/records" --sources \
  --export "$work/summary"
```
