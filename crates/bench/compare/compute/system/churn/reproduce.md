# Reproduce the Changing Replay Study

Run the following checks at the repository root. The [protocol](protocol.md) gives the workloads, target synchronization schedule, selection rule, costs, and timing safeguards.

## Offline Review

Ordinary tests use the Python standard library and synthetic histories. The tests reconstruct six sampled replay hashes without reading an archive.

```sh
study=crates/bench/compare/compute/system/churn
python3 -BS "$study/test_review.py"
sha256sum -c "$study/source.sha256"
```

The [measurement guide](../../../../measurements/README.md) covers local imports. Use the repository test entry point for the complete group. It checks the measured versions of the two project descriptions in `Cargo.toml` and `src/lib.rs` before reviewing with `--sources`. With the records restored to any single directory, pass its location to `review.py --records` instead. The review checks the exact four panels, four attempts, and one policy selection. Missing or unexpected files, a different execution order, numerical disagreements, and summary changes fail the review. The original run compared the entire training state in memory. The archive stores its digest, the loss digest, and both greedy policies. Regenerating the weights requires training.

```sh
scripts/test/compute churn
```

Add `--sources` in the measured source tree to rebuild the [base input identity](base.sha256). The [manifest](source.sha256) covers the study code, imported components, seed commitment, and protocol. The base digest covers the [staged source list](../stage.py), including the Burn test crate, core code, dependencies in the repository, and the previous CPU study. Its full path and digest list goes into the disposable build as `inputs.sha256`. The original training sources remain unchanged.

## Build and Train Without Any Archive

Use the measured sources, locked Cargo dependencies already in the local cache, and an empty Cargo configuration. Build on Linux with the AArch64 Rust target, cargo-zigbuild, and Zig. Use the native build below to test the code on a different Linux CPU. These Rust tests require the optional Burn dependencies. Use Python 3.11 through 3.15 and the GNU checksum utility.

```sh
set -eu
study=crates/bench/compare/compute/system/churn
mkdir -p archives/lab
work=$(mktemp -d archives/lab/churn.XXXXXXXX)
export CARGO_BUILD_JOBS=1 CARGO_INCREMENTAL=0 CARGO_NET_OFFLINE=true
export CARGO_TARGET_DIR="$PWD/$work/native-cache"
python3 -BS "$study/build.py" "$work/native" --build
RAYON_NUM_THREADS=1 "$work/native/system-runner" compute::churn:: --test-threads=1
export CARGO_TARGET_DIR="$PWD/$work/arm-cache"
python3 -BS "$study/build.py" "$work/arm" --arm
```

The [builder](build.py) stages a private test module beside the CPU cursor. It exposes the four fields of a temporary feature index to that module and exposes the replay digest for verification. It imports the earlier [fit helpers](../repetition/fit.rs), using an array iterator for the fixed sweep length. It verifies the optimized compiler invocation and records its digest. The earlier build helper replaces embedded home prefixes in diagnostic strings with equal-length placeholders before recording the binary hash. The compiler command stays local.

Assemble the minimal run directory. On an isolated Linux AArch64 CPU, from inside that directory, use the second block of commands. Use a fresh output directory and one pinned CPU. No archive or previously trained model is needed.

```sh
mkdir "$work/run"
for name in system-runner build.json study.sha256 runner.py panel.py model.py \
  replay.py collect.py base.sha256 seeds.sha256
do
  cp "$work/arm/$name" "$work/run/"
done
cp "$study/seeds.txt" "$work/run/"
```

```sh
set -eu
RAYON_NUM_THREADS=1 ./system-runner compute::churn:: --test-threads=1
cpu=$(python3 -BS -c 'import os; print(min(os.sched_getaffinity(0)))')
for phase in develop validation a b
do
  python3 -BS runner.py "$phase" --cpu "$cpu" --seeds seeds.txt --records records
done
```

Preserve any incomplete series including its attempt files. Each later phase verifies all earlier panels before registering. The two blind panels must finish before inspection. After a successful repeat, place the nine files from `records` into a new local directory such as `"$work/records"`. Produce separate summaries from the repository root. New times, process IDs, and file hashes will differ.

```sh
python3 -BS "$study/review.py" --sources --records "$work/records" \
  --export "$work/summary"
```
