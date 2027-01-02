# Reproduce the Repeated-Root Study

## Offline Checks

The synthetic checks use only the standard library and the source tree. From the repository root run

```sh
d=crates/bench/compare/compute/parallel/runs
python3 -BS "$d/test_readout.py"
python3 -BS "$d/test_capture.py"
```

With the local archive cache populated, run the complete review in a disposable source copy.

```sh
python3 -BS scripts/measurements.py run --group compute-runs -- scripts/test/compute runs
```

The review needs all 12 development files and both host records. It checks the source, content, and key commitments, replays each seed and action sequence, recomputes control and application statistics, and compares every table. The [derived report hashes](../../../../measurements/samples.md) (`tables/derived.tsv`) also cover per-process clocks and per-panel checks. Call `review.host` to obtain the report bytes in memory. Only the default review mode verifies the archived record hashes and published tables. The `--output` mode creates new tables for records using the registered binaries and schedule.

## New Measurements

Use an export of the measured sources following [collection from source](../../../../measurements/README.md#collect-from-source). The [builder](build.py) accepts the two exact source images recorded here. It recreates the opposite image in a temporary directory. Keep the entire checkout for both the rebuild and the review.

For a separate development run use an x86-64 Linux CPU. The [screen](development/screen.py) builds the old library and the two original candidates plus the corrected candidate. The measured run reused libraries between builds. The result files contain medians from 18 paired rounds per cell. The selection protocol, the Rust client, and both candidate implementations were frozen before this comparison. The final correction was fixed before the paired tests.

```sh
d=crates/bench/compare/compute/parallel/runs
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/runs.XXXXXXXX")
nice -n 15 taskset -c 5 python3 -BS "$d/development/screen.py" --work "$w/development"
```

For new confirmation clocks build the two orders with the same compiler and options. Run the following on each Linux host with a fresh work directory. The capture requires one permitted logical CPU. Substitute the CPU number for a different machine.

```sh
d=crates/bench/compare/compute/parallel/runs
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/runs.XXXXXXXX")
python3 -BS "$d/build.py" --work "$w/bin"
case $(uname -m) in
  x86_64) cpu=5; level=15 ;;
  aarch64) cpu=2; level=0 ;;
esac
nice -n "$level" taskset -c "$cpu" python3 -BS "$d/capture.py" \
    --bin "$w/bin" --keys "$d/reveal.txt" --out "$w/$(uname -m).jsonl"
```

The recorded builds used rustc 1.101.0 on x86-64. For AArch64 the cross compiler used `--arch aarch64 --linker PATH` with an executable shell wrapper for `zig cc -target aarch64-linux-gnu.2.31 "$@"`, Zig 0.17.1. Both link orders ran with the [same key commitments](../../../../measurements/samples.md) (`commitments.txt`) on each host. The [build record](../../../../measurements/samples.md) (`binaries.json`) gives source, library, and executable digests. The [start record](started.sha256) binds that file and the protocol to the keys. The [reveals](../../../../measurements/samples.md) (`reveal.txt`) are now available to anyone reading this study. New timings are replications on known inputs. Compiler paths, linkers, and source locations can affect the executable hashes.

For an independent replication, place both new JSONL files in one folder. From the study directory call `review.evaluate(records, builds, reveal)`. Pass a `Path` for the folder, the new `binaries` objects from both `build.json` files keyed by architecture, and the same reveal text. The analysis requires the specified CPU numbers and priorities. If these differ, report the changed environment separately. Do not replace the registered outputs.
