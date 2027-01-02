# Check One-List Gradients

From the repository root use Python 3.11 or later for the exact calculations and Rust 1.101.0 for the two compiled checks. All ordinary checks are offline. The optional numerical counterexample proposal needs NumPy and SciPy. The [stored checksums](records.sha256) cover seven private files totaling 23,676,259 bytes under `archives/lab/renew/feedback/single/`. The numeric input stream and both workers' replies can also be regenerated from code. No release or commit is associated with these measurements.

## Exact and Numerical Checks

```sh
set -eu
d=$PWD/crates/bench/compare/compute/parallel/feedback/batch/single
mkdir -p archives/lab
out=$(mktemp -d "$PWD/archives/lab/single.XXXXXXXX")
python3 -BS "$d/test_single.py"
python3 -BS "$d/audit.py"
python3 -BS "$d/limits.py"
python3 -BS "$d/swap.py" --grid
python3 -BS "$d/swap.py" --rare
python3 -BS "$d/numeric.py" "$out/stream"
python3 -BS "$d/build.py" "$out/native"
"$out/native/check" --test-threads 1
"$out/native/replay" <"$out/stream" >"$out/native/first"
"$out/native/replay" local <"$out/stream" >"$out/native/local"
for mode in first local; do
  python3 -BS "$d/compare.py" "$out/stream" "$out/native/$mode"
done
(cd "$out" && sha256sum stream native/first native/local native/sources.sha256)
```

Use `--small` with [numeric.py](numeric.py) for the 1,000-record engineering check. Each packet starts with prior total as u128, then lower bound, upper bound, slot count, and stratum as u64. Each slot stores the prior count and both the student and teacher scores as u64, then the two rational answers rounded to f64. All numbers are little endian. The worker ignores the answers. It returns the complete and ordered f64 values for each slot. The comparison also reports tiny inaccuracies outside the [predeclared gates](numeric-plan.md).

To repeat on AArch64 add `--arm LINKER` to the [build](build.py) in another directory using the [previous flags](../reproduce.md). Send the two programs and the identical stream. Run the same three worker commands on one logical CPU. Verify hashes in transit and use the optional third argument to [compare.py](compare.py) for the other host's corresponding output. Both modes agreed on all bytes on HW4 and HW1. The Rust input inventory, including the public library and final regression test, had SHA-256 `6f1960e22171ae7e2b2f897a5254078cff2369348097b8f6e50184dc1bdc7453`. Adding the regression test left both replay executables unchanged. An initial test-only transfer omitted an output for its checksum manifest. Returning the test summary and executable digest verified all four tests again.

Python 3.14.4 on HW1 took 332.54 s for the full rational numerical grid. Including transfer took 342.80 s. The independent absorption and orientation grids took 69.43 and 63.37 s including transfer. The first two cross-platform builds together took 22.4 s on HW4. The two native replays with checks took 4.50 s. The two reference replays on HW1, tests, startup, and verified transfer took 20.5 s. These costs cover verification, with no throughput claim. The first Rust build tried an unavailable slice helper. Splitting off the first eight bytes explicitly fixed the input reader.

### Counterexample Search

[The plan](swap-plan.md) precommits the mechanism, cases, and optimizer. For the optional candidates use one CPU with Python 3.15, NumPy 2.5.5, and SciPy 1.18.0. The replay uses only the standard library. Inputs are normalized from their serialized decimals and evaluated as rationals, including the final sign decision with upper and lower logarithms. On HW4 the proposal stage took 112.72 s and certification 9.84 s. A different numerical environment can change proposals.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B "$d/probe.py" >"$out/probes"
python3 -BS "$d/swap.py" --records "$out/probes" >"$out/certified"
```
