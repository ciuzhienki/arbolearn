# Reproducing the Quote Screen

Run the [ordinary checks](README.md#reproduction) from the repository root. The [protocol](protocol.md) fixes both the compiler options and the seven price feeds. The [source list](source.sha256) covers the numerical code, counters, scheduler, reviewer, and tests. The tests require no archive. Use a Rust compiler supporting edition 2024 and Python 3.11 or later.

## A Development Example

This example runs on Linux for x86-64 or Arm64. Create a private directory and build the native worker. The builder uses the standard library without Cargo. The worker arguments are method, feed, hexadecimal key, order count, and width. It refuses to replace an existing output file. This example leaves the deterministic decisions of one quote stream available for inspection.

```sh
set -eu
d=crates/bench/compare/compute/parallel/pricing
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/pricing.XXXXXXXX")
(cd "$d" && sha256sum -c source.sha256)
python3 -BS "$d/capture.py" build --work "$w/build"
mkdir "$w/example"
(cd "$w/example" && "$w/build/worker" update spread 4d7eac81db625029 64 257)
sha256sum "$w/example/output.bin"
```

For all 77 development processes run the following commands in the same shell. The runner needs Linux, `taskset`, `setpriv`, and a nice value of 15. Set `CPU` to an available logical processor. Start at nice zero.

```sh
taskset -c "$CPU" nice -n 15 python3 -BS "$d/capture.py" smoke \
  --work "$w/build" --records "$w/development"
python3 -BS "$d/review.py" --records "$w/development" \
  --lock "$w/build/development.json" --out "$w/checks"
```

## Capturing a New Campaign

Use an Arm Linux system with the CPU features in the [registration](protocol.md). Start with the native Arm build above. To prepare an Arm executable on x86-64, add `--arch aarch64` to the build command in a fresh directory. This variant needs the installed Rust standard library for the target and Zig with its C linker. The linker can warn that it ignores a deprecated optimization setting of one. Rust uses optimization level three. The target is the GNU C library version 2.31.

Make a new lock for every reproduction. The script records the ordered jobs and executable by digest. Use a quiet core and allow up to ten minutes. The host generates all quote books locally.

```sh
python3 -BS "$d/capture.py" freeze --work "$w/build" --lock "$w/run.json"
taskset -c "$CPU" nice -n 15 python3 -BS "$d/capture.py" run \
  --record --work "$w/build" --lock "$w/run.json" --records "$w/records"
python3 -BS "$d/review.py" --records "$w/records" --lock "$w/run.json" \
  --out "$w/tables"
```

For a separate execution host, the portable layout needs the worker, `build.json`, and the new lock. Put the four modules `capture.py`, `plan.py`, `ledger.py`, and `review.py` beside `source.sha256`. Add `--portable` only to the execution command. This checks the runner files and the exact registration digest. Keep a full source copy for building and reviewing. Verify returned files and preserve a backup before removing the private working directory. A partial run, a failed worker, or missing evidence fails the review. Keep failed records and any surviving deterministic input separately from successful runs. Local diagnostics can include paths and must stay private.

## Reviewing a Saved Run

The offline command is `python3 -BS crates/bench/compare/compute/parallel/pricing/review.py --records DIR` for the registered campaign. Add `--out DIR` with a new directory to materialize all tables. For a new run, also pass its own `--lock FILE`. The reader checks every process, all counters against the oracle evidence, and all result digests. It never starts the worker or requires an accelerator. The recorded counts concern the original solver and message contract.

The [writer](worker.rs) serializes the following bytes in `output.bin`, little-endian and without padding. Each job's `hash` in the journal covers all these bytes. Rebuild just one invocation from its job tuple by passing the last field first, followed by the feed, key, orders, and width.

1. Write eight pairs of base and express bytes. Then write two hub identifiers and a prior byte per lane, followed by the complete vector of initial quotes.
2. Write initial replies in rule order, then in order of delivery. Each reply contains a signed 64-bit numerator, an unsigned 64-bit denominator, and the best and modal slots as unsigned 16-bit integers. A single-rule process writes only the max plane.
3. Repeat ten times. Write the incoming dense bytes, sorted 32-bit change records, or no payload on Hold. Then write every updated reply in the same order.

The [ledger](ledger.py) reconstructs the active quote book and distinct tree parents while the arrays are present. The historical journal stores the projection and full-output hashes. Hash comparisons alone cannot reveal which lane differed. Regenerate the relevant arrays for that comparison. Recomputing a decision does not reconstruct historical timing.

The service matrix reports times in nanoseconds and work over ten measured requests. The columns for the second and third service show the warm calls. The first delivery includes construction and generation of its first input. The amortization projection starts at three uses, treats quote production as common, and compares to a fixed reference chosen by steady service time. The table of quickest methods marks short observations below the resolution threshold. Each paired ratio divides candidate time by reference time.

## Compact Records

Run `python3 -BS crates/bench/compare/compute/parallel/pricing/brief.py --records DIR` to check the four retained tables against the original journal. This additional reader runs the registered review and independently recomputes the decisions from the raw service clocks. For a new campaign, give it the new `--lock FILE` and a separate `--out DIR`.

- The [primary rows](../../../../measurements/samples.md) (`primary.tsv`) and [decisions](../../../../measurements/samples.md) (`gates.tsv`) come directly from the frozen analysis.
- The [service matrix](../../../../measurements/samples.md) (`services.tsv`) takes the median of the four process medians in nanoseconds. A blank means one or more of those medians fell below the resolution criterion.
- The [cost diagnostics](../../../../measurements/samples.md) (`costs.tsv`) describe the paired dense and sparse prices and the adverse winner updates. The columns ending in `_saved_ns` subtract Spread service time from the best service on Hidden for each contract. Each column ending in `_fallback` counts complete scans caused by the loss of a winner over all ten Spread messages. The last six columns compare Update on Spread and Tree on Raise with the best of the other five three-rule methods. The steady ratio uses service medians. The ten-call ratio uses initial construction plus the ten observed service times. The reference minimizes the corresponding cost in each comparison.

The diagnostics were added after registration. They estimate the headroom for supplying change information and the sensitivity of preparation costs to winner losses. They do not alter the registered comparisons.
