# Reuse the Labels of a Fixed Teacher

## Scope

The original example A runs a search on each collection request. B searches every live state once and uses the existing per-lane policy. R applies the [lookup from the earlier study](../runs/adapter.rs) to A and borrows missing reports from the same table. All use the same 32 visits, fixed teacher, four ordered actions, and deterministic decision. A changing teacher, restricted menu, or noisy search would need a separate check.

This is a portable account of the collection plan frozen before compilation. The application change qualifies for review if every check passes, all worker groups close and the number of teacher solves falls by at least 95%. Elapsed time is descriptive. The later release C adds a guard against search noise and clarifies the audit. The measurements cover A, B, and R only.

## Checks

Run both examples directly once in each mode. Then run a single instrumented binary once per arm and mode with tracing on. The modes are `--local`, no arguments and `--audit`. Each of the last two starts eight local workers over pipes. Require identical ordinary output within each mode and complete all checks before interpreting times.

Compare 128 waves of eight transitions, including ordered observations, next observations, actions, rewards, discounts, episode ends, and full reports. B logs the corresponding entry in its label table. Compare the eight final runner states and all four words of each of their three random streams. Check the ordered targets, 160 losses, 709 exported parameters, and all 11 policy and value predictions for each fit by their bits. Only the first audit fit uses the ten collected states. State 3 must remain absent from this fit even though the audit then evaluates all states. The complete fit adds the missing label in state order.

The [CPU dispatch](../../../../../device/src/plan/repeated.rs) cannot compact a table of 60 states for batches of eight. Count one solve for each of A's 1,024 requests plus one missing label, against 11 solves and 1,024 lookups in B and R. Exclude subsequent student evaluation searches. The number of distinct states summed over waves plus the supplement is an additional check after collection. It estimates the work if a separate cache were available only within each wave.

## Clocks

Start a fresh process for every call. With tracing off, run ABR, RBA, BRA, ARB, RAB, and BAR once per mode. Rotate the three modes by one place each block. Stop on failure, 45 seconds per call, or 180 seconds for the schedule. Keep any partial evidence. Count worker starts directly in the traces and by schedule elsewhere. Check that every process group has exited.

In [the timing table](../../../../measurements/samples.md) (`summary.tsv`), preparation combines the initial setup after the common model, target assembly, filtering, and supplementation. The teacher subtotal adds runner startup, collection, and shutdown. It excludes the first audit fit and its evaluation. The next row adds common model setup. Wall time covers launch through exit, including all training and evaluation. CPU time sums user and system time from `wait4`. Report the minimum, median, and maximum in milliseconds over six blocks. Ratios are medians of paired B/A or B/R times in each block, also split by whether B ran earlier or later than its comparator.

## Reproduction

Run `python3 -BS review.py RAW` here with the directory that holds the registered `records.tar.gz`. The verifier checks its hash and each original file. It reconstructs both [the recorded identities](../../../../measurements/samples.md) (`identity.json`) and the timing table. No compilation or training is needed.

For a new collection, use Linux, Python 3.11 or later, GNU Patch, Rust, and the locked dependencies available offline. The measured host ([HW4](../../../../measurements/hardware.md)) used rustc 1.101.0 and Burn 0.22.1 with the default CPU backend. It reused local release libraries. The portable build obtains library paths from one offline Cargo build and links the example programs with the same compiler flags. Executables and times may differ. Set `CARGO_TARGET_DIR` to an existing compatible cache to reuse it.

Run the following from the repository root. Use two available CPUs if the recorded pair is unavailable. The children inherit the parent's affinity and priority. The collector limits numerical libraries and Rayon to one thread.

```sh
work=$(mktemp -d)
python3 -BS scripts/measurements.py sources --study compute-labels --output "$work/src"
cd "$work/src/bench/compare/compute/parallel/labels"
python3 -BS build.py "$work/build"
taskset -c 9,10 nice -n 15 python3 -BS capture.py "$work/build" "$work/raw"
python3 -BS review.py "$work/raw" --fresh "$work/tables"
```

For a source check alone, pass `--stage-only` to the build command and stop there. The generator accepts A, B, or C. It checks the [A to C patch](../../../../measurements/labels.patch) and the [B to C patch](../../../../measurements/noise.patch), reconstructs both measured examples from C, and verifies the generated sources against the original instrumented files. The historical source export supplies A and the measured library revisions.
