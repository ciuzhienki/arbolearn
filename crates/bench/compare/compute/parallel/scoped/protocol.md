# Sparse Menus with Restricted Layout Sharing

Run the [CPU acceptance screen](../compact/protocol.md) once more with the final planner. Use the original menu library as A. To form B, apply the [size check](../../../../measurements/menus.patch) followed by the [layout restrictions](../../../../measurements/scoped.patch). Verify the device source digest at each step.

The second change retains the exclusion list when a sparse menu has one action, the model stores hidden state, or the depth limit is below the visit budget. In those cases grouping different active roots into a single physical block can change its storage requirements. The final planner still rejects invalid observations before considering this shortcut.

## Scope and Decision

Use the [same eight public panels](../../../../measurements/samples.md) (`../menus/reveals.json`), all [17 menu cases](../menus/protocol.md#paired-inputs), both budgets of 2 and 32 visits, and both link orders. The timed inputs all have multiple actions, no hidden state, and no depth cap. They exercise the common path through the new checks. The [logical work](../../../../measurements/samples.md) (`../menus/work.tsv`) should be unchanged from the previous candidate. Check this and the [output and stream fingerprints](../../../../measurements/samples.md) (`../menus/checks.tsv`) byte for byte. These timings cannot validate the exceptional layouts or measure their cost.

Keep the [paired clocks](../menus/protocol.md#correctness-and-clocks) and [decision rule](../compact/protocol.md#locked-decision) unchanged. Every case must pass controls, warm safety, and first-call safety. Acceptance also requires qualifying gains for two repeated states at both budgets and for 64 distinct states at two visits. Report the sparse restrictions separately, including losses below the slowdown threshold. Compare qualifying cases with the [previous screen](../../../../measurements/samples.md) (`../compact/cases.tsv`). Separate builds and timing windows cannot isolate the cost of either change.

## Reproduction

The [driver](screen.py) reuses the [collector](../menus/capture.py) and [reader](../compact/study.py). The [source inventory](source.sha256) includes the [previous inventory](../compact/source.sha256) by reference. The reader checks both that list and the [original sources](../menus/source.sha256). It accepts either the measured baseline or the exact final version of the single changed file. No other inputs may differ.

The registered build reuses the original core and control libraries. Compile B once with warnings denied and the same optimized flags and path mappings as the [menu builder](../menus/build.py). Link the same client twice, with A on the left for `ab` and B on the left for `ba`. Pin the serial run to one logical CPU on Linux at nice level 15. The registered command replaces `repeat` below with `run`, requires the [frozen binaries](../../../../measurements/samples.md) (`binaries.json`), and creates an exclusive start record before launching either worker. Retain partial records on failure. Keep all clocks outside Git.

To check the archived results, set `records` to the extracted directory. Python 3.11 or later suffices.

```sh
d=crates/bench/compare/compute/parallel/scoped
python3 -BS "$d/screen.py" --records "$records"
```

For fresh timings, start from the original menu snapshot with the registered study files and both patches. Select an available logical CPU. The builder makes a private copy for B. New binary hashes and timings can differ.

```sh
tmp=$(mktemp -d)
python3 -BS "$d/screen.py" build --work "$tmp/build"
python3 -BS "$d/screen.py" check --work "$tmp/build"
taskset -c "$cpu" nice -n 15 python3 -BS "$d/screen.py" repeat \
  --work "$tmp/build" --records "$tmp/records" --out "$tmp/tables"
```
