# A Single Training Graph for a Fixed Replay

This [A16 experiment](../../../../../../docs/performance/burn/profiling/a16-gradient-roots/single/README.md) tests whether a resident learner can omit an unused CUDA graph when it knows every batch in advance. The [patch](single.patch) changes preparation for the benchmark worker. It reuses Burn gradients, the existing ordered root objective, the checked optimizer, and the fit boundary.

## Recording Rules

- `off` records a supervised gradient graph. The worker forms labels outside that graph.
- `dual` can record both the supervised and ordered objectives, then choose per group.
- `single` inspects the whole schedule before recording. Ordered replay requires fixed row counts, supported readouts, compatible parameters and streams, and live successors in every batch. The number of live successors may vary. The worker uses supervised replay throughout if any batch has only closed transitions, requires a host prior, or uses fixed returns.

Invalid schedules fail before recording. The ordered runner rejects an incompatible group before staging. A replay error discards the working copy and propagates without retry. Tests inject a stale column after a valid step, then compare the next successful update, online and target parameters, and clocks with a clean run. The ordinary preparation interface still accepts mixed groups.

## Offline Checks

Run from the repository root with Python 3.11 or newer, Bash, GNU patch, and sha256sum.

```bash
study=crates/bench/compare/cubecl/gradient-roots/single
work=$(mktemp -d)
bash "$study/probe.sh" "$work/check"
python3 -BS "$study/summary.py"
```

The [prediction source check](../../prediction-prefix/restore.sh) restores the archived output handling in the temporary tree before the prediction patches run.

The [compatibility patch](restore.patch) also restores the original Burn manifest and gradient module in that tree. It keeps the newer labelled learner in a sibling module and forwards its synchronization check to the original function. All eleven recorded source hashes still apply to the build inputs. The manifest covers the listed files only.

[probe.sh](probe.sh) stages [gradient roots](../README.md), packed rows, and the two source changes [predict-prefix](../../prediction-prefix/predict-prefix.patch) and [packed-independent](../../prediction-prefix/packed-independent.patch). It skips the prediction measurement patches. It then applies the single-graph patch and checks the [source hashes](single.sha256). Staging stops before compilation.

[summary.py](summary.py) checks the archived pair order, startup and memory summaries, paired ratios, family intervals, and 5% decisions. It uses the published pooled timings and deletion ranges. Rebuilding those fields requires the individual calls.

## Fresh Capture

Use the [parent GPU setup](../README.md) with an idle A16, two logical CPUs, offline Cargo dependencies, NumPy, and Nsight Systems. Choose a fresh output directory.

```bash
bash "$study/probe.sh" "$work/new-run" --run
python3 -BS "$study/summary.py" "$work/new-run/tables"
```

The explicit `--run` path runs the tests, builds all three workers, and writes the memory, semantic, pilot, trace, and timing reports under `$work/new-run/reports`. A timing gate failure with a complete report propagates after export. Keep the reports with both manifests. Memory snapshots omit executable hashes.

Run `python3 -BS "$study/review.py" "$reports"` to check a complete original capture against the published files. For fresh evidence use `--write NEW_DIRECTORY`. [review.py](review.py) reuses the parent readers to verify identities, calls, diagnostics, clocks, allocator pools, and the ordered kernel counts. The GEMM symbols and multiplicities describe the measured A16 library stack. Recheck them when changing hardware or CUDA libraries.
