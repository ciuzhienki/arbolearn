# Replaying the A16 Workspace Experiment

Use the [results and caveats](../../../../../docs/performance/burn/profiling/a16-workspace/README.md) to decide what to remeasure. The workspace patches are experimental. Apply the patches only in a disposable source copy. Run these commands from the repository root with Python 3.11 or newer and GNU patch.

The [source copy step](prepare.py) restores the earlier input layout before any study patches run. It accepts the archived inputs or one matching revision of the shared layout. It checks the SHA-256 digests of the changed files before and after applying [layout-bench.patch](layout-bench.patch) and [layout-src.patch](layout-src.patch) to the temporary copy. Other revisions stop the run.

The historical A16 workers use the original `mcts` crate names and `MCTS_*` controls. Staging converts the Arbolearn names and restores Cargo's package and dependency order in the disposable copy. The [source patch](rename.patch) and [batch patch](host-inputs.patch) restore the original imports, line wrapping, CUDA test switches, checkpoint code, and host batch preparation before the historical optimizer overlays. The input and output digests cover all affected files. The [offline staging tests](../optimizer-state/live/test_stage.py) check all three original lockfiles and the supervised fixture. The [current CUDA window test](../optimizer-state/published/labelled/timing/current/README.md) uses the Arbolearn sources directly.

## Inspect without a GPU

```sh
study=crates/bench/compare/cubecl/workspace
python3 -BS "$study/prepare.py"
python3 -BS "$study/check.py"
python3 -BS "$study/run.py" qmem
```

The first command applies each patch in a temporary copy and checks the four source hashes in [sources.csv](../../../measurements/samples.md). The second recomputes the paired ratios, sign intervals, Holm decisions and memory summaries from the published CSVs. It also checks the launch order, readiness, and memory maxima. The third prints the memory and timing commands. The run manifest lists effective arguments after overrides, with `qmem` as the example output path. All three work without Cargo or a GPU. Use a new output directory for each run.

| Raw Executable | Workspace Change |
|---|---|
| `q-baseline` | Original graph scratch allocation and `GEMMEx` path |
| `q-dedicated` | [Dedicated storage](dedicated.patch) for the same requests |
| `q-lt` | [Lt v1](lt-v1.patch) attempts zero-scratch plain products while recording |
| `q-lt-v2` | [Lt v2](lt-v2.patch) expresses that selection with an explicit Lt configuration and tests four physical transpose combinations |

Apply only one workspace patch at a time. All arms share [score.patch](score.patch) when replaying on a checkout with in-place scoring. It restores the historical export, DQN reconstruction and scoring after a timed fit, including on the memory path. The original worker already did this and is recognized by its hash. The rest of the source tree may have advanced. A new build tests the historical boundary on the chosen checkout. Its binary hash and timings can differ from the archived run.

## Rebuild and Measure on an Isolated GPU

The archived machine used an NVIDIA A16 with driver 580.178.04, Rust 1.100.1, Burn 0.22.1, CubeCL 0.11.4 and CUDA 13. Installed packages included nvidia-cublas 13.11.0.59, nvidia-cuda-runtime 13.5.76, nvidia-cudnn-cu13 9.29.0.40, Python 3.12.3, NumPy 2.5.5 and JAX 0.12.2 with its CUDA 13 plugin. Provide the CUDA toolchain and loadable libraries in the same environment for both peers. JAX is only needed for the named JAX comparisons. Use an idle device and reserve two logical CPUs for the workers. Allow sufficient space under `TMPDIR` for a release build.

```sh
python3 -BS "$study/prepare.py" --build qmem
python3 -BS "$study/run.py" qmem --execute
```

The build shares one temporary Cargo target directory, restores each arm from baseline and touches both crate entry points to force a rebuild. It records SHA-256 digests and runs the v2 BLAS and workspace tests, including the device-specific checks that require successful zero-scratch Lt plans. Those requirements can fail on other devices. Check the local diagnostics before comparing results.

For a subset, pass `--memory` or one or more `--trial NAME` arguments to `run.py`. The [trial definitions](study.py) determine the label, executable, replay parameters, and worker order. The runner sets `XLA_PYTHON_CLIENT_PREALLOCATE=false`, requests deterministic XLA GPU operations and clears forced synchronous launches and JIT overrides. It runs one process at a time and refuses to reuse existing outputs. A completed timing regression yields status 1 **after** the remaining panels. Inconclusive comparisons or data failures stop execution. Keep the full output directory, including regressions.

## Verify an Existing Archive

```sh
python3 -BS "$study/export.py" qmem
python3 -BS "$study/perf.py" qmem
```

These commands compare the published CSV files byte for byte with the supplied capture. Use `--write --dest /path/to/fresh/tables` on each exporter to publish a new run separately. A partial timing export needs an independent destination and one or more `--trial NAME` arguments.

The raw JSON files and binaries stay outside the repository. The archive must contain the baseline source manifest `files.txt`, the executable list `hashes.txt`, per-arm `*.sources.txt` records and the relevant `mem-*/{baseline,dedicated,lt}.json` or `lt-*.json` reports. The exporters cross-check source records and any available executables. The control worker records its own program identity. Single-process memory reports use the archive filenames and the executable manifest for attribution. Hashes allow comparison with a known capture. They do not authenticate an unknown archive.

The timing exporter reuses the control driver's option parser and `crates/bench/compare/training/control_table.py` to recompute warm sample statistics, throughput, paired signs, Holm corrections, and memory coverage. It checks the declared workload, process order, worker identities, JAX configuration, warmups, clock endpoints, and retained quality evidence. A valid adverse result is preserved. The reported weight deltas come from the live paired comparison. Only the separate memory reports retain both full weight vectors.
