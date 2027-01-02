# Captured Prediction Transfers

Reproduce the [A16 comparison](../../../../../docs/performance/burn/profiling/a16-prediction-prefix/README.md) in an isolated Rust tree. Each run uses one frozen network and one fixed CUDA graph per model in each test process. The timing begins with an owned feature vector and ends with synchronized host scores. Each call checks every returned value against the padded reference after timing. The initial vector clone, capture, warmup, serialization, and Nsight collection stay outside the latency samples.

## Offline Checks

Run these commands in Bash from the repository root with Python 3.11 or later, GNU patch, and GNU core utilities. The first command recomputes paired ratios, family intervals, and Holm tests from the published [per-process quantiles](../../../measurements/index.md#burn-a16-prediction-prefix). The second stages and checks both sets of Rust sources. Use a new path outside the checkout.

```bash
study=crates/bench/compare/cubecl/prediction-prefix
python3 -BS "$study/tables.py"
work=$(mktemp -d)
bash "$study/probe.sh" "$work/source-check"
```

All four builds use the same [source check](restore.sh) before applying study patches. It accepts the archived inputs or restores them from the matching production revision with a [checked patch](restore.patch) in the temporary copy. It also checks `_parallel.rs` because this file shares the host output validation code. An unknown revision stops the run.

[The script](probe.sh) starts with the [gradient study](../gradient-roots/README.md), including its packed root patch. The [prediction change](predict-prefix.patch) opts the MLP and the residual network into partial transfers. The [test probe](predict-probe.patch) compares them with padded transfers. A [root guard](packed-independent.patch) confines packed replay to the same model contract. The [second build](predict-four.patch) validates row strides and adds the additional read paths and balanced order. Each stage checks the hashes of all seven prediction and root sources touched here. The first attempted pilot build needed a closure argument annotated as `usize`. The pilot patch includes that compile fix. No timings come from the failed build.

## Measure Both Builds

Use an idle CUDA GPU with NVML and Nsight Systems, Rust with the locked dependencies available offline, and the CUDA 13 toolkit and libraries on the search path. The A16 had driver 580.178.04, CUDA runtime 13.5.76, cuBLAS 13.11.0.59, and cuDNN 9.29.0.40. Keep the CPU service available for the entire run. The drivers need only the Python standard library. The script leaves the build, tests, per-process timing records, clock samples, and CUDA trace exports under the selected directory.

```bash
study=crates/bench/compare/cubecl/prediction-prefix
work=$(mktemp -d)
bash "$study/probe.sh" "$work/run" --run
python3 -BS "$study/tables.py" --raw "$work/run/pilot" "$work/run/four" --write "$work/tables"
```

The first two builds run 15 pilot and 16 follow-up tests before the corresponding timing run. [The pilot](measure.py) alternates which path runs first. [The four-arm study](four.py) rotates four orders within each process. [The trace reader](inspect_prefix.py) checks every host copy by direction, size, and order against the live row count, then checks the kernel nodes between the two copies. It requires node-level CUDA traces. The drivers record missing or unstable clock coverage without discarding a latency block.

Pass both original run directories to [the exporter](tables.py) without `--write` to check all six CSV files byte for byte. A fresh experiment will have different binary and trace hashes and timing samples. The compact check uses only per-process median and P95 values. Rebuilding pooled quantiles, clock coverage, and trace evidence requires the original raw data.

## Wider Output Heads

Run the [wide output check](../../../../../docs/performance/burn/profiling/a16-prediction-prefix/wide/README.md) independently. Its [capture changes](wide-capture.patch) and [probe](wide-probe.patch) start from a copy of the production sources. This comparison omits the experimental gradient roots, their feature, and the custom CubeCL read descriptor. Both [wide.py](wide.py) and [four.py](four.py) use the same [order and clock checks](interleaved.py).

```bash
study=crates/bench/compare/cubecl/prediction-prefix
work=$(mktemp -d)
python3 -BS "$study/tables.py" --wide
bash "$study/probe.sh" --wide "$work/source-check"
bash "$study/probe.sh" --wide "$work/run" --run
python3 -BS "$study/tables.py" --wide --raw "$work/run/wide" --write "$work/tables"
```

Only the command with `--run` builds and measures the wide study. The staged Rust probe checks the three paths on a single recording per model, then times six balanced orders. Each arm reuses the production graph submission, input checks, and host synchronization. The trace reader uses CUPTI correlation IDs to connect each graph, download, and event wait to its CUDA API call. It verifies the temporal order before comparing queue times.

## Partial Downloads

The [partial download comparison](../../../../../docs/performance/burn/profiling/a16-prediction-prefix/window/README.md) adds [one patch](window.patch) to the wide sources. It keeps short uploads and a Burn transaction on all three paths. The test binary records the output row pitch and the required alignment. The trace check expects an aligned view with no extra GPU kernel. It rejects a run that needs a separate slice kernel.

```bash
study=crates/bench/compare/cubecl/prediction-prefix
work=$(mktemp -d)
python3 -BS "$study/tables.py" --window
bash "$study/probe.sh" --window "$work/source-check"
bash "$study/probe.sh" --window "$work/run" --run
python3 -BS "$study/tables.py" --window --raw "$work/run/window" --write "$work/tables"
```
