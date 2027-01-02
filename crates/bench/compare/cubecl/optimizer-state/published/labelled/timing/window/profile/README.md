# CUDA Activity Within One Training Window

Deferring the checks removed three event waits and six refresh kernels per 32 updates on an A16. Both paths launched four graphs. Each uploaded 512 bytes in four transfers and downloaded 128 bytes in four transfers. Each trace shows zero driver allocation, free, or module calls. All memory usage records predate capture. Pool activity and compilation outside the range remain unmeasured.

| Case | Mode | Kernels | In Graph | Refresh | Event Waits | Milliseconds Busy | Milliseconds Idle |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ce-odd | once | 564 | 548 | 16 | 5 | 1.103 | 1.708 |
| ce-odd | window | 558 | 548 | 10 | 2 | 1.095 | 0.538 |
| mse-wide | once | 564 | 548 | 16 | 5 | 1.459 | 1.655 |
| mse-wide | window | 558 | 548 | 10 | 2 | 1.449 | 0.615 |
| soft-tiny | once | 436 | 420 | 16 | 5 | 0.605 | 1.691 |
| soft-tiny | window | 430 | 420 | 10 | 2 | 0.596 | 0.814 |

The [probe](../../probe.rs) captured interval seven once per process with Nsight Systems 2026.5.2. Busy time covers the union of kernels and copies. Idle time counts gaps inside that span. Calls to `cuCtxSetCurrent` fell from 77 to 32. Each trace includes one context wait after `cuProfilerStop`. Profiling changes scheduling. Use the [paired measurements](../README.md) for performance.

All 1,090 losses and the weights, Adam moments and held-out predictions at steps 33, 129, 1089 and 1090 matched bitwise within each pair. Clocks and validation scores agreed. The [archive](../../../../../../../../measurements/index.md#cubecl-optimizer) has uncompressed SHA-256 `ffd969f579641ccccfc04ea738ef024f9e5b132e34259b1a23e432ec06cd669f`.

## Reproduce

Run the first two lines from the repository root. For new captures first [build the release worker](../../README.md#collect-new-measurements) through the `test -x` check. Keep the same shell.

```sh
study=crates/bench/compare/cubecl/optimizer-state/published/labelled/timing/window/profile
python3 -BS "$study/audit.py" --readme
out=$(mktemp -d)
nsys --version >"$out/version"
sha256sum "$worker" | cut -d' ' -f1 >"$out/worker"
export MCTS_TEST_CUDA=1 MCTS_SEED=8015 MCTS_WINDOW_PROFILE=1
for case in ce-odd mse-wide soft-tiny
do
    for mode in once window
    do
        path="$out/$case-$mode"
        MCTS_CASE=$case MCTS_MODE=$mode MCTS_REPORT="$path.json" \
            nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx \
            --cuda-graph-trace=node --cuda-memory-usage=true \
            --capture-range=cudaProfilerApi --capture-range-end=stop \
            --export=sqlite -o "$path" "$worker" --ignored --exact \
            supervised::tests::labelled::timing::publication --test-threads=1
    done
done
python3 -BS "$study/audit.py" --raw "$out"
```
