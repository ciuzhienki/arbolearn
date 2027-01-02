# Which Graph Kernels Changed with the Input Layout?

Reusing the input prefix during backpropagation recovered **35.10 µs per fit on Lake** and **33.72 µs on Inventory** relative to the separate input path. The same change on Cliff saved 0.22 µs in this capture. The first two changes track one matrix kernel symbol. Cliff used a different set of matrix kernels.

The three executable labels describe the captured revisions.

- `stock` used the original online path.
- `current` read separate training inputs and used the output offset directly.
- `prefix` reused the training rows at the start of the combined input in the backward pass and kept the offset readout.

## Node Captures

Each row is one warm NVIDIA A16 capture with driver 580.178.04 and Nsight Systems 2026.5.2. Double DQN used two workers, resident data, a batch of 256, 192 hidden units, 16 updates per fit, seed 5573, target interval 5, discount 0.95 and learning rate 0.004. Eight warmup fits preceded six measured fits. The three executables share the workload and replay hashes within each task. [fits.csv](../../../../../../../crates/bench/measurements/samples.md) retains the full SHA-256 identifiers.

All durations below are **mean microseconds per fit**. NT denotes the exact symbol `ampere_sgemm_128x32_nt`. Other covers every remaining GPU kernel. Wait is the CUPTI event wait. Launch and Copy API measure host calls. DtoH measures the corresponding device-to-host transfer on the GPU.

| Task | Layout | Kernels | Total | NT | Other | Wait | Launch API | Copy API | DtoH |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| lake | stock | 305 | 1256.578 | 143.674 | 1112.904 | 966.016 | 416.892 | 10.819 | 1.163 |
| lake | current | 305 | 1291.369 | 178.191 | 1113.178 | 1032.032 | 359.601 | 9.917 | 1.195 |
| lake | prefix | 305 | 1256.268 | 143.642 | 1112.626 | 943.255 | 428.580 | 10.632 | 0.981 |
| inventory | stock | 305 | 1266.359 | 143.770 | 1122.589 | 984.837 | 364.187 | 9.463 | 1.136 |
| inventory | current | 305 | 1301.655 | 178.207 | 1123.448 | 1043.216 | 369.393 | 9.777 | 1.056 |
| inventory | prefix | 305 | 1267.937 | 143.834 | 1124.102 | 951.770 | 409.461 | 10.760 | 1.152 |
| cliff | stock | 321 | 1465.435 | 0.000 | 1465.435 | 1123.526 | 398.380 | 11.976 | 1.008 |
| cliff | current | 321 | 1466.406 | 0.000 | 1466.406 | 1152.625 | 368.764 | 10.466 | 1.845 |
| cliff | prefix | 321 | 1466.186 | 0.000 | 1466.186 | 1135.065 | 357.834 | 10.072 | 1.008 |

Lake and Inventory each launched the NT kernel 16 times per fit. Going from `stock` to `current` added 34.79 and 35.30 µs of total kernel time. NT accounted for 34.52 and 34.44 µs of those increases. With `prefix`, its time returned to within 0.07 µs of `stock` on both tasks. Cliff had no calls to this exact symbol. Kernel counts stayed fixed within every task. These samples localize a layout-sensitive cost. They cannot establish an address alignment requirement or an end-to-end speedup.

Each fit submitted one graph, waited on one event, and read 16 float32 losses in one 64-byte copy. No host-to-device transfer or CUDA allocation API was recorded in the measured fits. One context synchronization occurred per **capture**. Its duration is separate in the CSV. Event waits overlap device work. Adding them to kernel time would count the same interval twice. For these serial traces, kernel, transfer, and `memset` durations sum to `active_us`. Adding the measured GPU idle time recovers the GPU span.

The CUDA memory records have zero initial device bytes at timestamp zero. They attribute 42,075,136 device bytes to the Lake and Inventory ranges and 44,172,288 to Cliff, with zero recorded frees. Pinned memory was 8,388,608 bytes per range. These values describe what the exporter attributed to the capture, including possible setup state. They cannot establish a per-fit allocation rate or the occupancy of internal pools.

## Independent Diagnostics

[whole.json](../../../../../../../crates/bench/measurements/index.md#burn-a16-live-layouts) retains relative nanoseconds from two Lake whole-graph exports. The graph and launch tuples contain start, end, and correlation ID. Copy tuples contain start, end, copy kind, and bytes. Both exports carried eight unpaired intervals ending before time zero. The six remaining IDs matched the six measured launches in order, each followed by a 64-byte copy. The capture names identify the two layouts. The SQLite time records alone do not carry the executable or replay hashes.

| Layout | All 14 Intervals (Milliseconds) | Excluded 8 (Milliseconds) | Kept 6 (Milliseconds) | GPU Span (Milliseconds) |
| --- | ---: | ---: | ---: | ---: |
| stock | 18.288548 | 10.451162 | 7.837386 | 8.120490 |
| current | 18.775754 | 10.745821 | 8.029933 | 8.258445 |

Graph intervals include internal gaps. In this capture mode the mean host `cuGraphLaunch` durations fell to 150.960 and 118.791 µs respectively. That sensitivity to profiling mode makes launch time unsuitable as an estimate of uninstrumented overhead.

[jit.json](../../../../../../../crates/bench/measurements/samples.md) covers a separate JAX 0.12.2 compilation probe on Cliff. It used the `current` replay worker, seed 3283, batch 65, 127 hidden units, four groups of six updates, and deferred losses. The logger counted one setup event, one inference event, and two first-fit events. It saw none in five warmups, twelve repeats, or shutdown. This addresses recompilation only for that JAX configuration.

## Verification and Reproduction

Run these commands from the repository root. The verifier checks the archived CSV against integer nanosecond sums, synchronization and transfer counts, memory accounting, build settings, and paired identities. It also verifies the JAX counts and whole-graph time windows. The JSON projections preserve the required totals and symbols. The executable and replay hashes were recorded by the worker. Rechecking the archive needs neither binaries nor a GPU. Displayed means are rounded independently.

```sh
panel=crates/bench/compare/cubecl/optimizer-state/live/layouts
python3 -BS "$panel/profile.py"
python3 -BS "$panel/test_profile.py"
```

To collect another panel on CUDA, use a fresh output directory in `OUT` and a directory `BIN` containing the three named release workers. Install the optional JAX comparison environment and Nsight Systems before profiling. Use Bash and run each command serially.

```bash
set -eu
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_FLAGS=
panel=crates/bench/compare/cubecl/optimizer-state/live/layouts
mkdir -p "$OUT"
profile_layout() {
    local name=$1
    shift
    python3 -B crates/bench/compare/training/control_profile.py --method double \
        --boundary fit --operation train --inference graph --workers 2 \
        --output "$OUT/$name" "$@" > "$OUT/$name.json"
}
for task in lake inventory cliff
do
    for arm in stock current prefix
    do
        args=(--program "$BIN/$arm" --engine graph --task "$task" --seed 5573
              --steps 16 --batch 256 --hidden 192 --sync 5 --warmup 8 --repeat 6)
        profile_layout "$task-$arm" "${args[@]}"
        if [[ "$task" == lake && "$arm" != prefix ]]
        then
            profile_layout "whole-lake-$arm" "${args[@]}" --whole-graph --sample-clocks
        fi
    done
done
profile_layout jit --program "$BIN/current" --engine rolling --task cliff \
    --seed 3283 --steps 24 --group-steps 6 --batch 65 --hidden 127 --sync 5 \
    --warmup 5 --repeat 12 --defer-losses --jax --jax-powi --jax-controls \
    --jax-unroll 4 --compilations
python3 -BS "$panel/profile.py" --reports "$OUT" > "$OUT/fits.csv"
```

The `--reports` option reads the nine node reports and the separate JAX probe. Whole-graph exports remain independent. The control profiler verifies their launch correlations when negative intervals appear.
