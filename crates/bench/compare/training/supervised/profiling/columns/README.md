# A16 Replay Input Checks

Packing the features and targets into two columns halved the number of direct refresh launches from 16 to eight on all three tasks. Each run still launched four graphs for 32 updates. Binding the inputs to a single graph reduced the refresh count to two. That comparison also changed the number of updates in each graph and the number of loss transfers.

The [protocol](../../controls/columns/protocol.md) separates these questions. Use the [paired Burn runs](../../controls/columns/) to estimate the effect of layout and [each layout's JAX panel](../../archive/columns/) to compare frameworks. Each observed row comes from a single Nsight Systems capture of sequence replay. The profiler can change both host delays and device scheduling.

## Expected Launches

All three layouts run one prefix update and then 32 updates under the [same capture boundary](../README.md#capture-boundary). The [two-layer network](../../../../../../burn/bench/supervised.rs) has four parameter tensors and eight Adam moment tensors. The [refresh list](../../../../../../burn/src/_capture/groups.rs) includes these 12 tensors and one schedule. Each group after the first also saves the previous loss vector. A [refresh kernel](../../../../../../burn/src/_cube/refresh.rs) copies at most eight tensors.

| Layout | Example Tensors per Group | First / Later Tensor Counts | Refreshes per Graph | Graph Launches | Total Refreshes |
| --- | ---: | ---: | ---: | ---: | ---: |
| plain8 | 16 | 29 / 30 | 4 | 4 | 16 |
| columns8 | 2 | 15 / 16 | 2 | 4 | 8 |
| bound32 | 0 | 13 / - | 2 | 1 | 2 |

The [packed path](../../../../../../burn/src/supervised/replay.rs) stores eight feature matrices in one column and eight target matrices in another. Each step reads views of those two allocations. The 32-update [single group](../../../../../../burn/src/_capture/groups/sequence.rs) binds its immutable examples outside the range. It still restores the schedule, model, and moments. Both width-eight runs refresh the input data for each group. Padding and the different amounts of work per kernel prevent a direct conversion of launch counts to speedups.

## Observed Launches

All nine sequences matched the expected counts. The cases cover hard classification with 17 rows per batch (`ce-odd`), regression with 128 rows (`mse-wide`), and soft classification with one row (`soft-tiny`). The table separates kernels inside the graph from refresh kernels that the host launched directly. The last column lists the direct counts in replay order. Transfers from device to host (D2H) returned 32 losses in 128 bytes on every run.

| Case | Layout | Graphs | Refreshes | Graph Kernels | D2H Calls | Wait APIs | Refreshes per Graph |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ce-odd | plain8 | 4 | 16 | 548 | 4 | 3 | 4 + 4 + 4 + 4 |
| ce-odd | columns8 | 4 | 8 | 548 | 4 | 3 | 2 + 2 + 2 + 2 |
| ce-odd | bound32 | 1 | 2 | 545 | 1 | 3 | 2 |
| mse-wide | plain8 | 4 | 16 | 548 | 4 | 3 | 4 + 4 + 4 + 4 |
| mse-wide | columns8 | 4 | 8 | 548 | 4 | 3 | 2 + 2 + 2 + 2 |
| mse-wide | bound32 | 1 | 2 | 545 | 1 | 3 | 2 |
| soft-tiny | plain8 | 4 | 16 | 420 | 4 | 3 | 4 + 4 + 4 + 4 |
| soft-tiny | columns8 | 4 | 8 | 420 | 4 | 3 | 2 + 2 + 2 + 2 |
| soft-tiny | bound32 | 1 | 2 | 417 | 1 | 3 | 2 |

All nine runs recorded two event waits and one context wait. A context wait can occur after the profiler stop call. The warmed ranges showed no CUDA allocation calls, module loads, host callbacks, or graph setup. These traces cannot rule out reuse of pooled buffers or compilation on the host. The ranges exclude initial packing, graph capture, and warmup.

The two layouts with four graphs had equal counts of graph kernels. On both classification tasks the recorded symbol changed for 32 categorical kernels, so equal counts alone cannot establish identical instructions. The single graph executed three fewer kernels on every task. The symbol `full_kernel_c_f32_n_4_ef549057` appeared once there and four times with either shorter graph.

## Kernel Time

All three time columns use microseconds. Refresh Time and Graph Kernel Time sum individual kernel durations. Gap Time sums intervals with no observed kernel or transfer between the first and last GPU activities. Device MiB gives the peak number of bytes in the driver's device memory records divided by 1,048,576. It cannot identify which buffers the model still needs.

| Case | Layout | Refresh Time | Graph Kernel Time | Gap Time | Device MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| ce-odd | plain8 | 27.230 | 1076.055 | 485.499 | 44.126 |
| ce-odd | columns8 | 12.192 | 1075.380 | 308.414 | 44.126 |
| ce-odd | bound32 | 3.360 | 1087.061 | 740.057 | 44.126 |
| mse-wide | plain8 | 32.640 | 1419.443 | 443.034 | 44.126 |
| mse-wide | columns8 | 20.544 | 1421.171 | 312.060 | 44.126 |
| mse-wide | bound32 | 3.327 | 1431.986 | 734.778 | 44.126 |
| soft-tiny | plain8 | 24.544 | 576.859 | 958.646 | 44.126 |
| soft-tiny | columns8 | 11.423 | 575.355 | 672.442 | 44.126 |
| soft-tiny | bound32 | 3.712 | 585.403 | 693.978 | 44.126 |

In these captures, refresh time with `columns8` was lower than with `plain8` by 15.038 µs in hard classification, 12.096 µs in regression, and 13.121 µs in soft classification. Graph kernel time changed by less than 2 µs in each case. The single graph spent the least time on refreshes but had larger gaps than `columns8` on every task. A gap can include delays outside the model. These single traces cannot establish an effect on total latency.

## Numerical Checks

The [short checks](../review.py) passed for eager Burn, gradient replay, and sequence replay against the JAX scan in all nine captures. Across 33 losses including the prefix, the final parameters, and the scores on 512 held-out rows, the largest absolute differences were 2.63 × 10⁻⁶ or less for loss, 4.77 × 10⁻⁷ or less for parameters, and 5.73 × 10⁻⁶ or less for scores. No predicted class changed. The separate timing panels also check training through 129 updates.

## Collect

Use the same release executable built with `--no-default-features --features profile-rolling,cube-blas` for all nine runs. Set `worker` to the executable named `supervised` and `out` to a fresh directory. From the repository root on an A16 host with Nsight Systems, run the following commands.

```sh
d=crates/bench/compare/training/supervised
py=crates/bench/compare/.venv/bin/python3
mkdir "$out"
nsys --version > "$out/nsys.txt"
sha256sum "$worker" "$d"/*.py > "$out/workers"
for case in ce-odd mse-wide soft-tiny
do
    mkdir "$out/$case"
    for layout in plain8 columns8 bound32
    do
        set -- --width 8
        if [ "$layout" = columns8 ]
        then
            set -- --width 8 --columns
        elif [ "$layout" = bound32 ]
        then
            set -- --width 32
        fi
        dest="$out/$case/$layout"
        status=0
        "$py" -B "$d/capture.py" "$worker" "${case%-*}" "${case#*-}" \
            "$dest" --seed 41 "$@" || status=$?
        printf '%s\n' "$status" > "$dest.exit"
    done
done
```

Only the sequence process changes its command to `--rolling-columns 8` for `columns8`. The [controller](../../capture.py) checks the layout in the worker response. The eager export still supplies the JAX fixture. Each directory contains `profile.json` and a log, SQLite export, and Nsight report for each of eager, gradient, sequence, and JAX. Preserve nonzero exit codes and partial outputs. A failed numerical comparison returns 1 after writing the JSON.

## Audit

The captures used driver 580.178.04, JAX 0.12.2, and Nsight Systems 2026.5.2.448-265239295993v0. The worker hashes match the Burn and JAX timing runs. For each task the fixture hash also matches the JAX panel at seed 41. The paired Burn runs used separate seeds.

The [archive](../../../../../measurements/index.md#supervised-profiling) contains a manifest and the nine original JSON summaries. The manifest records the profiler version, worker hashes, exit codes, hashes of the summaries and SQLite exports, and kernel order within each sequence. For each graph it retains the preceding refresh symbols and durations, the counts of kernel executions and distinct nodes, and the sum of the kernel durations. The SHA-256 digest of the uncompressed archive is `b191ff4592277d6806910e45f0d05183bfb247dae813c8882813a6d8bacd651c`.

To replay the tables with the Python standard library, run the following commands from the repository root.

```sh
d=crates/bench/compare/training/supervised
python3 -BS "$d/profiling/columns/verify.py" --readme
```

The [reader](verify.py) checks the shared execution settings, fixtures, numerical results, and counts. It compares the saved refresh durations by symbol and the total graph work with the activity summary. Repeating the original event queries requires the private `sequence.sqlite` files. Keep the raw captures private because profiler metadata can contain local paths.

To check a new collection, keep the JSON summaries, exit codes, profiler version, worker hashes, and sequence databases in their original directory structure. The first command prints the full symbols and checks event order when the databases are present. The second requires all nine successful captures and databases before writing a new archive.

```sh
python3 -BS "$d/profiling/columns/verify.py" "$out" --symbols
python3 -BS "$d/profiling/columns/verify.py" "$out" --create --directory "$out/checked"
```
