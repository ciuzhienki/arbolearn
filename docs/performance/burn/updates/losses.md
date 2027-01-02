# Reading a Group of Losses

**The CUDA traces show 37, two, or one device-to-host copies per fit, all carrying the same 148 bytes.** The number of waits stayed the same. Two fresh process pairs per task leave the effect on training latency unresolved.

## Where the Copies Come From

The [recorded gradient](gaps.md#what-grouping-changed) overwrites one loss scalar at each update. A fit must return every loss in order. The control saved each earlier scalar in a separate allocation during the next input refresh. One CubeCL 0.11.4 read request enqueued a copy for each descriptor, then waited on one fence for the group.

Both experiments reserved a single private buffer. Each refresh wrote the preceding loss to a disjoint four-byte slot. The **separated** version read the first 36 losses from that buffer and the last loss from the graph output. The **packed** version launched one extra kernel to append the last scalar before reading the buffer. Both retained the optimizer write checks, waited for the read, and validated the losses before committing learner state. The single-update path stayed separate.

## What the Profiler Counted

Each [Nsight Systems trace](../../../../crates/bench/measurements/samples.md) (`loss-traces.csv`) covers three lake fits after 105 warmups. The table divides copy counts, bytes, and durations by three. Both times are in microseconds. GPU time sums transfer events. Host time sums the corresponding `cuMemcpyDtoHAsync_v2` calls. These intervals can overlap. The host column excludes completion waits. Neither column measures the full fit.

| Version | Executable SHA-256 Prefix | Copies | Bytes | GPU Copy Time | Host API Time | Sampled SM MHz |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Control | `81e9fe64ed43` | 37 | 148 | 60.608 | 106.519 | 615--675 |
| Separated | `20293666bc17` | 2 | 144 + 4 | 3.275 | 24.442 | 585--615 |
| Packed | `c2d1a8ab8c5e` | 1 | 148 | 1.632 | 14.901 | 645 |

All three captures recorded 111 graph launches, 1,665 kernels inside the graph, six `cuEventSynchronize` calls, no uploads, and no new device allocations at the driver. The logical loss buffers use CubeCL's pool. The control and separated traces each contained 2,909 kernels overall. Packed ran 2,912, including three `append_loss` launches totaling 8.16 µs outside the copy times. Packed saved one copy per fit relative to separated at the cost of another kernel.

Each trace came from a separate run with different sampled clocks. The lake workload fingerprint was `59244234d4b9` throughout. Profiling used the resident inference setting and timing used graph inference, so their exact replay fingerprints differ. Both measured training. The trace spans include gaps between fits. They cannot establish a latency ranking.

## Which Programs Ran?

The first attempt, `lossTrysplit`, ran the control executable on **both** sides. The identical SHA-256 digests make these six pairs an accidental A/A control. After a rebuild, the dependency list included the new loss buffer module, the executable digest changed, and the measured transfer count confirmed the separated path. Only `lossTryseparated` measures that candidate.

The [18 training pairs](../../../../crates/bench/measurements/index.md#burn-cuda-updates) used [HW5](../../../../crates/bench/measurements/hardware.md) and two logical CPUs. Each fit started a fresh learner and applied 37 Double DQN updates with 23 resident rows, 53 hidden units, seed 41, and a target copy every eight updates. The [timer](../../../../crates/burn/bench/q_control.rs) included learner initialization from a prepared snapshot, the loss read, and a final device synchronization. Setup, graph capture, scoring, and weight export ran outside the timer.

Each trial ran two isolated process pairs on each of lake, cliff, and inventory. Each worker warmed up for at least 2,100 ms and timed 37 fits. The `rust` worker ran first in pair 1 and second in pair 2. The ranges cover all six ratios per trial, dividing each worker median or nearest-rank P95 by the corresponding `peer` value. All pairs passed the 5% endpoint clock check. The trials checked numerical traces without a timing gate.

| Trial | Comparison | Order Seed | Median Ratios | P95 Ratios | Pairs with High Wait |
| --- | --- | ---: | ---: | ---: | ---: |
| `lossTrysplit` | Control / control | 90412 | 0.697 to 1.016 | 0.677 to 1.423 | 1/6 |
| `lossTrypacked` | Packed / control | 90413 | 0.698 to 1.428 | 0.678 to 1.445 | 3/6 |
| `lossTryseparated` | Separated / control | 90412 | 0.652 to 1.432 | 0.670 to 1.583 | 4/6 |

High wait means either worker spent over 30% of [thread demand waiting to run](README.md#check-the-service-and-the-clocks). That worker had the higher median and P95 in all eight affected pairs. On lake the separated median ratio swung from 0.652 to 1.432 as the higher wait moved from the reference to the candidate. The A/A control alone reached 0.697. None of these pairs were discarded.

The reported losses, Q values, greedy actions, and final online and target weights agreed. GPU residency snapshots showed 138 MiB for both sides. The experiments establish the change in transfer count. They leave open whether either layout saves time across tasks and group sizes.

The 1,332 timed fits exclude warmup, separate validation, and profiling. Those also consumed resources. The reports contain no billing records, so the transfer times cannot establish a saving in cloud costs.

## Check the Tables

The [pair exporter](../../../../crates/bench/compare/cubecl/conditions.py) reads the three timing reports in table order. Run the [trace exporter](../../../../crates/bench/compare/training/control_gaps.py) separately for each binary because it rejects mixed executables. The CSV retains device transfer totals in `dtoh_ns`. For the host column, convert `api.cuMemcpyDtoHAsync_v2.total_ms` from each profiler report to microseconds and divide by `repeat`.

```bash
python3 crates/bench/compare/cubecl/conditions.py \
    lossTrysplit.json lossTrypacked.json lossTryseparated.json > losses.csv
for capture in prof-loss{control,separated,packed}.json; do
    python3 crates/bench/compare/training/control_gaps.py \
        --gemm-symbol 'volta_sgemm_,gemmSN_' "$capture"
done | awk 'NR == 1 || !/^case,/' > loss-traces.csv
```
