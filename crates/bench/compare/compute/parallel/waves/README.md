# Distributing a Fixed Tree on a GPU

**Prefer a block per root for the two smaller batches and launches by depth for the largest in this prototype.** All 24 pairwise comparisons with one thread per root met the [local speed criterion](protocol.md) on [HW4](../../../../measurements/hardware.md). All three schedules returned the same actions as the CPU reference. They implement one [recursive rule](../segments/README.md). Switching from the current default to that rule would change the decisions.

## A Schedule Without Host Decisions

The integer arrays store each subtree in its own interval. Five 32-bit words and two 64-bit values cost 36 bytes per slot regardless of action width. The offset key belongs to the root and slot. The worker never asks the host for a frontier size.

[Serial](gpu.rs) scans intervals forward and backward. Waves issues one initialization, one expansion per possible edge depth, and one propagation per level including the root. The [depth bound](bounds.rs) needs only the public priors. A thread reads the current depth tag and writes children on the other plane. Parents own disjoint intervals. Distinct launch steps on one queue order those writes before the next read.

Block assigns consecutive threads within a block to one root. All threads reach each memory barrier, including inactive threads. There are no shared writes between blocks. The layout keeps roots adjacent at a given slot. Adjacent threads in one block therefore stride across a large batch. All modes add one action selection kernel and one host read. The timing loop also measures fetching targets directly.

## Resident Decision Times

These are median microseconds for the whole batch at 128 transitions per root. Compare schedules across a row. [All timings](../../../../measurements/samples.md) (`clocks.tsv`) include the smaller budget and transfer sizes. [Paired ratios](../../../../measurements/samples.md) (`paired.tsv`) use the opposite orders together before dividing. Each task has just two maps with nested root subsets. The intervals describe local timing variation under the sign assumptions in the protocol.

| Task | Roots | Serial | Waves | Block | T16 | C | Flat 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tag | 1 | 911 | 279 | 233 | 4,982 | 4,982 | 48 |
| Tag | 64 | 5,920 | 560 | 502 | 17,114 | 17,114 | 79 |
| Tag | 1,024 | 7,370 | 4,275 | 4,964 | 22,890 | 22,890 | 107 |
| Stations | 1 | 1,125 | 529 | 514 | 19,172 | 37,272 | 92 |
| Stations | 64 | 10,204 | 953 | 813 | 38,195 | 73,777 | 111 |
| Stations | 1,024 | 12,843 | 5,196 | 7,236 | 55,194 | 102,760 | 229 |

[Host measurements](../../../../measurements/samples.md) (`host.tsv`) change the recommendation. At one root, CPU K takes 7.5 to 9.4 µs on Tag and 10.8 to 15.4 µs on Stations. At 1,024 roots, solving the entire known table on one CPU takes 180 to 182 µs and 862 to 873 µs, respectively, plus 21 to 23 µs and 67 to 71 µs for lookups. The solver can reuse those results. These times exclude common table construction. A simulator that exposes only sampled transitions cannot use this shortcut.

At the largest Stations shape, Waves returns 197,060 decisions per second or 195,660 policy rows per second. The tree baseline returns 18,389 rows per second with extra visit and value columns. Training efficiency still depends on what a learner does with each target.

## Quality and Storage

Average [regret](../../../../measurements/samples.md) (`decisions.tsv`) in ticks at 1,024 roots shows why throughput is insufficient. One tick is 1/32 of a reward unit. C is the [development choice](../../../../measurements/samples.md) (`../fronts/selection.tsv`). T16 provides a separate comparison.

| Task | Budget | Direct | T16 | C | K | Flat 4 | Flat 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tag | 32 | 0.367 | 0.066 | 0.054 | 0.136 | 1.106 | 2.055 |
| Tag | 128 | 0.367 | 0.011 | 0.011 | 0.056 | 0.499 | 0.876 |
| Stations | 32 | 0.463 | 0.357 | 0.229 | 0.375 | 1.937 | 1.877 |
| Stations | 128 | 0.463 | 0.189 | 0.229 | 0.299 | 2.407 | 3.954 |

At 128 transitions K [covers](../../../../measurements/samples.md) (`shape.tsv`) an optimal action in every root of both batches. Even so, Tag loses at least four ticks to C twice. At 32 transitions on Stations, the time allowance of C can already pay for Waves at 128, but its regret still exceeds C's. The [cost table](../../../../measurements/samples.md) (`caps.tsv`) marks unattained targets with `NA`. Its tree limit only applies to methods that store trees. [Total payloads](../../../../measurements/samples.md) (`clocks.tsv`) include the separate model and working arrays for each isolated method, including Flat.

On Stations at 128 transitions and 1,024 roots, K requires 9.34 MB of named arrays against 66.81 MB for T16. The [isolated sensor runs](../../../../measurements/samples.md) (`load.tsv`) show 122 and 180 MiB of sampled device use, respectively. Waves averages 89% busy time in that window. The columns labeled `idle` are prelaunch readings. Utilization there was 57 to 100% despite 11 MiB used throughout those baseline samples. Sensor history or other activity can affect these board-wide readings. The auxiliary buffering library failed to load. The sensor still flushed each sample, with 14 to 16 settled samples per run and a maximum observed interval of 131 ms or less.

## Verification

Each run checked every integer slot and compared every propagated value and root output with the host. The largest absolute discrepancy was 2.67 × 10⁻¹⁵ or less. Only the maxima survive in the archive. The [independent replay](oracle.py) checked all 8,712 roots, including repeated prefixes. Its largest numerical difference from host K was below 1.1 × 10⁻¹⁴. The device library's CPU and CUDA decisions agreed for every method.

A separate [comparison](bridge.py) with the generic model worker found 21 T16 differences and 20 C differences in 8,192 distinct map, start, and budget combinations per method. K and both Flat methods agreed throughout. This prevents treating the two tree implementations as interchangeable. [The independent quality screen](../fronts/README.md) uses the generic worker.

From the [source export](../../../../measurements/README.md), set `d=crates/bench/compare/compute/parallel/waves` and `r=$d/records`. To reproduce the tables from attached data or run an independent replay, use the following commands.

```sh
python3 -BS "$d/review.py" --records "$r"
python3 -BS "$d/capture.py" cells |
  python3 -BS "$d/oracle.py" - "$r/paired.txt.gz" --samples 0
```

For fresh data, follow the [offline toolchain instructions](build.py). Set `w` to a new scratch directory. The two CUDA commands require a CUDA card, the matching toolkit, and `nvidia-smi`.

```sh
python3 -BS "$d/build.py" --work "$w/cpu" --program measure
python3 -BS "$d/capture.py" cells | "$w/cpu/measure" cpu >"$w/host.txt"
python3 -BS "$d/build.py" --work "$w/gpu" --program measure --cuda
python3 -BS "$d/capture.py" run "$w/gpu/measure" "$w/records"
python3 -BS "$d/review.py" --fresh --records "$w/records" --out "$w/tables"
```
