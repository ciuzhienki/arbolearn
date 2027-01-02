# Reusing Serial Search Buffers on a CPU

**Keep the existing plan.** Two implementations cut requested storage for serial search. Each also missed the latency target set before measurement. The second version's losses of 0.6% to 0.8% are small in practice. Reordering code to tune such differences on one CPU would have little value.

A worker can retain every root and reuse descendant slots after it emits each report. Eight roots with 32 visits need 40 slots instead of 264. Across seven eligible workloads the main arrays requested **78.55% to 83.43% fewer bytes** summed over all blocks. The largest block of `parallel` went from 26,752 to 5,280 bytes. These are logical lengths, excluding allocator rounding. Interpreter and worker state dominate RSS. Median process peaks fell by 0.045 to 0.150 MiB, with comparable changes even in controls that kept the original capacity. No process memory saving is established.

## Paired Results

Each implementation ran against a separate build of the same control source. Ratios below one favor reuse. Parentheses give 95% simultaneous intervals for the median ratio. Complete P50 and P95 results are in [results.csv](../../../../../crates/bench/measurements/samples.md).

| Integration | Adjusted P50 Wins | Adjusted P50 Loss | Ratio and Interval | Holm Probability |
| --- | ---: | --- | ---: | ---: |
| Execution driver | 5 | `single-tree` | 1.0368 (1.0141--1.0649) | .01968 |
| CPU plan | 3 | `tracking-multi` | 1.0078 (1.0046--1.0126) | .00246 |
| CPU plan | same run | `puct-multi` | 1.0058 (1.0010--1.0104) | .01837 |

Neither build had an adjusted P95 loss. Both had to improve P50 at two or more action widths and on affine and finite models, with no adjusted P50 or P95 losses on any workload.

* **Driver.** The single-tree control cannot reuse storage. A follow-up with two byte-identical copies of each build measured a 2.54% slowdown in the paired means, with all 16 groups slower. Neither comparison between copies of one build showed a significant change.
* **Plan.** Two copies of a third binary selected a layout once before warmup. All 324 markers matched the requested mode. Of 252 eligible initial plans, 126 reused storage. Enabling reuse improved six P50s with no adjusted loss. The two production losses became gains of 0.52% and 1.54% in that comparison. Both disabled mode and the production candidate slowed relative to the control there. Different code placement, planner changes, and diagnostic overhead remain confounded. Correcting all 54 plan tests jointly still found the `tracking-multi` loss.

A practical follow-up would measure achievable batch size and allocator pressure under a real memory limit. Revisit the design if reducing concurrent storage increases capacity. These timings establish no JAX parity. A separate seed on the driver build still yielded a 1.293 median ratio to JAX for `parallel`. No JAX timing was transferred to the plan build.

## Recheck

Both studies used one logical CPU on separate [HW2](../../../../../crates/bench/measurements/hardware.md) instances, Rust 1.100.1 release, Python 3.13.13 and NumPy 2.5.5. Each installation passed 210 configurations with 11,004 input rows, 1,732 identical output arrays and 14 matching error cases. The panel included six affine workloads, a finite grid, a single root, and a retained forest. Seed 20261227 and workload digests matched across studies.

Each primary experiment used 18 fresh groups per workload, a first call, five warmups and four balanced blocks of 21 calls. The driver follow-up used 16 groups and 101 calls per block. For each P50 or nearest-rank P95 take the median of four paired ratios, then the median across groups. The two-sided sign tests have Holm families of 18 per production comparison, 16 for duplicate controls, and 36 for the plan diagnostics. Group results can share host effects.

Run the following from the repository root.

```sh
archive=docs/performance/regression/cpu-search/serial
PYTHONPATH=crates/device/bench:crates/bench/compare/cpu/search python3 -BS "$archive/replay.py"
```

The script verifies the input hashes and uses the repository's restart comparison to regenerate 88 tests and [resources.csv](../../../../../crates/bench/measurements/samples.md). The latter reports total visits divided by total timed seconds and median peak RSS. [blocks.csv.gz](../../../../../crates/bench/measurements/index.md#regression-cpu-search) contains four paired block quantiles per metric and worker plus totals from 133,360 calls. [capacity.csv](../../../../../crates/bench/measurements/samples.md) separates the largest block from summed lengths. [manifest.json](../../../../../crates/bench/measurements/samples.md) records source, patch, workload, binary, and raw evidence hashes. The archive supports statistical replay from the recorded blocks. It omits the experimental builds and individual call traces.
