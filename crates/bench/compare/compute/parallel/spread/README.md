# Running Independent Trees on CUDA

## Decision

Use the same [row assignment](../../../../../device/src/kernel/rows.rs) for static table search with visits and the deep forest operations that produce labels, a value snapshot, or several action rankings. Keep the tree on the device. Independent rows run in parallel. Within one tree the search, backup, and reverse traversal order stay intact. No extra model calls, workspace, or user settings are needed.

This changes the schedule on the existing CUDA backend. It leaves CPU search, device choice, callback expansion, shallow projection, and the zero-visit path alone. It also leaves the policy, training target, and arithmetic unchanged. We measured synchronized service latency on [HW4](../../../../measurements/hardware.md). We did not measure a change in decision quality.

## What Can Run in Parallel?

A static search or evaluation owns one tree per row. A row reads shared inputs and writes its own part of each plane. No thread in these three kernels relies on a barrier, a warp reduction, or the old block number. The [launcher](../../../../../device/src/cuda.rs) always uses 32 physical threads per block. The [protocol](protocol.md) gives the distribution of work. A small batch uses more blocks so that different multiprocessors can run the independent traversals. The cost is unused lanes. When the multiprocessor count is unavailable we fill the blocks.

Let `n` be the number of rows and `s` the chosen limit on rows per block, from 1 to 32. Use `g = ceil(n / s)` blocks and `w = ceil(n / g)` rows per block. Then `w ≤ s`, `(g − 1) w < n ≤ g w`. Every row below `n` has exactly one quotient and remainder on division by `w`. The kernel skips any extra lanes and any index at or above `n`. The [shape checks](../../../../../device/src/plan/shape.rs) exclude empty launches and bound the number of rows by `2²⁸ − 1`. Even the last index, at most 31 past the last row, fits in 32 bits. Changing the number of rows does not compile another block shape.

### Error Priority

A separate regression exposed a pre-existing error. With an empty first root and a projection overflow on a later row, the value pass reported the later row as a search failure. Its numerical status was indistinguishable from a failed traversal. The [fix](control.patch) uses the same projection status as label generation. Both timed versions include it. The [mixed failure test](../../../../../device/tests/forest/ranked/mixed.rs) checks error order and subsequent reuse.

## Results

Each entry is a median over 24 randomized blocks of the geometric mean of paired elapsed time ratios across inputs. Smaller is faster. The old schedule used 64 threads. [Validation](../../../../measurements/samples.md) (`tables/validation.tsv`) selected four active rows per block as the strongest fixed alternative for each operation. The first two columns cover the same four main workloads. The last two include the pressure cases too.

| Operation | A / Old | B / Old | A / Fixed Four | B / Fixed Four |
|---|---:|---:|---:|---:|
| Play from a prepared table | 0.580 | 0.578 | 0.903 | 0.899 |
| Labels from the retained forest | 0.497 | 0.495 | 0.849 | 0.848 |
| Recompute values and read a snapshot | 0.530 | 0.530 | 0.888 | 0.886 |
| Read three rankings | 0.488 | 0.488 | 0.876 | 0.875 |
| Upload, prepare, search, and read labels | 0.573 | 0.570 | 0.893 | 0.889 |

For example, the 60 roots in [take-away](../../../../../device/examples/take_away/explain.rs) use 17,400 visits, 9,861 expansions, and 1,815,840 bytes of retained trees. The new grid has 60 blocks instead of one. In A, median play time went from 51.71 to 33.71 ms, reading labels from 7.13 to 3.64 ms, and the fresh call from 58.93 to 37.17 ms. The [case table](../../../../measurements/samples.md) (`tables/workloads.tsv`) gives latency, work, and throughput. A single deep root had play ratios of 1.011 and 1.008.

The [80 checks](../../../../measurements/samples.md) (`tables/checks.tsv`) account for 59,998,007 output words across schedules and operations, including repeated reference outputs. The [driver](driver/cross.rs) compares actual words, recreates forests, checks both players, and recovers from errors. Take-away also agrees with the CPU on actions, visits, and ranking evidence. The archive stores counts and signatures. Only a new run repeats the direct comparisons.

### Short Calls

**The original play decision failed.** All [20 tests](../../../../measurements/samples.md) (`tables/decisions.tsv`) met their Holm limits, but one step on 193 roots exceeded the 1.10 pressure limit in both panels. The upper ratios were 1.137 and 1.131. Even a duplicate of the old schedule reached 1.110 in B. A single call took about 66 µs. The observations alone cannot identify the cause.

A separately [registered follow-up](resolution/protocol.md) kept the kernels, fixed competitor, and limits. It added six short workloads, two new seeds, and switches for search and projection separately. Each half of a short block included 32 synchronized play calls or eight fresh calls. Each block still counted once. All [16 tests](../../../../measurements/samples.md) (`tables/follow.tsv`) had 24 strict wins and Holm probabilities of 9.54 × 10⁻⁷. The upper ratios on the original short play case were 0.999 and 1.002. Both duplicate controls passed. This resolved the question about typical repeated cost under the follow-up rule.

| Operation | C Main | D Main | C Short | D Short |
|---|---:|---:|---:|---:|
| Play | 0.580 | 0.579 | 0.952 | 0.959 |
| Fresh labels | 0.570 | 0.572 | 0.982 | 0.989 |
| Fresh labels with only the deep projection changed | 0.915 | 0.915 | No deep pass | No deep pass |

The last row includes uploading, preparing, and searching with the original schedule. It measures the saving in the complete call attributable to changing its final phase. The follow-up addresses a question selected after the first experiment. Blocks on the same machine may also share clock and temperature effects.

### Limits

- Short play on 4,097 roots **slowed** by 2.6% and 2.4%. Its single-call 95th percentiles went from 92.2 to 98.4 µs and from 91.0 to 92.4 µs. One block of identical deep roots in A took 2.45 times the original time. The [per-case results](../../../../measurements/samples.md) (`tables/precision.tsv`) distinguish the single-call percentiles from ratios of summed times. There is no tail latency guarantee.
- The registered pressure checks use observation 17 of 24. Meeting every test for a joint decision differs from reporting simultaneous confidence bounds for many separate effects. A [post hoc check](../../../../measurements/samples.md) (`tables/sensitivity.tsv`) uses the first order statistic with a one-sided binomial error at most 0.05 / 70. This selects observation 21. Three upper bounds exceed 1.10, for short play on 4,097 roots in C and fresh labels on 61 roots and on a single visit in D. These bounds are descriptive and leave the original decisions intact.
- [Four cold pairs](../../../../measurements/samples.md) (`tables/startup.tsv`) include compilation and initial transfers. First play took about 5.76 s previously and 5.66 s now. The ranking pass can reuse the value kernel. The separate trace found one compilation per version of each of the three kernels across three row counts. Do not apply the warm ratios to the first call.
- [Initial](../../../../measurements/samples.md) (`tables/machine.tsv`) and [follow-up](../../../../measurements/samples.md) (`tables/recheck.tsv`) samples give mean whole-device utilization of 77% to 83% during test panels. The largest sample was 224 MiB in those panels. These samples can miss peaks and include other device work. They do not measure allocations by the search alone. Different cards, concurrent kernels, and a single large tree need separate measurement.

## Verification

Follow the [reproduction steps](reproduce.md) for ordinary tests, archive review, or fresh collection. Independent readers recompute the [original contrasts](audit/recompute.py) and the [follow-up](audit/repeat.py). Run the device regression suite separately on a production build with no timing harness. Keep new tasks and cards independent of the choice of two nominal blocks per multiprocessor.
