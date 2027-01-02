# Fresh Double DQN Fits on the A16

Sharing the online projection and reusing the input prefix cut median rolling fit time by **6.7% to 17.0%** across 12 task and shape combinations. The fixed graphs already shared the projection. On Lake and Inventory, changing where the backward pass read its inputs added about 2.7% to the median. Reusing the prefix brought both medians back to within 0.04% of the original.

Every timed fit started from the same resident weights with fresh Adam state. Only groups inside one fit carried state forward. The [continuing learner](../README.md) starts from a trained model and carries state across timed calls. Its timings and policy checks answer a different question.

## Fixed Graphs

The original `stock` graph used the first rows of the combined input during the backward pass. The `current` build used a separate copy of the same training rows and indexed the successor scores by offset. The `prefix` build restored the shared input while retaining the offset. Each candidate ran against `stock` in a separate trial. The table gives paired candidate / stock latency ratios for 16 updates with batches of 256 and 192 hidden units. Values below one favor the candidate.

| Task | Current P50 | Current P95 | Prefix P50 | Prefix P95 |
| --- | ---: | ---: | ---: | ---: |
| Lake | 1.0265 | 1.0223 | 0.9997 | 1.0011 |
| Inventory | 1.0272 | 1.0269 | 1.0003 | 1.0034 |
| Cliff | 1.0008 | 1.0001 | 1.0002 | 1.0013 |

In `graph-broad-127`, both statistics on Lake and Inventory detected slowdowns after Holm correction (p = 0.00293 each). The Inventory P95 family interval [1.0151, 1.0507] also crossed the 5% limit. In `graph-broad-140`, all six intervals included one and their upper bounds stayed below 1.011. The [kernel profiles](../profile/README.md) trace most of the extra time on Lake and Inventory to one matrix kernel. Cliff never launched that symbol. The smaller `graph-tiny-140` fits had P50 ratios of 0.9764 to 0.9780 and P95 ratios of 0.9753 to 0.9783.

## Rolling Fits

The rolling `stock` worker performed separate online passes. The `prefix` worker projected the current and successor rows together, trained on the prefix, and selected from the remaining scores. Both used the same target refresh interval and returned losses only at the end of each fit. The ranges span Lake, Inventory, and Cliff. Each row uses one seed per task. The fixed graphs above used the same tiny and broad workloads in one recording per fit.

| Trial | Seed | Batch | Hidden | Groups × Updates | Target Interval | Prefix / Stock P50 | Prefix / Stock P95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `single-140` | 5563 | 1 | 47 | 1 × 17 | 3 | 0.8873 to 0.8947 | 0.8785 to 0.9056 |
| `tiny-140` | 41 | 17 | 31 | 5 × 7 | 8 | 0.8490 to 0.8634 | 0.8506 to 0.8685 |
| `irregular-140` | 3283 | 65 | 127 | 4 × 6 | 5 | 0.8298 to 0.8452 | 0.8302 to 0.8461 |
| `broad-140` | 5573 | 256 | 192 | 2 × 8 | 5 | 0.8874 to 0.9328 | 0.8886 to 0.9380 |

All 24 family intervals ended below 0.950. The earlier `current` worker also reduced rolling time. The 36-pair `repeat-broad-129` trial gave P50 ratios of 0.8877 to 0.9312 and P95 ratios of 0.8886 to 0.9359 against `stock`. That result alone would have missed the fixed graph regression.

Earlier fits used a separate optimizer build with the [same layout variants](../README.md#controlled-changes). Joining the online passes reduced all 12 paired medians. Extracting rows with additional slices then raised all six tested medians. Combining the offset with separate training inputs (`mapped`) was slower than `joined` on broad Lake and Inventory. Reusing the input prefix (`alias`) gave P50 ratios of 0.8308 to 0.9304 against `separate`. The extra workspace (`ws`) raised all three tiny medians and [failed a longer trajectory check](../README.md#a-workspace-that-failed-the-training-check).

## JAX Comparisons

The three broad trials ending in `148` paired `prefix` with JAX 0.12.2. JAX used scan unroll four, resident controls, and the integer power schedule for Adam. The times below are pooled microseconds per completed call. Each pair of times gives Rust first and JAX second. The ratios use independent process pairs, so they can differ from the quotient of pooled times.

| Task | Operation | Pooled P50 | Pooled P95 | Paired P50 | Paired P95 |
| --- | --- | ---: | ---: | ---: | ---: |
| Lake | Fit | 1517.8 / 1612.0 | 1573.5 / 1938.0 | 0.9411 | 0.8967 |
| Inventory | Fit | 1521.3 / 1623.8 | 1565.1 / 1812.7 | 0.9381 | 0.9285 |
| Cliff | Fit | 1682.3 / 1774.4 | 1717.2 / 2007.7 | 0.9554 | 0.9317 |
| Lake | Inference | 32.0 / 270.6 | 52.8 / 329.1 | 0.1290 | 0.1309 |
| Inventory | Inference | 32.7 / 250.9 | 50.0 / 325.0 | 0.1361 | 0.1484 |
| Cliff | Inference | 31.4 / 249.0 | 47.3 / 330.1 | 0.1289 | 0.1275 |

All 12 family intervals ended below one. Pooled fit P95 ratios ranged from 0.812 to 0.863. The warm fit medians imply 2.43 to 2.70 million transitions per second for Rust and 2.31 to 2.54 million for JAX. Inference used the initial model on 11, 13, or 37 live states, respectively. During training requests, the median fraction of runnable thread time spent waiting ranged from 0.04% to 0.06% for Rust and 10.2% to 15.2% for JAX. This includes work outside the timer. The figures describe these workers and host conditions.

Setup and first use are separate. Median setup across workers ranged from 703 to 745 ms for Rust and 428 to 433 ms for JAX. Median first fit time ranged from 36.7 to 38.5 ms for Rust and 20.9 to 30.9 seconds for JAX including compilation. The steady timings exclude both.

Earlier comparisons used other binaries. The following ratios each compare a rolling fit with its own JAX worker. Only the Lake report was available for the broad `current` comparison. The archive ends with the three `148` trials. A power interruption left no recoverable results for trial `151`.

| Trial | Rust Layout | Shape | Paired P50 | Paired P95 |
| --- | --- | --- | ---: | ---: |
| `active99` | joined | tiny | 0.4950 to 0.5119 | 0.4328 to 0.4818 |
| `single121` | alias | single | 0.6774 to 0.8483 | 0.6695 to 0.8257 |
| `irregular124` | alias | irregular | 0.6397 to 0.6917 | 0.5646 to 0.6172 |
| `broad-lake-128` | current | broad | 0.8963 | 0.7996 |

## Memory and Policy Checks

[Memory samples](../../../../../../../crates/bench/measurements/samples.md) (`memory.csv`) cover both operations in one worker. Peak host RSS includes setup. GPU residency was sampled after training and inference. It cannot measure peak device allocation. For the three broad `prefix` / JAX trials the largest observed RSS in each trial ranged from 429.9 to 443.0 MiB for Rust and 1012.1 to 1048.0 MiB for JAX. The corresponding GPU readings were 98 to 104 MiB and 584 MiB.

Paired `prefix` / `stock` peak RSS ratios ranged from 0.998 to 1.011. The largest increase between worker maxima was 22.4 MiB on rolling tiny Lake. GPU residency rose by 2 MiB on rolling irregular Lake and Inventory. Reusing input storage gives no general memory saving here.

The table reports the largest absolute differences across the indicated fits. Weight checks cover the online and target networks.

| Fit Comparison | Maximum Absolute Q Gap | Loss Gap | Weight Gap | Absolute Change in Q RMSE |
| --- | ---: | ---: | ---: | ---: |
| Prefix / stock, fixed | 0 | 0 | 0 | 0 |
| Prefix / stock, rolling | 3.28 × 10⁻⁷ | 9.54 × 10⁻⁷ | 1.19 × 10⁻⁷ | 1.87 × 10⁻⁸ |
| Prefix / JAX, broad | 9.54 × 10⁻⁷ | 3.81 × 10⁻⁶ | 8.94 × 10⁻⁸ | 1.69 × 10⁻⁸ |

Across all 100 cases the mean and start return differences were zero for both operations. The original reports recorded no disagreements over greedy actions in any process pair. Repeated JAX fits in the broad `148` trials differed in Q by up to 2.38 × 10⁻⁷. The short runs used one seed per task and shape with no policy significance test. They cannot establish equivalent learning over long trajectories.

## Reading the Archive

The 36 reports cover 1,326 process pairs on an NVIDIA A16 with driver 580.178.04 and two logical CPUs. Each trial balanced which implementation ran first. Most cases used 12 pairs. The two fixed graph trials ending in `140` and the same-binary control used 18 per task. The broad rolling repeat used 36 per task. Each process trained before inference, warmed up five calls, and preconditioned the GPU for at least 220 ms before each block. A block timed 51 fresh fits or 401 inference calls. The discount was 0.95 and learning rate 0.004. All sampled clock endpoints read 1755 MHz. That check cannot detect changes inside a request.

Each side contributed 67,626 timed fits and 531,726 timed inference calls. Across both sides these calls took 199.8 seconds for training and 53.7 seconds for inference. Separate sums from the raw reports were 1,774.1 seconds for setup, 3,104.6 seconds for five warmup calls per block including first use, and 1,176.9 seconds for preconditioning. These are worker times. They exclude other costs such as process startup and cannot determine the GPU bill.

[Timings](../../../../../../../crates/bench/measurements/samples.md) (`timings.csv`) pool calls within each operation. The [statistical evidence](../../../../../../../crates/bench/measurements/samples.md) (`evidence.csv`) divides the candidate statistic by its reference within each process pair, then takes the median ratio. P95 uses the nearest rank. Each trial has a separate family of four or twelve tests. A one-sided sign test with Holm correction screens for any slowdown. A second screen uses two-sided 95% Bonferroni sign intervals for a 5% slowdown margin. A result is within the margin only if the family upper bound, pooled ratio, and every pooled ratio after deleting one pair are at most 1.05. A lower bound above 1.05 is outside. All other comparisons remain unresolved.

| Operation | Within 5% | Unresolved | Outside 5% | Same Binary | Holm Slowdowns |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fit P50 | 95 | 2 | 0 | 3 | 13 |
| Fit P95 | 90 | 7 | 0 | 3 | 13 |
| Inference P50 | 64 | 33 | 0 | 3 | 2 |
| Inference P95 | 24 | 73 | 0 | 3 | 0 |

All 36 fit comparisons for `prefix` against `stock` met the 5% margin. **Inference remains unresolved** for the median on rolling broad Lake and for 15 of 18 tails. Only the three `graph-tiny-140` inference tails met the margin. Even with the same binary on both sides in `control-broad-129`, Inventory inference had a paired median ratio of 1.004 and a pooled ratio of 0.933. Dropping one pair at a time moved that pooled ratio between 0.853 and 1.076. Such controls measure noise and cannot establish a speedup.

The [archive checker](../../../../../../../crates/bench/compare/cubecl/optimizer-state/live/layouts/controls.py) rebuilt all three tables from the original 36 JSON reports before adding the layout labels. The CSVs retain 200 timing rows, 400 statistical results, and 500 memory rows in 371,052 bytes. The originals occupied 20,363,998 bytes. The compact tables retain digest prefixes and the derived intervals. Recomputing the intervals, Holm tests, action comparisons, and deletion ranges requires the original samples. See the [reproduction instructions](../../../../../../../crates/bench/compare/cubecl/optimizer-state/live/layouts/README.md) for the worker setup.
