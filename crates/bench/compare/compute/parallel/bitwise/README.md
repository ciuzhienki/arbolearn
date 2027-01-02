# Predict in Parallel and Correct Only Changed Inputs

**Sparse correction met the device latency target with the complete serial output** on [HW4](../../../../measurements/hardware.md). It gives this result for a two-state forecast of 2,048 steps with data already on the device. It does more arithmetic than the serial solver. The policy and model stay fixed. A prepared CPU solver was faster when the caller needed the result on the host.

## What Changed?

The [previous study](../blocks/README.md) found three probability errors outside tolerance on long chains. Keep that fast Newton solver as a predictor. Each of 256 lanes solves a section of eight steps. A lane has the correct input when it agrees in bits with the output of its right neighbor and that neighbor is correct. Test every boundary, propagate corrections, then reconstruct absolute values by adding common offsets in the original order.

- **Direct** finishes the remaining sections from right to left, skipping those whose inputs still agree.
- **Sparse** first repairs all mismatches in parallel for at most three rounds. Direct then finishes the remainder. Even a previously correct section can need another update.

The [proof and a 251-round example](proof.md) explain why the final pass matters. Exactness relies on matching the serial device arithmetic, including the order of additions and the signs of zeros. It says nothing about error against a solver over the real numbers.

## Four Planned Comparisons

Use the [frozen schedule](protocol.md), [commitment](commitment.sha256), and [revealed key](../../../../measurements/samples.md) (`reveal.txt`). Six new pages contain 192 distinct paths in familiar families. Each first path also supplies a single request. This gives only one single-chain input per family and price combination. The order of the two batch sizes and the price cannot be separated reliably. The six earlier [exception paths](../../../../measurements/samples.md) (`../blocks/tables/exceptions.tsv`) make a separate stress panel. The first hardware collection completed. Both corrections matched the serial device tables and boundary checks across all 18 requests. The original Newton output differed in every request. The host controls matched the serial tables as well. The retained evidence includes checksums at measurement checkpoints. It cannot certify intermediate outputs overwritten between two checks.

For the device test, keep inputs and outputs in chronological order and include both layout conversions. Divide the candidate duration by that for the complete serial GPU solver. Within each cycle use medians of five individual calls. The [ratios](../../../../measurements/samples.md) (`tables/ratios.tsv`) below summarize four cycles per page, then six pages. For Before and After, pool the cycle ratios from all six pages by whether the candidate ran before or after serial and take the median in each group. Require a ratio at most 0.75 on at least five pages and in both relative orders.

| Chains | Schedule | Median | Worst Page | Before | After | Pages at Target | Pass |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | Direct | 0.823 | 0.899 | 0.826 | 0.822 | 1/6 | No |
| 1 | Sparse | 0.434 | 0.678 | 0.434 | 0.454 | 6/6 | Yes |
| 32 | Direct | 1.447 | 1.543 | 1.448 | 1.446 | 0/6 | No |
| 32 | Sparse | 0.674 | 0.838 | 0.674 | 0.675 | 5/6 | Yes |

The 32-chain miss was page zero. On the old stress cases Sparse met the same page threshold four times and Direct never did. Those cases were selected for their previous failures. Neither panel establishes a population rate. The older approximate solver was much faster at 0.083 and 0.166 on the new inputs. It fails the byte comparison.

## Where the Time Goes

| Chains | Serial GPU | Sparse GPU | Serial with Transfers | Sparse with Transfers | Fresh Scalar CPU |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3,769 µs | 1,707 µs | 3,841 µs | 1,755 µs | 85 µs |
| 32 | 4,209 µs | 2,845 µs | 5,248 µs | 4,158 µs | 7,482 µs |

These are [individual call medians](../../../../measurements/samples.md) (`tables/times.tsv`). The denominator changes for the host comparison. With one chain the transfer ratio was 0.443 and all six pages met the same descriptive threshold. With 32 chains, Sparse including transfers took a median paired ratio of 0.772 against serial including transfers. **No page reached a 25% reduction with transfers at 32 chains.** A [prepared CPU plan](../../../../measurements/samples.md) (`tables/times.tsv`) with four chains processed together took only 1,409 µs including packing. The 95th percentile of 120 single device calls with 32 chains fell from 4,337 to 3,500 µs. The maximum increased from 6,470 to 10,106 µs.

The [work counts](../../../../measurements/samples.md) (`tables/work.tsv`) show how much serial work remains. Over the 192 new paths, 176 of 255 interior boundaries disagreed on average. Direct solved 195.28 sections again in series. Sparse repeated 343.47 sections across three parallel rounds and 71.26 in series. Every path still needed a serial correction. The maximum number of serial sections fell from 234 to 165. These counts do not isolate the source of the latency difference at 32 chains. Including prediction, the paired updates per chain were 2,048 for serial, 11,802 for Direct, and 13,558 for Sparse. Both corrections also carry out 4,096 ordered additions.

For 32 chains Sparse used 8,585,984 bytes of [native buffers](../../../../measurements/samples.md) (`tables/device.tsv`) and 16,974,592 with both layouts. Serial used 8,389,376 bytes. The host also generates one initial probability per path for scoring. Those eight bytes per chain are absent from the upload. Each Sparse block used 37,152 bytes of shared memory and each thread used 106 registers. [Samples](../../../../measurements/samples.md) (`tables/telemetry.tsv`) peaked at 122 MiB and 84% utilization. Utilization averaged 57.1% in the device windows and 52.7% across the session. The [host cost breakdown](../../../../measurements/samples.md) (`tables/host.tsv`) uses a separate instrumented run. The separate [diagnostics](../../../../measurements/samples.md) (`tables/setup.tsv`) took a median 18.3 ms for one and 151 ms for 32. Neither diagnostics nor input generation is in the solver times.

**Continue work on resident execution.** With many independent roots the serial solver can already fill the device. Test that crossover separately. For a host request, keep the prepared CPU control. There is no equal-memory result or evidence here on neural evaluation, policy strength, or end-to-end training. See the [reproduction guide](reproduce.md).
