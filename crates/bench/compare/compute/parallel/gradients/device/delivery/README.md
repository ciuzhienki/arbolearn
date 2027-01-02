# Delivering a Signed Training Step

The [resident comparison](../README.md) starts with a prepared array on the target machine. Here the [builder](feed.cu) consumes the actual ordered labels and the corresponding paid replies. The [protocol](protocol.md) distinguishes where the dense state resides and what the next request is allowed to reuse.

## What Crosses the Boundary

Each root sends two offsets, a paid count, four lengths, the sorted paid indices, and all ticket labels in order. Each number uses four bytes. One padding word at the end of the batch aligns the transfer when needed. Each paid reply adds eight bytes for an integer multiplier and a signed score. Each dense input holds two scalar fields, 362 normalized prior slots, and 362 initial logit slots in binary64. Only the legal prefix matters.

A block maps each label to its paid row. For every paid action, atomic integer operations combine the list membership bits, earliest position, and multiplicity. The block assigns a correction to the first copy of an exclusive action. All positions still contribute to the integral. A barrier separates layout construction from the [parallel reduction](../target.cu) in that same kernel. A second kernel takes a step on the logits and scalar. Cache restores the stored signed target before this step. The [CPU control](bridge.cpp) shares the layout formulas and handles independent roots on one or four threads. Its cache path reads the stored target directly.

Reuse changes the replies while keeping the same four lists. Negating each observed score and rebuilding its multiplier is a sensitivity check. A fixed, deterministic teacher on unchanged inputs could keep its original target instead. Its cache contains 2,904 bytes per root. Independent new labels need fresh tickets and the corresponding paid replies. Repeating a request measures latency at fixed inputs.

## Separate Calls

The Fresh screen [failed](../../../../../../measurements/samples.md) (`decision.tsv`) on all four new pages. The [paired ratios](../../../../../../measurements/samples.md) (`pages.tsv`) of GPU time to the faster CPU time were 1.566, 1.603, 1.495, and 0.991. Charging the new ticket lists and replies changes the engineering question. The host control now has four CPU threads, and the [earlier resident screen](../README.md) compared schedules on one GPU.

The table gives [median times](../../../../../../measurements/samples.md) (`latency.tsv`) in microseconds for 256 roots. The clocks include one final synchronization for each GPU request. Host also includes both transfers. Fresh and Reuse retain the updated student on the destination device.

| Delivery | One CPU Thread | Four CPU Threads | GPU |
|---|---:|---:|---:|
| Host | 1,200 | 370 | 820 |
| Fresh | 1,111 | 327 | 476 |
| Reuse | 1,045 | 320 | 468 |
| Cache | 563 | 205 | 84 |

[First construction](../../../../../../measurements/samples.md) (`first.tsv`) of a cached target took 658 microseconds on the GPU and 346 on four CPU threads. These times cover the signed target and storage before updating a student. They exclude device startup of 1.001 seconds, buffer setup, and obtaining the replies. Cache was faster on the GPU for every [order](../../../../../../measurements/samples.md) (`orders.tsv`) at 256 roots. At one root even Cache took 18.97 microseconds on the GPU versus 3.88 on one CPU thread. Retain a fixed label when the use case permits it. Never count reuse as a new independent draw.

In this harness the four-thread CPU used separate logical CPUs with passive waiting. The GPU launcher shared the CPU process. The GPU's sampled median SM clock was 960 MHz during the interleaved comparison and 1,860 MHz in the resident experiment. Its sampled busy fraction during this comparison was 9.68%. The measurement includes gaps for CPU controls and checks. Neither the clock nor the amount of extra work was independently controlled across those experiments.

The new lists cost 58,160 to 62,152 bytes and the changed replies 44,040 to 47,512 bytes per 256 roots. Python took 23.7 to 27.7 ms to draw the lists and 22.7 to 24.2 ms to build the input buffers. The [error checks](../../../../../../measurements/samples.md) (`errors.tsv`) covered reconstructed arrays, original replies, negated scores, and a stored label. No discrepancy exceeded 1.5 × 10⁻¹⁴. This comparison measures service after the contiguous inputs exist. It establishes no end-to-end advantage for the Python client.

## Continuous Requests

The [fixed follow-up](flow.md) sent 1,024 distinct Fresh requests of 256 roots. Each had new tickets. The dense inputs remained in place. Generating this queue and verifying the selected inputs took 10.09 seconds. It held 108,200,064 bytes of tickets and replies. Device initialization took 562 ms, followed by 20.65 ms for buffers, initial placement, and binding the calls. Holding every result until the service block ended used about 0.71 GiB of result storage on each machine.

The [full wall times](../../../../../../measurements/samples.md) (`flow.tsv`) were 1,156.79 ms on one thread, 353.80 ms on four, and 498.74 ms on the GPU. The GPU total includes 137.85 ms of clock polling. The final poll alone took 65.05 ms after the last request. The sums of individual request durations were 353.21 ms on four CPU threads and 360.31 ms on the GPU. These intervals exclude the polls themselves but still reflect any effect of the gaps on service.

The GPU clock rose from 1,095 to 1,875 MHz. The first and last quarters had median request times of 432 and 265 microseconds on the GPU versus 313 and 315 on four threads. This identifies a condition worth separating in future measurements. One ordered run with expensive monitoring cannot predict the result without polling. The original Fresh screen retains its failure.

The two CPU blocks produced identical bits. All 95,158,272 values on the GPU agreed with those results within 2.23 × 10⁻¹⁶. The [offline check](flow.py) regenerates all tickets and replies, verifies the compact record, and reevaluates the saved examples. The full output buffers were transient. The archive includes their digests and per-request maximum errors.

## Verify or Repeat

Start at the repository root. The ordinary test runs without measurement archives or GPU drivers. The archive review requires all three files from the [record inventory](records.sha256) and the original validation packets. Set `delivery` to the directory containing the three records and `validation` to the file generated by the [parent audit](../reproduce.md#check-the-measurement-archive).

```bash
p=crates/bench/compare/compute/parallel
e="$p/gradients/device/delivery"
(cd "$e" && sha256sum --strict --quiet -c sources.sha256)
python3 -BS "$e/test_delivery.py"
python3 -BS "$e/audit.py" --records "$delivery" --validation "$validation"
```

The following check builds only the CPU and simulated CUDA versions on Linux. It uses the [same simulator](../../../blocks/kernel/block_sim.cpp) as the original study and adds OpenMP. Use four available logical CPUs for the timing experiment. The launcher below uses the original affinity.

```bash
mkdir -p archives/lab
w=$(mktemp -d archives/lab/delivery.XXXXXXXX)
k="$p/blocks/kernel"
sed '/^#define ENTRY/,$d' "$k/block_sim.cpp" > "$w/host.hpp"
g++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared -Wall -Wextra -Werror \
    -Wno-unknown-pragmas -fopenmp -DPOOLED_TICKETS -I"$w" -I"$k" \
    "$e/bridge.cpp" -o "$w/feed.so"
export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE OMP_PLACES=threads
export OMP_PROC_BIND=close OMP_WAIT_POLICY=PASSIVE
nice -n 15 taskset -c 10-13 python3 -BS "$e/trial.py" --library "$w/feed.so"
```

Supplying a new records directory starts a fresh GPU experiment after the CPU checks. Use the [hardware prerequisites](../reproduce.md#repeat-on-a-gpu). Omit the validation option from both commands to run just the synthetic study.

```bash
export CUDA_CACHE_PATH="$w/jit"
mkdir "$CUDA_CACHE_PATH"
nice -n 15 taskset -c 10-13 python3 -BS "$e/trial.py" --library "$w/feed.so" \
    --validation "$validation" --records "$w/experiment"
python3 -BS "$e/audit.py" --records "$w/experiment" --validation "$validation" \
    --output "$w/tables"
```

For the continuous audit, set `flow` to the separate `flow.json` record. This command needs no compiler or device.

```bash
python3 -BS "$e/flow.py" --record "$flow"
```

A fresh continuous run needs NVML and the original four-CPU setup above. It uses the same compiled library and CUDA source. Give two new output paths.

```bash
nice -n 15 taskset -c 10-13 python3 -BS "$e/flow.py" --library "$w/feed.so" \
    --record "$w/flow.json" --output "$w/flow.tsv"
```
