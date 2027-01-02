# Scheduling the Reverse Pass

## Question

Can a block use shared memory or a different way to solve the same local equations to shorten a complete search without changing its action? Test a CUDA device with 32 threads per warp. Fix the [recursive rule](../segments/README.md), its scale of 0.25, the integer priors, and the credit assignment. The primary outcome is elapsed time through the synchronous return of one action per root. A separate diagnostic reuses the tree and measures the reverse pass through the same return.

## Workloads

Commit the SHA-256 digests of two independent 256-bit keys before collection. For each panel and width, hash the key bytes followed by `/map/4` or `/map/32` in ASCII. Set the top byte of the map seed to `0x75` and take the low 24 bits from the digest. Require four distinct seeds. Sort cases within a panel by the digest of the key bytes, a slash, and the case name. Complete both panels before examining performance.

Use [Tag and Stations](../waves/world.md) with local forecasts. On the same Stations map also use the [frozen value network](../neural/training.md). Its predictions leave priors and transitions unchanged. Use prefixes of 1, 64, and 1,024 distinct roots from the same draw at 32 and 128 transitions per root. Count absorbing work. The two budgets and the two Stations predictors reuse the root keys. Only two independent maps represent each task.

## Methods

One block per root generates the tree. With the network, one additional kernel uses an atomic claim per requested slot and evaluates each distinct state once for this batch. The next kernel consumes the completed predictions. Every method launches one reverse pass per batch.

| Code | Reverse Pass |
| --- | --- |
| G | Use the existing global arrays and sequential child order. |
| S | Stage metadata and values in shared memory. Preserve the Newton iteration and child order. |
| W | On Stations, assign a warp to nodes with at least nine slots in their subtree, including the parent. Reductions change the order of additions. Use S for smaller subtrees. |
| A | Keep the S root. For interior nodes, use [closed forms](algebra.md) for one or two children and accumulate the weighted value at the last Newton probe for larger sets. |

The real-valued equations do not guarantee identical rounding. The [small gap example](algebra.md#three-or-more-children) shows why a small mass residual alone cannot establish value accuracy.

## Checks

Before timing, compare CPU simulations with the original CPU calculation. For each device method, clear the buffers, run a complete search, and read back its results. Then preserve that tree and its predictions, clear the outputs, run the reverse pass alone, and read back the results again. This second check performs no expansion or prediction. Require matching actions across the two runs. Record the larger discrepancy in each error field.

For each check require exact agreement on the integer tree and the claimed state set. Maximum absolute discrepancies may reach `1e-6` for network estimates and `1e-9` for propagated values, root probabilities, the root value, and the policy expectation. Bound the mass residual at every level by `1e-11`. Reject missing, infinite, or undefined entries. Check the first maximum of each device policy and the repeated action on every timed call. Count all changes against the original CPU and G even on ties. A changed choice must be possible within the recorded maximum root error.

Rebuild the integer dynamic program, root draws, credits, distinct states, and depth counts offline. For local forecasts, independently bisect the policy equation and check the CPU root value and probabilities within `1e-9`. The records store CPU posteriors and maximum device discrepancies. Offline verification uses those observations for the network and checks consistency across prefixes. It needs no weights. Report optimal hits including ties, return with optimal continuation, regret, losses of at least four ticks, and the largest harm from a change. One tick equals 1/32 of a value unit.

## Timing and Decision Rule

Use one warm pair followed by 16 measured pairs per panel. Shuffle all full and fixed-tree methods together at the start of each pair, run that order and its reverse, and retain every measured pair. Generation and inference occur only in full calls. The fixed-tree pass uses the most recent identical tree and predictions.

Before every call in the paired experiment, write an invalid sentinel to every action slot, read back the column synchronously, and verify the sentinels. Start the clock only then. Stop after the synchronous return of four action bytes per root. The times, launch counts, and transfer sizes exclude this reset, initialization, compilation, and external checks. The extra synchronization changes the interval between calls and can affect cache state and clock speeds. Random order and reversal cannot rule out drift.

Compare S/G, A/G, and A/S everywhere. Add W/G and W/S on Stations. For each pair divide the candidate's sum of forward and reverse times by the reference sum. Sort the 16 ratios separately in each panel. Require the 15th ratio strictly below 0.95 in **both** panels. Check the threshold before rounding. Report these order statistics as `ord15_a` and `ord15_b`. Panel medians, the pooled median, and pooled order statistics 7 and 26 of 32 are descriptive. A strong panel cannot compensate for a weak one.

Require every action to agree among candidate, reference, G, and CPU on both panels. The `contrast_pass` field applies both the timing and action gates to the named comparison and scope. Only a complete search measured directly against G can earn `full_vs_g_pass`. Other rows have `NA` in that field. Comparisons with S describe local changes. For example, times of 100, 120, and 110 for G, S, and W allow W/S to pass while W/G fails. A faster fixed-tree pass alone cannot qualify the full method.

There are 78 comparisons per scope. The null for each contrast is that at least one panel has probability at most one half of a ratio strictly below 0.95. Conditional on the maps, assume independent signs within each panel with a common success probability for that panel. A null panel achieves at least 15 successes with probability at most `(16 + 1) / 2^16 = 17/65536`. Requiring both panels to pass gives this same one-sided bound by an intersection-union test. No independence between panels or contrasts is needed. The family bound over all 156 comparisons is `156 × 17/65536 < 0.04047`. Dependence between successive clocks can invalidate the sign assumption. Inference is limited to these maps and this device.

At each fixed budget report median pair time divided by two. Show equal-action latency only when the method, G, and CPU agree on all roots. Device payload excludes runtime pools. S, W, and A declare `16(B+1) + 8(w+1)` bytes of shared arrays per block for budget B and width w. S and A use four fewer bytes per slot if the compiler removes the unused child list. These counts do not measure occupancy.

After all paired trials, profile every applicable full method on panel A at budget 128 with 1 and 1,024 roots. Use 22 separate processes in keyed order. Warm each once and run for at least 2.6 seconds. These uninterrupted loads check every returned action without the extra sentinel cycle and measure throughput separately. Poll the board every 100 ms. Keep all in-window samples for peak memory and omit the first second for mean utilization, power, and clock. Require at least five settled samples and a median interval of 50 to 180 ms with every interval above 1 ms. Report the prelaunch reading and largest gap. The observed peak is a lower bound. Board readings cannot isolate this process.

## Reproduction

From this directory, verify the recorded archive with Python 3.11 or later and the standard library.

```sh
python3 -BS review.py --records "$RECORDS"
```

For new timings use the original checkpoint or reproduce it with the [training commands](../neural/training.md#reproduction). Set `MODEL` to the resulting `stations.f32` file. Its digest must match the frozen checkpoint. The [build](../waves/build.py) requires cached Rust and CUDA dependencies. Running requires the GPU driver and `nvidia-smi`.

```sh
work=$(mktemp -d)
python3 -BS build.py --work "$work" --cuda --avx2
python3 -BS capture.py run "$work/worker" "$MODEL" "$work/records"
python3 -BS review.py --records "$work/records" --fresh --out "$work/tables"
```
