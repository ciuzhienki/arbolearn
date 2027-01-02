# Fewer Root Scans on a Prepared CUDA Table

**Stop this candidate.** Moving winners to the front of the shortlist reduces the predicted number of entry inspections. In all 18 active configurations, median time favored the patch in both link orders. None earned a 5% reduction under the [registered screen](protocol.md). Keep the current device path. The result does not establish that the smaller effects are zero.

## Direction and Size

The table gives the median percentage reduction from the [crossed ratios](../../../../measurements/samples.md) (`ratios.tsv`). For each matched block, E is the geometric mean of the two candidate to original time ratios. A positive number means a shorter wait for actions. The last two columns give the 27th ordered value of H across 32 blocks. H charges the more expensive order and the larger control penalty in either direction. The [speed check](../../../../measurements/samples.md) (`checks.tsv`) needs both values below 0.95 for a two-budget result. The rest of the panel and repetition checks also apply.

| Task | Cap | Roots | Reduction at 32 | Reduction at 128 | H at 32 | H at 128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tag | 16 | 1 | 2.67% | 2.12% | 0.9838 | 1.0133 |
| Tag | 16 | 64 | 1.53% | 0.73% | 1.0010 | 1.0130 |
| Tag | 16 | 1,024 | 1.32% | 0.64% | 1.1304 | 1.0072 |
| Stations | 16 | 1 | 4.69% | 1.85% | 1.1228 | 1.0032 |
| Stations | 16 | 64 | 5.73% | 1.92% | 0.9699 | 0.9875 |
| Stations | 16 | 1,024 | 5.47% | 1.68% | 1.0030 | 0.9878 |
| Stations | 4 | 1 | 0.58% | 0.31% | 1.0338 | 1.0112 |
| Stations | 4 | 64 | 0.57% | 0.31% | 1.0326 | 1.0008 |
| Stations | 4 | 1,024 | 0.61% | 0.29% | 1.0125 | 1.0002 |

For Stations with 16 candidates, 32 visits, and 64 roots, E cleared 0.95 in 30 of 32 blocks. Both orders did so together in nine. H cleared it in four. With 1,024 roots the corresponding counts were 30, 12, and six. At 128 visits the percentage gain shrank. The larger absolute time per call still allows a larger saving in milliseconds. The [inspection counts](protocol.md#hypothesis-and-baseline) cover only part of a search.

The 24 comparisons all passed the two controls and the safety check. The `controls` column counts failures. In the 64-root case above, one panel had an original control median of 1.020063, just above the 1.02 warning line. Across active [process totals](../../../../measurements/samples.md) (`process.tsv`), the candidate was faster in 132 of 144 comparisons. On Tag with one root and 32 visits, the reverse order in panel c took 11.65% longer in total, although its median block ratio was 0.9762. No active case qualified, so the count of reversals **among qualifiers** is zero. The six bypass cases cover only 64 roots.

## Identity and Cost

Within each backend the [probe](probe.rs) checked the two implementations entry by entry. Every checked report agreed in both link orders. The [cross-backend counts](../../../../measurements/samples.md) (`probe.tsv`) cover one matched transcript of 3,234 roots per precision and 408,660 entries altogether. Across CPU and CUDA there were no differences in selected actions, visits, root values, or action values. The improved policy differed in 1,957 of 47,040 double precision entries and 8,857 of 47,040 single precision entries. Its expected values differed in 92 of 6,468 and 453 of 6,468 entries respectively. These counts give no error magnitudes. Neither comparison establishes bit identity across all machines or equal internal paths.

The [clocks](../../../../measurements/samples.md) (`clocks.tsv`) charge the synchronous decision and action readback. The original in forward order processed about 534,523 decisions per second on Stations at T16 with 1,024 roots and 32 visits. Its single-root latency was 0.936 ms. For 128 visits these figures were 19,400 per second and 16.84 ms. The maximum reported per-arm tree payload was 58,122,240 bytes. Action readback used four bytes per root. The [startup ledger](../../../../measurements/samples.md) (`setup.tsv`) covers packing, table preparation, and first reports separately. It gives no cold speed verdict.

The process group took 877 seconds including both probes. Across 4,219 auxiliary [device samples](../../../../measurements/samples.md) (`sensors.tsv`), board utilization averaged 88.25% and the maximum memory reading was 390 MiB. These are whole-board readings during a mixed sequence, including initialization. They cannot attribute power or peak memory to a single arm. No network was evaluated.

## Reproduce

Use `scripts/test/compute prefix` in the matching review snapshot. The archive holds the 19 primary files under `records/paired` and the auxiliary samples in `records/gpu.csv`. The [build guide](build.md) covers ordinary tests, registered capture, and fresh replay. For device sampling use [the wrapper](sensors.py) around a fresh run.

```sh
python3 -BS "$r/sensors.py" --records "$w/replay" --run \
  python3 -BS "$r/capture.py" run "$w/build" "$w/replay"
python3 -BS "$r/review.py" --records "$w/replay" --fresh --out "$w/new-tables"
```

The [decision](../../../../measurements/samples.md) (`decision.tsv`) and [paired budgets](../../../../measurements/samples.md) (`local.tsv`) follow the protocol. The sampling summary and counts explaining the near misses are descriptive. An implementation contributor used a separate decimal implementation to recalculate the eight primary tables from raw clocks. All 838 rows agreed to the displayed precision.
