# Sparse Menus with Restricted Layout Sharing

**The final planner passed the [registered CPU screen](../../../../measurements/samples.md) (`decision.tsv`).** For 64 distinct states with two visits per root, the two link orders saved 14.8% and 17.6% of warm request time. When every row withheld a legal action in a sparse menu, both orders were slower at two visits. The largest median penalty was 3.38%.

The [34 cases](../../../../measurements/samples.md) (`cases.tsv`) passed the control, warm safety, and first-call tests. The same six cases qualified as in the [previous screen](../../../../measurements/samples.md) (`../compact/cases.tsv`). Each of these six won in both orders on all eight panels. Both screens compare a candidate with the original planner. Different binaries and measurement windows prevent isolating the cost of the extra checks.

## Gains

The entries are median warm time ratios across eight panels. Each divides the final planner's elapsed time by the original's for a request of 64 rows.

| Input | Visits per Root | Original Linked First | Final Linked First |
| --- | ---: | ---: | ---: |
| 64 distinct states | 2 | 0.852 | 0.824 |
| 64 distinct states, single precision | 2 | 0.848 | 0.844 |
| Two repeated states | 2 | 0.283 | 0.282 |
| Two repeated states | 32 | 0.068 | 0.072 |
| Same requests with 62 unreachable states | 2 | 0.859 | 0.870 |
| Only the last row excludes a positive weight | 2 | 0.877 | 0.876 |

The largest savings came from solving two roots and returning 64 reports. Adding unreachable states prevented this sharing, yet the request retained a smaller gain at two visits. At 32 visits only the repeated two-state case qualified. For distinct states the ratios at 32 visits were 0.966 and 0.993. Neither budget established a material gain for one root, noisy roots, width eight, or a table with 4,096 states.

## Costs and Scope

For sparse subsets (`z1`, `zu`, `zr`, `qu`), all eight medians at two visits exceeded one. In the distinct-state batch with a positive weight excluded, the ratios were 1.034 and 1.017. At 32 visits every sparse subset had opposite directions across orders. The dense subset `du` ranged from 0.991 to 1.016. No case met the slowdown criterion. The worst individual warm ratio was 1.183 on a full menu that bypassed the new checks. Both medians there were below one.

The timed requests contain multiple actions, use no hidden state, and have no depth cap. The [final change](../../../../measurements/scoped.patch) preserves the original exclusion list in cases where regrouping active roots could change block storage requirements. This study covers ordinary CPU requests. It cannot establish performance for those exceptional layouts, other processors, or CUDA.

## Checks and Resources

The [worker](../menus/worker.rs) checked actions, visits, and all real output fields by bits. Scalar and batch replays agreed on final random streams. The [reader](screen.py) reproduced the [fingerprints](../../../../measurements/samples.md) (`../menus/checks.tsv`) and [logical work](../../../../measurements/samples.md) (`../menus/work.tsv`) for all 272 paired inputs. Including replays, the original planner used 9,704,480 visits and the final planner used 9,029,920.

The registered loop took 13.36 seconds including the two preliminary checks. All 16 [panel processes](../../../../measurements/samples.md) (`runtime.tsv`) ran serially on one logical CPU of the shared machine [HW4](../../../../measurements/hardware.md) at nice level 15. Each used at least 99.49% as much CPU time as elapsed time. The [protocol](protocol.md#reproduction) covers rebuilding and replay. Start from the historical source tree for this study. The [production patch](../../../../measurements/legal.patch) moves two tests into a separate module and preserves the measured runtime code. Use `scripts/test/compute scoped` with the [archived measurements](../../../../measurements/README.md) for a full review.
