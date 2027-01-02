# Sparse Menus with a Layout Check

**The guarded planner passed the [CPU screen](../../../../measurements/samples.md) (`decision.tsv`).** On 64 distinct states with two visits per root it saved about 15% to 16% of warm request time. When every row withheld a legal action, the sparse requests took slightly longer in both link orders. The largest median penalty was 3.09%.

All 34 [cases](../../../../measurements/samples.md) (`cases.tsv`) passed the control, warm safety, and first-call limits. The same six cases qualified as in the [earlier screen](../../../../measurements/samples.md) (`../menus/cases.tsv`). The [stronger rule](protocol.md#locked-decision) also required a gain on distinct states at two visits, so sharing identical searches alone could never pass.

## Where Time Changed

Each entry is the median of eight warm elapsed-time ratios, guarded B divided by original A. The columns reverse client link order. All six gains won in both orders on all eight panels.

| Request of 64 Rows | Visits per Root | A Linked First | B Linked First |
| --- | ---: | ---: | ---: |
| 64 distinct states | 2 | 0.847 | 0.838 |
| 64 distinct states, single precision | 2 | 0.858 | 0.854 |
| Two repeated states | 2 | 0.282 | 0.285 |
| Two repeated states | 32 | 0.072 | 0.071 |
| Same requests with 62 unreachable states | 2 | 0.859 | 0.868 |
| Last row excludes a positive weight | 2 | 0.868 | 0.867 |

For two repeated states, B can solve two roots and return 64 reports. Adding unreachable states disables that shortcut. The mixed request still packs a full prior plane. These controls preserve a smaller benefit at two visits. At 32 visits only the repeated two-state case qualified. The distinct double-precision case had ratios of 0.983 and 0.989. Single roots, noisy roots, width eight, and the larger 4,096-state table failed to qualify at either budget.

## Costs and Limits

- For the eight sparse restrictions (`z1`, `zu`, `zr`, `qu` at two budgets), all 16 order medians exceeded one. The range was 1.001 to 1.031, compared with 1.003 to 1.033 before adding the layout check. B still scans for additional legal actions and builds the mask. Five cases lost in both orders on at least six panels. None reached the registered slowdown threshold.
- The dense restriction `du` ranged from 0.998 to 1.009. Full menus that bypass the scan ranged from 0.988 to 1.015. The worst individual warm ratio was 1.232 on a full menu with repeated states at two visits. Its medians were 1.002 and 1.015.
- Every measured shape fits the new bound. This experiment measures the common path through the check. The results do not measure performance near the size limit. The public inputs repeat the earlier workload. Different windows, machine load, and binary layout preclude attributing small changes to the guard alone.

## Verification

The [worker](../menus/worker.rs) compared actions, visit counts, and every floating-point output by bits after each call. Final scalar and batch replays agreed on the complete random streams. The [reader](study.py) reproduced the [fingerprints](../../../../measurements/samples.md) (`../menus/checks.tsv`) and [logical work](../../../../measurements/samples.md) (`../menus/work.tsv`) on all 272 paired inputs. With replays, the two orders together accounted for 9,704,480 visits in A and 9,029,920 in B.

The registered loop took 13.88 seconds including the two checks. It ran serially on one logical CPU of the shared machine [HW4](../../../../measurements/hardware.md) at nice level 15. The 16 [panel processes](../../../../measurements/samples.md) (`runtime.tsv`) used 96.72% to 99.56% as much CPU time as wall time. No process was dropped. Follow the [reproduction guide](protocol.md#reproduction) for a new build or use `scripts/test/compute compact` with the archived clocks and the [measurement catalog](../../../../measurements/README.md).
