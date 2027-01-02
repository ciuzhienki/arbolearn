# Sparse Menus in the CPU Planner

**Advance the patch to independent confirmation.** The [registered screen](protocol.md) passed its control, safety, and paired first-call gates in all 34 cases. Six cases met the speed criterion. At 32 visits, only the repeated two-state batch qualified. All eight true subset cases had slower warm medians in both orders. The [candidate](menu.patch) stays separate from the production tree.

The change detects a complete sparse observation after checking legality and uniqueness. It removes a redundant exclusion list. A genuine restriction, even the omission of a legal action with weight zero, still requires that list. The distinction can determine whether the existing planner shares searches across requests.

## Results and Scope

The [case table](../../../../measurements/samples.md) (`cases.tsv`) reports both orders. Each number below is the median of eight ratios of warm elapsed time, candidate divided by original. Lower is faster. Each batch contains 64 requests. Every qualifying case won in both orders on all eight panels.

| Case | Visits | First Link Order | Reverse Order | Solved Roots in A | Solved Roots in B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Two repeated states, full sparse menu | 2 | 0.279 | 0.281 | 64 | 2 |
| Two repeated states, full sparse menu | 32 | 0.075 | 0.072 | 64 | 2 |
| Same requests with 62 unreachable states | 2 | 0.851 | 0.862 | 64 | 64 |
| Last request excludes a positive weight | 2 | 0.869 | 0.875 | 64 | 64 |
| 64 distinct states in double precision | 2 | 0.843 | 0.840 | 64 | 64 |
| 64 distinct states in single precision | 2 | 0.840 | 0.840 | 64 | 64 |

The [work table](../../../../measurements/samples.md) (`work.tsv`) derives counts from the source conditions. In the repeated case B still returns 64 reports. It solves two deterministic roots and gathers those results in caller order. This accounts for the entire change in logical visits. Padding the table preserves all outputs and removes that shortcut. In the last-row restriction case B skips 63 exclusion vectors and prepares three starts, but the full batch still needs the prior plane. These effects can coexist and the experiment does not isolate their individual time costs.

For distinct states at two visits, B scans 2,048 slots, avoids 64 exclusion vectors and 1,536 excluded indices, and omits 2,048 prior entries from packing. It can cache the first 64 rankings. The same requests on a 4,096-state table disable the index and produced ratios of 0.905 and 0.913. These narrowly missed the 0.90 cutoff. At 32 visits the distinct-state ratios were 0.987 and 0.982 on the smaller table and 1.007 and 0.990 on the larger one. Neither size demonstrated a material gain at this budget. A single root, noisy roots, and width eight also failed to qualify.

## Costs and Adverse Cases

- The strict subset still pays for the new scan. Its sixteen warm median ratios ranged from 1.003 to 1.033. Omitting the zero in the two-state batch cost more in both orders on all eight panels at two visits. Median ratios were 1.008 and 1.012. Neither reached the slowdown threshold. The full-width bypass controls had medians from 0.995 to 1.016.
- The [worst warm process](../../../../measurements/samples.md) (`timings.tsv`) omitted the zero from each of 64 distinct rows at 32 visits. The ratio was 1.193 on panel `g` in the first order and 0.921 in the reverse order. Both medians for that case exceeded one. No clock was removed.
- First use shows a position effect in the [archived clocks](startup.sha256). On the same panel, the two-visit full-width single root had a first-call ratio of 0.285 in the first order and 3.782 in the reverse order. The gate uses paired products. This controls a common multiplicative position effect. A fixed extra cost on the first call can still hide a regression. First use includes a new planner's initial search and any ranking index cost. Table and planner construction precede the clocks.
- The [recorded processes](../../../../measurements/samples.md) (`runtime.tsv`) used one logical CPU on the shared machine [HW4](../../../../measurements/hardware.md) at nice level 15. The 16 panel processes used between 99.47% and 99.56% as much CPU time as elapsed time. The full loop took 17.53 seconds including both preliminary checks. Each library had 25,888 timed calls. Summing those clocks, including controls, first use, and transitions, gives 7.070 seconds for A and 6.547 for B. This weights cases by the test schedule. Deployment frequencies can differ.

## Evidence and Next Step

Each timed call matched the reference decision and every output field in memory. Final replays checked both scalar and batch calls and compared the full random states. The [cross-process fingerprints](../../../../measurements/samples.md) (`checks.tsv`) agreed on 272 paired inputs. The [total visit counts](../../../../measurements/samples.md) (`decision.tsv`) include these extra panel replays. Separate preliminary checks covered invalid menus, chance successors, adjacent weights, alternate targets, forced moves, and all-zero priors.

Both programs use the same two optimized libraries in opposite positions. This design leaves physical crate names and machine-code layout tied to the two implementations. Small changes can reflect those effects. The screen provides descriptive evidence on one CPU and these tables. A confirmation should change processors and reverse the physical identities, keep genuine subsets, and include observed request frequencies before estimating an application benefit.

Run `scripts/test/compute menus` for the archive review. The [frozen guide](prepare.md) records the original build and first review. Its direct reader expected a table of individual clocks. The current command rebuilds that table in temporary storage, verifies the original digest, and compares the summaries. A new timing run verifies the registered non-timing fingerprints separately.
