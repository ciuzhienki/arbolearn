# Reusing the Unvisited Value

On [HW4](../../../../measurements/hardware.md), sharing one exponential across unseen moves sped up all 18 double-precision Tracking comparisons. **The engineering gate failed.** A control with two builds of the original implementation exceeded the registered timing tolerance in one panel. Keep the result and its [decision](../../../../measurements/samples.md) (`decision.tsv`) with the [protocol](protocol.md).

## What Changed

At an interior decision, Tracking compares a scaled normalized weight minus the visit count. An unseen move has count zero. Its completed score and its exponential factor are common to all unseen moves. With nonnegative priors, the first unseen maximum prior wins among them, including rounded ties resolved by prior and then slot order. The [candidate](mask.patch) still adds every legal weight in slot order. A 32-bit mask keeps the visited moves and the one remaining competitor.

The branch needs double precision, standardized values, unit scale, and a table width from three through 32. It leaves the first selection, chance, and root allocation alone. The proof depends on the evaluation order of the scalar operations. In particular, it does not cover the single-precision encoding of very small weights. The [single-step test](../selection/build.md) can exercise the comparison and normalization separately.

## Evidence

The [clocks](../../../../measurements/samples.md) (`clocks.tsv`) include a fresh search and synchronous action return on resident inputs. These are medians in milliseconds at 128 visits. The last column gives the median of the paired ratios from [checks](../../../../measurements/samples.md) (`checks.tsv`). A ratio of marginal medians can differ.

| Game | Cap | Roots | Original | Candidate | Paired Ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tag | 16 | 1 | 6.191 | 5.725 | 0.924 |
| Tag | 16 | 1,024 | 21.428 | 15.439 | 0.721 |
| Stations | 16 | 1 | 18.242 | 8.244 | 0.457 |
| Stations | 16 | 1,024 | 51.414 | 33.130 | 0.644 |
| Stations | 4 | 1 | 35.776 | 15.035 | 0.421 |
| Stations | 4 | 1,024 | 91.346 | 54.710 | 0.600 |

Each of the 96 cases has 68 action calls. Excluding warmup leaves 6,144 calls in 1,536 groups. All 18 Tracking rows passed the matched sensitivity check. Each of 12 fallback checks had an upper endpoint below 1.05. The columns `edges_a` and `edges_b` count budgeted root visits per second. They omit interior traversals. The tree size is per arm, and the action transfer uses four bytes per root. Packing, construction, and the first report appear as two-panel totals in [preparation](../../../../measurements/samples.md) (`preparation.tsv`). The [digest](startup.sha256) covers the original clocks.

Before timing, both workers compared every byte of the six reported arrays for each paired search. Each timed action vector matched the corresponding report. All 36 cases common to the two processes also agreed on the three stored digests. The archive can recheck these digests, root identities, and clocks. It cannot reconstruct the full report bytes or prove that hidden tree links agree.

## Why the Gate Failed

For Stations with 64 roots, 32 visits, and cap 16, two original builds gave a median ratio of 1.020962 in panel A against a limit of 1.02. Panel B gave 1.005249. The pooled median was 1.012768 with endpoints 1.005085 and 1.022198. In A, only five groups began with the first physical library. Their median was 1.009641. The other eleven gave 1.023077. These exploratory splits do not establish causation.

The [crossover build](../crossover/build.md) reverses the roles and adds a second control using two candidate builds. Balance timing positions before attributing a speed difference to the implementation.

## Reproduction

Use the registered `compute-tracking` data and `scripts/test/compute tracking` from the repository root. This checks the measured source revision and needs no GPU. For new measurements, follow the [build instructions](build.md) and supply the two programs to [capture.py](capture.py). Keep the new records in a fresh directory.

```sh
d=crates/bench/compare/compute/parallel/tracking
python3 -BS "$d/capture.py" run "$w/ab/worker" "$w/aa/worker" "$w/records"
python3 -BS "$d/review.py" --records "$w/records" --fresh --out "$w/tables"
```
