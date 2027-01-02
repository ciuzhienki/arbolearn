# Bounding Rival Actions in Greedy Sweeps

An existing greedy solver can spend most of its time confirming actions that already trail by more than one update can recover. The [candidate](candidate.patch) recomputes the previous winners, compares the result with a conservative ceiling on the other actions, and revisits the test after every accepted update. It reopens the entire row whenever that ceiling can still tie. The [bound](bound.md) covers stochastic weights, varying discounts, exact recovery after cancellation, and floating point rounding. The solver retains the original stopping rule and complete value vector.

**The candidate passed the [registered implementation screen](protocol.md) on one AArch64 machine.** All 1,152 paired records matched the original solver and a separate dense traversal of legal actions. Replaying on x86-64 reproduced every field except elapsed times, including all value bits, residuals, action IDs, and counts. Both machines also passed directed regressions and 4,032 small differential solves. This supports integration review for repeated greedy sweeps. The returned policy and tree search defaults stay unchanged.

## Where the Work Went

The two columns of paired medians give candidate time divided by original time. The intervals are simultaneous order-statistic bounds for the median under the protocol's independence assumption. The last column pools outcome counts across the two panels, charges one input for each scored outcome and each inspected outcome, and divides by the original scored outcome count. Inspection is cheaper than scoring and this count has no conversion to elapsed time.

| Task | Panel A | Panel B | Outcomes with Inspection |
|---|---|---|---:|
| Lake | 0.428 [0.423, 0.432] | 0.429 [0.422, 0.437] | 42.68% |
| Lake, 16 draws | 0.380 [0.374, 0.392] | 0.382 [0.374, 0.395] | 36.13% |
| Inventory | 0.062 [0.059, 0.066] | 0.062 [0.058, 0.065] | 6.06% |
| Inventory, 16 draws | 0.064 [0.061, 0.065] | 0.064 [0.062, 0.066] | 6.11% |
| Dispatch | 0.981 [0.964, 0.998] | 0.981 [0.964, 0.999] | 114.22% |
| Dispatch, 16 draws | 0.975 [0.953, 0.994] | 0.977 [0.939, 0.997] | 114.74% |

The two long cyclic tasks met the 0.90 upper bound for physical and fitted models in both panels. No paired group in those eight cells slowed down. The remaining timing intervals stayed below 1.10, and both A/A intervals included one. All four successive eight-group blocks in each main cell favored the candidate. A fixed physical lake measures repeatability on one graph. Inventory parameters, dispatch dynamics, and fitted models vary by group. Repeated runs on a single host can share timing disturbances. Cross-architecture verification concerns decisions and work counts only.

- **Dispatch** finishes after five checks. The candidate evaluated fewer scores while inspecting more total inputs. A separate original topological solver including greedy readout took about 85 to 86 microseconds per solve against 115 to 119 for the candidate and 117 to 120 for the original synchronous method. Prefer the topological schedule for this acyclic task when its convergence contract fits.
- **Short solves** with limits one and two and with zero discount keep the original scoring loop. Some block medians reversed. The worst individual ratio, 1.113 at panel B, index 4, limit one, was the only paired group at least 10% slower. The third limit admits the shortcut but visits 111.26% of the original input count including inspection.
- **Ties and offsets** explain the difference between timing and work. With two adjacent equal leaders at width 32 the candidate touched 7.34% of the original inputs. Moving those leaders to opposite ends forces every score to be computed. Complete ties and the large common offset also saved zero score calls. Faster observed clocks in those cases reflect differences in execution paths and cannot be attributed to removing scores.
- **Discount one** still allows one-update bounds. The fitted inventory probe used a fixed limit of 32 accepted updates, left a nonzero residual, and touched 21.57% of the original inputs. No infinite-horizon optimality guarantee follows.

[Timing](../../../../measurements/samples.md) (`timing.tsv`) includes median microseconds per solve for each method separately, paired ratios, totals, worst groups, order and block sensitivity, and the dispatch reference. The A/A row times the original on both sides. [Work](../../../../measurements/samples.md) (`work.tsv`) counts one logical solve per group including the final check. The A/A row shows candidate work from its separate integrity check. Input counts describe one fitted table per group and case. Several cases share the same random draws. Extra bytes are peak array payload per solve, including terminal entries, from 384 bytes on inventory to 2,448 on dispatch. The timers include that allocation, initialization, and release. They exclude fitting and model construction.

The original AArch64 collection used Linux CPU 3 for 13.672 seconds of wall time and 13.646 seconds of CPU time, plus a 0.136-second differential check. The CPU showed zero additional stolen ticks. Parallel work on the physical host is unknown. The x86-64 replay used a shared Linux machine and a single pinned CPU. No failed run was discarded.

## Reproduce

Use Python 3.11 or newer, Git, and Rust with edition 2024. The study uses the production sources listed in `source.sha256`. If the checkout has changed, run from the matching `compute-sweeps` source export. The build copies only required files and applies the candidate to a temporary tree. It builds original, candidate, and separately counted versions with the same compiler. The extra inspection and score counters run outside the timing intervals.

```sh
d=crates/bench/compare/compute/width/sweeps
python3 -BS "$d/test_sweeps.py"
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/sweeps.XXXXXXXX")
python3 -BS "$d/build.py" --source . --work "$w/worker"
cpu=$(python3 -BS -c 'import os; print(min(os.sched_getaffinity(0)))')
taskset -c "$cpu" python3 -BS "$d/review.py" --fresh "$w/worker" --out "$w/fresh.tsv.gz"
```

This fresh single-host run needs no archived observations. To reconstruct the original timing and work tables from all four restored files, run `python3 -BS "$d/review.py" --records "$d/records"`. Missing files, corrupt inputs, and changed deterministic fields fail the review. The archive contains one compressed record file and one runtime report per architecture. The release manifest supplies their locations when published.
