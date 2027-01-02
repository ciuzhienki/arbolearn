# Extending an Existing Search

**On one core, Fixed Stop preserved the selected fixed extension's decisions and saved 20% or 31% of total decision time on this contract model.** Each policy reused its risk table across 2,112 pools. These savings do not establish a benefit when building a table for just one pool. Allocating extra visits by expected gain improved mean return over both the deployed search and the fixed extension. It failed the risk requirement against the fixed extension at both budgets. The evidence supports skipping work that cannot change a decision in this model. It gives no setting where an adaptive allocation meets every requirement for replacement.

## The Decision

The deployed search (W2) pays for eight initial predictions and 32 recurrent rows. It searches two offers per menu on eight independent menus of 32 offers. Each offer has two forecasts with two or eight observations apiece. Search reveals 16 additional observations per paid offer. W2 limits the probability of any serious loss against the seeded forecast choice (Zero) to 5% under its model. Keep returns W2 unchanged.

The [registered experiment](protocol.md) adds 16 or 32 recurrent rows to W2. Each additional pair costs four rows on the same graph, reusing the initial prediction and earlier results. Only new offers strictly beating both previously paid scores can trigger a change. A second joint 5% limit protects the actual W2 choices, including choices kept after an earlier rejection. The two limits together give no 5% guarantee relative to Zero. No policy sees true rates or unpaid outcomes.

[Development](../../../../measurements/samples.md) (`selected.tsv`) compared five fixed allocations at 16 rows and fifteen at 32 on 192 new pools. Another 192 pools chose between the two finalists per budget. The validation margins were only 0.0135 and 0.0108 per menu. Both winners matched Spread, adding one pair to each of the first four or all eight menus. Count assigns these extensions to the least observed menus first. Room ranks the largest possible improvements. Gain ranks posterior expected improvements, assuming each menu could use the entire risk allowance. Only the final decision accounts for competition across menus.

Two independent blind panels of 2,112 pools each share draws across all methods and budgets. Stable execution uses the original success rates. Under drift, each rate independently changes to a new uniform draw with probability 1/32 after planning. Both evaluations score the same choices. Under this replacement process, mean differences shrink by a factor of 31/32 in expectation. The effect on severe losses can be larger.

## Return and Risk

The [46 tests](../../../../measurements/samples.md) (`tests.tsv`) use a one-sided Bonferroni tail of 0.05/46 and require the expected direction on both panels. All 20 mean claims passed, four of 16 risk claims passed, and seven of ten timing claims passed. The table shows extra return per menu for Gain over each alternative. The approximate lower bound uses the minimum among the three adjusted bounds against Fixed, Spread, and Count. At 16 rows Fixed and Spread coincide. At 32 rows all three coincide. These tests therefore cover two distinct controls at 16 rows and one at 32.

| Extra Rows | Execution | Over W2 | Over Fixed | Over Count | Lower Bound | Over Room |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 16 | Stable | 0.18287 | 0.10606 | 0.06200 | 0.05646 | 0.02349 |
| 32 | Stable | 0.20044 | 0.05204 | 0.05204 | 0.04683 | 0.00573 |
| 16 | Drift | 0.17685 | 0.10357 | 0.06143 | 0.05415 | 0.02225 |
| 32 | Drift | 0.19334 | 0.05143 | 0.05143 | 0.04450 | 0.00540 |

Stable [mean return](../../../../measurements/samples.md) (`quality.tsv`) rose from 7.9618 for Zero to 8.2276 for W2. At 32 extra rows Fixed reached 8.3760 and Gain reached 8.4280. Gain found the optimum on 14,544 of 33,792 menus against 13,747 for Fixed. Its mean regret was 0.3003 against 0.3524. Only 339 pools differed between Gain and Room at 32 rows. Under stable execution 268 favored Gain and 71 favored Room. Omitting the largest improvement left a mean advantage of 0.00560.

A serious loss means an expected return decrease strictly exceeding 0.5 on any menu. The [paired results](../../../../measurements/samples.md) (`paired.tsv`) count a pool once even when another menu improves by more. The table shows affected pools for Gain over pools where at least one action differs from that reference. The exact binomial upper bounds for all 4,224 pools and for changed pools must both be below 5%. Each panel's observed rates must also be below 5%. The risk rows in `tests.tsv` give the larger of the two bounds. Zero is a descriptive comparison.

| Extra Rows | Execution | Reference | Affected / Changed | Upper for All | Upper for Changed |
| ---: | --- | --- | ---: | ---: | ---: |
| 16 | Stable | W2 | 87 / 3,235 | 2.82% | 3.68% |
| 32 | Stable | W2 | 96 / 3,291 | 3.07% | 3.93% |
| 16 | Stable | Fixed | 149 / 2,338 | 4.48% | 8.07% |
| 32 | Stable | Fixed | 141 / 1,453 | 4.27% | 12.30% |
| 16 | Stable | Zero | 172 / 4,111 | 5.09% | 5.23% |
| 32 | Stable | Zero | 182 / 4,114 | 5.35% | 5.49% |
| 16 | Drift | W2 | 189 / 3,235 | 5.53% | 7.21% |
| 32 | Drift | W2 | 215 / 3,291 | 6.21% | 7.96% |
| 16 | Drift | Fixed | 205 / 2,338 | 5.95% | 10.70% |
| 32 | Drift | Fixed | 184 / 1,453 | 5.40% | 15.54% |
| 16 | Drift | Zero | 369 / 4,111 | 10.14% | 10.42% |
| 32 | Drift | Zero | 391 / 4,114 | 10.70% | 10.98% |

Room also passed against W2 only under stable execution. Against Fixed it lost severely on 408 of 2,349 changed pools at 16 rows and 237 of 1,568 at 32. For Gain the number of severe losses against Fixed fell slightly at 32 rows. The denominator shrank faster, raising the observed conditional rate from 6.37% to 9.70%.

Fixed and Fixed Stop have the same risk. These descriptive comparisons use the same tail probability as the registered tests. The fixed extension also failed the conditional requirement against W2 under drift. Under stable execution with 32 extra rows its conditional upper bound against Zero exceeded 5%.

| Extra Rows | Execution | Reference | Affected / Changed | Upper for All | Upper for Changed |
| ---: | --- | --- | ---: | ---: | ---: |
| 16 | Stable | W2 | 44 / 1,768 | 1.61% | 3.84% |
| 32 | Stable | W2 | 80 / 2,803 | 2.63% | 3.95% |
| 16 | Stable | Zero | 144 / 3,906 | 4.35% | 4.70% |
| 32 | Stable | Zero | 168 / 4,049 | 4.98% | 5.20% |
| 16 | Drift | W2 | 98 / 1,768 | 3.12% | 7.41% |
| 32 | Drift | W2 | 175 / 2,803 | 5.17% | 7.77% |
| 16 | Drift | Zero | 302 / 3,906 | 8.44% | 9.13% |
| 32 | Drift | Zero | 362 / 4,049 | 9.97% | 10.40% |

### How the Reference Changes the Result

The guard protects W2. It places no limit on losing an improvement that Fixed alone would accept. Failure against Fixed therefore matters for replacing that policy and can coexist with successful protection of W2.

In blind panel A, pool 1,494, menu 3, both extensions proposed offer 1 at both budgets. Fixed accepted it. Gain spent its joint allowance on other menus and retained W2's offer 7. Their stable values were 8.834 and 5.500. This was the largest stable loss against Fixed at either budget. It cost nothing against W2. The largest loss with drift at 32 rows occurred in panel B on menu 5 of pool 21. Gain chose offer 13 and Fixed chose offer 12. Drift cut the former from 7.799 to 0.024 and left the latter at 8.407. All indices start at zero.

A post hoc count separates losses by menu. At 16 rows there were 153 serious menu losses across 149 pools. Gain skipped 42 of these menus. On 44 others Gain proposed the same offer that Fixed accepted and stayed with W2. On 67 it changed the W2 action. At 32 rows the corresponding counts were zero, 85, and 60 for 145 serious menu losses across 141 pools. Thus even covering the relevant menu and finding the same offer can leave the two policies with very different outcomes.

## When Further Search Cannot Help

If the next forecast has k hits, even a perfect payment scores at most k + 16. Later offers have no higher ceiling. When the ceiling only ties a rejected W2 challenger, the strict improvement rule still bars the entire suffix. If the risk at that ceiling still exceeds the individual limit, monotonicity excludes every lower score. Any subset containing an individually infeasible proposal fails the joint limit. [Fixed Stop](schedule.rs) therefore skips each such suffix without reallocating it. Stop follows Gain until every remaining pair is infeasible. Neither shortcut assumes that every individually feasible proposal can pass together with the others.

Both shortcuts preserved every accepted mask and final action in every blind pool. The [mean times](../../../../measurements/samples.md) (`costs.tsv`) in microseconds per pool include forecast fitting, search, fitting paid offers, protection, scheduling, and release. The shared risk table costs each policy 0.377 microseconds per pool when amortized over one panel, covering both guards. Gain and Stop pay another 0.018 for the predictive table. This measurement assumes table reuse.

| Extra Rows | Keep | Fixed | Fixed Stop | Room | Gain | Stop |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 29.61 | 40.46 | 32.43 | 40.67 | 40.99 | 38.44 |
| 32 | 29.61 | 51.14 | 35.18 | 51.52 | 51.65 | 42.46 |

Fixed Stop skipped 51,396 of 67,584 additional rows and 102,600 of 135,168. It needed no extension on 1,422 and 466 pools respectively. Stop skipped 15,284 and 58,008 additional rows and saved 6.23% and 17.80% of total time against Gain. Even after stopping, the posterior calculation missed the 2% margin against Fixed Stop at both budgets.

The [timing tests](../../../../measurements/samples.md) (`timing.tsv`) use 132 blocks of 16 pools per panel, Bartlett weights through lag four, and an approximate Student cutoff with 131 degrees of freedom. The corrected lower bounds on time saved by Fixed Stop were 7.83 and 15.70 microseconds per pool. Room cleared the 2% allowance over Fixed at both budgets. Gain cleared it at 32 rows. At 16 rows the margin of 1.02 times Fixed time minus Gain time averaged 0.281 microseconds with a lower bound of −0.244. Lag 16 gave the same conclusions. Order rotation balances immediate predecessors within each budget. Effects from the preceding budget remain possible. These times describe a serial contract model on one processor.

## Resources and Checks

[All four panels](../../../../measurements/samples.md) (`panels.tsv`) ran serially on one pinned [HW1](../../../../measurements/hardware.md) core under AArch64 Linux. Each panel used a fresh process. The optimized worker used Rust 1.101.0, Zig 0.17.1, and a glibc 2.31 target. The final cross build took 36.13 seconds. The worker SHA-256 was `21cca2e63ea39ba73ff1d8dbd39fc07d155c52cded0628b2d4743af824bf6c14`. The selection file had the [recorded digest](records.sha256) before either blind job. All four measured jobs completed once, with no exclusions.

The 72,192 decisions over 4,608 pools used 577,536 initial and 3,628,072 recurrent rows. Generating the shared observations took 70.50 milliseconds for 11,788,800 forecast trials and 18,874,368 payment trials. Each policy fit its own forecasts and paid observations, totaling 184,817,664 and 29,024,576 trials respectively. Risk tables took 3.127 milliseconds and predictive tables 0.077 milliseconds. Decision clocks totaled 3.017 seconds, including 185.76 and 35.91 milliseconds for the 3,840 development and 768 validation decisions.

To check this total in `costs.tsv`, sum `pools × us_raw` over the four panels, excluding the aggregate rows labeled `both`. The eight blind policies together averaged 300.6104 and 361.0638 microseconds per pool at the two budgets, totaling 2.79491 seconds over 4,224 pools before adding development and validation. The column `us_with_tables` charges setup separately for each policy as if deployed alone. Summing it would count shared setup repeatedly.

Outside these clocks, replaying the first two panels took 4.91 seconds and selecting and sealing both stages took another 12.9 milliseconds. Including orchestration, compression, transfer, and storage, selection took 13.79 seconds. Blind collection including a second selection check took 20.89 seconds. Each stored panel decompressed to the worker's original bytes. The six files totaled 11,075,625 bytes. Independent replays of the records and their verified backup with Python 3.15.3 and 3.12.12 took 81.21 and 75.99 seconds and gave identical reports.

## Reproduction

Run the following commands from this directory in the full checkout. The Python entry points also accept an arbitrary working directory. The study needs Python 3.11 or later, a 64-bit Rust compiler for edition 2024, and a CPU. The worker links the local library directly. It needs no downloaded model or dataset. The source list comes from compiler dependency information, the study files, and the imported helpers.

For the archived run, set `records` to the directory containing the four restored compressed panels and the two selection files.

```sh
python3 -BS test_increment.py
python3 -BS review.py --records "$records"
```

The reader checks the [source inventory](source.sha256), [data inventory](records.sha256), and [salt commitments](../../../../measurements/samples.md) (`commitments.json`). It recreates every observation and drift draw. It checks both paid prefixes, both guards, all clock sums, every placement priority, and every table. The worker integrates risk with Gaussian quadrature. The reader reuses the [integer beta integral](../precision/allocation.py) and the [independent subset optimizer](../switch/policy.py). The worker computes marginal gains from crossing probabilities. The reader instead subtracts expected maxima using exact integer masses. Neither step uses the true rates during deployment.

For a fresh run without the archive on Linux, set `cpu` to a logical CPU available to the process. A new temporary directory keeps the records separate from source files. The test build uses Clippy.

```sh
work=$(mktemp -d)
python3 -BS build.py --work "$work" --check
python3 -BS build.py --work "$work"
python3 -BS study.py --records "$work/data" -- taskset -c "$cpu" "$work/native/increment"
python3 -BS review.py --records "$work/data" --fresh --output "$work/reports"
```

The collector selects two fixed schedules per budget from development, records the finalists, runs validation, and records the winners before issuing blind jobs. The two blind panels run in sequence. The fresh reader checks the [decision digest](decisions.sha256) and tables independent of timing. Expect new clocks. The archived reader also compares the time columns and timing claims. To cross-compile the measurement worker on Linux, install the Rust target `aarch64-unknown-linux-gnu` and Zig. Add `--arm` to the build command and use `arm/increment` on a compatible CPU.

To reproduce the post hoc diagnosis above from verified records, count changes, skipped menus, and rejected proposals for stable rates.

```sh
python3 -BS - "$records" <<'PY'
import json, sys
from collections import Counter
from pathlib import Path
import verify as v

d = Path(sys.argv[1])
rules = json.loads((d / "selection.json").read_text())["rules"]
salts = v.salts(v.HERE / "seeds.json")
counts = Counter()
for panel in v.BLIND:
    for p in v.read(d / (panel + ".tsv.gz"), panel, salts[panel], rules):
        for b in v.BUDGETS:
            g, f = p.arms[b, "gain"], p.arms[b, "fixed"]
            for i, values in enumerate(p.labels["stable"]):
                if values[f.actions[i]] - values[g.actions[i]] > 0.5:
                    if g.actions[i] != p.base.actions[i]:
                        counts[b, "changed"] += 1
                    elif not g.plan[i]:
                        counts[b, "skipped"] += 1
                    elif g.proposals[i] == f.actions[i]:
                        counts[b, "rejected"] += 1
                    else:
                        counts[b, "other"] += 1
print(counts)
PY
```
