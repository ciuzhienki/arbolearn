# Skipping Pairs That Cannot Change the Result

**Stop preserved every accepted mask and final action on Arm and x86-64. With reusable risk tables, Stop saved 23.14% to 34.54% of decision time against Full.** With fresh tables for every pool the measured saving fell to 1.60% to 2.36%. All eight warm comparisons and only one cold comparison cleared the 2% requirement. With nine of 16 passes the claim of a general practical speedup failed.

The shortcut works with a mistaken prior because it uses a bound on the decision rule itself. Protecting a deployed choice from actual losses requires a separate test. The extension improved mean return in all eight settings. Against the deployed two-offer search (W2), it met the 5% risk requirement under all four stable conditions and only one of four conditions with hidden drift.

## What Stopping Preserves

The [protocol](protocol.md) fixes the search selected in the [increment study](../increment/README.md). Eight independent menus each offer 32 contracts with expected return equal to nine times their true success rate. The rate distribution and the prior assumed for deciding are each either uniform (U) or the median of three independent uniform draws (M), giving a `Beta(2,2)` distribution. Each offer receives two forecasts of two or eight observations apiece. Only a paid search can reveal the 16 extra observations on that offer.

Both policies first pay eight initial predictions and 32 recurrent rows to search two offers per menu. The shared 5% limit protects the forecast choice at this first stage. Full spends 32 more recurrent rows to search the next pair everywhere. Stop skips any pair whose best possible score could never qualify. Neither method can change the placement of a saved visit. The same joint risk rule now evaluates every new proposal against W2.

Suppose W2 kept a score of 18 even though its first challenger scored 19. With four hits from four forecast observations, the next offer can reach 20. The integer table gives this ceiling 318 basis points of risk under U and 609 under M relative to the retained score. Stop must search under U. Under M, even a perfect payment would fail the 500 basis point limit. Every lower score also fails. No feasible combination of changes can include this menu. The argument would fail if the table allowed less risk at a lower score. A [negative test](test_stop.py) constructs exactly that counterexample.

The [exhaustive check](../../../../measurements/samples.md) (`proof.tsv`) covered 3,036,132 combinations of retained scores, first challengers, future forecast counts, and payment outcomes. In 1,012,894 of them the ceiling test excluded further search. No excluded outcome could pass both individual requirements. The states overlap and include unreachable combinations. These counts describe proof coverage, with no interpretation as frequencies in the population.

The worker integrates the risk with Gaussian quadrature. The independent [reader](audit.py) expands the beta density and survival function over the interval from zero to 17/18 and sums signed integers. It uses the exact integral of `x^i (17/18 - x)^j`, equal to `(17/18)^(i+j+1) i! j! / (i+j+1)!`. The reader checks all 3,060 entries rounded upward to basis points. It replays all observation bits and drift draws, tests every possible payment on an unpaid pair to determine eligibility, and reconstructs both decisions using the [independent optimizer](../switch/policy.py).

The two architectures produced identical observations, decisions, and model work for 8,448 pools. Both modes reproduced the same decisions. The 67,584 paired comparisons of Full and Stop across the two hosts reuse those pools.

## Quality and Risk

Two independent panels supplied 4,224 pools for each real rate distribution. Repeated policies, priors, processors, and table lifetimes on these pools do not increase the sample size. Drift replaces each offer's rate independently with probability 1/32, after planning, with a new draw from the same distribution. The same decisions receive both sets of labels. This assessment concerns expected return on the underlying offers.

The [32 registered claims](protocol.md#evidence-required) use a one-sided tail of 0.05/32. The [quality tests](../../../../measurements/samples.md) (`tests.tsv`) cover eight mean comparisons and eight risk comparisons against W2. Gain is the increase in mean return per menu for both Full and Stop. The mean bound uses a paired normal approximation. A pool incurs a severe loss if any menu gives up more than 0.5 against W2, including when the other menus improve. Each row gives losses over pools that changed at least one action. Both the exact binomial upper limit for all pools and that for changed pools must be below 5%, with the same direction in both panels. The last column is descriptive and uses the changed pools against the original forecast choice (Zero).

| Law | Prior | Execution | Gain | Lower | Losses / Changed | Upper for All | Upper for Changed | Upper against Zero |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| U | U | Stable | 0.1469 | 0.1381 | 71 / 2,711 | 2.35% | 3.66% | 4.64% |
| U | U | Drift | 0.1437 | 0.1337 | 135 / 2,711 | 4.08% | 6.34% | 9.69% |
| U | M | Stable | 0.1237 | 0.1153 | 28 / 2,037 | 1.12% | 2.32% | 2.72% |
| U | M | Drift | 0.1206 | 0.1116 | 69 / 2,037 | 2.30% | 4.74% | 6.64% |
| M | U | Stable | 0.1675 | 0.1579 | 90 / 2,652 | 2.87% | 4.56% | 5.98% |
| M | U | Drift | 0.1620 | 0.1516 | 167 / 2,652 | 4.92% | 7.81% | 9.80% |
| M | M | Stable | 0.1539 | 0.1446 | 50 / 2,352 | 1.76% | 3.16% | 4.35% |
| M | M | Drift | 0.1481 | 0.1382 | 118 / 2,352 | 3.63% | 6.49% | 8.09% |

The [paired outcomes](../../../../measurements/samples.md) (`quality.tsv`) illustrate why the denominator matters. Under drift all four upper limits for the full population stayed below 5%. **Three of the four limits among changed pools exceeded 5%.** For law M with prior U, the two limits were 4.92% and 7.81%. Even with the correct U prior, the loss rate of 4.98% among changed pools was too close to 5% to pass. Replacing the largest positive contribution with a loss of nine left every mean gain above 0.118.

Under true law U with drift, assuming M reduced the fraction of decisions that changed relative to W2. It also reduced final mean return from 8.249 to 8.196. Each prior defines its own W2. The observed success of M in that condition gives no general guarantee for a mistaken prior. Its upper limit against Zero among changed pools was 6.64%. These results do not justify changing from prior U to prior M. The two 5% limits apply separately. Even two successive losses of 0.4 can add up to a severe loss against Zero.

The worst loss against W2 occurred in panel B on menu 2 of pool 1,477 under U with prior U. Offer 15 scored 32 against 31 for W2's offer 17. Its expected value before drift was 8.211 against 8.678. Drift reduced it to 0.059. For each distinct pair of offers, the probability of at least one replacement is 1 − (31/32)², about 6.15%. The risk table ignores this possibility. A replacement need not cause a loss. Full and Stop both lost 8.619. Under law M the worst stable loss occurred in panel A on menu 6 of pool 1,341. Both priors changed from offer 12 to 23, giving up 2.178 despite a score advantage of four. All indices start at zero.

## Timing

Each host ran two fresh processes serially, each pinned to one logical CPU. Both machines exposed four logical CPUs under Linux. The Arm processor was [HW1](../../../../measurements/hardware.md) with glibc 2.43. The x86-64 processor ([HW8](../../../../measurements/hardware.md)) used glibc 2.39. Each host ran this workload alone among our experiments. Hypervisor contention and other machine activity were uncontrolled. The x86-64 collection followed a separate experiment. In the warm condition with law U and prior U, raw Full time on that host dropped from 49.56 microseconds per pool in panel A to 44.22 in panel B. The measurements cannot isolate an architecture effect or explain this variation.

Each decision includes fitting the forecasts, both searches and protections, testing the ceiling where applicable, and releasing temporary state. In cold mode each call builds and releases the complete risk tables for the precision levels in that pool. This leaves the process running and the processor caches intact. It does not measure process launch or computation of individual table entries as needed. In warm mode each policy builds and releases its tables once per panel and condition. Both pay the same average setup and release charge divided by 2,112.

The [timing tests](../../../../measurements/samples.md) (`timing.tsv`) use the ratio of mean times and pair blocks of 16 consecutive pools. The table reports microseconds per pool, percentage saved, and the smaller of two lower confidence bounds. Both bounds and both panel estimates must exceed 2% for practical success. We also report whether all four exceed zero. The bounds use Bartlett weights through lags 4 and 16, a Student cutoff of 3.318 with 22 degrees of freedom, and inversion of the paired ratio test. These intervals remain approximate and conditional on the measured setup costs.

| Host | Law | Prior | Cold Full | Cold Stop | Saved | Lower | Warm Full | Warm Stop | Saved | Lower |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Arm | U | U | 789.81 | 773.90 | 2.01% | 1.946% | 50.73 | 35.00 | 31.01% | 30.55% |
| Arm | U | M | 848.13 | 830.76 | 2.05% | 1.993% | 50.88 | 33.31 | 34.54% | 33.95% |
| Arm | M | U | 790.60 | 777.91 | 1.60% | 1.532% | 50.90 | 38.51 | 24.33% | 23.89% |
| Arm | M | M | 849.31 | 835.01 | 1.68% | 1.617% | 51.14 | 36.73 | 28.17% | 27.74% |
| x86-64 | U | U | 628.75 | 613.89 | 2.36% | 2.032% | 47.17 | 33.32 | 29.35% | 28.55% |
| x86-64 | U | M | 675.95 | 660.14 | 2.34% | 1.997% | 47.68 | 31.77 | 33.37% | 32.61% |
| x86-64 | M | U | 629.54 | 618.16 | 1.81% | 1.520% | 47.45 | 36.47 | 23.14% | 22.12% |
| x86-64 | M | M | 676.58 | 664.10 | 1.84% | 1.609% | 47.99 | 35.13 | 26.79% | 25.95% |

All 16 comparisons supported some saving. With fresh tables only x86-64 under U with prior U cleared the practical threshold. Its lower bound exceeded 2% by just 0.032 percentage points. With the same law and prior M its lower bound fell from 2.060% at lag 4 to 1.997% at lag 16. Omitting warm setup entirely or charging both policies the larger cost preserved all warm conclusions. Centering the lag 16 estimate on the pooled mean also left the decisions unchanged.

Each condition allowed 135,168 additional rows for one policy over the two panels. Stop omitted 102,636 with U and prior U, 115,256 with U and prior M, 81,148 with M and prior U, and 93,568 with M and prior M. Respectively, 498, 1,224, 64, and 234 pools needed no extension. Only 32 U pools and 24 M pools had a single precision and could avoid building a second cold table.

The [stage costs](../../../../measurements/samples.md) (`costs.tsv`) show that scheduling, extra visits, and final protection together averaged 17.73 to 21.41 microseconds per pool for Full and 2.96 to 8.91 for Stop across hosts and panels. These increments omit changes in release time. W2 alone was never timed as a separate policy. Cold table preparation alone averaged 571 to 798 microseconds per call. Amortized warm charges were 0.28 to 0.40 microseconds. Building complete tables dominates the cold percentages. For law U and prior U, Arm saved 15.91 microseconds with fresh tables and 15.73 with reuse. The corresponding percentages were 2.01% and 31.01%. A different way of preparing the risk entries could change that comparison.

### Sensitivity of the Narrow Cold Pass

A post hoc check for x86-64 under law U and prior U gives both policies the observed Full time outside the extension. This isolates the difference in placement, additional visits, and final protection while keeping the denominator equal to Full's total time. The estimated saving was 2.281%, with lower bounds of 2.126% and 2.035% at lags 4 and 16. Restricting the denominator to the extension itself yielded 73.29%, with a lower bound of 72.28%. These diagnostic estimates leave the registered timing decision unchanged.

### When to Use the Shortcut

For an existing Full policy on this contract model, exact agreement and practical savings favor Stop in every warm condition on both tested hosts. The 2% threshold compares Stop with Full. Starting from W2 requires extra work and a separate quality decision. We measured the extension stages and have no independent W2 timing.

With warm tables, practical savings against Full and both quality requirements against W2 held under stable execution and under drift with law U and prior M. With cold tables they held only on x86-64 under stable execution with law U and prior U. These conditions give no assurance against Zero. For example, stable law M with prior U had a 5.98% upper limit against Zero among changed pools. In total, 22 of 32 claims passed. These findings do not cover a search that reallocates unused visits or changes the acceptance rule.

### Measurement Boundaries

Each host processed 67,584 decisions, including 33,792 with fresh tables. The hosts received separately compiled binaries from the same study sources, using Rust 1.101.0 with optimization, a single code generation unit, and stripped symbols. Zig 0.17.1 linked both for GNU Linux with a glibc 2.31 target. The builds took 157.22 seconds for Arm and 69.97 seconds for x86-64. The linker reported that it ignored a deprecated optimization setting.

All four measured processes completed on the first attempt. The two Arm processes ran for 14.815 and 14.826 seconds. The x86-64 processes ran for 12.141 and 11.784 seconds. These elapsed times include writing the records. The Arm command took 35.12 seconds including launch, input transfer, and compression. Returning the files took another 5.56 seconds. The x86-64 run shared deployment and transfer with two other experiments. The combined command took 81.31 seconds including startup checks, all three collections, compression, and packaging. No separate x86-64 transfer time is available.

The four compressed records totaled 32,989,696 bytes. We verified the compressed and uncompressed digests against each host and verified a separate local backup before opening the panels. Collection, scoring, and replay clocks are separate from the comparisons of individual policies.

The [physical totals](../../../../measurements/samples.md) (`panels.tsv`) per host include 540,672 initial and 3,540,160 recurrent model rows. Generating 21,652,992 forecast and 34,603,008 payment trials took 137 milliseconds on Arm and 116 on x86-64. Fitting observations separately for each decision processed 173,223,936 forecast and 28,321,280 payment trials. Raw decision clocks totaled 2.942 and 2.895 seconds. Cold setup and release added 25.948 and 20.302 seconds. Warm setup and release added 12.67 and 10.22 milliseconds. All these pairs list Arm first.

Independent replays from the two copies took 313.08 seconds with Python 3.15.3 and 271.98 seconds with Python 3.12.12. Their reports matched byte for byte. A separate check recomputed the time sums and inverted the paired tests by bisection, expressing the Bartlett variance as a sum of squared moving sums with zero padding. It reproduced all 16 timing decisions.

## Reproduction

Run the following commands in this directory in the full checkout matching the [source inventory](source.sha256). Use Python 3.11 or later. For the archived run, set `records` to the folder with the [four compressed panels](records.sha256). The [revealed salts](../../../../measurements/samples.md) (`seeds.json`) open both [commitments](../../../../measurements/samples.md) (`commitments.json`).

```sh
python3 -BS test_stop.py
python3 -BS review.py --records "$records"
```

The archived reader requires both hosts. It checks the input digests, seed commitments, completeness, clocks, all decisions across hosts, and byte equality of the rebuilt reports. The [decision digest](decisions.sha256) excludes clocks and processor names. The [worker inventory](workers.sha256) records the two optimized binary hashes and the digest of their source list.

A fresh run needs no archived panels. Use a 64-bit Linux host running Arm or x86-64, Rust with edition 2024, Clippy, Bash, GNU `coreutils`, gzip, and `taskset`. Choose an available logical CPU on a quiet host. The launcher creates a sibling directory ending in `.meta` for status, checksums, and collection time.

```sh
work=$(mktemp -d)
cpu=$(python3 -BS -c 'import os; print(min(os.sched_getaffinity(0)))')
python3 -BS build.py --work "$work" --check
python3 -BS build.py --work "$work"
python3 -BS package.py --fresh --worker "$work/native/stop" --output "$work/package"
(cd "$work/package" && bash run.sh "$cpu" "$work/records")
python3 -BS review.py --fresh --records "$work/records" --output "$work/reports"
```

To repeat both architectures, build and package separately. For the original cross builds, add `--target arm` or `--target x86` and replace `native` in the worker path with the same target. Install Zig and the corresponding Rust target for GNU Linux. Copy only the package to each compatible host, run the launcher, and place all four compressed panels together for the fresh review. The fresh reader checks decisions and quality against this run and retains new clocks. A repeat on one host alone cannot confirm cross-processor agreement.

To reproduce the post hoc timing check on verified records, retain the cold U with prior U rows, identified by cell zero. The first ratio uses the shared time outside the extension. The second uses extension times alone.

```sh
python3 -BS - "$records" <<'PY'
import csv, gzip, sys
from pathlib import Path
from statistics import fmean
from estimates import blocks, lower

full, shared, extended, stopped = [], [], [], []
for panel in ("blind-a", "blind-b"):
    totals, extra = [], [[], []]
    with gzip.open(Path(sys.argv[1]) / f"x86-{panel}.tsv.gz", "rt") as stream:
        for r in csv.reader(stream, delimiter="\t"):
            if r[:2] == ["D", "0"]:
                method = int(r[2])
                if method == 0:
                    totals.append(sum(map(int, r[5:8])) / 1000)
                extra[method].append(sum(map(int, r[11:14])) / 1000)
    full.append(blocks(totals))
    shared.append(blocks([x - y + z for x, y, z in zip(totals, *extra, strict=True)]))
    extended.append(blocks(extra[0]))
    stopped.append(blocks(extra[1]))
for x, y in ((full, shared), (extended, stopped)):
    print(1 - fmean(y[0] + y[1]) / fmean(x[0] + x[1]))
    print([lower(x, y, lag) for lag in (4, 16)])
PY
```
