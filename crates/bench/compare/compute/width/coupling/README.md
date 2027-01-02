# Sharing Simulation Tails

Reusing a future after two simulations meet saved **27.30%** of the steps on fixed Maintenance requests and **1.66%** on fixed Boxes requests. Full searches with reuse took **2.55%** and **6.11%** longer than recomputing the identical trajectories. Neither [screening rule](protocol.md#screening-rules) passed. Stop here for these inexpensive simulators.

## What Changed

Every arm used the measured library's halving, transpositions, 128 or 256 root visits, a fresh search with uniform action priors, and the same native recommendation. Following the [point evaluation protocol](protocol.md#tasks-and-budget), all wrappers omitted the optional score range and fixed sum that [Boxes normally supplies](../../../../../../src/_testing/dots.rs). The experiment therefore says little about searches with [proofs and pruning](../../../../../../src/search.rs). We varied only the leaf evaluator and the bookkeeping it needs. Each nonempty packet was fixed before drawing any answers. Each request received one random continuation. A packet holds at most four requests at 128 visits or eight at 256. The initial root was alone. Singleton packets used the same independent rule throughout.

- Plain generated independent simulations in request order. Separate used an indexed stream specific to the first root action.
- Clock shared the random choice of a slot across actions at the same remaining time and occurrence index. The chosen actions may differ between states.
- Map shared only on meeting at an identical state and clock with the same occurrence index. Join used this same mapping and reused the future reward after a meeting. Both retained the prefix reward. They agreed on every request, response, root visit allocation, and recommendation.

An occurrence index counts earlier requests through the same first root action within the packet. The cache clears between packets. The state key includes scores and turn on Boxes. Maintenance fees and transition law stay fixed throughout a search. The mechanism and its [variance argument](protocol.md#question) assume independent random entries at distinct keys. Our reproducible generator approximates that model. Random simulation also values a different continuation policy from the one used to score play. Neither lower variance nor fewer simulated steps guarantees a better action.

## Results

Each task had 64 different inputs over two panels, each measured at both budgets. Higher return is better. The changes below subtract each primary reference from Join. The clock columns divide the sums of the decision medians by the same quantity for that reference. Smaller ratios are faster. Savings in the third column compare Join with Map on the same fixed Plain requests.

| Task | Visits | Steps Saved | Return vs Plain | Return vs Clock | Time vs Plain | Time vs Clock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Maintenance | 128 | 26.55% | +.000085 | −.000121 | .9975 | 1.0398 |
| Maintenance | 256 | 27.94% | +.000439 | +.000053 | .9936 | 1.0277 |
| Boxes | 128 | 1.32% | +.019097 | +.057292 | 1.0170 | 1.0382 |
| Boxes | 256 | 1.89% | +.008681 | +.012153 | 1.0394 | 1.0678 |

Maintenance already left little room to improve. Even perfect choices would gain only .000416 over Plain and .000120 over Clock on average. Join gained .000262 [−.000155, .000679] over Plain and lost .000034 [−.000137, .000069] relative to Clock. Join needed 3,159 live requests compared with 3,152 and 3,124. The equal visit budgets allow different request counts because of terminal visits and graph reuse. No absolute change exceeded .05. The worst change was −.006384 against both.

On Boxes, Join gained .013889 [−.004923, .032701] over Plain and .034722 [.006639, .062806] over Clock. It won, tied, and lost on 4, 123, and 1 decisions against Plain. The corresponding counts were 8, 119, and 1 against Clock. Each loss exceeded .05. Both comparisons identified **the same loss** in panel b at index 16 with 128 visits, where Join gave up three of nine boxes. All four and eight gains exceeded .05 as well. The pooled gains conceal variation. Against Plain on panel b, Join lost .006944 at 128 visits and gained .017361 at 256. Against Separate, the pooled change was only .001736 [−.008590, .012063], with two severe losses each way. The indexed control leaves the benefit of meeting itself unresolved.

The [gates](../../../../measurements/samples.md) (`gates.tsv`) apply jointly across both tasks and both primary references. Boxes met the panel quality thresholds but took 3.15% longer than Plain and 5.72% longer than Clock. Maintenance took .49% less time than Plain and 3.23% more than Clock, needed more requests, and missed the quality threshold. No task met the 5% time target. Both tasks met the budget and severe loss limits. A descriptive check of Map without caching gave time ratios of .9703 and .9720 against Plain and 1.0066 and .9963 against Clock, in task order. Map made the same decisions as Join. We did not select another rule from these panels.

## How to Read the Evidence

- [Fixed requests](../../../../measurements/samples.md) (`fixed.tsv`) keep the samples, slots in the packet, and root tags fixed. On Maintenance 977 hits skipped 29,574 of 108,310 steps. On Boxes 614 hits skipped just 1,484 of 89,285. A hit reuses one suffix. The observed saving reaches the step bound for exact reuse under this mapping. It assumes each distinct continuation needs evaluation once. The peak held 157 and 56 entries respectively. The fixed replay ran once in a fixed order and serves as an accounting check.
- [Live searches](../../../../measurements/samples.md) (`live.tsv`) include setup, tags where needed, routing, simulation, lookup, storage, choice, and disposal. Each row reports work for one pass. The logical cost includes skipped steps. Decisions and shocks count physical transitions. Packets count nonempty requests grouped by the library. The multi count requires different first actions. The roots hit column counts decisions with any hit. The median sum uses five rotated passes per decision. Rotation balances position but often retains the same preceding method. Raw totals over all five passes also put Join above Map by 2.48% and 9.05%.
- [Paired comparisons](../../../../measurements/samples.md) (`pairs.tsv`) average the budget differences within each input before giving each panel equal weight. For ratios we divide summed medians. For a ratio r, each linearized observation is the paired time difference after multiplying the reference by r, divided by the overall mean reference time. For either estimate, take the sample variance of the input means within each panel, divide each variance by 32, add, then divide by four. The intervals use 1.96 standard errors. They are descriptive, unadjusted and approximate, especially with few differing choices. They omit uncertainty across machines. Ties concern exact value. The minimum identifies the first worst loss as panel, zero-based input index, and visits.
- One post hoc calculation helps bound the scope. Suppose each physical simulation step costs an extra constant c nanoseconds and all search trajectories stay unchanged. Add c times the physical count to each live time sum. Join breaks even with Map at about 13.4 nanoseconds per step on Maintenance and 922 nanoseconds on Boxes. Even with arbitrarily costly steps the Boxes savings against Plain and Clock approach just 3.33% and 2.52%. This calculation assumes additive costs, unchanged cache behavior, and no other overhead changes. We did not time a slower simulator.

## Work and Checks

There was no development selection, training, retry, or rejected start. [Costs](../../../../measurements/samples.md) (`costs.tsv`) separate the two smoke cases from the paired panels. The five passes spent 1,228,800 root visits, 538,655 requests and 4,764,475 physical steps in .979 s of timed decisions. An additional tagged pass spent 245,760 visits, 107,731 requests and 952,895 physical steps in .200 s. The fixed replay spent 108,375 requests and 956,917 physical steps in .024 s without new root visits. The two panel workers together took 1.244 s wall and 1.235 CPU seconds. The smoke worker took .015 s wall and .014 CPU seconds. Peak child usage reached 27,992 KiB, a cumulative maximum across processes. Compression and checks outside the workers took another .031 s. Transfer and execution together took about 11 s. The temporary worker directory was removed before the result archive was written.

Measurement used one pinned CPU on Linux [HW1](../../../../measurements/hardware.md), glibc 2.43, Python 3.14.4, with all methods interleaved within each panel process. No other study shared the measured CPU. Host noise can still affect time ratios. Rust 1.101.0 built the dependency directly with the search feature and one code generation unit. The optimized stripped worker used Zig 0.17.1 targeting GNU Linux 2.31. The linker warned about an ignored optimization setting. The local Rust checks and final cross build took 5.71 and 40.79 s wall respectively, plus 4.73 and 25.58 s for earlier development builds. The transmitted archive held only the binary, synthetic jobs, and digest list.

The [source list](source.sha256), seeds, protocol and executable were bound before measurement. The local commitment has no external timestamp. The worker digest was `aa43844385bf242bdacc2b6c121391446939af76ab342380e2d581c815a1f71c`. Both panels finished before scoring. The six [record digests](records.sha256) cover 766,450 bytes, including the worker and job signatures. A second copy passed verification including the fresh comparison mode. This check used the same measurements.

[The independent replay](audit.py) checks each recorded packet, time order permutation, returned value, physical count and skipped suffix by regenerating complete continuations. It takes native search requests as given. It checks visit and packet constraints without independently reimplementing halving. The last column of the cost table binds the trace fields after removing times. The worker compared repeated decisions and counts, including the tagged rerun of the untagged Plain baseline. [Scoring](scoring.py) cross checked all 704 legal action values using two exact recurrences per task. Maintenance used integer numerators and a separate fraction recursion over eight tickets. Boxes used terminal scores under exhaustive play and an independent recursion over remaining edges. The ordinary archive review took about six seconds on one x86-64 CPU with Python 3.15.3. Python 3.12.12 reproduced every table from the backup.

## Reproduction

Run from the root of the measured checkout with the original halving implementation. The ordinary tests need no records. With the archive restored, the second command checks the complete source list, the record inventory, and all five published tables.

```sh
f=crates/bench/compare/compute/width/coupling
python3 -BS "$f/test_coupling.py"
python3 -BS "$f/review.py" --records "$f/records"
```

For a fresh run without the archive, use Linux, Rust with Clippy, and standard library Python 3.11 or later. This example builds natively. To repeat the cross build, add `--arm` to the optimized build with the Rust AArch64 target and Zig available, then run the serving step on AArch64. The worker needs an executable temporary directory. Compare deterministic fields and complete traces with the published values. Fresh timings, compressed bytes and time based screening outcomes may vary.

```sh
set -eu
f=crates/bench/compare/compute/width/coupling
mkdir -p archives/lab
d=$(mktemp -d "$PWD/archives/lab/coupling-repeat.XXXXXXXX")
python3 -BS "$f/build.py" --work "$d/test" --check
python3 -BS "$f/build.py" --work "$d/fast"
python3 -BS "$f/collect.py" prepare "$d/fast/worker" "$d/packet.tar"
cpu=$(python3 -BS -c 'import os; print(min(os.sched_getaffinity(0)))')
taskset -c "$cpu" nice -n 15 python3 -BS "$f/collect.py" serve < "$d/packet.tar" > "$d/raw.tar"
python3 -BS "$f/collect.py" restore "$d/raw.tar" "$d/records"
python3 -BS "$f/review.py" --records "$d/records" --fresh --export "$d/tables"
```
