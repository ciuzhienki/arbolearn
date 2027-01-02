# Distilling Decisions from Offline Search

**Stop at the feasibility screen.** We tested one search teacher with sequential halving, up to 16 visits, uniform priors, and zero leaf values. On both tasks its student lost to the same network trained on one-step improvement in all 16 independent test blocks. The exact teacher improved the Storage student in all 16 blocks on fresh prices, but the benefit reversed on more persistent prices. On one CPU, dynamic programming (DP) took less time per original path on average than each of the three students.

The [design](protocol.md) gives the policies the full eight-period sequence before the first decision. Both problems are offline. Neither experiment models trading on forecasts or observations of the past alone. The 128 training paths per fit exclude its evaluation paths. [Input checks](../../../../measurements/samples.md) (`audit.tsv`) found no matching training state even when testing every stock level on the evaluation paths. Fresh blocks change paths, behavior, initialization, and training order. The two tasks use independent fits. The shift modifies the distribution of the visible inputs without changing either task's transition rules.

## Where Search Labels Failed

On each behavior state C compares all first actions followed by immediate greedy play. S uses fresh deterministic sequential halving with at most 16 visits, a uniform prior, and zero leaf values. F uses the exact action from a table computed once per path. Each teacher labels the same states. Each student is a single 16-unit Burn network trained on hard action labels. The 64-visit search with tree reuse serves only as a deployment control. We did not train students on that search, other leaf predictions, or full search policies. [Development](../../../../measurements/samples.md) (`selection.tsv`) selected 0.01 for every student except F on Load, which selected 0.003. No policy uses validation observations after training.

| Task | Decision Rule | Original Return | Shifted Return | Original Severe | Shifted Severe |
| --- | --- | ---: | ---: | ---: | ---: |
| Load | Immediate greedy | 0.19035 | 0.19190 | 885 | 762 |
| Load | Direct C | 0.25562 | 0.22481 | 466 | 301 |
| Load | Fresh search with 16 visits | 0.23461 | 0.20211 | 657 | 657 |
| Load | Reused tree with 64 visits | 0.25739 | 0.22173 | 438 | 357 |
| Load | Exact DP | 0.28767 | 0.24148 | 0 | 0 |
| Load | Student C | 0.25503 | 0.20471 | 484 | 611 |
| Load | Student S | 0.22967 | 0.19222 | 698 | 760 |
| Load | Student F | 0.25123 | 0.19225 | 553 | 770 |
| Storage | Immediate greedy | 0.04617 | 0.04617 | 1,005 | 388 |
| Storage | Direct C | 0.15759 | 0.06914 | 238 | 70 |
| Storage | Fresh search with 16 visits | 0.08409 | 0.04882 | 967 | 387 |
| Storage | Reused tree with 64 visits | 0.11472 | 0.05378 | 796 | 345 |
| Storage | Exact DP | 0.17195 | 0.07475 | 0 | 0 |
| Storage | Student C | 0.15820 | 0.06470 | 201 | 113 |
| Storage | Student S | 0.07048 | 0.04751 | 995 | 385 |
| Storage | Student F | 0.16376 | 0.06063 | 90 | 166 |

Each [return](../../../../measurements/samples.md) (`returns.tsv`) uses 1,024 paths. Severe counts here measure the number losing at least 0.025 to optimal play. Original and shifted paths share the underlying draws. Storage's immediate greedy rule sells once at the unchanged first price and then idles. Its equal returns follow from that policy.

### Matched Training

The following [paired differences](../../../../measurements/samples.md) (`pairs.tsv`) subtract student C on original inputs. Each interval uses the 16 training block means pooled across the two panels, 15 degrees of freedom, and a two-sided Student critical value of 2.83663. The approximate 95% family intervals adjust for four comparisons and condition on one development selection. Severe losses now count falls of at least 0.025 relative to C. The tail averages the 52 lowest differences. The 64 paths in each block share a model.

| Task | Student | Difference | Adjusted Interval | Losing Blocks | Losing Paths | Severe | Tail | Worst |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Load | S | −0.02536 | [−0.03145, −0.01927] | 16 | 486 | 387 | −0.15853 | −0.25969 |
| Load | F | −0.00380 | [−0.01161, +0.00400] | 13 | 408 | 259 | −0.09574 | −0.12301 |
| Storage | S | −0.08772 | [−0.09515, −0.08028] | 16 | 1,007 | 950 | −0.17942 | −0.22471 |
| Storage | F | +0.00556 | [+0.00379, +0.00733] | 0 | 214 | 23 | −0.02680 | −0.05385 |

The C student leaves room for gains of 0.03264 on Load and 0.01374 on Storage. The 0.002 requirement is feasible in both cases. On Load even F fails to match the strongest simple control, direct C. On Storage F closes only 40.4% of the gap between the strongest simple control, student C, and the optimum. F beats online search with both budgets on Storage. Under the price shift F trails C by 0.00407, with an adjusted interval of [−0.00707, −0.00108]. Fourteen of sixteen block means fall. The [secondary table](../../../../measurements/samples.md) (`secondary.tsv`) uses a separate family of 24 intervals. Its C, greedy, and improve rows measure the margin above the required 80% recovery. Its search, reuse, and shift rows give direct return differences.

### Why Coverage Is Insufficient

The [teacher records](../../../../measurements/samples.md) (`teachers.tsv`) span 16,384 labeled states per task on the test panels. Load has 5,929 forced actions. Removing these leaves optimal labels on 81.67% of choices for C and 71.25% for S. Storage has no forced actions. There C picks an optimal action 86.16% of the time and S only 58.43%. The average immediate regret against optimal continuation is 0.00237 for C and 0.01263 for S.

A diagnostic after the screen counted the action code 1 in each Storage teacher's labels. S recommends buying only 361 times. C recommends buying 3,915 times and F recommends buying 4,009 times. S visited all 43,431 available root actions. Buying incurs an immediate cost while its benefit requires a later sale. Zero leaf values can hide that benefit. This is a hypothesis about the weak teacher. The comparison does not isolate the leaf value from the budget or allocation rule.

Before legal action filtering on original inputs, C, S, and F had 27, 51, and 20 illegal top scores on Load and 10, zero, and eight on Storage, each out of 8,192 decisions. No deployed action was illegal. Training used ordinary cross entropy over every output. Illegal actions can consume gradient effort even with zero target mass. The Load results cannot separate a limitation of the network from this loss choice. A masked training objective remains untested. On Storage the poor S result persists even when its raw decisions are legal. The exact teacher also fails the recovery floor. We cannot attribute all loss to finite search labels.

## Can Faster Decisions Pay for the Training?

An exported network is much faster than serial tree search but costs more than a fresh exact solution. Even if the network were free to train, no number of these new paths would pay for deploying it instead of DP. These are small deterministic tasks. An offline solver can reuse values across all eight decisions within a path. A larger state space could change that comparison.

The [deployment clocks](../../../../measurements/samples.md) (`deployment.tsv`) below give microseconds per complete original path on one CPU, averaged over the test blocks. Search times include the interface counters. C and DP need no external model calls because their laws are given. Storing one separate schedule for a repeated identical sequence could be cheaper still.

| Task | Greedy | Direct C | DP | Search 16 | Reuse 64 | Student C | Student S | Student F |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Load | 0.048 | 0.267 | 0.267 | 32.14 | 105.77 | 1.642 | 1.569 | 1.605 |
| Storage | 0.032 | 0.196 | 0.113 | 73.87 | 301.60 | 1.253 | 1.175 | 1.213 |

For each new path DP examines at most 144 legal transitions on Load and 96 on Storage. Its decision table occupies 576 bytes and its two value arrays use 72 bytes on this host. A policy uses 338 exported doubles on Load or 227 on Storage, for 2,704 or 1,816 bytes. Eight network calls use 2,560 or 1,664 dense matrix products and additions respectively, plus bias, activation, and masking. These counts exclude common inputs, allocator overhead, and temporary buffers. The deployment table records mean peak node count per block. It does not measure resident memory.

### Time Savings Against Search Alone

The [recovery counts](../../../../measurements/samples.md) (`break_even.tsv`) give the first number of distinct paths that pays back preparation time through faster queries. The counts ignore return. The full cost test requires recovery against both DP and reused search within 100,000 paths. No student recovers against DP.

Times in the first two numeric columns are milliseconds. The first column for each search budget uses one new training run. The second includes development at both learning rates, validation, and one new run. The full charge includes the common preparation of paths and behavior and the labels, fitting, verification probes, and rate selection of that student.

The last two columns report whether the student meets the return requirements against both searches on original paths and whether it passes the full [quality test](protocol.md#decision-boundaries). Each search comparison requires an adjusted lower bound of at least −0.002. Student S trails both searches in mean return on both tasks. Only F on original Storage passes both search comparisons. It still misses the 80% recovery floor and loses under the shift.

| Task | Student | Fit Time | Full Time | Fit vs. 16 | Full vs. 16 | Fit vs. 64 | Full vs. 64 | Both Search Comparisons | Full Quality Test |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Load | S | 64.39 | 1,016.20 | 2,107 | 33,243 | 618 | 9,752 | Fail | Fail |
| Load | F | 58.44 | 925.78 | 1,914 | 30,321 | 561 | 8,888 | Fail | Fail |
| Storage | S | 78.54 | 1,049.96 | 1,081 | 14,445 | 262 | 3,495 | Fail | Fail |
| Storage | F | 68.37 | 900.79 | 942 | 12,399 | 228 | 2,999 | Pass | Fail |

### Accounting

The 50 blocks use 6,400 training paths and 51,200 behavior transitions. Each teacher supplies 51,200 labels, including forced actions. C examines 514,284 suffix transitions. F examines 639,862 DP transitions. S uses 670,368 visits, 1,784,787 simulated action applications, and 537,702 separate reward queries. The latter two counters measure interface calls and can concern the same edge. Budget and prior choices specific to this search teacher matter.

The 198 fits use 76,032 updates with 32 rows each. Development evaluates each task, teacher, and rate on 256 paths, charging identical selection budgets. The held-out validation process evaluates each selected configuration on 32 fresh paths per task. With both test panels, the networks make 124,416 deployment decisions and use 6,336 additional training-row probes. The direct policies each make 37,376 decisions. The online 16-visit control adds 435,904 visits. The 64-visit control with subtree reuse adds 1,861,440 visits. The [cost tables](../../../../measurements/samples.md) (`teachers.tsv`) report nanoseconds and mean work per block. The deployment time column alone divides by path count. Entries for illegal choices and search work remain per block.

| Stage | Blocks | Wall Seconds | Child CPU Seconds | Collector CPU Seconds |
| --- | ---: | ---: | ---: | ---: |
| Development | 16 | 5.353 | 4.462 | 0.025 |
| Validation | 2 | 0.397 | 0.294 | 0.002 |
| A | 16 | 3.738 | 2.829 | 0.022 |
| B | 16 | 3.864 | 2.920 | 0.025 |

The stage clocks include process launches and compression. Overall collection plus immediate verification took 20.0 seconds with 17.0 CPU seconds. A separate Python 3.11 review took 6.4 seconds. We ran locally with one worker after two unrelated synthetic blocks took a combined 0.84 CPU seconds. The resulting estimate of 16 to 22 CPU seconds for collection and checks was below the startup and cleanup cost of a remote run. No remote resources were opened. Deployment times are descriptive on a shared host. They measure one implementation and one process per block.

## Reproduce

Run `python3 -BS test_review.py` in this directory for five checks requiring no archive. Use `python3 -BS report.py --records "$records"` on the extracted original records. Missing or changed inputs fail the review. Fresh collection from the repository root needs cached dependencies and the [measured sources](source.sha256), including the [Rust build inputs](rust.sha256).

```sh
set -eu
g=crates/bench/compare/compute/parallel/distill
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/distill-repeat.XXXXXXXX")
export CARGO_TARGET_DIR="$w/target" CARGO_BUILD_JOBS=1 CARGO_NET_OFFLINE=true
python3 -BS "$g/build.py" "$w/build" --lint
nice -n 15 python3 -BS "$g/report.py" --build "$w/build" --records "$w/records" --retrained
python3 -BS "$g/report.py" --records "$w/records" --retrained
```

The [seed commitments](seeds.sha256) cover independent streams for training paths, behavior, weights, permutations, and evaluation. The worker records every teacher label, all deployment choices and payoffs, and each exported network. The Python reader reconstructs the exact and greedy teachers and every neural trajectory. It checks legal actions, visits, and payoffs for search. Recreating the search decisions and optimization requires a fresh run. The [observation hashes](observations.sha256) exclude clocks. Retraining checks the deterministic results, since rebuilding or contention can change costs and recovery estimates. Changes in floating-point reductions can fail the strict digests.
