# Checking Whether Another Fall Could Change the Action

**Flip passed four of fourteen mechanism tests and zero practical screens.** On noisy Cliff it reduced the probability of a fall by 6.22 and 10.29 percentage points at the two budgets against the occupation schedule. Rechecking a risky choice explained most of the return improvement. Asking whether an additional fall would actually overturn that choice contributed a further 3.33 and 2.35 units. On mild Cliff the smaller budget produced two newly severe cases against the occupation schedule. Both also occurred with Local. Keep the existing defaults.

## What Changed

The [protocol](protocol.md) defines the observations, schedules, and statistical decisions. The [Wait study](../wait/README.md) and later exploratory trials on its old records guided this design. No pilot observations entered the new panels.

On each task `Oa`, Local, and Flip first buy two observations per primitive pair, fit an initial policy, and use the same reservation for reset. Local then gives priority to the current best action in a menu with a witnessed fall and positive provisional occupancy. Its scores use the saved continuation after 63 initial planning sweeps. Flip requires one more condition. If appending a copy of a local fall to this action's observed outcomes would make a rival strictly cheaper, the row qualifies for priority. This calculation can posit an event that the candidate action never produces. It never modifies the paid rows. After the next real observation, only the sampled menu needs a new local calculation. All three schedules then refit and repair a stationary primitive policy under the same anchored pricing rule.

The agent has no access to the true probabilities or unused observations. After fitting, an offline evaluator calculates return, success, the probability of one or more falls, expected further falls, time at reset, and the probability of staying there throughout 64 steps. Every primitive costs one, including a wait. A fall adds 99. The planning preference for reaching the goal contributes no reward. A trap means that a closed class without a goal is reachable under the actual law. This support property differs from either staying at reset or missing the goal within a finite horizon.

## Results by Task

Each row uses two independent panels of 1,024 tasks with paired calls within each task. Cap 4 adds a quarter round and cap 2 adds a half round. Brackets give empirical intervals at 2.691 standard errors. Each of the fourteen hypotheses has one-sided level 0.05/14. Both return contrasts, both panel directions, and every registered safety requirement must pass together. Fall changes use percentage points. Severe counts give additions followed by removals against `Oa`. A severe task has expected return below −1,000 on Cliff or −200 on Bridge.

| Band | Cap | Return vs `Oa` | Return vs Local | Falls vs `Oa` | Severe +/− | Mechanism |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Cliff | 4 | −4.158 [−7.012, −1.305] | +0.122 [−0.074, +0.318] | +0.621 | 2/0 | Blocked |
| Cliff | 2 | −0.939 [−4.180, +2.302] | +0.185 [−0.066, +0.435] | +0.791 | 0/2 | Blocked |
| CliffNoisy | 4 | +18.390 [14.740, 22.040] | +3.331 [1.941, 4.721] | −6.223 | 0/2 | Pass |
| CliffNoisy | 2 | +24.661 [21.201, 28.121] | +2.349 [1.045, 3.653] | −10.289 | 0/2 | Pass |
| Rare | 4 | Tied | Tied | 0 | 0/0 | Unresolved |
| Rare | 2 | −0.008 [−0.029, +0.013] | +0.017 [0.005, 0.030] | −0.011 | 0/0 | Blocked |
| Middle | 4 | Tied | Tied | 0 | 0/0 | Unresolved |
| Middle | 2 | +0.314 [0.189, 0.440] | +0.086 [0.042, 0.130] | −0.194 | 0/0 | Pass |
| Delayed | 4 | Tied | Tied | 0 | 0/0 | Unresolved |
| Delayed | 2 | +5.071 [3.976, 6.166] | −0.894 [−1.480, −0.308] | −2.063 | 2/20 | Blocked |
| Shift | 4 | Tied | Tied | 0 | 0/0 | Unresolved |
| Shift | 2 | +4.535 [3.489, 5.582] | −1.022 [−1.508, −0.537] | −2.139 | 0/3 | Blocked |
| Ledge | 4 | +9.081 [5.766, 12.395] | +0.773 [−0.339, +1.884] | −4.051 | 1/1 | Blocked |
| Ledge | 2 | +6.444 [3.922, 8.965] | +1.169 [0.119, 2.218] | −3.527 | 0/0 | Pass |

The [paired results](../../../../measurements/samples.md) (`effects.tsv`) include both panel means, confidence limits, tail differences, and the largest losses with panel and zero-based task index. The [absolute results](../../../../measurements/samples.md) (`matrix.tsv`) include the mean shortfall below the severe threshold across all tasks. The [decision table](../../../../measurements/samples.md) (`decisions.tsv`) reports `primary` and `practical` **for each cell**. A recommendation would require practical success at both budgets in the same band. An application would also need independent knowledge of its noise regime. We did not construct an online detector of high noise.

### High Noise and Deployment

At the smaller and larger budgets Flip averaged −141.46 and −118.60 on noisy Cliff. Success was only 43.21% and 46.85%. Always choosing left is legal. Starting in the leftmost column, the only possible directions are left, up, and down, so this policy never falls or succeeds and returns exactly −64. This counterexample to a return-only criterion requires no probes. It also explains why improvement over another learner alone cannot establish usefulness.

Against `Oa`, noisy Cliff gained 0.94 and 1.83 percentage points of success and spent 0.57 and 0.85 fewer steps at reset. The mean of the worst 5% rose by 47.14 and 70.74. The two panels individually gained 19.08 and 17.70 at the smaller budget and 24.54 and 24.78 at the larger budget. Compared with Local, falls decreased by a further 1.22 and 1.07 percentage points. Capping each task's return change at ±99 retained gains of 3.22 and 2.35 against Local. The distribution-free lower bounds against Local were −471.42 and −472.41. The positive inference relies on the empirical intervals. The worst 5% and individual losses are descriptive.

Each worst 5% mean uses its own marginal tail. Different tasks can occupy those tails. Read the difference alongside newly severe and removed cases. On Ledge at cap 2 the return lower bound against Local was only +0.119, compared with −473.59 under the distribution-free check.

The [fixed selections](../../../../measurements/samples.md) (`selection.tsv`) used separate development and validation data for each family. U always selected Group order without reservation. F chose Group with full and half reset reservations on Cliff respectively. U and F coincided on Bridge at both budgets. Keep these comparisons paired. Fixed schedules can use the family, while the adaptive schedules have no family selector. Ledge changes the movement law spatially, and Shift moves danger to reset. Neither entered selection. Results against the transferred controls conflate generalization and scheduling quality.

Cliff selection weighted mild and noisy tasks equally. A deployment with prior knowledge of high noise would also need a fixed control tuned specifically to noisy tasks.

On noisy Cliff, Flip gained 25.97 and 45.63 return units against F. At the larger budget it still had 90 traps against 73 for F, a 0.83 percentage point increase above the permitted 0.50 points. Against U, the success lower bounds were −2.33 and −1.84 percentage points, below the permitted −1.00. The smaller budget also increased expected reset time by 1.29 steps. The larger budget added 14 traps. The practical checks are secondary screens without separate confirmatory status. These failures rule out deployment even in a known high-noise setting under this protocol.

### Failures and Dormant Checks

The secondary checks illustrate limits on transfer. Against Both, Flip lost 20.22 and 16.12 return units on Delayed, and 1.16 at the larger budget on Middle despite its mechanism pass there. On noisy Cliff, WatchFlip gained 5.99 [3.96, 8.03] and 0.81 [−0.13, 1.76] over Watch. The second interval includes zero. At the smaller budget WatchFlip averaged 5.04 more than Flip on noisy Cliff, a descriptive difference without its own interval. It also added five severe cases and removed none against Both on mild Cliff. These results offer no general reason to adopt the overturn test.

On mild Cliff the small-budget mean loss against `Oa` was 4.16 and the worst 5% lost 36.29. Both Local and Flip produced the same two newly severe cases. All three schedules share the reset reservation. The change in severe outcomes accompanied the common local recheck priority. The subsequent overturn filter added and removed zero cases relative to Local. In blind panel 2, task 6258, state 25 had no observed fall under any action in its initial menu. Action 2 twice moved to 26. Flip used all 13 calls after reset on other priority rows and selected action 2 at state 25. The occupation schedule bought a third observation there, saw a fall, and selected action 1. Expected further falls rose from 0.216 to 10.404 and return dropped from −81.29 to −1,174.47 with Flip. Other policy entries also changed, which prevents attributing the full loss to a single row.

On noisy Cliff at the larger budget, one severe task remained under both `Oa` and Flip. In blind panel 1, task 2787, Flip assigned no priority checks and returned the same policy and −1,119.80. Among the 2,037 tasks with an initial reachable warning in that cell, 271 had no assignments. At the larger budget on Delayed, 346 tasks had no observed fall anywhere after the initial two draws. Eighty later activated Flip. The [exposure table](../../../../measurements/samples.md) (`exposure.tsv`) distinguishes an empty stratum from dormant checks.

On Bridge the quarter-round budget provides only 14 extra calls. The three reset actions can absorb 18. That leaves no calls for either local intervention. Only ten of the fourteen registered cells could test a change in priority. All four mechanically tied cells remain in the practical assessment and the original multiplicity correction. They provide no evidence of superiority. At the larger budget the incremental comparison against Local reversed on Delayed and Shift, with 11 newly severe tasks and one removed on Delayed, and one new and none removed on Shift. The corresponding one-sided upper limits on newly severe tasks were 1.138% and 0.381%. For the 2,002 and 2,031 tasks at or above the threshold under Local, the conditional limits were 1.165% and 0.384%.

The alternative Both schedule reserves no calls for reset and first checks waits in eligible menus. Compared with Both, Flip added 53 and 34 severe cases on Delayed and removed two and one. On Shift it added 20 and eight while removing 68 at each budget. The unconditional upper limits on new cases were 3.683% and 2.575% on Delayed and 1.722% and 0.932% on Shift. Restricting the denominator to tasks above or at the threshold under Both gave 3.724% and 2.605% on Delayed and 1.796% and 0.968% on Shift. Every value exceeds the 0.5% safeguard. This comparison changes both the allocation and its reservation. Watch and WatchFlip add the two local interventions to Both instead. WatchFlip tied Watch on Delayed and Shift at both budgets. Relative to Both, WatchFlip tied on Delayed. On Shift its mean return changed by +0.0042 and −0.0408, with one additional trap at each budget. These comparisons are descriptive.

Under the registered exact bound, two new events in 2,048 give an upper limit of 0.472%, and three give 0.557%. Zero new events still give 0.275%. On noisy Cliff the conditional reference populations against `Oa` numbered 2,046 and 2,045. Both conditional limits were about 0.275%. Empty exposure would be reported as unknown. The conditional diagnostic and capped returns cannot rescue a blocked primary test.

## Costs and Checks

The [charge ledger](../../../../measurements/samples.md) (`charges.tsv`) distinguishes schedule calls, initial fits, scans, urgent checks, menu updates, synthetic tests, and real assignments. The [clock ledger](../../../../measurements/samples.md) (`clocks.tsv`) records shared elapsed time for generation, planning, scoring, and stream output. The two selection phases each comprised 480 tasks. Each blind panel comprised 7,168. The first collection used Linux x86-64, Rust 1.101.0, Python 3.15.3, and two workers. Each paired phase ran concurrently, so its durations cannot be summed to estimate wall time. The two blind streams took 46.55 and 58.97 seconds, excluding compilation, compression, and replay.

Physical generation used 703,488 transitions for selection and 10,813,440 for blind tests. The schedules charge 57,861,824 logical calls across both stages because they share the potential observations. The 260,992 fitted readouts include selection, initial references, and all blind methods. Every adaptive readout also uses one provisional fit. The two budgets charge 333 and 370 real transitions per Cliff task and 122 and 135 per Bridge task. Across the blind tasks, both `Oa` and Flip cost 3,045,376 and 3,379,200 calls per schedule. Flip added 301,056 and 741,376 menu updates. Its 83,411 and 195,647 hypothetical tests led to 61,921 and 181,710 real priority assignments. Priorities can persist across reveals elsewhere. Test and assignment counts need not match. Each deployed policy uses one lookup per executed primitive. Equal calls imply no claim of equal latency or faster execution.

The Rust replay independently reconstructs the 63-step continuation, provisional occupancies, eligible menus, and every paid priority from the initial policy and observed prefixes. The permutation and initial policy use the same implementation as collection. Independent forward mass propagation checks backward scores to 1e−8. Python checks ordered records, coverage, support flags, and costs. Full review requires the exact files and hashes and recomputes every table. It does not retrain a model or draw a fresh bank.

### Cross-Architecture Replay

The [additional protocol](cross.md) followed x86-64 collection and preceded the AArch64 run. Both selection streams agreed before the blind replay. All 276,288 uncompressed lines matched by SHA-256, including probes, charges, decisions, and six scores printed to twelve decimal places. The AArch64 run used a stripped executable and only the seed, count, and configuration arguments. It added 11,516,928 physical transitions and no independent samples. This check excludes internal floating-point bit identity, Python inference on the second architecture, and elapsed time.

| Phase | Lines | SHA-256 |
| --- | ---: | --- |
| Development | 9,120 | `ae072557e3fcc5ad9105a496968781145018a34ca5fadc29f3c3c4a28684cffe` |
| Validation | 9,120 | `f6a035fef664621ab9993c753b6488b7133f0c3f34e0a266c99b56e1d69f61c0` |
| Blind 1 | 129,024 | `97c066ff5222587e19e694a36f4f184b60063a13a4930d9d4e862697d080e36d` |
| Blind 2 | 129,024 | `ee0be877417bcbbe018589655b02fadcacd36b27ca6cc4b02313c6108424e76b` |

## Reproduction

Run from the repository root with Python 3.11 or newer and Rust 1.91 or newer. The ordinary test uses small disposable inputs and no archive.

```sh
p=crates/bench/compare/compute/risk/flip
python3 -BS "$p/tests/test_flip.py"
```

For full offline review set `records` to the restored directory containing the eight files in [records.sha256](records.sha256). Missing or altered evidence fails review.

```sh
python3 -BS "$p/review.py" --records "$records" --workers 2
```

To generate fresh copies from the committed seed reveals without an archive, use an empty directory. The repeat command checks all non-timing outputs and physical counts. The original two collection phases used a selection-only seed file first and locked the [selection digest](selection.sha256) before using the two blind seeds. The repeat command enforces the same selection check.

```sh
mkdir -p archives/lab
work=$(mktemp -d archives/lab/risk-flip.XXXXXXXX)
TMPDIR="$work" python3 -BS "$p/review.py" --phase repeat --records "$work/records" --workers 2
```

For the cross-architecture comparison, run the repeat command independently on each machine and check the uncompressed streams against the table.

```sh
python3 -BS - "$work/records" <<'PY'
import hashlib
import lzma
import sys
from pathlib import Path

for file in sorted(Path(sys.argv[1]).glob("*.txt.xz")):
    data = lzma.decompress(file.read_bytes())
    print(file.stem, data.count(b"\n"), hashlib.sha256(data).hexdigest())
PY
```
