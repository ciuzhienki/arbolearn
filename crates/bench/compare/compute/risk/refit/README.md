# Planning for Interruption on Bridge

**Refit narrowed the middle-range loss. Both candidates missed their joint requirements.** With identical observations and the same cutoff, planning over primitive actions after the trigger gained 0.01974 mean return over Guard. All required empirical return gains for Refit passed. In the rare range it still added 0.605 percentage points to the chance of any fall relative to Primitive, above the 0.5 point margin. The conservative limits also failed. Retain the library defaults.

## Which Decisions Improved?

At 144 calls per root, the panel gains over Guard were 0.02017 and 0.01932. The pooled descriptive 95% paired interval was [0.01610, 0.02339]. The bootstrap lower limit was 0.01623 and the finite lower limit was −0.11429. Only 353 of 4,096 pools changed mean return by more than 1e−8.

| Policy | Return | Any Fall | Worst 5% |
|---|---:|---:|---:|
| Refit | −23.408 | 1.031% | −25.986 |
| CountRefit | −23.417 | 1.075% | −26.199 |
| Guard | −23.428 | 1.073% | −26.319 |
| Quota | −23.437 | 1.105% | −26.566 |
| Count | −23.440 | 1.118% | −26.571 |
| Random | −23.445 | 1.106% | −26.629 |
| Length | −23.470 | 0.976% | −26.331 |
| Interrupt | −23.477 | 0.917% | −26.186 |
| Primitive | −23.478 | 0.812% | −25.777 |
| Suffix | −25.913 | 3.315% | −60.687 |

The [branch counts](../../../../measurements/samples.md) (`branches.tsv`) separate two comparisons. Against Guard at the same cutoff, only tasks where the trigger fired can change. Against Primitive on the same evidence, only tasks retaining the skill can change. Each contribution uses every task in that range as denominator. The two columns have different references and should not be added. Every task had direct skill observations.

- In the middle range, Refit triggered on 8,068 of 8,192 tasks. It gained 0.05810 [0.04723, 0.06896] against Guard and reduced any fall probability by 0.082 percentage points. Relative to Guard, 172 tasks gained and none lost by more than 1e−8. Of the 124 tasks that retained the skill, 101 lost return against Primitive. The mean gap against Primitive narrowed from −0.07824 for Guard to −0.02014 [−0.02487, −0.01542] for Refit. Only the normal limit cleared the −0.05 margin. The finite lower limit was −0.10289.
- In the rare range, Refit triggered on 1,426 tasks and gained 0.00113 [−0.00005, 0.00232] against Guard. That interval includes zero. Relative to Guard, 121 tasks gained and 74 lost by more than 1e−8. Against Primitive the mean gain was 0.22885. Fall probabilities were 2.649% for Refit, 2.694% for Guard, and 2.044% for Primitive. The upper normal and finite limits for the increase over Primitive were 0.626 and 0.665 percentage points respectively. This was Refit's only failed empirical range check.
- In the delayed range, every task triggered. Refit, Guard, and Primitive had the same return on all tasks. Both candidates removed one severe case against Suffix and 2,817 against Force without introducing any. There were no changes in severe cases against Guard or Primitive. The exact upper limit for a pool with a new severe case was 0.09002% per range.

## Changing Allocation or Budget

CountRefit gained 0.02305 against Count and 0.02793 [0.02029, 0.03558] against random assignment of the same three extensions. It lost 0.00881 [−0.01774, +0.00011] against uniform Refit. Both panel means were negative, leaving the requisite advantage unresolved. This comparison changes collection and allocation together. The finite lower limit for the gain over random assignment was −0.10627.

Relative to Primitive, CountRefit increased rare fall probability by 0.694 percentage points and lost 0.04377 on middle return. The respective upper and lower normal limits were +0.722 points and −0.06750. It also missed the rare fall check against Interrupt. The observed increase of 0.477 percentage points had an upper limit of 0.504. The registered margin applies to the limit.

Calls match over the whole pool. CountRefit spent 3,446 per rare task, 3,291 per middle task, and 2,335 per delayed task on average. Refit and Primitive both spent 3,024 throughout. CountRefit used about 9% more calls in the middle range than native 144. Its middle return gap was −0.03496 against Primitive on its own evidence and −0.04377 against native 144 Primitive. The difference of −0.00880 reflects different allocations and collection streams. In the rare range Refit earned 0.00804 less than Quota [−0.01444, −0.00164]. Quota spent 3,874 calls there per task.

At the fixed cutoff of 3/64, Refit gained 0.04073, 0.01974, and 0.01251 against the corresponding original Guard policy at 96, 144, and 192 native calls per root. The middle gains were 0.12280, 0.05810, and 0.03652. These descriptive results use the same laws across budgets. A larger native search also changes the probe schedule.

On the separate triangular mixture, Refit gained 0.08219 against Guard but lost 0.02166 against Primitive. CountRefit gained 0.08477 against Count but lost 0.09080 against Refit and 0.11246 [−0.15469, −0.07022] against Primitive. Its gain of 0.03461 against random assignment had an interval of [−0.00207, +0.07128]. This mixture omits the delayed range.

## Cases Worth Replaying

- Panel two, draw 11,364 had nine falls in 209 launches at 144. The observed fraction was below 3/64. Refit retained the skill, which started at reset. Its expected return was −28.924 with an 8.62% chance of a fall. Primitive scored −24.000 with no fall.
- Panel two, draw 22,080 had ten falls in 211 launches, just above the cutoff. Refit took a slow final step. It lost 1.041 against Guard while reducing fall probability from 2.38% to 1.59%.
- On panel one, CountRefit gave no extension to draw 22,803. It took a fast step at position 15 and lost 22.078 against Refit. On draw 25,618 it also skipped extension but avoided the fast step and gained 22.509. Each first round had 131 launches. Launch counts alone did not predict which fit would perform better.
- Panel one, draw 3,923 was the severe Suffix case at 144. Suffix scored −231.866, starting the skill at reset. After 145 falls in 217 launches, Guard interrupted and Refit removed the skill from the menu. Both scored −24.000.

## What Changed

On the [previous budget panels](../budget/README.md), planning for a full skill and then interrupting it lost return against a primitive planner in the middle range. Here the trigger is unchanged. After observing h falls in n completed first launches, keep the original Suffix plan if n is positive and `64h ≤ nt`, with cutoff t/64. Otherwise Guard interrupts each skill after a single fast step. Refit plans with only primitive commands. At zero launches both take the fallback branch as a precaution. The decision applies to the entire table.

The chosen branch needs just one fit. The experiment builds both tables for paired comparison. The skill table uses shared continuations, while Primitive uses primitive observations including paid steps inside skills. The primitive observations match across the two models. The action menu, continuation values, and effective degree of caution can change together. Restricting the menu does not correct the fitted transition model or alter sampling.

The [protocol](protocol.md) fixes two preselected schedules. Guard and Refit use native 144 calls per root. Count and CountRefit use 96, extending the three of six tasks with the fewest observed launches by another 96. Ties follow the shuffled order. The two rounds are independent and the merged fit includes calibration once. Quota uses proximity to its cutoff to select three tasks. No scheduler sees hidden hazards, labels, later observations, or offline scores. The previous 128-pool feasibility check used only earlier development data and contributed no new calls. The two blind panels include 4,096 primary pools and 512 separate transfer pools in total. Each primary pool has two tasks per range. Transfer changes the distribution and the competition for three slots. It retains the same state graph.

## How Stable Was the Trigger?

All five tuned interruption rules selected **3/64** with equal range weights. Length selected three steps. The table shows each selected numerator, or duration for Length, followed by the number of times it won in 1,000 repeated selections. The other two mixtures are diagnostics on selection data. They do not determine any blind action.

| Rule | Three Ranges | Outer Ranges | Triangular Weights |
|---|---:|---:|---:|
| Refit | 3 (1,000) | 4 (970) | 2 (953) |
| CountRefit | 3 (723) | 4 (712) | 2 (708) |
| Guard | 3 (1,000) | 4 (979) | 2 (905) |
| Count | 3 (962) | 4 (697) | 2 (649) |
| Quota | 3 (995) | 3 (617) | 2 (723) |
| Length | 3 (824) | 15 (990) | 0 (999) |

For Refit the selected setting was stable under repeated sampling at equal weights. Changing the weights shifted the preferred setting in both directions. On CountRefit the equal-weight choice also depended on the sample, with 277 selections of 2/64. Under triangular weights the validation score at 2/64 exceeded the equal-weight choice by 0.02928 for Refit and 0.08650 for CountRefit. The blind transfer panels evaluate the locked 3/64 only. Neither these frequencies nor the validation differences establish a better deployment cutoff under a shift.

Several controls coincide in this trial. Guard equals Same, Count equals SameCount, and Refit equals both Uniform and AtGuard. The tables retain these comparisons for audit. Duplicate rows add no independent evidence. At the selected settings we identify the change of fit and have no separate contrast for a change of cutoff.

## How to Read the Tables

The [selection table](../../../../measurements/samples.md) (`selection.tsv`) gives seven choices per tuned rule. Settings are cutoff numerators over 64 except for Length, which reports steps. All deployment choices use equal range weights. The other rows change only the offline selection scores. They leave the six tasks in each pool together for allocation. Frequency counts selections from 1,000 paired repetitions that draw whole development and validation pools with replacement independently. Signed validation regret compares each mixture's selected setting against the equal-weight selection on that mixture. It repeats on all seven rows. It can be negative if the equal-weight setting missed the mixture's shortlist. This uses validation scores twice.

The [matrix](../../../../measurements/samples.md) (`matrix.tsv`) reports panel and pooled means. The exact offline evaluator starts at reset, charges one per step and 99 more per fall, and stops after 64 steps or at the goal. The planner's preference for completion does not enter these scores. Other columns give completion, any fall, expected repeats, time at reset, the chance of never departing, the number of severe cases below −200 expected return, and the mean of the worst 5% of tasks.

The [effects](../../../../measurements/samples.md) (`effects.tsv`) give left minus right, descriptive 95% paired intervals using independent pools, newly severe and removed cases, losses above 1e−8 in magnitude, and worst draws. An NA for the worst draw means no recorded loss. Same and SameCount are the original rules at each candidate's selected cutoff. Uniform and Random use CountRefit's cutoff with native 144 and three random extensions respectively. Only the latter isolates allocation. AtGuard applies the new fit at Guard's cutoff. Fit96 and Fit192 use Refit's 144 cutoff unchanged, as do the corresponding Old controls.

The [joint decisions](../../../../measurements/samples.md) (`decision.tsv`) require every [gain](../../../../measurements/samples.md) (`gains.tsv`) and [range check](../../../../measurements/samples.md) (`ranges.tsv`) in the protocol, using one-sided 0.025 per claim. This does not give simultaneous coverage across rows. The empirical limits can miss rare losses. Even if every delayed task ties, the conservative lower return limit is −0.272, below the registered −0.05 margin. A tied outcome provides no evidence of superiority.

The delayed return requirement has a stronger limitation than the protocol anticipated. In a check after collection, the [finite bound](../commitment/protocol.md) would require a mean gain above 0.2225 to clear −0.05. This follows by bounding the geometric mean by the arithmetic mean, giving a necessary gain of approximately `(0.272300376 − 0.05) / 0.025^(1/4096)`. Against the observed delayed Primitive mean of −24.002745, even a policy with access to the true law could gain at most 0.002748.

To see the ceiling, use the [Bridge kernel](../task.rs) for offline analysis. Fast steps from positions zero through 14 are safe. At positions 15 through 17, a fast step has immediate expected cost at least 1 + 99 × 0.12 = 12.88. Finishing with slow steps costs at most nine in expectation, including any truncation. Waiting gives no benefit. The best policy takes 15 fast steps followed by slow steps until three advances or the remaining 49 steps expire. Its expected cost is 15 plus the sum, over t from zero to 48, of the probability of fewer than three successes in t independent trials with success probability 1/3. That gives 23.999997558. The finite delayed comparison against Primitive therefore could not certify either rule on the recorded panels. This does not explain away the other missed limits.

## Calls and Time

One calibration costs 432 calls. Each of 18 roots then takes 96, 144, or 192 calls, giving 2,160, 3,024, or 3,888 calls per task. A second independent round of 96 adds 1,728 with no second calibration. The main policies all cost 18,144 calls per six-task pool and 74,317,824 calls across both main panels. The [cost ledger](../../../../measurements/samples.md) (`costs.tsv`) charges calibration only to the first stream. Add 432 per task if pricing either native stream alone.

The paired collection includes the union of requested alternatives, with each task paying for all four streams. The extra round is available only on tasks selected for it. Selection, main tests, and transfer cost 45,785,088, 244,187,136, and 30,523,392 calls respectively, totaling 320,495,616. This includes 13,934,592 calibration calls, 229,637,997 probe calls, 44,649,142 accepted search calls, and 32,273,885 discarded calls. The discarded work contained 512,496 falls and 3,374,877 goals. The native 192 diagnostic accounts for 111,476,736 of all collection calls.

Collection ran on one logical CPU of [HW8](../../../../measurements/hardware.md) running Linux with glibc 2.39 and Python 3.12.3. The collector was built with rustc 1.101.0, edition 2024, optimization level 3, and one code generation unit. The binary removed symbols and remapped build paths. A synthetic comparison reproduced the original byte stream. Only the program, a small standard-library wrapper for compression, and the configuration for the active phase went to the host. After the selection files returned, local verification used Python 3.15.3 on Linux x86-64. The blind configuration followed verification of the selection lock.

| Phase | Setup | Quota Scheduling | Search and Traces | Primitive Fits | Suffix Fits | Offline Scoring |
|---|---:|---:|---:|---:|---:|---:|
| Selection | 0.034 | 0.00055 | 3.252 | 1.195 | 1.625 | 2.460 |
| Main | 0.167 | 0.00170 | 18.946 | 7.041 | 9.510 | 9.732 |
| Transfer | 0.021 | 0.00023 | 2.172 | 0.799 | 1.115 | 1.112 |

These are seconds for the shared collector, with other work on separate cores. Setup covers calibration and shuffling. Scheduling covers the original priority assignment and its companion masks, with all seven cutoffs during selection. At 144 the selection stage scored all seven Length settings as well as the four basic tables. Its scoring time was 2.68 times that for native 192, which scored four tables. The times exclude the Count sort, table selection, compression, and file operations. The paired collector fits both models on all four streams. They differ in cost. Neither the aggregate times nor equal simulator bills establish equal deployment latency.

## Reproduction

From the repository root use Python 3.11 or later with the standard library. Only the second test requires rustc. Neither test needs records.

```sh
d=crates/bench/compare/compute/risk/refit
python3 -BS "$d/tests/test_refit.py"
python3 -BS "$d/tests/test_refit.py" --smoke
```

For the full offline review, set `r` to the directory with all eight [archived files](records.sha256). The command checks the record set and hashes, replays accepted observations, independently rebuilds both fits, checks scores by forward propagation, and recomputes selection and the paired tables. This covers 576,000 scored tables. It does not reproduce every search visit or clock reading. A separate local calculation read the compressed evidence and scores directly. It checked scores and bootstrap selection frequencies for all 126 settings, mean changes and normal intervals for 120 paired effects, and finite return limits for 23 required gains. The case counts and example draws above use this direct read of the traces. This second calculation reused the archived policy values.

```sh
python3 -BS "$d/run.py" --records "$r"
```

To collect again with no archive, use a clean directory and the [measured sources](source.sha256). The [seeds](../../../../measurements/samples.md) (`seeds.tsv`) reproduce the [local commitments](../../../../measurements/samples.md) (`commitments.tsv`). Collection checks the [selection lock](selection.sha256) before running the blind streams. Fresh timings and compression can vary. The deterministic uncompressed records and scored tables must match.

```sh
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/risk-refit.XXXXXXXX")
python3 -BS "$d/run.py" --phase repeat --records "$w/records"
```
