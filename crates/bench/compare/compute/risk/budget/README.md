# Bridge Budgets at Two Fixed Interruption Cutoffs

**The old cutoff change reversed the observed budget gain.** Moving from 96 to 192 calls per root increased mean return by 0.159 at a cutoff of 1/16 and by 0.339 at 1/8. Changing both together, as in the [previous trial](../execution/README.md), gave a decrease of 0.149 on the new, equally weighted three-range comparison.

**Neither new allocation rule met its registered requirements.** Giving extra work to uncertain tasks improved the point estimate against random assignment. It did not establish an advantage over the tuned uniform 144 budget. Keep both scheduling rules experimental. The results give no reason to change library defaults.

## Separating Cutoff and Budget

The [crossovers](../../../../measurements/samples.md) (`cross.tsv`) apply the two cutoffs to the same fitted table at each budget. They also compare budgets at a fixed cutoff. Entries below are paired differences in expected return. A larger cutoff retains the skill more often.

| Change | Rare | Middle | Delayed | Equal Weight |
|---|---:|---:|---:|---:|
| 96 to 192 at 1/16 | +0.008 | +0.460 | +0.008 | +0.159 |
| 96 to 192 at 1/8 | +0.009 | +1.001 | +0.008 | +0.339 |
| 1/16 to 1/8 at 96 | −0.005 | −1.460 | 0 | −0.488 |
| 1/16 to 1/8 at 192 | −0.004 | −0.920 | 0 | −0.308 |
| Both changes | +0.004 | −0.459 | +0.008 | −0.149 |

Only four of the 8,192 delayed tasks changed return by more than 1e−8 between 96 and 192 at either cutoff. The middle range explains most of the reversal. At 192, raising the cutoff increased the probability of at least one fall there by 1.194 percentage points. At 96 it added 1.759 points. Neither cutoff changed the number of severe cases on the shared 96 tables. The interactions in return are +0.540 on the middle range and +0.180 with equal weights. The budget benefit was larger at the higher cutoff. These are descriptive paired comparisons.

The [prefix audit](../../../../measurements/samples.md) (`prefix.tsv`) found different accepted command sequences for native 96 and 192 at all 580,608 roots across all phases. The probe targets differ, at 72 and 144 primitive calls. A single command can consume many calls. The first difference occurred at command 16 through 73, counting from one. The table counts accepted commands at 96 in `pilot_commands` and the initial matches with 192 in `shared_commands`. The codes encode the probe marker, first action, duration, fall, total calls, and fall count. On each root the last accepted command at 96 was the first mismatch. Changing the budget also changes collection. Two independent rounds of 96 gave a lower mean than one native 192 run. The differences were −0.01107 [−0.01930, −0.00283] at 1/16 and −0.02234 [−0.04603, +0.00135] at 1/8. In the tables, `GTwo` denotes the two rounds and the trailing digit gives the cutoff numerator over 64.

## Did the Scheduler Identify Useful Work?

Each pool has six tasks. Quota extends three and Stop extends up to three. Both use the cutoff selected for Quota. A single round has 96 calls per root. Extension adds another independent 96 and retains the first round's observations. Quota and Stop used 40% and 13.36% more calls than the first round alone on the main panels. The [gains](../../../../measurements/samples.md) (`gains.tsv`) compare the two policies against controls that isolate different parts of the decision.

- **Quota versus the first round** gained 0.10897. Its gain over random assignment of the same three extensions was 0.03755. Both normal lower limits were positive, but the respective finite limits were −0.02542 and −0.09671.
- **Quota versus uniform 144** had a mean change of −0.00557, with a descriptive 95% paired interval of [−0.01516, +0.00403]. This leaves a small benefit and a small loss plausible. This comparison also changes the collection schedule. Only the same-cutoff rotation isolates allocation.
- **Stop versus the first round** gained 0.03513. Its gain over assigning the same number of extensions at random was 0.00557, with a normal lower limit of −0.00072. Stop lost 0.07940 against uniform 144 on average and 0.23870 on the middle range.

| Rule | Calls per Task | Return | Any Fall | Worst 5% |
|---|---:|---:|---:|---:|
| First | 2,160 | −23.526 | 1.237% | −28.041 |
| Fixed | 3,024 | −23.411 | 1.078% | −26.272 |
| Primitive | 3,024 | −23.461 | 0.814% | −25.752 |
| Interrupt | 3,024 | −23.458 | 0.922% | −26.129 |
| Rotation | 3,024 | −23.454 | 1.148% | −27.019 |
| Count | 3,024 | −23.420 | 1.104% | −26.495 |
| Quota | 3,024 | −23.417 | 1.093% | −26.466 |
| Matched | 2,448.63 | −23.496 | 1.199% | −27.631 |
| Stop | 2,448.63 | −23.491 | 1.182% | −27.617 |

Quota's gains over Fixed had opposite signs on the two panels, −0.01360 and +0.00247. Against Count, which prioritizes tasks with fewer launches, the mean gain was +0.00317 [−0.00435, +0.01068]. The data leave the additional value of using the fall counts uncertain.

Of 8,192 tasks per range, [Quota extended](../../../../measurements/samples.md) (`usage.tsv`) 8,112 rare, 4,171 middle, and only five delayed tasks. Stop extended 3,509, 596, and zero respectively. All first rounds observed at least 16 launches. [Stop](../../../../measurements/samples.md) (`stopping.tsv`) made zero, one, two, or three extensions on 1,167, 1,882, 918, and 129 pools respectively. It saved 19.03% of calls, clearing the 10% requirement even at the finite lower limit of 18.34%. In the middle range it added 0.272 percentage points of fall probability against Fixed.

Quota averaged +0.04377 against Primitive, combining +0.23422 on rare, −0.09500 on middle, and −0.00790 on delayed tasks. On rare Bridge, Quota increased fall probability by 0.688 percentage points against Primitive. On the middle range, it lost 0.095 return against Primitive. These two outcomes alone defeat the range checks. The main table of means can hide both failures.

Quota's return check also failed against Interrupt in the middle range, with a normal lower limit of −0.06063 against a margin of −0.05. Stop missed the rare fall check against Primitive and the middle return check against Primitive, Interrupt, Fixed, Rotation, and Quota. Neither rule added or removed severe cases against its required controls. The exact upper limit was 0.0901% per pool in each range. This cannot establish superiority for rare events. Against the separate Suffix and Force controls at 144, Quota removed two and 2,741 severe cases respectively and added none.

## Transfer and Counterexamples

The transfer pools use a triangular distribution with mode 0.02 on [0.002, 0.12]. All six tasks in a pool use this distribution. It excludes the most dangerous delayed laws. Quota gained 0.049 against Rotation but lost 0.069 against uniform 144 and 0.170 against Primitive. Stop gained 0.044 against Matched but lost 0.211 against uniform 144. These comparisons cannot isolate a change in the distribution from a change in competition for the three available extensions. The state graph and observation model are unchanged. Stop made 1.254 and 1.215 extensions per pool on the two transfer panels and saved 16.63% and 17.00% of calls against uniform 144.

Three cases illustrate different reasons a policy can lose. Draw numbers are local to each blind panel.

- On panel two, draw 28,260 had 15 falls in 127 launches at 96. The same fitted table interrupted at 1/16 but kept the full skill at 1/8. The expected return fell from −24.000 to −60.349 and the probability of any fall rose from zero to 27.20%.
- On panel two, draw 3,794 had 48 falls in 129 launches. Neither scheduler extended it. The policy still chose a fast step at position 15. Fixed chose a slow step there and scored −24.000 against −44.080. High confidence in the interruption choice can coexist with an error in the fitted policy.
- On panel one, draw 14,885 had 29 falls in 129 launches. Quota extended it. Another 29 falls in 132 launches kept the interruption choice unchanged, but the updated table switched from slow to fast at position 15. The expected return fell by 9.527.

## Rules and Accounting

Start from the [Bridge interruption study](../execution/README.md). Suffix commits to the full skill. Interrupt performs its first fast step and returns control to the same table. Guard uses Interrupt everywhere if the fraction of observed skills that ended in a fall exceeds the cutoff, or if it saw none. Otherwise it uses Suffix. Count only complete launches from probes and first commands in accepted simulations, once per launch. Shared continuations and discarded fragments cannot vote. The simulator knows the true hazard. Neither the scheduler nor the policy observes it.

The [selection scores](../../../../measurements/samples.md) (`selection.tsv`) use 384 development pools for shortlists and 384 validation pools for the final choices. Each tuned rule has seven settings. In the `value` column the cutoff numerator has denominator 64. For Length multiply the index by three to get the maximum duration in steps. Indices zero and six always interrupt and always retain respectively. The zero beside an untuned rule is a placeholder. The independent choices for Quota, Rotation, and Guard at 96 and 144 calls all gave **3/64**. Fixed, the tuned Guard at 144, won validation among fixed policies. Length chose a maximum duration of three steps. As a result First and Early coincide, as do Rotation and Turn, and Fixed, Same144, and Champion. The registered checks retain the duplicates. They supply no extra evidence. The eight required return comparisons for Quota reduce to five distinct controls.

Quota ranks the six first-round pairs of failure and launch counts by distance from the cutoff in units of a binomial standard error at the cutoff. The statistic is a priority, with no claim of independent launches. A task with no observations goes first. Random order resolves equal priorities. Quota extends the first three in this ranking. Stop extends only those among the three within one standard error or without observations. Rotation extends the first three in random order. Matched extends the first k in random order after paying for Stop's choice of k. Count extends the three tasks with the fewest launches. Every assignment precedes the extra simulator calls.

A first round costs 432 calibration calls plus 18 × 96 online calls, totaling 2,160. Each extra round restarts search with independent streams and costs 1,728. The combined fit includes the first calibration once. The standalone 144 and 192 budgets cost 3,024 and 3,888 per task. Quota and Rotation spend 18,144 per pool, the same total as six native 144 fits. Stop and Matched each spend 12,960 + 1,728k. No execution step triggers a new search.

The [cost ledger](../../../../measurements/samples.md) (`costs.tsv`) counts calibration once per task in the first row. The next row covers just the extra round. The last two rows use the shared calibration and pay all online work again for the two native controls. Add 432 calls per task when pricing either native row alone. Collecting every paired alternative cost 9,936 physical calls per task. The 32,256 tasks cost 320,495,616 calls in total, including 45,785,088 for selection, 244,187,136 for the main panels, and 30,523,392 for transfer.

The physical total includes 13,934,592 calibration calls, 229,633,764 probes, 44,646,181 calls in accepted searches, and 32,281,079 discarded calls. Discarded work contained 511,643 falls and 3,378,883 goals. Paying for a fragment leaves these outcomes out of the fit.

| Phase | Setup | Scheduling | Search and Traces | Primitive Fit | Suffix Fit | Offline Scores |
|---|---:|---:|---:|---:|---:|---:|
| Selection | 0.039 | 0.00084 | 4.674 | 1.617 | 2.261 | 3.822 |
| Main | 0.273 | 0.00437 | 28.054 | 9.938 | 13.703 | 16.879 |
| Transfer | 0.034 | 0.00037 | 3.513 | 1.260 | 1.692 | 2.125 |

These component times are seconds on the collection CPU. Setup includes calibration and the shuffle. Selection scoring at 144 includes all seven Length settings. Scheduling covers all thresholds during selection and the single locked one on blind pools. Fits include the merge of accepted evidence. Search includes trace construction. The timers omit file operations, compression, some bookkeeping and control transformations, and offline ranking. The pooled scheduling time covers Quota, Stop, and the same-count comparison together. The table cannot establish deployment latency.

## Evidence and Limits

The [protocol](protocol.md) uses 2,048 independent six-task pools per blind panel. Each pool contains two new laws per range in a random order. The ranges have equal weight. Matched observations share calibration and the first root streams across native budgets. The unit of inference is the entire pool, including both tasks in each range. Reported changes in return are policy expectations from reset under the hidden law, evaluated offline for at most 64 steps. A step costs one and a fall costs 99 more. The 64-point preference for completion enters planning alone.

The [matrix](../../../../measurements/samples.md) (`matrix.tsv`) reports panel and combined means. Calls are per task and include calibration. Other columns cover return, completion, any fall, expected additional falls, steps at reset, never departing, severe cases, and the worst 5% mean. The [effects](../../../../measurements/samples.md) (`effects.tsv`) and [crossovers](../../../../measurements/samples.md) (`cross.tsv`) use left minus right. They include descriptive 95% paired normal intervals, panel gains, newly severe and removed cases, counts of losses larger than 1e−8, and worst examples. A severe case has expected return below −200. An NA in a worst example means there was no loss. The interaction has no single pair of policies to compare for severe counts. The `changed` count in the gain checks uses 4,096 pools. The `losses` count uses tasks, including 24,576 for the three-range mean. In the joint decisions `worst_gain` gives the lowest range mean against Champion only. Against Primitive the lowest means were −0.09500 for Quota and −0.31467 for Stop, both in the middle range.

Each of the two [joint decisions](../../../../measurements/samples.md) (`decision.tsv`) requires all of its component checks at one-sided 0.025. This intersection rule covers two claims at nominal 0.05, without simultaneous guarantees on individual comparisons. The [gain checks](../../../../measurements/samples.md) (`gains.tsv`) require positive panel means and positive pooled lower limits under both paired normal inference and 10,000 bootstrap samples of whole pools within panels. The [range checks](../../../../measurements/samples.md) (`ranges.tsv`) use normal lower limits for return and completion and upper limits for fall, reset, and stay measures. The exact binomial upper limit concerns pools with any new severe case in the given range. Point checks on severe counts and the observed worst 5% mean are additional vetoes. The [finite limits](../commitment/protocol.md) use physical bounds. At this sample size ties everywhere would still give a lower return limit near −0.134 for the three-range mean.

The delayed return difference between Quota and First was zero on every task. The empirical range check passes on a tie, but even this gives a finite lower limit of −0.27230, far short of −0.05. A supported claim would be difficult at this sample size. Neither equality nor superiority follows from the tie.

Review reconstructs the accepted first commands and their order, counts censored events, and reconstructs 576,000 scored policies from evidence. Independent forward propagation checks the backward evaluator. The scheduler masks are checked with exact fractions against the first round alone. This audit does not recreate every internal search visit or elapsed time. Fresh collection separately tests the deterministic observation hashes.

## Appendix on the Two Updates

The [separate plan](mechanism.md) predates inspection of selection scores and collection of the blind panels. It follows the primary source lock. The [appendix code](mechanism.sha256) was written during collection. These descriptive comparisons affect neither selection nor the joint claims.

The [results](../../../../measurements/samples.md) (`mechanism.tsv`) leave tasks without an extension unchanged. For an extended task, change just the interruption decision using the pooled counts, just the fit using the pooled observations, or both. Each substitution pays for both rounds. Entries below are mean changes from First across all 24,576 tasks. The interaction is the joint change minus the two separate changes.

| Rule | Decision Only | Fit Only | Interaction | Both |
|---|---:|---:|---:|---:|
| Quota | +0.01351 | +0.09415 | +0.00131 | +0.10897 |
| Stop | +0.01334 | +0.02069 | +0.00111 | +0.03513 |

Quota made 12,288 extensions. Of these 507 switched to interruption and 523 to retention. Changing only the decision raised the mean probability of a fall by 0.0041 percentage points, while changing both lowered it by 0.1433 points. In the middle range the fit alone gained 0.27143 and the decision alone gained 0.02377. On rare tasks the respective gains were 0.01101 and 0.01676, with an interaction of −0.00679. On rare tasks, changing only the decision increased the chance of a fall by 0.0519 percentage points. These substitutions describe the two updates on selected tasks. They do not separate the effects of targeting from the value of extra samples.

Quota assigned 66% of extensions to the rare range. Relative to First, the mean gain per selected task was 0.021 there and 0.601 in the middle range. These means divide the sum of gains in each range by its extension count. The eligible tasks differ in many ways. They cannot establish the effect of moving a slot from one range to another. The appendix pools panels and reports descriptive means without intervals.

## Reproduction

Use the repository root and the [measured source](source.sha256). Collection used x86-64 Linux, one logical CPU of [HW4](../../../../measurements/hardware.md), rustc 1.101.0 with edition 2024, optimization level 3, and one code generation unit, and Python 3.15.3. The collector links the search code directly with rustc. Python uses the standard library. The first two tests below need no records. The last also compiles and runs synthetic Rust cases.

```sh
d=crates/bench/compare/compute/risk/budget
python3 -BS "$d/test_budget.py"
python3 -BS "$d/test_mechanism.py"
python3 -BS "$d/test_budget.py" --smoke
```

For a strict review set `r` to the directory containing the eight [archived files](records.sha256). Missing, additional, or changed records fail review. Run the appendix after the primary review.

```sh
python3 -BS "$d/review.py" --records "$r"
python3 -BS "$d/mechanism.py" --records "$r"
```

Fresh collection needs no archive. The [seeds](../../../../measurements/samples.md) (`seeds.tsv`) reproduce the [local commitments](../../../../measurements/samples.md) (`commitments.tsv`). Check the [selection hash](selection.sha256) before the blind panels. The fresh checks accept different timings and compression while retaining the uncompressed observation hashes.

```sh
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/risk-budget.XXXXXXXX")
r=$w/records
python3 -BS "$d/collect.py" --records "$r" --phase repeat
python3 -BS "$d/review.py" --records "$r" --repeat
python3 -BS "$d/mechanism.py" --records "$r" --repeat
```
