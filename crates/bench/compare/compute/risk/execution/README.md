# When Should Bridge Interrupt a Skill?

**At 96 calls per root, Guard gained 0.03865 return over the tuned fixed limit on skill length when rare and delayed hazards had equal weight. The finite lower limit was only +0.00217.** Guard met the registered quality checks at this budget. At 192 calls the comparison with the fixed limit remained inconclusive. On the intervening range, unconditional interruption and a policy using only primitive actions both earned more than Guard. Reusing fast commands saved table reads and cost time on the tested Arm CPU. Keep both changes experimental and retain the current library defaults.

## What Changed

[Earlier work](../commitment/README.md) found that switching to primitive actions reduced delayed falls at a cost on rare falls. Here one search stream supplies every policy at each budget. Suffix plans with the full skill, including the [observed continuations](../suffix/README.md), and commits to it. Interrupt takes only the first fast step and looks up the next command. Both use the same estimates. Primitive fits only the primitive actions. Force makes each of its fast steps start a full skill.

Guard counts how often a directly observed complete skill ended in a fall. For an interior cutoff it applies Interrupt to the whole table if the fraction exceeds the cutoff or if no complete command was observed. Otherwise it keeps Suffix. The two endpoints always interrupt or always keep Suffix. The decision uses only paid observations. Pooling starts, early release, and the search choices affect this fraction. It need not estimate any particular launch probability. Length uses a fixed limit on the maximum duration of the skill, equal here to the remaining distance to the goal. It interrupts skills above that limit. Both rules retain Suffix's original valuations, which assume completion even on interrupted commands. Both run without further planning or simulation calls.

The [selection scores](../../../../measurements/samples.md) (`selection.tsv`) cover seven settings per rule, including both constant endpoints. Each budget and rule has a shortlist of three from development and one choice from validation. Each selection panel has 96 laws in each outer range. At 96 calls the selected limits were 1/16 and 15 steps. At 192 they were 1/8 and six steps. The [selection hash](selection.sha256) was fixed before opening either blind panel. The two independent panels each contain 9,216 new laws per range. The same laws supply both budgets. The rare and delayed ranges used step hazards of 0.002 to 0.02 and 0.12 to 0.45 respectively. The middle range of 0.02 to 0.12 was withheld from all selection in this study. These are new laws on the same fully visible task.

## Return and Falls

The [protocol](protocol.md) uses exact offline evaluation from reset for up to 64 steps. The controller sees observations, never the true hazard used by the evaluator. A step costs one and a fall costs another 99. The planning preference of 64 for reaching the goal adds nothing to the score. The table gives Guard minus Suffix on 18,432 matched law draws per row. The fall column is the change in the probability of at least one fall in percentage points. Losses count return changes below −1e−8. A severe case has expected return below −200.

| Range | Calls | Return | Fall Change | Losses | Newly Severe | Removed |
|---|---:|---:|---:|---:|---:|---:|
| Delayed | 96 | +6.5390 | −3.4484 | 0 | 0 | 55 |
| Delayed | 192 | +0.4744 | −0.2786 | 0 | 0 | 0 |
| Rare | 96 | +0.0040 | −0.1292 | 238 | 0 | 0 |
| Rare | 192 | 0 | 0 | 0 | 0 | 0 |
| Middle | 96 | +9.0874 | −7.9486 | 0 | 0 | 0 |
| Middle | 192 | +2.6387 | −2.2268 | 0 | 0 | 0 |

Against Suffix on delayed Bridge, the finite lower bounds on return gain were +5.629 and +0.363 at 96 and 192 calls. The corresponding lower bounds on fall reduction were 2.745 and 0.210 percentage points. Against Suffix on rare Bridge, the finite return limits were −0.00663 and −0.01044, both above the allowed −0.05. On rare Bridge at 192 calls, the row marked pass in the [decisions](../../../../measurements/samples.md) (`decision.tsv`) is a tie with Suffix on all 18,432 draws. It supports only the registered loss limits.

For the equally weighted outer ranges the gains over Length were +0.03865 and +0.02896. The finite lower limits were +0.00217 and −0.00660. At 192 the normal lower limit was +0.02661. Only the finite limit failed, leaving the joint decision unresolved. The observed gain over Length at 192 came entirely from rare Bridge. Against Interrupt, the gains were +0.11728 and +0.05982 with finite lower limits of +0.08156 and +0.02419. The entire observed advantage over Interrupt came from rare Bridge.

**The risk checks by range apply only to Suffix.** Relative to Interrupt, Guard increased the probability of a fall on rare Bridge by 0.746 and 0.753 percentage points. Both exceed the 0.5 percentage point margin used against Suffix. Relative to Length the increases were 0.132 and 0.473 points. Against Force, Guard lost 0.01691 and 0.01522 return on rare Bridge while reducing falls by 0.271 and 0.227 points. Force produced 6,198 severe cases on delayed Bridge at each budget.

The [quality matrix](../../../../measurements/samples.md) (`matrix.tsv`) reports actual return, completion, at least one fall, expected falls beyond the first, steps at reset, never leaving reset, severe cases, and the worst 5% mean. The [paired effects](../../../../measurements/samples.md) (`effects.tsv`) give descriptive 95% normal intervals for return. They also list loss counts and worst examples against each control. The [usage counts](../../../../measurements/samples.md) (`usage.tsv`) separate triggering interruption from changing a table. The aggregate fraction weights launches. The [pooled checks](../../../../measurements/samples.md) (`gates.tsv`) weight law draws equally. Read the normal, bootstrap, and finite columns as lower limits for return and completion and upper limits for all other means.

Use the final review section of the [protocol](protocol.md) for the stronger criteria added before collection. The [panel rows](../../../../measurements/samples.md) (`effects.tsv`) give the point checks by range and budget. For each panel average the rare and delayed return gains against each fixed rule. At 96 calls those panel averages were +0.03973 and +0.03758 against Length and +0.11987 and +0.11469 against Interrupt. At 192 the corresponding gains were +0.02930 and +0.02863 against Length and +0.05944 and +0.06019 against Interrupt. Both panels had to be positive. At 96 the separate interval for delayed Bridge against Length on the second panel included zero, from −0.00007 to +0.05203. For delayed Bridge against Suffix both panels improved return and reduced falls. The pooled change counts for each of these two outcomes were 1,370 and 128 at 96 and 192 calls, above the minimum of ten but a small fraction of all draws.

Each budget has one joint claim at one-sided 0.025. The two claims share a family limit of 0.05. Mean checks against Suffix require paired normal, bootstrap, and finite limits together. The 50,000 bootstrap samples preserve pairs and resample IDs separately by panel before pooling. Checks against Length and Interrupt use normal and finite limits plus positive point gains in both panels. NA marks inapplicable checks. The [product bound](../commitment/protocol.md) needs independent draws and the physical limits of this task. The bound on the absolute return difference is 302.489 on delayed Bridge and 52.186 on rare Bridge. The other checks include no net increase in severe cases and a 97.5% binomial upper bound on introductions below 0.5%. The absence of new severe cases gives an upper bound of 0.02001% to five decimal places. It cannot rule out every rare event. On the worst 5% mean, the bootstrap lower limits against Suffix were +100.586 and +7.797 for delayed hazards and +0.032 and zero for rare hazards. Each cleared the −5 limit. The separate conservative upper bounds on tail losses were below 1.211 throughout the outer ranges.

## Limits and Counterexamples

The middle range reveals a failure of transfer. Guard lost 0.153 and 1.021 return on average against Interrupt at 96 and 192 calls. Against Primitive the losses were larger at 0.272 and 1.061. Against Length it gained 1.097 at 96 and lost 0.977 at 192. As a descriptive sensitivity check, giving all three ranges equal weight at 192 calls would yield a loss of 0.300 against Interrupt. At 192, draw 48662 with hazard 0.07522 kept a skill at reset. Its expected return was −48.335 against −24.000 under Interrupt. The higher cutoff at the larger budget can leave risky commitments in place. The study did not isolate the effect of the cutoff from that of extra observations.

At 96 calls Guard triggered on 866 rare draws. It changed 682 tables and 662 expected returns. At 192 calls it never triggered on rare draws. It triggered on all delayed draws at both budgets. Among the middle draws it triggered on 17,022 and 12,697 respectively.

There were costs on the outer ranges too. On rare draw 48317 at 96 calls, Guard interrupted, avoided a possible fall, and lost 2.433 return against Suffix. On delayed draw 43565 at 96 calls, Guard still chose a fast primitive in the hazardous region and lost 25.988 against Primitive. Interrupt and Guard had identical delayed outcomes. The comparison with Primitive changes both the estimates and the action set. The evidence does not establish that these choices transfer to hidden states or changing policies.

## What a Skipped Lookup Cost

The [three dispatchers](../commitment/dispatch/README.md) run each frozen table with identical actions. Original reads at each decision. Repeat reuses an unchanged slow or stationary command. Run also compiles an 18-byte plan for fast steps and checks the observed successor before continuing. Release, fall, and mismatch invalidate a prediction. None needs a new lookup while a skill is active. The [counts](../../../../measurements/samples.md) (`dispatch.tsv`) average over 1,179,648 simulated paths per policy, range, and budget. Checks include misses. Both deployment sizes replay those paths.

The [paired timings](../../../../measurements/samples.md) (`paired.tsv`) give the median ratio of right time to left time across 288 blocks. Above one favors the left method. To support an advantage, Run had to beat **both Original and Repeat** by a factor above 1.05 in each panel and at the adjusted lower limits. No condition did. Original divided by Run ranged from 0.804 to 0.868 for a single episode and 0.898 to 0.981 for 64 episodes per deployment. Repeat divided by Run ranged from 0.832 to 0.871 and from 0.937 to 0.979, respectively. Even the largest upper limits for either comparison stayed below 0.984 in both the main and the grouped analysis. The descriptive Original to Repeat ratio ranged from 0.939 to 1.003 across deployment sizes. Repeat and Original were close on rare Bridge with Guard and Suffix. Fewer reads of a tiny resident table did not pay for the new implementation.

For Guard at 96 calls on delayed Bridge, Run reduced the mean number of reads from 24.000 to 4.000 and required 21.999 successor checks. The single-use median times per episode were 194.3 nanoseconds for Original, 206.9 nanoseconds for Repeat, and 241.5 nanoseconds for Run. With 64 uses they were 196.8, 204.2, and 216.7 nanoseconds. For this condition Run took over 10% longer than Original on all 288 single-use blocks and 176 of the 288 repeated-use blocks.

Each block measures 64 tables with 64 episodes each. In the single-use case Run compiles the plan every episode. In the other case it compiles once per 64 episodes. The [batch times](../../../../measurements/samples.md) (`times.tsv`) report median nanoseconds per episode and the shortest whole batch. The minimum positive clock reading was 40 nanoseconds and the shortest batch took 536,083 nanoseconds. Each time includes initialization, transitions, decisions, result handling, and a rolling checksum of actions, successors, falls, and return. This common checksum cost may dilute ratios. The benchmark uses opaque inputs and outputs and a separate step function. It excludes fitting, process startup, transfer, output, and one warmup table per implementation per block.

The two panels interleave and each uses every dispatcher order 24 times per condition. Sign intervals adjust over the 72 Run comparisons. The sensitivity check groups each four consecutive blocks of a condition. The column `slower10` counts blocks in which the left method took more than 110% of the right time. These are timings from one process on one pinned [HW1](../../../../measurements/hardware.md) core. Correlation across blocks can affect interval coverage. Decoding, branches, and compilation all contribute. Larger tables, expensive lookups, and other processors may give different results.

## Accounting and Reproduction

Each standalone fit pays 432 calibration calls and 96 or 192 calls at each of 18 roots. This gives 2,160 or 3,888 calls. The [cost ledger](../../../../measurements/samples.md) (`costs.tsv`) charges probes, accepted search work, and discarded fragments. The 75% allocation is a target subject to complete commands and remaining budget. Achieved shares across all panels were 71.62% at 96 calls and 76.68% at 192. The ledger charges 28,094,520 calls on discarded fragments, which included 469,736 falls. All policies share the observations. The two budgets reuse calibration. Across 384 selection laws and 55,296 blind laws the standalone total of 336,752,640 calls required 312,698,880 physical calls. Selection used 2,156,544 of those calls.

On one [HW4](../../../../measurements/hardware.md) logical CPU, selection took 0.280 s for collection, 0.081 and 0.110 s for the Primitive and Suffix fits, 0.003 s for both grids, and 0.582 s for offline scoring. The two blind panels took 25.420, 8.198, 11.052, 0.119, and 19.404 s for the same stages with only the selected rules. Collection includes trace generation. Timers omit calibration, serialization, compression, and selection bookkeeping. These component times cannot establish the speed of either rule alone.

Deployment used 127,401,984 timed episodes and 1,990,656 warmup episodes. Timed batches took 23.823 s in total. These use the same laws and contribute no new quality samples. The review independently reconstructs 677,376 policy tables and their choices from the evidence, evaluates scores by forward propagation, and replays each timing block without the continuation cache. The replay shares the simulator and checksum function. A separate Python check reproduced the checksum from integer operations on the first block of all 36 conditions. It also reproduced all 108 median ratios and both sets of 108 rank intervals from the raw times.

Use the repository root and the [measured source](source.sha256). Collection used Python 3.15.3 and rustc 1.101.0 on x86-64 Linux with Rust edition 2024, optimization level 3, and one code generation unit. The Arm executable used the Rust target `aarch64-unknown-linux-gnu` with Zig 0.17.1 as the linker driver targeting `aarch64-linux-gnu.2.31`. The ordinary tests need no experiment records. The second command below also runs synthetic Rust checks.

```sh
d=crates/bench/compare/compute/risk/execution
python3 -BS "$d/test_execution.py"
python3 -BS "$d/test_execution.py" --smoke
```

For strict review set `r` to the restored directory containing the nine [original records](records.sha256). Missing, extra, or changed files fail review. No retraining is required.

```sh
python3 -BS "$d/review.py" --records "$r"
```

To collect afresh without an archive, set `cpu` to one available, idle logical CPU on Linux. Use a native Arm host for equivalent timing conditions. The [revealed seeds](../../../../measurements/samples.md) (`seeds.tsv`) match the [local commitments](../../../../measurements/samples.md) (`commitments.tsv`). Fresh review checks the deterministic observations and counts and accepts different wall times.

```sh
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/execution.XXXXXXXX")
r=$w/records
python3 -BS "$d/collect.py" --records "$r" --jobs "$w/jobs.tsv"
rustc --edition=2024 -Copt-level=3 -Ccodegen-units=1 "$d/timed.rs" -o "$w/timed"
taskset -c "$cpu" "$w/timed" < "$w/jobs.tsv" > "$r/execution.tsv"
python3 -BS "$d/review.py" --records "$r" --repeat
```
