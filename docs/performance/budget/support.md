# Do Newly Observed Outcomes Explain the Benefit of Pooling?

## Preregistration

In the [previous experiment](pooled.md#confirmation-results), pooling reduced mean losses from increasing search in all six groups. Three passed the screen. Most of the net improvement on the cliff came from fits that missed at least one fall. Those observations motivated this test. Exclude all earlier fits from the results.

Test whether restoring outcomes first seen in the critic sample reduces budget losses on fresh fits. Measure separately what changes when the model also uses the new counts to adjust probabilities for previously observed outcomes. Keep the planner and its decision rule fixed.

Freeze **8980000 through 8980255** and **8981000 through 8981255** on FrozenLake, the slippery cliff, and Contracts. Each of the six groups has 256 fits. Preserve the [two observation streams](pooled.md#change-only-the-model-used-for-search), prior calibration at 510000 through 510063, and 16 independent observations per stream and row. Use A and the critic C_B to set the priors once. All arms share those priors and C_B. Leave the verifier H sealed on the new panels. Collect no validation episodes.

## What Counts as a New Outcome?

Within a single state and action, group observations by the exact triple of next state, reward, and task discount. The support is the set of groups with positive counts. Two slips that have the same observable result can occupy different slots in the simulator. A fall and a harmless move back to the same state have different rewards and belong to different groups.

For each original slot i, let aᵢ and bᵢ count its observations in A and B. A group is new if its total in A is zero and its total in B is positive. Let m be the sum of bᵢ over all slots in new groups divided by 32. Keep the original slot order in all three arms. Omit slots with zero assigned mass.

| Model | Slot in a New Group | Other Slot |
|---|---:|---:|
| A | 0 | aᵢ / 16 |
| S | bᵢ / 32 | (1 − m) × aᵢ / 16 |
| A+B | bᵢ / 32 | (aᵢ + bᵢ) / 32 |

S assigns the same mass as A+B to each new group. Its remaining mass preserves the proportions among outcomes already observed in A. If B observes a new slot within an old group, only A+B activates that slot. S and A+B thus share the same observable support. The change from S to A+B includes revised probabilities and possible changes in how the tree allocates visits among duplicate slots.

For example, the [earlier cliff fit](pooled.md#what-the-samples-contained) at 8971182 had counts (0, 13, 3) and (4, 4, 8) for a fall and two harmless returns. S assigns (16, 91, 21) / 128. A+B assigns (16, 68, 44) / 128. Both assign probability 1/8 to falling, with identical one-step expected rewards. Search may still treat the two harmless branches differently.

For Contracts, group the observed **payments** of zero and one for each contract before replacing them by a single mean reward. Each opening action still leads to the same contract. If a new payment appears, there was exactly one old payment type. On that row S then has the same mean as A+B. Otherwise S retains the mean from A. Neither case adds a transition slot.

### What Remains Unknown

For an event with true conditional probability p in a fixed row, the joint probability that A misses it and B observes it is `(1 − p)^16 × [1 − (1 − p)^16]` over the two streams. Both miss it with probability `(1 − p)^32`. Neither S nor A+B can restore an event that neither stream observed. Even on discovery the mass assigned can be inaccurate. Conditional on discovery, its expected estimate is `p / (2 × [1 − (1 − p)^16])` for p strictly between zero and one. This follows by conditioning the B count on being positive. These formulas describe a row fixed before search. They give no error guarantee for actions selected from many rows.

## Score Complete Policies

Run fresh eight- and 128-visit searches under each model at every decision state. Copy forced actions. Use the [same allocation, widening, and noise settings](../../../examples/budget/audit.rs) in all arms. Freeze all six complete policies before computing their expected returns J on the true task. Use the reset state, exactly 512 transitions with zero tail, learner discount 0.9, and task discounts. The [same truncation bound](switch.md#two-decisions-from-one-pair-of-tables) applies to each pairwise comparison.

Keep the [paired loss measure](pooled.md#separate-score-gains-from-smaller-budget-losses). For every ordered comparison X to Y, positive R means that the loss from increasing the search budget shrank. Positive G means that the score at that fixed budget rose.

```text
L(X) = max(0, J8(X) − J128(X))
R(X,Y) = L(X) − L(Y)
G8(X,Y) = J8(Y) − J8(X)
G128(X,Y) = J128(Y) − J128(X)
R(A,A+B) = R(A,S) + R(S,A+B)
```

The same additive identity holds for G8 and G128. Verify all three identities per fit within 1e-9. Report **A to S** as the primary comparison, **A to A+B** as a replication, and **S to A+B** as the remaining contribution in every group. This particular order gives any interaction between the two changes to the second step. The decomposition assesses a path through three models. It cannot identify separate causal effects of every added slot.

## Decision Criteria

Use all 256 paired fits per group, including unchanged policies. For each comparison report means and paired standard errors for R, G8, G128, and G128 − G8. Divide the sample standard deviation of the fit differences by 16. Keep the six groups separate. Visits, states, and arms within a fit share evidence. Use unrounded values for means and decisions. Reserve 1e-9 for event labels and accounting checks.

Apply the [original screen](pooled.md#decision-criteria) separately to each comparison. Require mean R − 2 SE above zero and nonnegative means for G8 and G128 in all six groups for a general recommendation. Any negative mean R, G8, or G128 rejects that recommendation. Other failures are inconclusive. These are descriptive checks without simultaneous coverage guarantees.

For each fit also compute `D = R(A,S) − R(S,A+B)`. To conclude that restoring new outcomes contributed more along this path, require positive mean R for both A to S and A to A+B and positive mean D − 2 SE in every group. Compute the error from the paired D values directly. A negative mean D in any group refutes consistent dominance. Equal scores after pooling can hide two large changes in opposite directions.

### Risks and Failures

For each model report the frequency of budget losses, mean loss over all fits, and mean severity among losing fits. Leave severity blank when there is no loss. For each comparison count removed, new, and persistent losses. Sum reductions and increases separately. Count positive R without positive G128. Record the largest R and its seed, and the smallest mean R after omitting any one fit. Keep that fit in the primary estimate.

Retain all six scores and all work counts for every seed, including any lower score at a fixed budget, worse budget loss, or missed gain. A single newly introduced budget loss rules out guaranteed safety. On the cliff, also count returns below −10 at each budget. Such a return requires exposure to falls. A higher score can still hide some risk.

Report the number of fits with and without new observable groups. Within each subset report mean R for all three comparisons, leaving empty subsets blank. For the second step also split by whether A+B activates additional slots beyond S. These subsets depend on the samples. They are descriptive and cannot replace the full groups for any decision.

## Check the Controls and Costs

Require A+A to reproduce A bit for bit. If a fit has no new groups, S must reproduce A's model, actions, and row counts. Verify equal initial row counts, complete seed coverage, and unchanged observation costs. A failed control or accounting check invalidates the comparison.

Across 1,536 fits count **3,276,800 observations** once for A and B together. The [pilot](pooled.md#observation-and-search-costs) is separate. The six searches use 25,088 initial rows each, or 150,528 in total. Report actual recurrent rows and paired differences at both budgets. Count added groups and added positive slots once per fit. Grouping, model construction, the critic solve, and offline scoring have separate costs. Equal visits do not establish equal runtime.

## Reproduce

```sh
cargo test --locked -p arbolearn --example budget pooled -- --test-threads=1
cargo run --locked --release -p arbolearn --example budget -- --support
```

Strip the `support_fit,` prefix from the [experiment output](../../../examples/budget/pooled.rs) and retain one header and one row per task, panel, and seed. The six `_j` fields and six `_rows` fields correspond to the three models and two budgets. Read `roots` once per policy. The fields `added_groups`, `s_added_outcomes`, and `added_outcomes` count newly observed groups, extra S slots over A, and extra A+B slots over A. Subtract the two slot counts to identify additional branches in the second step. Compare actions at all decision states, including those unreachable under the deployed policies.

---

## Confirmation Results

**Restoring missing outcomes accounted for most of the reduction in budget losses on the cliff. The second step contributed more on FrozenLake and Contracts.** The claim that the first step consistently contributes more fails on four groups. The other two groups had large uncertainty. None of the three comparisons supports a general recommendation under the preregistered rules.

The three comparison columns give mean R ± paired standard error from all 256 fits. The last column gives mean D ± its paired standard error. Positive R means less loss from increasing the search budget. Positive D favors the first step.

| Task | Panel | A to S | S to A+B | A to A+B | D |
|---|---:|---:|---:|---:|---:|
| FrozenLake | 8980 | 0 | +0.0005588 ± 0.0002397 | +0.0005588 ± 0.0002397 | −0.0005588 ± 0.0002397 |
| FrozenLake | 8981 | +0.0000123 ± 0.0000123 | +0.0003639 ± 0.0001523 | +0.0003762 ± 0.0001527 | −0.0003515 ± 0.0001529 |
| Slippery cliff | 8980 | +0.0621885 ± 0.0553327 | −0.0001964 ± 0.0003230 | +0.0619921 ± 0.0553218 | +0.0623849 ± 0.0553454 |
| Slippery cliff | 8981 | +1.2639817 ± 1.2615656 | +0.0005225 ± 0.0003228 | +1.2645042 ± 1.2615774 | +1.2634593 ± 1.2615538 |
| Contracts | 8980 | +0.0042643 ± 0.0031313 | +0.0186231 ± 0.0081506 | +0.0228874 ± 0.0086957 | −0.0143589 ± 0.0087670 |
| Contracts | 8981 | +0.0008647 ± 0.0008647 | +0.0377096 ± 0.0135588 | +0.0385743 ± 0.0135769 | −0.0368449 ± 0.0135957 |

### Why the Fixed Budgets Matter

Each pair below shows mean G8 / G128. The [paired comparisons](../../../crates/bench/measurements/samples.md) (`data/support-effects.csv`) also give the errors for both gains and for their difference.

| Task | Panel | A to S | S to A+B | A to A+B |
|---|---:|---:|---:|---:|
| FrozenLake | 8980 | +0.0000091 / +0.0001279 | +0.0028036 / +0.0060795 | +0.0028127 / +0.0062073 |
| FrozenLake | 8981 | 0 / +0.0000436 | +0.0025031 / +0.0063847 | +0.0025031 / +0.0064283 |
| Slippery cliff | 8980 | +0.5045276 / +0.4529397 | +0.0027006 / +0.0031834 | +0.5072282 / +0.4561232 |
| Slippery cliff | 8981 | +0.3074602 / +1.4303316 | +0.0024325 / +0.0034465 | +0.3098927 / +1.4337781 |
| Contracts | 8980 | −0.0022911 / −0.0041179 | +0.0022911 / −0.0041100 | 0 / −0.0082279 |
| Contracts | 8981 | 0 / −0.0014621 | 0 / +0.0103049 | 0 / +0.0088428 |

- **A to S.** Mean G128 was negative on both Contracts panels. Neither cliff panel cleared the two-standard-error check on R. Only one FrozenLake fit, 8981224, had a smaller budget loss after restoring new events.
- **S to A+B.** Both cliff groups gained at both fixed budgets. Mean R was negative on cliff panel 8980. The longer search lost less often but the remaining losses were larger on average. Contracts panel 8980 also had negative mean G128.
- **A to A+B.** Mean R was positive in all six groups, as in the [previous panels](pooled.md#confirmation-results). On Contracts panel 8980, G128 was negative. Eleven gains totaled 5.85917 while twelve decreases cost 7.96551. Mean G128 of −0.00823 was smaller in magnitude than its paired standard error of 0.01440. Its sign still fails the preregistered criterion.

### Frequency and Severity

Each triple gives A / S / A+B. Counts are out of 256. Mean loss includes all fits. The last column averages only losses.

| Task | Panel | Losses | Mean Loss | Mean per Losing Fit |
|---|---:|---:|---:|---:|
| FrozenLake | 8980 | 24 / 24 / 15 | 0.0008278 / 0.0008278 / 0.0002689 | 0.0088296 / 0.0088296 / 0.0045899 |
| FrozenLake | 8981 | 23 / 22 / 8 | 0.0005241 / 0.0005118 / 0.0001479 | 0.0058333 / 0.0059551 / 0.0047331 |
| Slippery cliff | 8980 | 147 / 150 / 146 | 0.0656492 / 0.0034607 / 0.0036572 | 0.1143279 / 0.0059063 / 0.0064125 |
| Slippery cliff | 8981 | 161 / 162 / 148 | 1.2678099 / 0.0038282 / 0.0033057 | 2.0158965 / 0.0060495 / 0.0057180 |
| Contracts | 8980 | 16 / 14 / 5 | 0.0359625 / 0.0316982 / 0.0130751 | 0.5753995 / 0.5796244 / 0.6694445 |
| Contracts | 8981 | 16 / 15 / 4 | 0.0447640 / 0.0438993 / 0.0061897 | 0.7162248 / 0.7492155 / 0.3961416 |

Across all task and seed pairs, S removed seven budget losses from A and introduced seven. Both lost on 380 fits. The second step removed 157 losses and introduced 96, with 230 persistent losses. Comparing A+B directly with A gives 160 removed, 99 introduced, and 227 persistent. A loss can appear in one step and disappear in the next. The total counts therefore need their own comparison.

### How Sensitive Is D to Extreme Fits?

This retrospective check computes `D = L(A) − 2 × L(S) + L(A+B)` once per [fit](../../../crates/bench/measurements/index.md#budget-support). Signs use the original 1e-9 tolerance. The median D was exactly zero in every group. The fourth count shows how many positive contrasts also had a smaller loss under S than under A.

| Task | Panel | Positive D | Negative D | Ties | Positive D with Lower Loss | Range of Means | Fewest Omissions to Reverse |
|---|---:|---:|---:|---:|---:|---:|---:|
| FrozenLake | 8980 | 13 | 22 | 221 | 0 | −0.0006072 to −0.0004429 | 8 |
| FrozenLake | 8981 | 8 | 21 | 227 | 1 | −0.0003923 to −0.0002801 | 9 |
| Slippery cliff | 8980 | 100 | 95 | 61 | 6 | +0.0074875 to +0.0627041 | 5 |
| Slippery cliff | 8981 | 88 | 108 | 60 | 7 | +0.0019071 to +1.2685842 | 3 |
| Contracts | 8980 | 2 | 9 | 245 | 2 | −0.0171687 to −0.0087885 | 4 |
| Contracts | 8981 | 1 | 11 | 244 | 1 | −0.0378575 to −0.0282629 | 10 |

No single omission reversed the sign of mean D. The range covers all 256 ways to omit one fit. For the last column, remove the largest D values first if the mean is positive, or the smallest first if negative. Stop at a strictly opposite mean. This gives the greatest shift toward reversal at each count. All fits remain in the original results.

On cliff panel 8981, seed 8981043 supplied 99.85% of net D. Negative contrasts outnumbered positive ones. In 81 of the 88 positive cases the first step left the loss unchanged and the second increased it. These counts and ranges describe sensitivity within this sample. The priors stayed fixed and restoration always came first. Neither sign frequencies nor mean differences isolate what would happen with new priors or the reverse order.

## When the Sample Contained New Events

There were 516 fits with a new observable event. Restoring events changed at least one action at either budget on 55 of them. On the 1,020 fits without new events S exactly reproduced A. For those fits R from A to S was zero, so the two comparisons ending at A+B agree.

The first three means below use fits with new events. The last uses those without any. The subsets depend on which outcomes the samples contained. They have no role in the decision criteria.

| Task | Panel | Fits with New Events | A to S | S to A+B | A to A+B | Fits without New Events | S to A+B without New Events |
|---|---:|---:|---:|---:|---:|---:|---:|
| FrozenLake | 8980 | 50 | 0 | +0.0009445 | +0.0009445 | 206 | +0.0004652 |
| FrozenLake | 8981 | 39 | +0.0000808 | +0.0004427 | +0.0005236 | 217 | +0.0003497 |
| Slippery cliff | 8980 | 136 | +0.1170606 | +0.0000715 | +0.1171322 | 120 | −0.0005001 |
| Slippery cliff | 8981 | 126 | +2.5680899 | +0.0005561 | +2.5686460 | 130 | +0.0004899 |
| Contracts | 8980 | 83 | +0.0131524 | +0.0295687 | +0.0427211 | 173 | +0.0133718 |
| Contracts | 8981 | 82 | +0.0026996 | +0.0116295 | +0.0143291 | 174 | +0.0500003 |

On 12 fits, full pooling also activated a duplicate slot in an existing group. The [conditional means](../../../crates/bench/measurements/samples.md) (`data/support-effects.csv`) separate those cases using `r_extra_slots` and `r_no_extra_slots`. FrozenLake had four such fits on panel 8980 and one on 8981. The cliff had one and six. The means from S to A+B on fits without these extra slots retained the sign of the full group in all six comparisons. Even when the number of slots is fixed, changing probabilities can change visit allocation.

## Which Cases Drove the Result?

These retrospective checks use the recorded seeds to reconstruct the two [sample streams](../../../examples/budget/tasks.rs) after the comparison. They help explain the results. Their selection cannot establish prevalence.

### Slippery Cliff

At eight and 128 visits A scored below −10 on seven and nine fits on panel 8980, and seven and six on panel 8981. These counts cover ten and eight distinct fits respectively. Neither S nor A+B scored below −10 at either budget. Higher scores do not exclude every fall. A missed a fall in at least one row on 14 and 11 fits respectively. Those fits accounted for nearly all the net R from A to S.

- **One extreme loss.** At 8981043 the original search fell from −17.02644 to −340. The [opening action bound](pooled.md#why-one-cliff-fit-lost-330-points) identifies a repeated downward move at state 36. A missed the fall at that action and at state 27, action 3. B supplied two and five falls respectively. Restoring these two events raised the scores to −9.96179 and −9.97253. The budget loss shrank by 322.96282 but remained positive. This one fit supplied 99.81% of net R from A to S on that panel. Omitting it reduces the mean from 1.26398 to 0.00242.
- **Equal gains.** At 8980060 restoring the fall at state 36, action 1, raised both scores by 82.5. The change in budget loss was below 1e-14. At 8981094 only the short score improved, by 0.70122. This introduced a budget loss of 0.02332.

On cliff panel 8980, seed 8980017 supplied 88.30% of net R from A to S. Omitting it reduces the mean from 0.06219 to 0.00730. Both cases remain in the primary estimates.

### Contracts

At 8980079 contract 7 paid on 16 of 16 draws in A and 14 of 16 in B. Seeing the first missed payment lowered the estimate in S to 30/32. Contract 2 had 15/16 in A and 14/16 in B. It kept its old estimate under S, tying contract 7. Pooling both streams lowered contract 2 to 29/32. At both budgets A and A+B chose contract 7 while S chose contract 2. This cost 0.58652 at each budget and left R at zero. It was the only change in the eight-visit choice on Contracts.

At 8980180 every model scored 4.61158 at eight visits. A and S improved to 6.50344 at 128 visits. Full pooling returned to the original contract. No budget loss occurred under any model. The opportunity cost of giving up the longer search's gain was 1.89186.

## Work and Archived Checks

The [experiment](../../../examples/budget/pooled/support.rs) used the same 3,276,800 observations and 150,528 initial rows throughout confirmation. Groups count new observable events. Extra slots give the additional positive slots for S / A+B relative to A. Each visit column gives actual recurrent rows for A / S / A+B.

| Task | Panel | Groups | Extra Slots | 8 Visits | 128 Visits |
|---|---:|---:|---:|---:|---:|
| FrozenLake | 8980 | 56 | 56 / 60 | 22,528 / 22,528 / 22,528 | 291,420 / 291,451 / 292,122 |
| FrozenLake | 8981 | 44 | 44 / 45 | 22,526 / 22,526 / 22,528 | 291,932 / 291,997 / 292,490 |
| Slippery cliff | 8980 | 183 | 183 / 184 | 75,774 / 75,774 / 75,776 | 1,197,901 / 1,197,920 / 1,198,988 |
| Slippery cliff | 8981 | 180 | 180 / 186 | 75,775 / 75,775 / 75,776 | 1,197,840 / 1,197,875 / 1,199,153 |
| Contracts | 8980 | 106 | 0 / 0 | 2,048 / 2,048 / 2,048 | 32,768 / 32,768 / 32,768 |
| Contracts | 8981 | 98 | 0 / 0 | 2,048 / 2,048 / 2,048 | 32,768 / 32,768 / 32,768 |

The first step added zero recurrent rows at eight visits and 150 at 128. The second added five and 3,510 respectively. No timing comparison follows from these totals.

- The [archive](../../../crates/bench/measurements/index.md#budget-support) contains all 31 fields for 1,536 fits in `support-cases.csv` and the original cliff diagnostics in `support.csv`. The three additive identities held within 5.69e-14. All model copies, initial row counts, and unchanged fits passed the controls. Replaying both streams reproduced the group and slot counts for every fit.
- Each row of the [summary](../../../crates/bench/measurements/samples.md) (`data/support-summary.csv`) gives scores, losses, D, and work for 256 fits on one task and panel. For the retrospective cliff check, `posthoc_missed_rows` counts each combination of fit, state, and action where A observed no falls and B observed at least one. The field `posthoc_falls_in_b` sums the falls B observed on those rows. The field `posthoc_affected_fits` counts distinct fits, and `posthoc_as_r_sum` sums R from A to S once per affected fit. These four fields are blank for the other tasks.
- The [18 comparisons](../../../crates/bench/measurements/samples.md) (`data/support-effects.csv`) give the paired results, loss counts, total reductions and increases, and costs relative to the first model. The field `inter` means G128 − G8. The field `lost_gains` counts positive budget gains that ceased to be positive. The field `lost_amount` sums those previous gains. Conditional means with no fits are blank. Tied maxima list the first seed.

The [prior experiment](prior-cross.md) crosses both search models with both prior sources while holding the critic fixed.
