# Does Reusing Critic Observations Reduce Losses from More Search?

## Preregistration

The [cliff replay](tails.md) traced a large loss to an unobserved fall. A second stream of observations already supplies the critic. Test whether including those observations in the transition model reduces the loss from increasing search from eight to 128 visits. The replay motivated this test. Its seeds contribute no evidence here.

Freeze two new panels at **8970000 through 8970255** and **8971000 through 8971255** on FrozenLake, the slippery cliff, and Contracts. Each of the six groups has 256 fits. Keep the [original prior calibration](../../../examples/budget/tasks.rs) at 510000 through 510063, outside all scores. Use every fit once per comparison, including unchanged policies. No interim choice of seeds, budgets, or tasks.

## Change Only the Model Used for Search

Draw two streams A and B independently conditional on the task. Each contains 16 observations per legal state and action on the grids or 16 binary payments per contract. Preserve the sampled contract rates and all stream assignments within a fit. The independent verifier H stays sealed. Generate no H samples on these panels and collect no validation episodes.

Solve B once for the critic C_B. Compute the prior logits once from A and C_B. Keep the same critic, logits, and calibrated temperature in both searches.

- **A** uses the empirical transition probabilities from A, or its payment means on Contracts.
- **A+B** pools the two sets of counts before normalization. Its probabilities or payment means use all 32 observations. B now influences both the critic and the model. This comparison measures the net effect of reuse, including dependence between their errors.
- **A+A** duplicates the counts from A as a control. Require the normalized model to match A bit for bit on every fit. Check predictions, actions, and work on regression cases. This control supplies no new evidence and needs no third full panel run.

On both arms run [separate searches](../../../examples/budget/audit.rs) at eight and 128 visits at every state with a choice. Use the original adaptive allocation, progressive widening, and zero search noise. Copy forced actions. Freeze all four complete policies before scoring. Use the true expected return J from reset under each policy for 512 transitions, with discount 0.9, task discounts, and a zero tail. The [bound on omitted rewards](switch.md#two-decisions-from-one-pair-of-tables) applies to each pairwise difference. Each budget runs on its own. There is no rule choosing between budgets.

## Separate Score Gains from Smaller Budget Losses

For each fit and model m, measure the signed effect of more visits and the size of any loss. The primary paired observation R is positive when pooling reduces that loss.

```text
Δ(m) = J128(m) − J8(m)
L(m) = max(0, −Δ(m))
R = L(A) − L(A+B)
G8 = J8(A+B) − J8(A)
G128 = J128(A+B) − J128(A)
Δ(A+B) − Δ(A) = G128 − G8
```

Equal gains at both budgets leave R at zero. Lowering the short score alone can also shrink a loss. Report both fixed-budget gains, their difference, and how often R improves while G128 fails to improve. The signed difference also captures changes to profitable searches. Larger wins on other fits cannot offset losses in L.

For each group report mean L, loss frequency, and mean loss among losing fits for each arm. Leave conditional severity blank when there are no losses. Separate newly introduced, removed, and persistent losses. Report the total reductions and increases as the sums of the positive and negative parts of R. Retain the full fit records including seeds for both arms' failures, larger losses after pooling, and lower scores at either fixed budget. Use 1e-9 only to label events. Compute means, sums, and decision criteria from unrounded values.

## Decision Criteria

Report means and paired standard errors for R, G8, G128, and G128 − G8 in each group. Divide the sample standard deviation of the 256 paired differences by 16. The fit is the unit of replication. Repeated visits and multiple policies supply no additional replicates. Keep the six groups separate. Report the smallest mean R after deleting any single fit as a sensitivity check. Never drop that fit from the primary result.

Require **mean R − 2 SE > 0** and **nonnegative mean G8 and G128** in every group to recommend reuse across these tasks. Any negative mean R, G8, or G128 rejects that recommendation. Other failures to clear the criterion are inconclusive. The two standard errors form a descriptive screen with no simultaneous coverage guarantee. A single new loss refutes a guarantee of safety. A control failure, a missing fit, or a change to the observation budget invalidates the comparison.

## Observation and Search Costs

Each fit shares the observations across both arms and budgets. Each stream costs 704 draws on FrozenLake, 2,368 on the cliff, and 128 on Contracts. Across 1,536 fits this gives **1,638,400 draws per stream** and **3,276,800 total**. Count B once. The separate pilot uses another 204,800 draws per stream for A, B, and its verifier. Pooling requires access to the original counts. On Contracts it changes rewards with no change to the set of successors.

Report actual recurrent rows for each arm and budget and differences between arms at fixed visits. Each of the four policies requires 25,088 initial rows across all fits. Count added positive outcome slots in the full model once per fit. An added slot need never be searched. Equal visits and observations allow different branching, model calls, and elapsed time. The count merge, calibration, control checks, critic solve, and offline true policy scores are separate from MCTS rows. This test makes no timing claim.

## Reproduce

```sh
cargo test --locked -p arbolearn --example budget pooled -- --test-threads=1
cargo run --locked --release -p arbolearn --example budget -- --pooled
```

Remove the `pooled_fit,` prefix and keep the header once. Require a unique row per panel, task, and seed. The four `_j` fields hold the scores and the four `_rows` fields hold recurrent work. Read `roots` once for each arm and budget. The fields `a_changes` and `ab_changes` compare actions between budgets. The fields `changed8` and `changed128` compare models within a budget. These counts cover all states, including those unreachable from reset.

---

## Confirmation Results

**Pooling reduced mean budget losses in all six groups. The result for general use is inconclusive.** FrozenLake panel 8970 and both Contracts panels passed the screen. The other three groups fell short of the two-standard-error criterion. None had negative mean R, G8, or G128. Keep the default unchanged.

A [follow-up on new outcomes](support.md#confirmation-results) separated the effect of discovering a missing event from changes to the probabilities of previously observed events. The first step accounted for most of the reduction in budget losses on the cliff.

Each row includes 256 fits. Lower subtracts two paired standard errors from mean R. The last column omits the largest R in that row. Every mean remained positive after this check, although the magnitude changed substantially on the cliff.

| Task | Panel | Mean L for A | Mean L for A+B | R ± SE | Lower | Smallest Mean |
|---|---:|---:|---:|---:|---:|---:|
| FrozenLake | 8970 | 0.0007789 | 0.0000923 | +0.0006866 ± 0.0001969 | +0.0002929 | +0.0006037 |
| FrozenLake | 8971 | 0.0006286 | 0.0004339 | +0.0001948 ± 0.0002719 | −0.0003491 | +0.0000483 |
| Slippery cliff | 8970 | 0.0176737 | 0.0032625 | +0.0144112 ± 0.0080706 | −0.0017299 | +0.0084638 |
| Slippery cliff | 8971 | 1.4478447 | 0.0040112 | +1.4438336 ± 1.2933353 | −1.1428370 | +0.1552629 |
| Contracts | 8970 | 0.0739162 | 0.0084877 | +0.0654284 ± 0.0193334 | +0.0267617 | +0.0522714 |
| Contracts | 8971 | 0.0418029 | 0.0085177 | +0.0332852 ± 0.0114149 | +0.0104555 | +0.0265655 |

### What Improved at a Fixed Budget?

A positive G means a higher score after pooling at that budget. The last column counts the subset of fits with a smaller budget loss and no better 128-visit return.

| Task | Panel | G8 ± SE | G128 ± SE | G128 − G8 ± SE | R Improved | Without G128 Improvement |
|---|---:|---:|---:|---:|---:|---:|
| FrozenLake | 8970 | +0.0024206 ± 0.0007532 | +0.0077075 ± 0.0007121 | +0.0052869 ± 0.0008804 | 27 | 5 |
| FrozenLake | 8971 | +0.0039443 ± 0.0007807 | +0.0070399 ± 0.0007803 | +0.0030956 ± 0.0009438 | 24 | 1 |
| Slippery cliff | 8970 | +0.1408454 ± 0.0841672 | +0.0234134 ± 0.0089726 | −0.1174320 ± 0.0845656 | 120 | 16 |
| Slippery cliff | 8971 | +0.0404748 ± 0.0267511 | +1.4670411 ± 1.2933448 | +1.4265663 ± 1.2934663 | 119 | 7 |
| Contracts | 8970 | 0 | +0.0356783 ± 0.0216408 | +0.0356783 ± 0.0216408 | 18 | 0 |
| Contracts | 8971 | 0 | +0.0195633 ± 0.0134641 | +0.0195633 ± 0.0134641 | 15 | 0 |

Of the 323 reductions in budget loss, 29 came without a better long search. At FrozenLake seed 8970220 the 128-visit return stayed at 0.035232 while the eight-visit score fell from 0.050322 to 0.035232. Both scores fell at cliff seed 8971128. The short score fell further, removing a loss of 0.013711.

The reverse occurred at cliff seed 8970237. Pooling raised the short score by 16.57613 and the long score by 0.00487. The short score moved ahead, introducing a budget loss of 0.00317. On this panel, 8970, pooling improved the short score enough to reverse the mean effect of more visits from +0.116529 to −0.000903.

### Which Losses Remained?

The first two numeric columns give A / A+B. Losses are counts out of 256. Mean per loss includes only losing fits. The last two columns sum the amounts saved and lost, including changes in severity on persistent losses. Subtract the increase from the reduction and divide by 256 to recover mean R before rounding.

| Task | Panel | Losses | Mean per Loss | Removed | New | Persistent | Total Reduction | Total Increase |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FrozenLake | 8970 | 29 / 8 | 0.006876 / 0.002954 | 26 | 5 | 3 | 0.197999 | 0.022231 |
| FrozenLake | 8971 | 24 / 16 | 0.006705 / 0.006942 | 22 | 14 | 2 | 0.156714 | 0.106853 |
| Slippery cliff | 8970 | 168 / 131 | 0.026931 / 0.006376 | 70 | 33 | 98 | 4.140435 | 0.451168 |
| Slippery cliff | 8971 | 173 / 151 | 2.142475 / 0.006800 | 68 | 46 | 105 | 370.138862 | 0.517466 |
| Contracts | 8970 | 23 / 5 | 0.822719 / 0.434572 | 18 | 0 | 5 | 16.749683 | 0.000000 |
| Contracts | 8971 | 20 / 5 | 0.535077 / 0.436105 | 15 | 0 | 5 | 8.521021 | 0.000000 |

Pooling removed 219 budget losses and introduced **98 new ones**, ruling out guaranteed safety. On 218 fits both arms lost. At fixed budgets, pooling reduced the true score on 330 fits at eight visits and 238 at 128. These are counts across tasks. The estimates and their standard errors stay separate by task and panel.

- At FrozenLake seed 8971232 pooling changed an improvement of 0.004608 into a loss of 0.028955. Losses became less frequent on that panel but slightly larger on average among the remaining cases.
- At cliff seed 8970208 the loss grew from 0.001151 to 0.023188. The two models had the same set of positive outcome slots. Changing probabilities alone can change the chosen actions.
- Contracts had no new budget losses. Pooling still gave up 18 profitable changes at 128 visits. At 8971123 the pooled policy at both budgets earned 6.60192. The original long policy earned 7.66399.

## Why One Cliff Fit Lost 330 Points

This section diagnoses cases **after** seeing the results. It does not supply a new confirmation panel. At 8971182, A scored −9.970635 at eight visits and −340 at 128. A+B scored −9.966838 and −9.966048. This fit supplied 89.29% of net R on cliff panel 8971. Together with 8971098 and 8971173 it supplied 99.96%.

The [cliff dynamics](../../../crates/envs/src/grid.rs) identify the opening action from the score. At reset, state 36, choosing down can slide right into a fall, attempt to move down, or slide left. All three return to 36. The true expected step cost is `1 + 99/3 = 34`. No action anywhere on this grid costs more in expectation. Repeating down gives `−34 × (1 − 0.9^512) / 0.1`, which rounds to −340 at the precision shown.

Up and right also risk falling at reset, but each reaches state 24 with probability 1/3. There a fall is impossible on the next move. This saves at least `0.9 × 33/3 = 9.9` relative to the worst return. Only down can explain −340. Only left avoids the initial risk, so it must have opened all three policies scoring above −34.

### What the Samples Contained

Replay the first two [observation streams](../../../examples/budget/tasks.rs) in state, action, and outcome order. Count the three outcomes separately even when they share a destination. At 8971182 the only added slot was the fall on down at 36. For that action A observed **0 falls, 13 down attempts, and 3 left slides**. B observed 4, 4, and 8. Repeating down would score −10 on A and −133.75 on A+B. These are policy values on the fitted models. The tree need not estimate either value exactly.

The [paired regression](../../../examples/budget/pooled.rs) also checks 8971181, where the same slot was missing. A observed 0, 9, and 7. Its long policy still took left and scored −9.97621. Missing evidence alone did not force the bad decision. Pooling also changed other probabilities, so the gain at 8971182 cannot be attributed to restoring one slot alone.

There are 33 state and action pairs with a possible fall. At 36 the risky actions are up, right, and down. At states 25 through 34 they are right, down, and left. On panels 8970 and 8971, A missed a fall in one row on 12 and 9 fits respectively. A+B missed none. Those fits contributed 95.76% and 99.97% of net R. The replay reproduced the recorded count of added slots on all 512 cliff fits. The concentration helps explain the large standard errors.

A policy that never falls loses at most one point per step, for a discounted cost of at most ten. A scored below −10 on ten fits at eight visits and 12 at 128, covering 17 distinct fits. All 17 had a missing fall. Increasing the budget on A hurt nine of them and helped eight. Neither pooled policy scored below −10. A score above this bound can still hide a rare fall.

## Actual Work and Records

The [experiment](../../../examples/budget/pooled.rs) checked the A+A model against A on every fit. It used 3,276,800 observations across the two streams and 100,352 initial rows across the four searches, excluding the pilot. Pooling added eight recurrent rows at eight visits and 4,852 at 128 visits. The two visit columns give recurrent rows for A / A+B. Extra slots count the entire model once per fit.

| Task | Panel | Extra Slots | 8 Visits | Change at 8 | 128 Visits | Change at 128 |
|---|---:|---:|---:|---:|---:|---:|
| FrozenLake | 8970 | 47 | 22,525 / 22,528 | +3 | 290,988 / 291,823 | +835 |
| FrozenLake | 8971 | 50 | 22,527 / 22,528 | +1 | 291,261 / 291,848 | +587 |
| Slippery cliff | 8970 | 166 | 75,774 / 75,776 | +2 | 1,197,541 / 1,199,115 | +1,574 |
| Slippery cliff | 8971 | 161 | 75,774 / 75,776 | +2 | 1,196,972 / 1,198,828 | +1,856 |
| Contracts | 8970 | 0 | 2,048 / 2,048 | 0 | 32,768 / 32,768 | 0 |
| Contracts | 8971 | 0 | 2,048 / 2,048 | 0 | 32,768 / 32,768 | 0 |

The [archive](../../../crates/bench/measurements/index.md#budget-pooled) contains all 20 fields per fit in `pooled-cases.csv` and the original cliff diagnostics in `pooled.csv`. Each row of the [summary](../../../crates/bench/measurements/samples.md) (`data/pooled-summary.csv`) covers 256 fits for one task and panel. The field `inter` means G128 − G8. The `cost8` and `cost128` columns subtract A rows from A+B rows. The `roots` total applies to each search separately.

For the retrospective cliff check, `posthoc_missed_rows` counts each combination of fit, state, and action where A observed no falls and B observed at least one. The field `posthoc_falls_in_b` sums the falls B observed on those rows. The field `posthoc_affected_fits` counts distinct fits, and `posthoc_net_r` sums R once per affected fit. These four fields are blank for the other tasks.
