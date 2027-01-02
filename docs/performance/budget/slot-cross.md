# Equivalent Chance Branches Can Change the Selected Action

Merging identical outcomes changed 252 of 2,048 grid policies at 128 visits. Of those, 61 scored higher from reset, 165 scored lower, and 26 tied. The model assigned **exactly the same probability to each observable event** before and after the change. This is a property of finite search. It did not require a new outcome, a change to the critic, or a different amount of training data.

The narrower concern in the [support study](support.md#what-counts-as-a-new-outcome) was a second slot appearing for an already observed event. Activating just those slots after equalizing the splits changed **no action** in the ten new fits or the twelve historical fits with such a slot. Two historical fits did change the amount of inference. The small number of affected fits limits this finding.

Retain the original slot identities while fitting independent samples. At search time, record the representation when comparing planners or model updates. These results give little reason to merge all duplicate outcomes by default.

## Compare the Same Laws

The [protocol](slot-cross-protocol.md) specified two new panels of 256 fits for each of three tasks. Model S restores observable outcomes first seen in sample B while preserving the relative weights from A for familiar outcomes. Model AB pools both samples. The critic and priors stay fixed across all sixteen policies per fit. Scoring uses the true task after search.

Each form represents a given model in a different way. N retains all original positive slots. U divides each event's mass evenly over its current slots. E uses AB's slots and divides the same mass evenly over them. M merges identical events in first appearance order. E and M each give both grid models a common layout. An event includes the successor, reward, and task discount. For example, a cliff fall and a safe return to the same state remain separate.

In the [finite model](../../../src/rl/planning/finite.rs), a chance node has a separate branch for each positive slot. The [search tree](../../../src/search/model.rs) can accumulate different evidence beneath two branches that reach the same state. The [allocator](../../../src/search/_chance.rs) tracks each slot's probability separately. On the first visit to an outcome, it chooses the largest probability.

Consider two terminal events returning 0 and 1 with probabilities 5/8 and 3/8. The exact afterstate value is 3/8. With one branch per event the first outcome returns 0. Split the zero event evenly into two branches of mass 5/16 each. The largest branch now returns 1. The [backup](../../design/estimation.md#chance-nodes) gives the afterstate estimate and the first outcome equal weight, producing **3/16 versus 11/16**. Every number is exactly representable in binary, and neither choice involves a tie. This explains one way the effect can arise. The panel results include all later allocation, backup, and rounding effects as well.

## Does the Effect of Pooling Change?

For each policy pair, the loss L is the positive part of the drop in return from eight to 128 visits. R is the loss under S minus that under AB. Positive R means that pooling reduced this loss. The primary contrast is R under N minus R under M. The table gives paired means ± standard errors over all 256 fits per row. Values are in units of task return.

| Task | Panel | R under N | R under M | N Minus M |
|---|---:|---:|---:|---:|
| FrozenLake | 9010 | 0.0005184 ± 0.0001717 | 0.0004003 ± 0.0001662 | 0.0001181 ± 0.0000853 |
| FrozenLake | 9011 | 0.0003242 ± 0.0001891 | 0.0001877 ± 0.0001780 | 0.0001365 ± 0.0000681 |
| Slippery cliff | 9010 | 0.0002181 ± 0.0003290 | 0.0001862 ± 0.0003281 | 0.0000319 ± 0.0000565 |
| Slippery cliff | 9011 | −0.0004355 ± 0.0003698 | −0.0004488 ± 0.0003678 | 0.0000133 ± 0.0000492 |
| Contracts | 9010 | 0.0406448 ± 0.0124591 | 0.0406448 ± 0.0124591 | 0 |
| Contracts | 9011 | 0.0381240 ± 0.0145235 | 0.0381240 ± 0.0145235 | 0 |

Merging preserved the direction of all six group means. The lake results suggest a larger reduction with the original slots. The cliff differences between representations were small next to their uncertainty, and the two cliff panels disagree on whether pooling reduced loss at all. Contracts uses one fitted payment mean per contract. The four representations of each model produced identical actions and inference counts on every fit.

A retrospective check shows why the small differences deserve caution. Only 16 and 14 of the 256 lake fits per panel had a nonzero primary contrast at the event tolerance. Omitting any one lake fit left the mean contrast positive in both panels. On cliff panel 9011, omitting seed 9011125 alone changed it from 0.0000133 to −0.0000029. All six primary contrast medians were zero.

To see why a reduction in loss can mislead, let G be the return under AB minus the return under S at one budget. The table splits the primary contrast into successive contributions and shows how the change to representation affects G. The U minus E term was zero throughout. The other two contributions sum to the primary contrast before rounding. Their sizes depend on the order of the interventions.

| Task | Panel | R, N Minus U | R, E Minus M | G8, N Minus M | G128, N Minus M |
|---|---:|---:|---:|---:|---:|
| FrozenLake | 9010 | 0.0000428 ± 0.0000481 | 0.0000753 ± 0.0000848 | −0.0001590 ± 0.0001225 | 0.0002150 ± 0.0001951 |
| FrozenLake | 9011 | −0.0000234 ± 0.0000455 | 0.0001599 ± 0.0000767 | −0.0002363 ± 0.0001203 | 0.0003677 ± 0.0001185 |
| Slippery cliff | 9010 | −0.0000381 ± 0.0000288 | 0.0000701 ± 0.0000561 | −0.0000237 ± 0.0000431 | 0.0000119 ± 0.0000684 |
| Slippery cliff | 9011 | −0.0000007 ± 0.0000381 | 0.0000140 ± 0.0000616 | −0.0000159 ± 0.0000360 | −0.0000207 ± 0.0000681 |

Mean G itself stayed positive at both budgets in all four grid groups under both N and M. A positive mean return change can coexist with a worse mean loss, as on cliff panel 9011. On Contracts, pooling left every eight-visit choice unchanged. Mean G128 was 0.01078 ± 0.01856 and −0.00094 ± 0.01990 in the two panels even though mean R was positive in both.

## Changes within a Fit

Each row below compares forms within one model at the same budget. Counts combine the two grids and both models. Per budget there are 2,048 policies covering 49,152 decisions, including those unreachable from reset. The two models of a fit share data. These counts describe the runs and carry no independence assumption. Gains and losses compare the second form with the first using a tolerance of 1e-9.

| Change | Visits | Actions Changed | Policies Changed | Gains | Losses | Ties |
|---|---:|---:|---:|---:|---:|---:|
| N → U | 8 | 156 | 152 | 52 | 88 | 12 |
| N → U | 128 | 101 | 100 | 47 | 41 | 12 |
| U → E | 8 | 0 | 0 | 0 | 0 | 0 |
| U → E | 128 | 0 | 0 | 0 | 0 | 0 |
| E → M | 8 | 348 | 331 | 161 | 145 | 25 |
| E → M | 128 | 294 | 283 | 74 | 181 | 28 |
| N → M | 8 | 274 | 263 | 113 | 132 | 18 |
| N → M | 128 | 260 | 252 | 61 | 165 | 26 |

The following examples were selected after the runs. They remain in all summaries.

- **Reversal.** Moving from N to M reversed the sign of R once on the lake and nine times on the cliff, excluding ties. At lake seed 9011206 S and AB had identical event support and slot counts. In N, S fell from 0.058031 to 0.051857 while AB scored 0.051857 at both budgets. The entire 0.006174 reduction in loss came from the worse short policy. In M, S scored 0.058031 twice and AB fell from 0.058031 to 0.051857. This reversed R to −0.006174. Only the reset action changed between representations in the affected policies.
- **Cancellation.** At lake seed 9011118 with AB and 128 visits, U changed the reset action from 2 to 3. Return fell from 0.058567 to 0.028014 with exactly 1,164 recurrent rows in each search. M returned to action 2. Comparing N and M alone misses the loss from redistributing probability.
- **Opposite outcomes.** At lake seed 9010095 with AB and 128 visits, merging changed action 0 to 1 at state 4 and cost 0.021876, the largest N to M loss at that budget. At 9010090, merging changed the reset action from 3 to 1 and gained 0.025748. On the cliff, 9010221 lost 0.004263 when the action at state 23 changed from 1 to 3.

## Replay and Work

The [historical records](../../../crates/bench/measurements/index.md#budget-support) identify twelve fits where AB added a duplicate slot. All original scores, search counts, action disagreement counts, and observations for S and AB matched the replay. Adding that slot in E changed long search work for S from 1,175 rows to 1,176 on lake seed 8980027 and from 4,699 to 4,698 on cliff seed 8981100. Neither policy changed. Merging all duplicates changed R only on cliff seeds 8981181 and 8981230 among the historical fits. Both retained positive R. The replay is separate from every table above.

The new panels used 3,276,800 observations, 401,408 initial rows, and 25,974,552 recurrent rows. The replay used 40,192 observations, 5,024 initial rows, and 328,430 recurrent rows. Merging saved 230 recurrent rows across the new panels compared with N. The eight-visit totals were identical. These counts omit conversion, pilot calibration, and scoring costs.

The [Rust checks](../../../crates/bench/compare/budget/slots.rs) compared event order and total mass exactly after model construction. The largest absolute one-step difference with the fixed critic was about 1.42e-14. No chance row became deterministic in the measured fits. A separate synthetic test covers that possibility.

## Reproduce and Inspect

Follow the [protocol](slot-cross-protocol.md#reproduce) to regenerate the [paired records](../../../crates/bench/measurements/index.md#budget-slot-cross). The [optional checker](../../../crates/bench/compare/budget/slot_cross.py) needs only the Python standard library.

```sh
python3 -B -S -m unittest discover -s crates/bench/compare/budget -p test_slot_cross.py
python3 -B -S crates/bench/compare/budget/slot_cross.py slot-cross-cases.csv \
  docs/performance/budget/data/support-cases.csv > slot-cross-summary.csv
cmp slot-cross-summary.csv docs/performance/budget/data/slot-cross-summary.csv
```

The [642 summary rows](../../../crates/bench/measurements/samples.md) (`data/slot-cross-summary.csv`) include all scores, work, loss frequencies, changes, and paired effects by task and panel. For example, `S_n_loss` reports loss under native S, with `positive` giving the count of budget drops. For `AB_nm_gain128`, the `minimum` and `min_seed` give the worst return change from N to M and its first seed. For `AB_nm_moves128`, `total` counts changed actions and `positive` counts affected fits. For `R_nm`, `G8_nm`, and `G128_nm`, the direction is the effect of pooling in N minus that in M.
