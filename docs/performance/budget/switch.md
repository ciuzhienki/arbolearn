# Choose a Search Budget at Reset or at Each Decision?

## Preregistration

The [verifier split](split.md) sometimes prevented a loss but also rejected useful changes to the complete controller. Test whether a controller can keep useful moves from **both** budgets. This experiment compares two uses of the same independent model. It uses no real validation episodes or sign threshold beyond strict improvement.

Freeze two fresh panels at **8950000 through 8950255** and **8951000 through 8951255** on FrozenLake, the slippery cliff, and Contracts. Each of the six groups contains 256 independent fits. Reuse the prior calibration at 510000 through 510063. Exclude calibration from all scores. Freeze the original 8-visit and 128-visit policies from separate MCTS runs at every decision state. Keep the [three observation streams](held.md#cost) at 16 draws per row. Search uses only the fitted dynamics and critic. The third stream supplies the verifier.

## Two Decisions from One Pair of Tables

Let h count the remaining transitions. For each policy i, compute verifier values Vᵢ(h, s) from a zero tail. Use h from 1 to 512, learner discount 0.9, and the task discounts. No oracle information enters selection. Equal scores retain the 8-visit policy.

- **A** chooses the better complete policy at reset with h = 512. It follows that policy to the end.
- **D** chooses the action of the policy with the larger Vᵢ(h, s) at each state and time. Reduce h by one after every transition, including a return to the same state.

Use [policy restriction and countdown](../../design/equivalence.md#retain-moves-from-several-searches) with each policy alone. Layer zero holds a zero continuation. Asking for 513 layers exposes continuations for exactly 0 through 512 transitions. Reading the action values at the last layer would add a transition. Check the two endpoint values against direct 512-step evaluation. For any extension of these policies past the horizon, each reward has magnitude at most 100 and each task discount is at most one. The discarded tail of a policy difference has magnitude at most `2 × 100 × 0.9^512 / (1 − 0.9) < 7.47e-21`. This only bounds omitted rewards.

On the model supplying these tables, D is at least as valuable as both policies, up to rounding. At h = 0 their values agree. At each later h the selected action has the larger policy value under its own continuation. Following D afterwards preserves or improves that continuation by induction. This guarantee applies to the verifier. The real task may have a different transition law.

## Measure Opportunity and Loss

Lock A and D before using the true task. Let A and D also denote their true expected returns from reset. Compute four references at the same horizon.

- **E** takes the better true return of the two complete policies.
- **S** uses the same switching procedure as D with true policy values.
- **U** optimizes over the two proposed actions at every state and remaining time under the true law.
- The two original policies supply the gain or loss of increasing the budget unconditionally.

In exact arithmetic U ≥ S ≥ E ≥ A and U ≥ D. The identity below separates the opportunity to recombine moves, a mistake when choosing one complete policy, and the unused opportunity under D.

```text
D − A = (U − E) + (E − A) − (U − D)
U − D = (U − S) + (S − D)
```

The last signed term can be negative. Even the rule using exact policy values need not find the best combination of proposed actions.

To locate losses, set W(h, s) to the maximum of the two **true** policy values. At each decision visited by D, compare its true action value followed by W(h − 1) to W(h, s). Weight by the probability of reaching that decision and all preceding discounts. These contributions telescope to D − E. Sum their positive and negative parts separately. Distinguish the initial decision, later visits to reset, and visits to other states. Keep each fit as one observation.

## Decision Criteria

The primary measure is D − A. Report its mean and paired standard error over every fit in each task and panel, including identical policies. Claim a consistent improvement only if all four multistage groups have positive means and the lower endpoint of the descriptive mean ± two standard errors is positive in each. A negative mean in any group rejects a general benefit. Any individual loss refutes a guarantee on the true task. Record all losses, gains, and opportunity costs. Event labels use the existing 1e-9 tolerance. Use unrounded values for decisions and means.

Contracts has one irreversible choice. A and D must agree in realized policy value on every fit, and U must equal E. A failure of this control, the same-model guarantee, the horizon check, or either accounting identity invalidates the experiment.

## Costs

Identical policies skip the verifier. Otherwise A and D share the two tables and their observation budget. Each table has at most 512 sweeps. Count actual sweeps through the first exact fixed point, live rows, and outcome terms. The common upper limit across all fits is 29,884,416 live row backups. Keep model fitting, MCTS rows, and offline reference evaluations separate.

A can discard intermediate layers and retain one choice. D pays for extra comparisons at states with different actions, a table of choices, and one lookup per real decision. Report the expected number of lookups without discounting under the actual deployed policy. No timing equivalence follows from equal model work.

## Reproduce

```sh
cargo test --locked --release -p arbolearn --test adaptive_reanalysis 'budget::switch::checks::' -- --test-threads=1
cargo test --locked --release -p arbolearn --test adaptive_reanalysis switch_budget_fresh -- --ignored --nocapture --test-threads=1
```

The [experiment](../../../tests/adaptive_reanalysis/budget/switch.rs) prints one `switch_fit` record per fit and one `switch_summary` record per task and panel. Remove the two [prefixes](../../../tests/adaptive_reanalysis/budget/switch/report.rs) into separate CSV files. The [synthetic cases](../../../tests/adaptive_reanalysis/budget/switch/checks.rs) exercise both strict improvement and a failure below both complete policies.

The generator collects `held_fit_draws` even if the policies agree. Fitting the verifier only when they differ would cost `held_demand_draws` instead. Each `table_values` entry is one binary64 value and each `d_flags` entry is one byte, excluding container overhead. The table size describes construction. Only the flags and the original policies are necessary to execute D. `expected_different` counts actions differing from A on the states visited by D. All expected visits, oracle returns, independent horizon checks, and attribution calculations are offline measurements.

---

## Confirmation Results

**The experiment missed the criterion for general use.** Choosing at each decision improved the mean over choosing once on all four multistage groups. Both cliff groups cleared the two-standard-error criterion. Neither FrozenLake group did. The six synthetic checks, both horizon checks, the model guarantees, and the accounting identities passed. Contracts gave the same returns for A and D on all 512 fits, with U equal to E.

Each row includes 256 fits. Positive D − A favors choosing again. The lower column subtracts twice the paired standard error from the mean. This is the preregistered descriptive check. Wins and losses compare D to A. The last two columns compare D with both original policies on the same fit.

| Task | Panel | D − A ± SE | Lower | Wins | Losses | Above Both | Below Both |
|---|---:|---:|---:|---:|---:|---:|---:|
| FrozenLake | 8950 | +0.0001894 ± 0.0001770 | −0.0001645 | 15 | 13 | 7 | 1 |
| FrozenLake | 8951 | +0.0001446 ± 0.0001657 | −0.0001867 | 16 | 10 | 7 | 1 |
| Slippery cliff | 8950 | +0.0038830 ± 0.0018712 | +0.0001407 | 99 | 33 | 78 | 4 |
| Slippery cliff | 8951 | +0.0019823 ± 0.0006497 | +0.0006829 | 107 | 24 | 89 | 4 |
| Contracts | 8950 | 0 | 0 | 0 | 0 | 0 | 0 |
| Contracts | 8951 | 0 | 0 | 0 | 0 | 0 | 0 |

The 80 individual losses rule out guaranteed improvement on the true task. D beat both original policies 181 times and trailed both ten times. Three further cliff differences from A had magnitude at most 1.07e-14. They contribute to the means and count as ties.

### Compare with Simply Spending More Visits

The first difference measures the unconditional change from eight to 128 visits. The second compares switching with always using 128 visits. Each comparison uses the true 512-step returns. Both selectors performed worse on average than the 128-visit policy on both FrozenLake panels.

| Task | Panel | 128 Minus 8 ± SE | Larger Search Losses | D Minus 128 ± SE |
|---|---:|---:|---:|---:|
| FrozenLake | 8950 | +0.006285 ± 0.000602 | 27 | −0.000471 ± 0.000304 |
| FrozenLake | 8951 | +0.008336 ± 0.000692 | 23 | −0.001329 ± 0.000423 |
| Slippery cliff | 8950 | +0.059033 ± 0.054299 | 150 | +0.027957 ± 0.019216 |
| Slippery cliff | 8951 | −0.070988 ± 0.072060 | 167 | +0.094301 ± 0.070703 |
| Contracts | 8950 | +0.071142 ± 0.030529 | 22 | +0.025180 ± 0.013388 |
| Contracts | 8951 | +0.044549 ± 0.023923 | 15 | +0.008847 ± 0.016337 |

On cliff panel 8950 the larger search lost on 150 fits but gained 9.55243 at 8950090 alone. That fit supplied 63.2% of the net improvement. On panel 8951 the loss of 17.54567 at 8951177 accounted for 96.5% of the net decrease. Both A and D kept the better return on these two fits. Choosing again added nothing there. Both examples remain in the estimates.

The [action replay](tails.md) traces the loss at 8951177 to a missing fall in the fitted model. Restoring one move recovers 17.54198. A [test of reusing critic observations](pooled.md#confirmation-results) reduced mean budget losses in six fresh groups. Only three passed its decision criterion.

A [follow-up with a common continuation](guard.md#confirmation-results) compared both moves followed by the eight-visit policy. It used fewer verifier backups and improved the mean over D on both fresh cliff panels. Only one of the four multistage groups passed all checks.

## Where Switching Helped

The remaining comparisons pool both panels within each task for diagnosis. Each mean includes all 512 fits. The first two columns measure the potential gain over the better complete policy and the amount A lost to that policy. Subtract the third column to recover D − A. The last two columns partition the unused opportunity U − D.

| Task | U − E | E − A | U − D | U − S | S − D |
|---|---:|---:|---:|---:|---:|
| FrozenLake | 0.0005855 | 0.0017060 | 0.0021244 | 0.0002778 | 0.0018467 |
| Slippery cliff | 0.0066096 | 0.0023579 | 0.0060347 | 0.0028821 | 0.0031526 |
| Contracts | 0 | 0.0255923 | 0.0255923 | 0 | 0.0255923 |

On the cliff, combining proposed actions could beat both complete policies on **466 of 512** fits. On FrozenLake this was possible on **57 of 512**. Even the switching rule with true policy values fell short of the best combination on average. The fitted verifier sometimes chose a better combination by chance. D exceeded S on 58 cliff fits and nine FrozenLake fits.

### Which Visits Contributed Losses?

These contributions compare D with the better complete policy E. Subtract all three loss columns from the positive column to recover D − E. The terms use the true policy values W and the state probabilities under D. A and D always take the same opening action. An initial loss here means that their shared opening fell short of W.

| Task | Positive | First Decision Loss | Return to Start Loss | Other State Loss | D − E |
|---|---:|---:|---:|---:|---:|
| FrozenLake | 0.0003402 | 0.0001138 | 0.0001897 | 0.0015757 | −0.0015390 |
| Slippery cliff | 0.0040778 | 0 | 0 | 0.0035030 | +0.0005748 |
| Contracts | 0 | 0.0255923 | 0 | 0 | −0.0255923 |

All negative cliff contributions arose away from the start. Those states accounted for 83.8% of the negative FrozenLake contributions. Counting each visit as an independent example would overstate the number of fits supporting these results.

- **A profitable change.** At cliff seed 8950153 the two policies returned −16.72018 and −16.36507. D raised the second score to −15.96172. Positive contributions of 0.41805 outweighed 0.01470 in later losses. This fit supplied 40.6% of the net improvement over A in panel 8950.
- **A misleading forecast.** At FrozenLake seed 8951049 the verifier predicted 0.03591 for A and 0.04129 for D. True return fell from 0.04738 to 0.02841. The largest individual negative contribution occurred at state 10 with 506 decisions left. In total, later states cost 0.01897.
- **Below both policies.** At cliff seed 8951004 D lost 0.00448 relative to A and 0.00355 relative to the weaker complete policy. The largest negative contribution occurred at state 21 with 485 decisions left.
- **A shared error.** At contract seed 8950110 both verifier estimates were 4.5. The tie kept the short search and lost 1.35515 relative to the longer one. Agreement of the two rules on this task follows from the irreversible choice. It gives no guarantee that the verifier ranks contracts correctly.

## Model Work and Deployment

Across the six groups the searches consumed 50,176 initial rows, 200,695 recurrent rows at eight visits, and 3,043,761 at 128 visits. The generator collected 1,638,400 observations for each of the three models. Fitting the verifier only on the 1,000 distinct policy pairs would replace its 1,638,400 observations with 1,500,096. The prior pilot used a further 204,800 observations per model. No paired real episodes entered selection.

The shared tables required 13,590,559 live row backups before the fixed points or horizon. The first four numeric columns below are totals across both panels. The comparison count covers only the additional value comparisons for D. The final two columns give expected decisions per episode **among fits with distinct policies**, without discounting. A different action means D departed from the action A would take in the same state.

| Task | Distinct Fits | Live Rows | Outcome Terms | D Comparisons | D Lookups | Different Actions |
|---|---:|---:|---:|---:|---:|---:|
| FrozenLake | 391 | 1,932,469 | 5,786,884 | 356,352 | 24.63 | 0.19 |
| Slippery cliff | 512 | 11,077,356 | 33,170,728 | 1,584,128 | 89.42 | 2.86 |
| Contracts | 97 | 580,734 | 580,734 | 49,664 | 512.00 | 0 |

The largest construction used 393,984 bytes for the two value arrays across all horizons, plus 24,576 bytes for flags. These counts exclude allocation and container overhead. A requires only one comparison at reset and no flags. The 512 contract lookups never changed the action. This test measured model work and expected access counts. It cannot establish a latency improvement.

## Archived Checks

The [six summaries](../../../crates/bench/measurements/index.md#budget-verification) retain the original 34 fields, cost totals, additional comparison counts, and seeds for failures of the longer search and of the reset choice. The [1,536 fit records](../../../crates/bench/measurements/index.md#budget-verification) preserve true scores, verifier scores, occupancy contributions, and the location and magnitude of the largest individual loss. Use task, panel, and seed together. Blank verifier fields indicate identical policies. Blank locations indicate no negative term.

All summary fields and failure lists were recalculated from the fit records before archiving. Subtract `a` from `d` for the primary comparison. Use `max(j8, j128)` for E. The `held_d` column evaluates the frozen switching rule on the verifier for the same-model check. It has no role in the decision.
