# Should a Longer Search Have to Improve the Next Move?

## Preregistration

The [switching experiment](switch.md#compare-with-simply-spending-more-visits) found a loss of 17.54567 when replacing eight visits with 128 on slippery cliff fit 8951177. Both existing selectors avoided that loss. This follow-up asks whether comparing the two proposed moves with the **same continuation** improves on choosing between complete policies at every decision. The historical fit motivates the question and contributes no observations.

Freeze two panels at seeds 8960000 through 8960255 and 8961000 through 8961255 on FrozenLake, the slippery cliff, and Contracts. Include every fit, even when the policies agree. Repeat the [original calibration](../../../examples/budget/tasks.rs) on seeds 510000 through 510063 outside the panels. Keep the original search, discount, and reward laws, including the cliff penalty and reset. Fit the transition model, critic, and verifier from three separate streams with 16 draws per estimated row. No real validation episodes enter the decision.

## Freeze the Actions

Run separate searches with eight and 128 visits at every decision state. Freeze their recommendations as policies 8 and 128. Use only these recommendations and the independent verifier to build the selectors below. With h transitions left, let Vᵢ(h, s) denote the value of continuing with policy i on the verifier. Start with zero at h = 0. Apply the learner discount of 0.9 and each outcome's task discount. All decisions use strict improvement. A tie keeps 8.

- **A** compares the two complete policies at reset with h = 512 and keeps its choice.
- **D** compares V₁₂₈(h, s) with V₈(h, s) at each decision, as in [the previous experiment](switch.md#two-decisions-from-one-pair-of-tables).
- **G** takes the action from 128 only if its expected reward plus discounted V₈(h − 1) exceeds V₈(h, s). Reconsider after every transition, including a return to the same state.

The [finite policy guard](../../../src/rl/mdp/_policy/_guard.rs) uses the same baseline continuation. Its general rule allows a move with equal value. Here the two policies are deterministic and the strict comparison preserves the original tie rule. On the verifier, G is at least as good as 8 up to rounding. If that holds with h − 1 steps left, following G after today's action can only improve on following 8 because all discounts are nonnegative. Today's check then gives the claim at h. This argument gives no ordering against 128 or D and no guarantee on the true task.

Consider a two-step example. Policy 8 takes five immediately. Policy 128 moves to another state where the two policies earn four and nine respectively. D takes the continuation worth 8.1. G keeps five because the same move followed by 8 is worth 3.6. Reversing the two later rewards reverses the advantage. The [checks](../../../tests/adaptive_reanalysis/budget/switch/guard.rs) also cover a misleading verifier, exact ties, and the first fixed point.

## Outcomes and Decision Rule

Lock every action before scoring the policies under the true transition law. Report expected discounted return from reset through 512 transitions. The sampling unit is a fit. For each reference R in D, A, 8, and 128, report the paired mean of G − R, its standard error from the sample variance, wins, losses, extreme differences and their seeds, and mean gains and losses over all fits. Use 1e-9 only for classifying events and checking numerical identities. Decisions and amounts use unrounded values.

Split each loss into upside forgone above 8 and additional downside below 8. Split each gain into recovered downside and additional upside. The four quantities are nonnegative. In the following formulas, B is the true return of 8 and positive(x) is max(x, 0).

```text
forgone = positive(R − max(G, B))    exposed = positive(min(R, B) − G)
saved   = positive(min(G, B) − R)    added   = positive(G − max(R, B))
G − R   = saved + added − forgone − exposed
```

The primary family consists of **G against D** on each of the two panels of each multistage task. In every group test whether wins are more frequent than losses. Conditional on the count of non-ties, use the upper binomial tail for the observed wins at probability one half. Assuming independent fits from the same distribution within a group, a cutoff of 0.05 / 4 per test bounds the probability of any false positive across the four tests by 5% via the union bound. A group with no non-ties has p = 1. The test addresses frequency. A rare large loss can reverse the mean.

Advance G for broader evaluation only if **all four groups** meet every condition below. Keep the default unchanged in this experiment.

1. The one-sided sign test passes the corrected cutoff.
2. Mean G − D exceeds twice its paired standard error. This is a descriptive magnitude check.
3. Mean downside relative to 8 does not increase, equivalently mean exposed is at most mean saved against D.
4. G requires no more verifier row backups or outcome terms in total than D.

All other comparisons are descriptive. Contracts is an irreversible choice with identical continuations after the opening. G, A, and D must agree on each fit. A failure of that control, the verifier guarantees, or the accounting checks invalidates the run.

## Cost and Reproduction

Both selectors share the same two searches, observations, and baseline table. Identical policies skip the verifier after fitting. Charge A and D for both complete policy tables. Charge G for the baseline table and one extra action backup per disagreement per layer through the baseline's first exact fixed point. Later G layers copy the last choices. Count a row and its outcome terms for every backup. When generating all selectors together, only the extra backups are incremental to D. Report table values, choice flags, and expected undiscounted decision lookups separately. A needs just one comparison at reset. All scoring, independent checks, and occupancy calculations are offline. These counts do not measure elapsed time.

```sh
cargo test --locked --release -p arbolearn --test adaptive_reanalysis 'budget::switch::guard::' -- --test-threads=1
cargo test --locked --release -p arbolearn --test adaptive_reanalysis guard_budget_fresh -- --ignored --nocapture --test-threads=1
```

The [experiment](../../../tests/adaptive_reanalysis/budget/switch/guard.rs) emits one `guard_fit` record per fit, one `guard_summary` per reference and group, and one `guard_verdict` for the full comparison. Empty verifier values identify identical policies. The `d_only` and `g_only` columns count state and horizon pairs where just that selector uses the move from 128. The lookup counts weight visits by their true probabilities under the deployed selector.

---

## Confirmation Results

**Keep the default unchanged.** Only cliff panel 8961 passed all four checks. G improved the mean on both cliff panels, but on 8960 it also increased the mean shortfall below the eight-visit policy. On FrozenLake neither panel cleared the sign or magnitude check. G used 42.3% fewer verifier row backups overall.

Each group contains 256 fits. Positive differences favor G. The lower column subtracts twice the paired standard error. Compare the one-sided p values with 0.0125. The sign test excludes ties, while the mean and standard error include every fit.

| Task | Panel | G − D ± SE | Lower | Wins | Losses | Ties | Sign Test | Worst G − D |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FrozenLake | 8960 | −0.0000169 ± 0.0001589 | −0.0003348 | 9 | 12 | 235 | 0.8083 | −0.0170163 |
| FrozenLake | 8961 | +0.0000129 ± 0.0002172 | −0.0004214 | 10 | 11 | 235 | 0.6682 | −0.0285177 |
| Slippery cliff | 8960 | +0.0015632 ± 0.0002529 | +0.0010573 | 131 | 68 | 57 | 4.71e−6 | −0.0083348 |
| Slippery cliff | 8961 | +0.0016547 ± 0.0002417 | +0.0011714 | 146 | 56 | 54 | 9.55e−11 | −0.0193072 |

G and D differed at some state and horizon on 613 fits. Only 443 had reset returns differing by more than 1e-9. The Contracts control passed on all 512 fits. The verifier and accounting checks passed.

### Why the Two Cliff Panels Differ

The four middle columns split the mean gains and losses against D around the return of 8. The last column measures the change in mean shortfall below 8, equal to exposed minus saved. Positive values fail the downside check.

| Task | Panel | Saved | Added | Forgone | Exposed | Change in Shortfall |
|---|---:|---:|---:|---:|---:|---:|
| FrozenLake | 8960 | 0.0000016 | 0.0002455 | 0.0002294 | 0.0000346 | +0.0000330 |
| FrozenLake | 8961 | 0.0000692 | 0.0003063 | 0.0003599 | 0.0000026 | −0.0000666 |
| Slippery cliff | 8960 | 0.0002749 | 0.0019597 | 0.0003166 | 0.0003549 | +0.0000799 |
| Slippery cliff | 8961 | 0.0003945 | 0.0018417 | 0.0002741 | 0.0003073 | −0.0000872 |

On cliff panel 8960, G fell below 8 on 55 fits and D on 52. Mean shortfall rose from 0.0005274 to 0.0006073. On 8961 each fell below 8 on 50 fits, yet G reduced the mean shortfall from 0.0005976 to 0.0005105. Counts alone miss this difference.

- **Extra downside.** On cliff fit 8960147, the verifier valued G at −9.97391 and both D and 8 at −9.97852. On the true task D matched 8 at −9.96251. G earned −9.97037, losing 0.00786.
- **Forgone upside.** On FrozenLake fit 8961070, the verifier forecast 0.10427 for G and 0.10264 for D. G earned 0.04022, above the 0.03121 of 8 but below D's 0.06874. This was the largest loss against D. Even on the passing cliff panel, fit 8961146 lost 0.01931 against D while still improving on 8.
- **A profitable combination.** On cliff fit 8960139, D matched 128 at −9.97924. G reached −9.95259, beating both D and the −9.97454 of 8.

### Compare with the Other Baselines

These differences are descriptive paired means with their standard errors. G beat both fixed budgets on 350 fits and fell below both on 17.

| Task | Panel | G − A | G − 8 | G − 128 |
|---|---:|---:|---:|---:|
| FrozenLake | 8960 | +0.0002539 ± 0.0002245 | +0.0073422 ± 0.0006250 | −0.0002699 ± 0.0003670 |
| FrozenLake | 8961 | +0.0001588 ± 0.0003047 | +0.0067721 ± 0.0006132 | −0.0002200 ± 0.0003763 |
| Slippery cliff | 8960 | +0.0027326 ± 0.0002895 | +0.0322340 ± 0.0214659 | +0.0482008 ± 0.0428858 |
| Slippery cliff | 8961 | +0.0046759 ± 0.0017425 | +0.0357211 ± 0.0184646 | +0.0260973 ± 0.0169007 |
| Contracts | 8960 | 0 | +0.0582001 ± 0.0187578 | +0.0189640 ± 0.0137288 |
| Contracts | 8961 | 0 | +0.0581059 ± 0.0190502 | −0.0226806 ± 0.0134970 |

Cliff fit 8960082 alone contributed 89.0% of the net gain over 128 in panel 8960. Policy 128 earned −20.93820, D earned −9.95660, and G earned −9.95447. The gain over D on that fit was just 0.00213. On Contracts fit 8961084 the verifier priced both proposals at 3.9375. All three selectors kept 8 and missed a true gain of 1.81781.

## Measured Work

The table sums both panels per task. Lookup counts are expected decisions per episode among the fits with distinct policies. D and G both skip the tables for identical policies.

| Task | Distinct Pairs | D Rows | G Rows | D Terms | G Terms | D Lookups | G Lookups |
|---|---:|---:|---:|---:|---:|---:|---:|
| FrozenLake | 395 | 1,916,849 | 1,057,617 | 5,744,283 | 3,168,973 | 24.88 | 24.86 |
| Slippery cliff | 512 | 11,078,429 | 6,454,967 | 33,188,001 | 19,338,248 | 88.75 | 87.10 |
| Contracts | 79 | 473,040 | 262,800 | 473,040 | 262,800 | 512.00 | 512.00 |

Across all fits D needed 13,468,318 rows and 39,405,324 outcome terms. G needed 7,775,384 rows and 22,770,021 terms. Building both together added 1,078,465 rows and 3,180,045 terms to D because the two selectors shared the baseline table. G stored half as many continuation values as D. Both retained one choice flag per state and horizon.

The searches shared 50,176 initial rows and used 200,697 recurrent rows at eight visits and 3,044,218 at 128. Each of the three observation streams supplied 1,638,400 draws, excluding calibration. Fitting the verifier on demand for 986 distinct policy pairs would require 1,500,608 draws.

## Archived Checks

The [1,536 fit records](../../../crates/bench/measurements/index.md#budget-verification) retain every fit, including failures. Join the [24 comparisons](../../../crates/bench/measurements/index.md#budget-verification) by panel and task. Each comparison also identifies its reference. The archive appends tie counts, the lower descriptive check, the change in shortfall, and space-separated win and loss seeds. Negative differences always favor the reference.

An independent calculation from the fit records reproduced all summaries and the decision to stop. It used sample standard deviations for the paired errors and integer binomial coefficients for the sign probabilities. It also checked the four components against the changes in positive gains above 8 and shortfalls below 8, the verifier inequalities at reset, and the work totals.
