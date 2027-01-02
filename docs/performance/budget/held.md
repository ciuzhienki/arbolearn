# Can an Independent Model Resolve Tied Returns?

On two new slippery cliff panels, a verifier recovered **68 missed improvements and accepted 41 new losses**. Mean regret fell on both panels. Evaluating the search model itself also helped on average. The evidence for paying for a separate verifier is weak. Keep the default unchanged.

The [follow-up on two halves of the verifier](split.md#confirmation-results) tested whether requiring both halves to favor a switch could prevent those losses. It kept the same observation budget and compared two rules with identical evaluation costs.

## Switch Only on Missing Evidence

The [previous experiment](omit.md#what-two-zero-means-hide) found that distinct policies could disagree on actions yet tie on every paired return. This experiment keeps any evidence from real episodes, even a single large gain.

The [preregistration](../../../tests/adaptive_reanalysis/budget/verify/omit/held.rs#L1-L9) covers 6,240 fits, including 1,536 new fits and 4,704 historical fits. Freeze separate 8- and 128-visit policies at every decision state. Compare them on [two blocks of 64 paired episodes](verification.md#compare-frozen-policies-from-reset) from the true reset state. Each pair shares transition, payment, and survival draws. An event means a nonzero difference in episode return. Returning to the start within a trajectory adds no pair.

- **Raw** switches to 128 visits if the pooled gain is strictly positive.
- **Held** consults the [third independent model](../../../examples/budget/tasks.rs) only when distinct policies produce 128 zero differences. Switch if the 128-visit policy has a strictly higher expected return from reset on that model. Otherwise follow Raw, including when positive and negative differences cancel. Identical policies skip verification.

Search and verification share the underlying task. The transition model for search, the critic, and the verifier each use a separate stream of observations. The verifier evaluates two **whole policies**. The optimal continuation at a single sampled state would answer [a different question](dependence.md#one-sampled-action-and-the-whole-policy).

After fixing the choices, [evaluate both policies](../../../tests/adaptive_reanalysis/budget/verify/omit.rs#L217-L247) under the true transition law. Let `Δ = J128 − J8` denote the difference between their [returns from reset](../../../tests/adaptive_reanalysis/budget/verify.rs#L71-L86). Identical policies share one evaluation. Every policy evaluation uses 512 decisions, discount 0.9, and task discounts. The primary measure includes every fit, even when the policies agree.

```text
Regret = max(Δ, 0) − switch × Δ
D = Regret(Held) − Regret(Raw) = −Δ on a new switch, 0 otherwise
Mean D = mean added loss − mean recovered gain
Paired SE = sample standard deviation of D / √n
```

## Confirmation Panels

Each task has 256 fits per panel. Seeds start at 8930000 and 8931000. The prior scale still uses the pilot at 510000 through 510063. A loss is a harmful switch and a miss is a rejected improvement. Counts show Raw / Held. All means in this table include unchanged policies.

| Panel | Task | Consultations | Raw Regret | Held Regret | Mean D ± SE | Losses | Misses |
|---|---|---:|---:|---:|---:|---:|---:|
| 8930 | FrozenLake | 7 | 0.0029337 | 0.0029150 | −0.0000187 ± 0.0000182 | 8 / 8 | 57 / 55 |
| 8931 | FrozenLake | 15 | 0.0018503 | 0.0018136 | −0.0000368 ± 0.0000439 | 10 / 11 | 47 / 42 |
| 8930 | Slippery cliff | 142 | 0.0029487 | 0.0026867 | −0.0002620 ± 0.0001488 | 23 / 45 | 68 / 36 |
| 8931 | Slippery cliff | 147 | 0.0071924 | 0.0068696 | −0.0003228 ± 0.0001666 | 28 / 47 | 72 / 36 |
| 8930 | Contracts | 0 | 0 | 0 | 0 | 0 / 0 | 0 / 0 |
| 8931 | Contracts | 1 | 0.0000197 | 0.0000197 | 0 | 0 / 0 | 1 / 1 |

No confirmation row increased mean regret, satisfying the preregistered screen. Each decrease was smaller than two paired standard errors on its own panel. A reduction in mean regret still permits a higher frequency of harm.

- **FrozenLake.** Seven recoveries included +0.01104 at 8931187. The one new loss was 0.00204 at 8931007. Only 22 fits consulted the model.
- **Slippery cliff.** The 109 new switches recovered 0.30320 in total and lost 0.15349. Losses rose from 51 to 92. The best recovery at 8931154 gained 0.01683. At 8931092 the verifier forecast +0.01265 but switching lost 0.01116.
- **Contracts.** At 8931136 both the real pairs and the independent model tied. The search model predicted +1.6875. The true gain was only 0.00503. Only this fit triggered verification.

## Separate Sample Noise from Model Error

On the cliff, 386 fits had no event in the first real block. Of these, 97 had an event in the second. Of the remaining 289, 288 reached a state where the policies chose different actions. Only one fit never reached a disagreement.

Two diagnostic rules use the same triggers. **Fit** computes the expected gain on the dynamics used during search. **Sample** runs 128 new paired episodes on the independent verifier. Flip seed bit 62 before the usual validation seed transformation to separate these draws from the real episodes. Neither rule influences Held.

The following descriptive comparison pools both new panels within each task. A negative regret difference favors Held. The policy estimates use all 512 fits per task. All rules have the same search and real episode budgets. Their [extra model costs](#cost) differ.

| Task | Held Minus Raw ± SE | Held Minus Fit ± SE | Held Minus Sample ± SE |
|---|---:|---:|---:|
| FrozenLake | −0.0000277 ± 0.0000237 | −0.0000005 ± 0.0000004 | −0.0000059 ± 0.0000100 |
| Slippery cliff | −0.0002924 ± 0.0001116 | −0.0000988 ± 0.0001044 | −0.0005068 ± 0.0001271 |
| Contracts | 0 | +0.0000098 ± 0.0000098 | 0 |

For consulted fits only, let H be the expected gain on the verifier and S its sampled gain. The sampling error `x = S − H` and model error `y = H − Δ` add to `S − Δ`. Keep the cross term when decomposing mean squared error (MSE). Fit MSE compares the expected gain on the search model with Δ.

| Task | Fits | Sampling MSE | Model MSE | Twice the Mean Product | Total MSE | Fit MSE |
|---|---:|---:|---:|---:|---:|---:|
| FrozenLake | 22 | 0.00001187 | 0.00000899 | −0.00001375 | 0.00000710 | 0.00002141 |
| Slippery cliff | 289 | 0.00601207 | 0.00010604 | −0.00033193 | 0.00578618 | 0.00022103 |
| Contracts | 1 | 0 | 0.00002531 | 0 | 0.00002531 | 2.83070277 |

On the cliff, the mean signed error was +0.000523 for the verifier and −0.007150 for the search model. Sampling the verifier added a mean error of −0.009439. A single event of −99 at 8931241 accounted for 28.8% of the squared sampling error across both cliff panels. Held and Sample both correctly rejected the switch on that fit.

The verifier simulations had no event on 181 of those 289 fits. Held switched on 74 of them, gaining on 46 and losing on 28. Both 8931154 and 8931092 fell in this group. Evaluating the expected return resolves the sampling uncertainty on a given model. It still leaves errors in the model itself.

## Historical Replay

The seven known panels start at 540000, 550000, 8370000, 8910000, 8911000, 8920000, and 8921000. Each contributes 256 fits per task except 837, which contributes 32. The 4,704 records match the earlier [omission study](omit.md) on the shared raw decisions, episode scores, costs, and true values. These panels informed the design.

| Task | Consultations | Mean D ± SE | New Losses | Recoveries |
|---|---:|---:|---:|---:|
| FrozenLake | 95 | −0.0000633 ± 0.0000231 | 4 | 27 |
| Slippery cliff | 856 | −0.0009359 ± 0.0003937 | 151 | 197 |
| Contracts | 0 | 0 | 0 | 0 |

On FrozenLake panel 8910 the sole new switch lost 0.000144. On the cliff, Held recovered 0.40367 at 540152 and lost 0.07460 at 550080. At 8921074 a single real pair gained 99. Held preserved Raw's choice and the [gain of 2.88174](omit.md#a-rare-gain-on-the-cliff).

## Horizon and Sign Stability

[Dynamic programming](../../../src/rl/mdp/_policy.rs) starts with a zero continuation. It stops after 512 steps or earlier when the entire next value vector equals the previous one in binary64. A [regression](../../../tests/adaptive_reanalysis/budget/verify/omit/held/checks.rs) places the first reward at step 513. That reward cannot break a tie.

For comparison with continuing these same policies indefinitely, each reward has magnitude at most 100 and task discounts are at most one. The discarded tail of a policy **difference** is bounded by `2 × 100 × 0.9^512 / (1 − 0.9)`, below 7.47e-21. This bound covers truncation alone. It gives no guarantee against rounding or model error.

Across 1,263 consultations, 65 verifier differences were exactly zero in binary64. They kept the incumbent. The smallest nonzero magnitude was 2.606e-8 on FrozenLake at 8931222. Requiring a gain above 1e-9 would leave all verifier decisions unchanged. Switching on the 65 exact ties would recover two gains and add three losses. Twelve nonzero true differences were within 1e-9, all outside the trigger. Loss and recovery labels use this tolerance. Means and decisions use the unrounded values.

## Cost

One fit uses 16 observations per legal state and action on the grids or 16 payments per contract. That gives 704, 2,368, and 128 observations per model on FrozenLake, the cliff, and Contracts respectively.

| Panels | Fits | Fitted Draws | Critic Draws | Verifier Draws as Run | Verifier Draws on Demand |
|---|---:|---:|---:|---:|---:|
| Confirmation | 1,536 | 1,638,400 | 1,638,400 | 1,638,400 | 699,968 |
| Historical | 4,704 | 5,017,600 | 5,017,600 | 5,017,600 | 2,093,888 |

All rules share the fitted dynamics and critic. The generator already collected the third model's `held_fit_draws`. Reusing it takes no further observations. Starting without that model and fitting only on demand would cost `held_demand_draws`. Count only one of those two verifier columns. These samples require access to individual state and action pairs. The separate pilot costs 204,800 observations per model each time the panel suite fits its prior scale.

The shared searches and real verification run once. Real steps count both policies in both blocks.

| Panels | Initial Rows | Recurrent at 8 | Recurrent at 128 | Real Pairs | Real Steps | Survival Draws |
|---|---:|---:|---:|---:|---:|---:|
| Confirmation | 50,176 | 200,694 | 3,042,973 | 124,416 | 2,236,869 | 2,210,786 |
| Historical | 153,664 | 614,632 | 9,323,128 | 391,040 | 7,035,932 | 6,948,304 |

Held adds two policy evaluations per consultation. The row and outcome limits describe the same evaluations. Live rows exclude terminals. Outcome terms count branches of the selected actions. Early convergence can reduce actual work.

| Panels | Model | Calls | Row Cap | Live Row Cap | Outcome Term Cap |
|---|---|---:|---:|---:|---:|
| Confirmation | Held | 624 | 14,574,592 | 11,206,656 | 33,539,072 |
| Confirmation | Fit diagnostic | 624 | 14,574,592 | 11,206,656 | 33,547,776 |
| Historical | Held | 1,902 | 43,630,592 | 33,502,208 | 100,361,728 |
| Historical | Fit diagnostic | 1,902 | 43,630,592 | 33,502,208 | 100,320,768 |

Sample adds 39,936 simulated pairs, 785,860 model steps, and 784,389 survival draws on confirmation. Replay adds 121,728 pairs, 2,364,742 steps, and 2,358,233 survival draws. Both diagnostics, preparation of the reference labels, and one final true policy comparison per fit are outside the cost of deploying Held.

## Reproduce

```sh
cargo test --locked --release -p arbolearn --test adaptive_reanalysis held_ties_ -- --ignored --nocapture --test-threads=1
```

Use `held_ties_fresh` or `held_ties_history` to run one suite. Strip the `held_fit,` and `held_summary,` prefixes into separate files and keep each header once. The [27 summaries](../../../crates/bench/measurements/index.md#budget-verification) start with all 47 [reported fields](../../../tests/adaptive_reanalysis/budget/verify/omit/held/report.rs). Additional columns give cost totals, sign checks, mean errors, and space-separated seed lists for each rule's losses and misses. They also identify new harms, recoveries, remaining misses among consultations, exact verifier ties, and tiny nonzero true differences.

Group by task and panel. The means for loss, recovery, and available gain use all fits, with zero contribution outside consultations. Available gain counts every positive Δ among consultations. Error means use only consultations. An empty error field means no consultation. Empty seed lists and zero worst-case seeds indicate no qualifying case.
