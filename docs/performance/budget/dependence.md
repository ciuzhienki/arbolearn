# What Repeated Samples and Ties Can Explain

On the slippery cliff, the sampled action stayed the same in **267 of 333** historical fits where the larger search lost return. In the later [survival experiment](survival.md), the entire net increase in harmful cliff switches came from fits where both validation blocks averaged zero. We chose these comparisons after seeing the results on the fixed panels. A [preregistered follow-up](omit.md) tests whether a switch survives removing the best pair and records how often individual pairs tie.

## One Sampled Action and the Whole Policy

The [task generator](../../../examples/budget/tasks.rs#L158-L178) samples a decision state uniformly. The [search](../../../examples/budget/audit.rs#L269-L309) builds separate 8- and 128-visit policies at every decision state. Both budgets reuse a single compiled graph per fit. Each search starts a new tree and pays for its own inference rows. Define `Δ = J128 − J8` using exact expected return from reset under the true dynamics for 512 decisions with discount 0.9 and the task discounts.

On panels 54 and 55, each task has 512 fits. Losses count fits with `Δ < −1e-9` before screening. The share divides the sum of `−Δ` on losses with the same sampled move by the sum on all losses. The last column counts losses where the sampled move also got worse under optimal continuation (`optimal_gap < −1e-9`).

| Task | Losses | Same Sampled Move | Share of Lost Return | Worse Sampled Move |
|---|---:|---:|---:|---:|
| FrozenLake | 66 | 59 | 88.37% | 5 |
| Slippery cliff | 333 | 267 | 99.63% | 48 |
| Contracts | 34 | 0 | 0% | 34 |

The [comparison](../../../tests/adaptive_reanalysis/budget.rs#L80-L112) separates two effects.

- **Later decisions.** From the same sampled state, taking the new move once and following the old policy helped on eight cliff fits where replacing the whole policy hurt. At seed 540184, `first_gap` was +0.000335 and `whole_gap` was −0.000894. FrozenLake and Contracts showed no such reversal.
- **Starting state.** At cliff seed 550223, both policies chose action 2 at state 10. The whole policy gained 0.46967 from there and lost 82.49110 from reset. State 36 contributed −82.5 to the reset change. The share above groups fits by the sampled move. It cannot assign a loss to that state.

## What a Second Block Adds

For distinct policies, the [validator](../../../tests/adaptive_reanalysis/budget/verify.rs#L148-L193) runs two blocks of 64 episode pairs on the true task. The blocks use separate random streams. Within a pair both policies share the same draws. Let `x1` and `x2` be the raw mean gains. The [rule](../../../tests/adaptive_reanalysis/budget/verify/control.rs#L57-L68) switches only for a positive score.

```text
Regret R(x) = max(Δ, 0) − Δ × 1[x > 0]
Copied      = (R(x1) + R(x2)) / 2
Pooled      = R((x1 + x2) / 2)
```

Using the same block twice leaves its decision unchanged. Averaging the two possible regrets gives the expected cost of picking one block at random and repeating it. That counterfactual uses 64 distinct pairs. Pooling uses 128. The comparison reuses existing observations and adds no simulations. These single-agent tasks have no opponent identities, so this cannot measure the effect of facing the same opponent twice.

The new panels (8910 and 8911) have 512 fits per task. Historical panels (54, 55, and 837) have 544. Identical policies contribute zero. The last column gives the mean paired difference and its standard error (SE) across fits.

| Panels | Task | Copied | Pooled | Copied Minus Pooled ± SE |
|---|---|---:|---:|---:|
| New | FrozenLake | 0.003208 | 0.002416 | +0.000793 ± 0.000181 |
| New | Slippery cliff | 0.006257 | 0.003852 | +0.002404 ± 0.001904 |
| New | Contracts | 0.000099 | 0 | +0.000099 ± 0.000065 |
| Historical | FrozenLake | 0.002848 | 0.002072 | +0.000776 ± 0.000156 |
| Historical | Slippery cliff | 0.008067 | 0.005125 | +0.002942 ± 0.002269 |
| Historical | Contracts | 0 | 0 | 0 ± 0 |

Only FrozenLake shows a gap larger than two standard errors in both sets. Even 128 independent pairs may miss late decisions. With the [survival coin](../../../tests/adaptive_reanalysis/budget/verify.rs#L118-L146) alone, the probability that no pair reaches decision 65 is `(1 − 0.9^64)^128 ≈ 86%`. Earlier task termination can raise it. The block means alone cannot tell us which losses came from late decisions.

## Two Ways to Tie

For distinct policies, a pooled tie can mean both block means were zero or two nonzero means canceled. Zero means can hide offsetting episodes. The table counts ties of each kind, switches the adjusted rule made on those ties, and the **sum** of Δ over those switches. Wins and losses exclude changes within `1e-9` of zero.

| Panels | Task | Block Means | Ties | Switches | Wins | Losses | Sum of Δ |
|---|---|---|---:|---:|---:|---:|---:|
| New | FrozenLake | Both zero | 45 | 15 | 11 | 2 | +0.01608 |
| New | FrozenLake | Canceling | 31 | 16 | 15 | 1 | +0.20375 |
| New | Slippery cliff | Both zero | 290 | 145 | 55 | 90 | +0.02650 |
| New | Slippery cliff | Canceling | 2 | 0 | 0 | 0 | 0 |
| Historical | FrozenLake | Both zero | 52 | 18 | 14 | 4 | +0.08661 |
| Historical | FrozenLake | Canceling | 24 | 12 | 11 | 0 | +0.12309 |
| Historical | Slippery cliff | Both zero | 288 | 130 | 55 | 75 | +0.24720 |
| Historical | Slippery cliff | Canceling | 0 | 0 | 0 | 0 | 0 |

On the new cliff fits, each rule accepted 65 losses outside ties. Adjustment added 90 losses on ties. One gain at seed 8911143 (+0.34525) exceeded the net gain on all 145 switches. The same happened historically at seed 540152 (+0.40367). Contracts had no pooled ties among distinct policies, yet adjustment accepted three losses and missed one improvement on the new panels.

Keeping the old policy whenever both means were zero would have cut adjusted cliff losses from 155 to 65 on the new panels. It would also have raised missed gains from 83 to 138. Against the raw rule the mean regret change was −0.000066 ± 0.000102. This retrospective check gives little support for adopting a veto.

## One Fit Can Dominate Error Correlation

Across the 512 new cliff fits, the Pearson correlation between `x1 − Δ` and `x2 − Δ` was **+0.747**. Seed 8910019 alone supplied 92.63% of the sum of `((x1 + x2) / 2 − Δ)^2`. Its block means were 13.921875 and 20.109375 against Δ of +9.19880. Both blocks chose the better policy, giving zero regret. Omitting that fit for sensitivity analysis gives a correlation of **−0.131**. All tables retain it. A correlation across fits cannot establish reuse of random draws.

## Reproduce

```sh
cargo test --locked --release -p arbolearn --test adaptive_reanalysis verify_budget_history -- --ignored --nocapture --test-threads=1
cargo test --locked --release -p arbolearn --test adaptive_reanalysis survival_control_ -- --ignored --nocapture --test-threads=1
```

Keep the `policy_fit,` rows for the sampled moves and `control_fit,` rows for the other comparisons. Strip each prefix and retain each header once. Group by task and panel, counting each seed once. Use `a8 == a128` for the same move, `raw1` and `raw2` for the two means, and `changed_states > 0` for distinct policies. Test raw ties with exact equality. Divide the sample standard deviation of paired differences by the square root of the fit count for each standard error.

Check losses against the `full` rows of the [policy summaries](../../../crates/bench/measurements/samples.md) (`data/verification.csv`). Check pooled regret and switches on ties against `raw_regret` and `switches_from_ties` in the [survival summaries](../../../crates/bench/measurements/index.md#budget-verification). The breakdowns above require the individual fits.
