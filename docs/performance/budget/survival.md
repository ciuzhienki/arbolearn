# Does a Survival Control Variate Improve Policy Selection?

A frozen critic reduced decision regret on both new FrozenLake panels. On the slippery cliff it reduced the mean squared error of the estimate on both panels, yet harmful switches rose from **65 to 155**. On Contracts it introduced four mistakes. These results do not support changing the default. A [follow-up analysis](dependence.md) examines repeated samples, tied block means, and the influence of individual fits.

## Correct the Same Paired Episodes

The [experiment](../../../tests/adaptive_reanalysis/budget/verify/control.rs) starts with the pooled `real-mean` rule from [whole-policy verification](verification.md). Freeze the 8- and 128-visit policies and their shared search critic before validation. The [task generator](../../../examples/budget/tasks.rs) fits the critic on a separate model sample. The prior scale still uses pilot seeds 510000 through 510063.

For distinct policies, run two blocks of 64 paired episodes from reset in the true task. Each block uses a fresh stream independent of the fit. Each pair shares dynamics, payment, and stopping draws. Both estimators use these same paths. At a live edge, let `W` be the product of preceding task discounts, `d` the current task discount, and `K` the indicator that the episode survives the independent draw with probability 0.9. Add the following term to each policy's return before taking the difference.

```text
W × d × (0.9 − K) × critic[next state]
```

Include draws that stop the episode. Skip terminal edges, zero discounts, and continuation beyond decision 512. Conditional on the observed transition and frozen critic, the correction has mean zero. It can still raise variance. In a [two-step check](../../../tests/adaptive_reanalysis/budget/verify/control/checks.rs) the exact critic removes survival noise and reversing its sign quadruples the variance.

The raw score averages the two block means of the sampled 128-visit return minus the eight-visit return. The adjusted score averages the corrected differences. Each rule switches only for a strictly positive score. After recording the decisions, compute `Δ = J128 − J8` from reset by [exact policy evaluation](../../../src/rl/mdp/_policy/_comparison.rs) under the true transition law for 512 decisions with discount 0.9 and the task discounts. This comparison uses each entire policy, including its later actions.

The primary measure is **regret** against the better of the two frozen policies, `max(Δ, 0) − switch × Δ`. The secondary measure is mean squared error (MSE) of the estimated gain against Δ. All differences below are adjusted minus raw. Negative favors adjustment. The paired standard error uses the sample standard deviation of differences across fits divided by the square root of the fit count. Identical policies contribute zeros.

## Two New Panels

We fixed both seed ranges and the rule before running the test. Panels 8910 and 8911 each use 256 fits per task, starting at 8910000 and 8911000 respectively. Losses count accepted changes that reduce return. Misses count rejected improvements. Each count shows raw / adjusted.

| Panel | Task | Raw Regret | Adjusted Regret | Regret Change ± SE | MSE Change ± SE | Losses | Misses |
|---|---|---:|---:|---:|---:|---:|---:|
| 8910 | FrozenLake | 0.002453 | 0.001720 | −0.000733 ± 0.000291 | −0.000006 ± 0.000026 | 12 / 14 | 58 / 38 |
| 8911 | FrozenLake | 0.002378 | 0.001676 | −0.000703 ± 0.000266 | −0.000032 ± 0.000023 | 7 / 9 | 58 / 45 |
| 8910 | Slippery cliff | 0.002187 | 0.002363 | +0.000175 ± 0.000239 | −0.003848 ± 0.001396 | 32 / 73 | 72 / 44 |
| 8911 | Slippery cliff | 0.005517 | 0.005107 | −0.000410 ± 0.001470 | −0.002512 ± 0.000727 | 33 / 82 | 70 / 39 |
| 8910 | Contracts | 0 | 0.001201 | +0.001201 ± 0.000756 | +0.006183 ± 0.003370 | 0 / 3 | 0 / 0 |
| 8911 | Contracts | 0 | 0.000196 | +0.000196 ± 0.000196 | +0.000847 ± 0.000635 | 0 / 0 | 0 / 1 |

- On **FrozenLake**, missed gains fell from 116 to 83 and harmful changes rose from 19 to 23. At seed 8910096 the correction broke a tie in favor of a switch that lost 0.02335.
- **Slippery cliff** showed no consistent regret benefit. Among 170 switches the raw rule declined, 145 came from ties in the raw estimate. Those switches gained on 55 fits and lost on 90. At seed 8911205 a tie became a predicted gain of 0.01102. The actual loss was 0.11196.
- On **Contracts**, the raw rule had zero regret. With shared uniform draws, the higher true payment rate can never pay less. The correction can reverse it. At seed 8910180 the estimate moved from −0.14844 to +0.13867, accepting a loss of 0.16651. At seed 8911136 it rejected a gain of 0.05013.

## Historical Replay

These panels were already known. Panels 54 and 55 start at 540000 and 550000 with 256 fits per task. Panel 837 starts at 8370000 with 32. The raw block means, choices, and real step counts matched the earlier pooled check on all 1,632 fits. The correction retained the cliff loss of 0.01255 at seed 550077 and the larger loss of 0.75901 at 550123.

| Panel | Task | Regret Change ± SE | MSE Change ± SE | Losses | Misses |
|---|---|---:|---:|---:|---:|
| 54 | FrozenLake | −0.000602 ± 0.000241 | −0.000066 ± 0.000024 | 11 / 13 | 51 / 38 |
| 55 | FrozenLake | +0.000091 ± 0.000161 | −0.000048 ± 0.000027 | 5 / 7 | 57 / 53 |
| 837 | FrozenLake | −0.000541 ± 0.001232 | +0.000007 ± 0.000049 | 1 / 1 | 6 / 3 |
| 54 | Slippery cliff | −0.001340 ± 0.001599 | −0.003586 ± 0.001899 | 29 / 65 | 73 / 44 |
| 55 | Slippery cliff | +0.000591 ± 0.000374 | +0.015387 ± 0.019733 | 28 / 71 | 61 / 40 |
| 837 | Slippery cliff | −0.000290 ± 0.000545 | +0.003102 ± 0.004262 | 3 / 6 | 11 / 6 |
| 54 | Contracts | +0.000407 ± 0.000407 | +0.002638 ± 0.000751 | 0 / 1 | 0 / 0 |
| 55 | Contracts | 0 | +0.002059 ± 0.000721 | 0 / 0 | 0 / 0 |
| 837 | Contracts | 0 | +0.000033 ± 0.000036 | 0 / 0 | 0 / 0 |

## Additional Work

The two readings share all search rows, true transitions, and survival draws. Adjustment adds a critic lookup and arithmetic per eligible draw. Identical policies need no validation episodes. Each row gives totals across the three tasks. The pilot, model fitting, and final exact evaluation are separate.

| Panels | Initial Rows | Recurrent at 8 | Recurrent at 128 | Pairs | Real Steps | Survival Draws | Extra Lookups |
|---|---:|---:|---:|---:|---:|---:|---:|
| New | 50,176 | 200,699 | 3,044,688 | 127,744 | 2,297,917 | 2,269,837 | 2,269,837 |
| Historical | 53,312 | 213,240 | 3,234,540 | 134,656 | 2,427,792 | 2,398,192 | 2,398,192 |

## Reproduce

```sh
cargo test --locked --release -p arbolearn --test adaptive_reanalysis survival_control_ -- --ignored --nocapture --test-threads=1
```

Use `survival_control_fresh` or `survival_control_history` to run one set. The [15 summaries](../../../crates/bench/measurements/index.md#budget-verification) retain all [reported fields](../../../tests/adaptive_reanalysis/budget/verify/control/report.rs) from `control_summary,`. The extra columns aggregate `control_fit,` records by task and panel. They give cost totals, space-separated seeds for every loss and missed improvement, switches from exact raw ties, and seeds with higher regret after adjustment. Losses, missed gains, and regret increases count only above `1e-9`. Means and decisions use the unrounded values. A zero worst-case seed or an empty list means no qualifying case.
