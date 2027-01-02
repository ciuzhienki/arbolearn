# Should One Paired Episode Decide a Policy Switch?

Requiring the gain to survive removal of the best pair cut harmful switches on the slippery cliff from **68 to 6**. It also missed a gain of **2.88174**. Mean regret rose on both FrozenLake panels and one cliff panel. Contracts showed no change. The rule failed the [preregistered criterion](../../../tests/adaptive_reanalysis/budget/verify/omit.rs#L1-L9) for a general benefit. Keep the default unchanged.

## Decision and Outcome

Freeze the 8- and 128-visit policies before [validation](../../../tests/adaptive_reanalysis/budget/verify.rs#L148-L193). Use pilot seeds 510000 through 510063 to set the prior scale. For distinct policies, sample two independent blocks of 64 episode pairs from reset in the true task. Each pair shares dynamics, payment, and stopping draws. The survival probability is 0.9 per step. Each pair supplies one return difference `dᵢ = G128 − G8`, even if the paths revisit the start. Let `a` and `b` be the block means.

```text
Raw   Switch if a + b > 0
Both  Switch if a > 0 and b > 0
Omit  Switch if Raw passes and (Σ dᵢ − max dᵢ) / 127 > 0
```

The [implementation](../../../tests/adaptive_reanalysis/budget/verify/omit.rs#L34-L73) holds one maximum aside and accumulates the rest directly. It removes just one copy of a tied maximum. All rules use the same paths. After fixing all three choices, evaluate `Δ = J128 − J8` exactly from reset for 512 decisions under the true dynamics, discount 0.9, and the task discounts.

```text
Regret(switch) = max(Δ, 0) − switch × Δ
D = Regret(Omit) − Regret(Raw)
  = 1[Raw passes and Omit fails] × Δ
Mean D = mean gain forgone − mean loss avoided
SE = sample standard deviation of D / √n
```

The primary outcome is mean D per task and panel, including zeros for identical policies. Any increase on a confirmation panel rules out a claim of general benefit. Both is a secondary comparison.

## Confirmation Panels

Panels 8920 and 8921 each use 256 consecutive seeds per task, starting at 8920000 and 8921000. The three rule columns give mean regret. Counts show Raw / Omit for harmful switches and missed improvements.

| Panel | Task | Raw | Omit | Both | Omit Minus Raw ± SE | Losses | Misses |
|---|---|---:|---:|---:|---:|---:|---:|
| 8920 | FrozenLake | 0.001765 | 0.002719 | 0.003910 | +0.000954 ± 0.000250 | 7 / 4 | 55 / 79 |
| 8921 | FrozenLake | 0.002287 | 0.003549 | 0.005565 | +0.001261 ± 0.000332 | 8 / 4 | 54 / 79 |
| 8920 | Slippery cliff | 0.002741 | 0.002442 | 0.005506 | −0.000299 ± 0.000215 | 35 / 1 | 64 / 84 |
| 8921 | Slippery cliff | 0.003019 | 0.014079 | 0.014033 | +0.011061 ± 0.011259 | 33 / 5 | 75 / 91 |
| 8920 | Contracts | 0 | 0 | 0 | 0 ± 0 | 0 / 0 | 0 / 0 |
| 8921 | Contracts | 0 | 0 | 0 | 0 ± 0 | 0 / 0 | 0 / 0 |

- **FrozenLake.** Omit prevented seven losses and missed 49 additional gains. Its worst accepted loss was 0.01547 at seed 8921076. The largest gain it rejected was 0.03795 at 8921055.
- **Slippery cliff.** The direction changed between panels. One positive pair and 127 zeros accounted for 75 of the 98 vetoes. Those 75 prevented 45 losses and discarded 30 gains. Omit still accepted a loss of 0.00964 at 8921179.
- **Contracts.** The policies differed on 75 of 512 fits. All three rules chose correctly on every fit.

### A Rare Gain on the Cliff

At seed 8921074 the only nonzero pair gained 99. The block means were 0 and 1.546875. Removing that pair left zero, so Omit and Both missed a true gain of 2.881739. This fit accounted for 96.49% of the gains Omit gave up relative to Raw on cliff panel 8921. Excluding it in a retrospective sensitivity check changes mean D to −0.000197 ± 0.000185. All tables retain it.

At 8920163 two pairs each gained 99 in the second block. The first block averaged zero. Omit kept the true gain of 0.78438 that Both rejected. At 8920051 all three rules missed a gain of 0.27267. Only misses that Raw would have accepted contribute to gains forgone.

## What Two Zero Means Hide

The [earlier analysis](dependence.md) could see block means only. The [new counters](../../../tests/adaptive_reanalysis/budget/verify/omit.rs#L77-L104) separate identical policies that skip validation from three ways both means can be zero.

- **Unreached** means neither path ever visited a state where the policies disagree.
- **Equal returns** means paths reached such a state, yet every pair returned a difference of zero.
- **Within** means at least one block had nonzero differences that canceled.

**Across** counts opposite nonzero block means. The table combines both confirmation panels. All three rules keep the old policy on a pooled tie.

| Task | Skipped | Unreached | Equal Returns | Within | Across |
|---|---:|---:|---:|---:|---:|
| FrozenLake | 94 | 17 | 10 | 12 | 29 |
| Slippery cliff | 0 | 1 | 277 | 2 | 1 |
| Contracts | 437 | 0 | 0 | 0 | 0 |

Of 280 cliff fits with two zero means, 277 reached a disagreement and had equal paired returns. Exact evaluation still favored switching on 96 of those 277 fits. On the earlier cliff panels 8910 and 8911, all 290 cases with two zero means fell in this same category.

The [follow-up with an independent verifier](held.md) keeps every decision based on a nonzero pair. It compares the two complete policies on a separate model only when all 128 pairs tie.

## Historical Replay

Panels 54, 55, 837, 8910, and 8911 contribute 1,056 fits per task. These results are diagnostic. Each fit has equal weight.

| Task | Raw | Omit | Both | Omit Minus Raw ± SE | Losses | Misses |
|---|---:|---:|---:|---:|---:|---:|
| FrozenLake | 0.002238 | 0.003058 | 0.004533 | +0.000820 ± 0.000118 | 36 / 23 | 230 / 316 |
| Slippery cliff | 0.004508 | 0.006486 | 0.009902 | +0.001978 ± 0.001973 | 125 / 16 | 287 / 354 |
| Contracts | 0 | 0.000040 | 0.000096 | +0.000040 ± 0.000029 | 0 / 0 | 0 / 2 |

On the cliff, Omit prevented a loss of 0.75901 at seed 550123, kept a loss of 0.01255 at 550077, and gave up a gain of 1.69657 at 8911212. The two missed Contracts gains were both on panel 8911.

## Cost

Raw and Omit use 128 episode pairs per fit with distinct policies. Omit adds one pass over the differences with no extra searches or transitions. The experiment ran both blocks for all three rules. Both alone could save `steps2 × 1[a ≤ 0]` steps per fit. Real steps sum both paths in both blocks. Reset revisits exclude the initial state. Disagreement visits count decisions where the policies differ, including repeats. Totals exclude pilot calibration, model fitting, and exact evaluation.

| Panels | Initial Rows | Rows at 8 | Rows at 128 | Pairs | Real Steps | Steps Saved by Both | Survival Draws | Reset Revisits | Disagreement Visits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Confirmation | 50,176 | 200,693 | 3,043,900 | 128,640 | 2,310,223 | 827,739 | 2,280,275 | 427,159 | 343,690 |
| Historical | 103,488 | 413,939 | 6,279,228 | 262,400 | 4,725,709 | 1,695,680 | 4,668,029 | 846,369 | 702,752 |

## Reproduce

```sh
cargo test --locked --release -p arbolearn --test adaptive_reanalysis paired_omit_ -- --ignored --nocapture --test-threads=1
```

Use `paired_omit_fresh` or `paired_omit_history` for one set. Strip the `omit_fit,` and `omit_summary,` prefixes and keep one header per file. The [21 summaries](../../../crates/bench/measurements/index.md#budget-verification) preserve the [reported fields](../../../tests/adaptive_reanalysis/budget/verify/omit/report.rs). The added columns total costs, count vetoes with a single positive pair and 127 zeros, and list space-separated seeds for each rule's losses and misses, losses avoided, and gains forgone. Worst cases refer to Omit. A zero seed or empty list means no qualifying case. Counts and worst cases use a threshold of `1e-9` on the size of a loss or improvement. Decisions and means use unrounded values.
