# Can Two Halves of a Verifier Screen Harmful Switches?

## Preregistration

Test on FrozenLake and the slippery cliff. For each task freeze the confirmation panels at **8940000 through 8940255** and **8941000 through 8941255**. Keep the prior pilot at 510000 through 510063. These 1,024 confirmation fits supply four separate comparisons. Do not adjust the rule after viewing a panel.

Replay the nine [verifier panels](held.md) on those two grids only for diagnosis. There are 4,160 historical fits. Contracts stores an empirical payment mean in each branch. This experiment splits observed transition counts with fixed rewards.

## Freeze the Choices

Keep the [original policies and real observations](held.md#switch-only-on-missing-evidence). Freeze separate 8- and 128-visit searches. Compare whole policies from reset on two blocks of 64 paired real episodes. Use 512 decisions, discount 0.9, and the task discounts throughout.

- **Raw** switches for a positive pooled mean. Identical policies skip validation.
- **Held** changes Raw only for distinct policies whose 128 paired differences are all zero. On these fits evaluate both frozen policies on the independent verifier. Switch only for a positive gain H.
- **Mean** and **Split** keep Held unless it accepted a switch on those all-zero pairs. Then both rules evaluate both halves of the verifier. Let A and B be the two estimated policy gains. Mean requires `A + B > 0`. Split requires `A > 0` and `B > 0`. Ties keep the incumbent.

Reconstruct the 16 observations in each legal verifier row. Reject counts off this lattice. Shuffle once per row in state and action order using one stream initialized with bit 61 of the fit seed flipped. Divide each row into two groups of eight without replacement. Verify that pooling the halves recovers the original branch counts. Never redraw on disagreement.

Both rules use the same real episodes, training observations, shuffle, and six policy evaluations on a proposed switch. Even a negative first half leaves the second evaluation in the cost. Other consultations cost two evaluations. Record row, live row, and outcome limits separately. Keep both original shadow diagnostics, Fit and Sample, outside this cost. Reuse the two-block and best-pair omission decisions as additional references.

## What Agreement Can Establish

Split accepts a subset of the switches under Held and Mean. It can still add losses relative to Raw. Conditional on the true task, frozen policies, and all-zero real evidence, suppose verifier observations are independent within and across rows and identically distributed within a row. The shuffled halves then have the same joint law as two independent fits. If a harmful proposal gets a positive estimate on eight observations per row with probability p, the probability Split accepts it is at most p². H uses the same observations as both halves. The bound does not condition on H being positive. The experiment supplies no known value for p.

For example, compare zero with a single reward of +1 or −2, each with probability 0.01, and zero otherwise. The true change is −0.01. Every real pair can tie while both halves observe a positive reward and no negative reward. Retain a test for this case.

## Evaluate the Decisions

After freezing all choices compute the true reset gain `Δ = J128 − J8` at the same horizon. Regret is `max(Δ, 0) − switch × Δ`. Compare Split with each reference on every fit. Give the mean of the paired regret differences and the sample standard deviation divided by the square root of the fit count. Include every unchanged fit. Save all seeds for losses and missed improvements. Also separate newly accepted losses, avoided losses, recovered gains, and forgone gains. Only event labels use the historical 1e-9 tolerance.

Any new loss against Raw refutes zero added harm. Higher mean regret than Raw on any confirmation task and panel refutes a general benefit. Compare against Held and the equal-cost Mean rule in the same four groups. Fewer losses alone cannot justify the extra work. Report lost gains, unchanged decisions after extra work, and all counterexamples, including where both halves favor a harmful switch.

## Reproduce

```sh
cargo test --locked --release -p arbolearn --test adaptive_reanalysis '::held::split::checks::' -- --test-threads=1
cargo test --locked --release -p arbolearn --test adaptive_reanalysis split_grid_ -- --ignored --nocapture --test-threads=1
```

Run `split_grid_fresh` or `split_grid_history` separately to isolate a suite. Strip the four [report prefixes](../../../tests/adaptive_reanalysis/budget/verify/omit/held/split/report.rs) into separate CSV files. Keep each header once.

- Join `held_fit` to `split_fit` by panel, task, and seed. Add `extra_calls` to `held_calls` once. The two unchanged call counts refer to additional evaluations that preserve the decision from Held under each rule. Shuffled observations count reused data.
- The sign pair records positive, negative, and zero estimates as P, N, and Z. Each half's error subtracts the true gain. Blank fields indicate no split. The paired differences subtract each reference's regret from Split's regret.
- `held_summary` retains the original aggregates. `split_summary` repeats costs across seven references. Count these costs once per panel and task. Seed lists use spaces between cases.

---

## Confirmation Results

**Split added 15 harmful switches relative to Raw.** This refutes zero added harm. It reduced mean regret relative to Raw in all four groups. Held alone had lower mean regret in all four groups and took fewer evaluations. Mean had lower mean regret than Split in three groups at the same cost. Keep the default unchanged.

Each row covers 256 fits. A probe is a positive Held proposal on 128 tied pairs. The four rule columns show mean regret across all fits. The last two columns count harmful switches and missed gains under Split.

| Task | Panel | Probes | Raw | Held | Mean | Split | Losses | Misses |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FrozenLake | 8940 | 3 | 0.0019841 | 0.0019126 | 0.0019126 | 0.0019132 | 8 | 52 |
| FrozenLake | 8941 | 9 | 0.0022691 | 0.0022303 | 0.0022328 | 0.0022657 | 9 | 54 |
| Slippery cliff | 8940 | 63 | 0.0050077 | 0.0047867 | 0.0048662 | 0.0048901 | 40 | 54 |
| Slippery cliff | 8941 | 47 | 0.0033104 | 0.0015039 | 0.0015832 | 0.0015223 | 42 | 50 |

Negative paired differences favor Split. Each change from Raw was smaller than two standard errors. The direction against the equal-cost Mean rule reversed between the cliff panels.

| Task | Panel | Split Minus Raw ± SE | Split Minus Held ± SE | Split Minus Mean ± SE |
|---|---:|---:|---:|---:|
| FrozenLake | 8940 | −0.0000709 ± 0.0000709 | +0.0000006 ± 0.0000006 | +0.0000006 ± 0.0000006 |
| FrozenLake | 8941 | −0.0000034 ± 0.0000031 | +0.0000354 ± 0.0000221 | +0.0000329 ± 0.0000220 |
| Slippery cliff | 8940 | −0.0001176 ± 0.0001116 | +0.0001033 ± 0.0001264 | +0.0000239 ± 0.0000946 |
| Slippery cliff | 8941 | −0.0017882 ± 0.0014134 | +0.0000184 ± 0.0000905 | −0.0000609 ± 0.0000638 |

### Gains and Losses Behind the Means

Pool the two confirmation panels within each task for this breakdown. Amounts sum the true reset gains or losses over the affected fits. The first two rows measure new switches relative to Raw. The remaining rows measure switches that Split rejected.

| Task | Reference | Effect | Gains | Gain Amount | Losses | Loss Amount |
|---|---|---|---:|---:|---:|---:|
| FrozenLake | Raw | Accepted | 3 | 0.019033 | 1 | 0.000014 |
| Slippery cliff | Raw | Accepted | 29 | 0.547447 | 14 | 0.059566 |
| FrozenLake | Held | Rejected | 8 | 0.009220 | 0 | 0 |
| Slippery cliff | Held | Rejected | 36 | 0.144567 | 31 | 0.113405 |
| FrozenLake | Mean | Rejected | 7 | 0.008579 | 0 | 0 |
| Slippery cliff | Mean | Rejected | 17 | 0.067747 | 21 | 0.077216 |

On FrozenLake, the improvement at 8940213 supplied 95.5% of the net gain over Raw. On the cliff, 8941026 supplied 73.8%. Both halves and the full verifier favored those switches. Both cases remain in every estimate.

### Why the Checks Disagree

All 110 cliff probes and 11 of the 12 FrozenLake probes reached a state where the policies chose different actions. Every paired return still tied. The one remaining fit, FrozenLake 8940102, never reached a disagreement. Both halves endorsed a true loss of 0.0000135 there.

- **Agreement can preserve a mistake.** The largest new cliff loss was 0.01151 at 8940126. The full model estimated +0.000698. The halves estimated +0.000912 and +0.000024. Conditioning on a positive full estimate selects the same observations used in both estimates. The p² bound applies before this selection. It gives no error rate among the selected probes.
- **A zero can block an improvement.** Five of the eight rejected FrozenLake gains had exactly one zero estimate. At 8941067 the estimates were 0 and +0.004197. Mean kept a true gain of 0.004412. The smallest nonzero magnitude among all 244 half estimates was 7.76e-7.
- **Averaging policy values can also veto a switch.** At cliff seed 8941035 the full model estimated +0.004388. The halves estimated +0.004863 and −0.008869. Both new rules gave up a true gain of 0.01250. Pooling counts before evaluating a policy can give a different answer from averaging two policy values. Later state visits depend on earlier transitions.

On the cliff, 29 proposals failed even the mean test. Rejecting those proposals gave up 19 gains and prevented 10 losses, for a net cost of 0.040632. Requiring agreement on top of Mean prevented another 21 losses and gave up 17 gains, recovering only 0.009470 net. This explains how Split could beat Mean on average over these two panels and still trail Held.

## Historical Replay

The 4,160 earlier grid fits reproduce all 53 fields of the previous verifier records exactly. These results use 2,080 fits per task. Known panels informed the experiment and stay separate from confirmation.

| Task | Probes | Split Minus Raw ± SE | Split Minus Held ± SE | Split Minus Mean ± SE |
|---|---:|---:|---:|---:|
| FrozenLake | 42 | −0.0000326 ± 0.0000145 | +0.0000219 ± 0.0000113 | +0.0000208 ± 0.0000113 |
| Slippery cliff | 457 | −0.0005486 ± 0.0002194 | +0.0002289 ± 0.0002021 | +0.0002448 ± 0.0002004 |

Against Held, Split prevented five historical FrozenLake losses and gave up 19 gains. On the cliff it prevented 123 losses and gave up 155 gains. It avoided a loss of 0.07460 at 550080. A zero half estimate cost a gain of 0.40367 at 540152. At 8931092 both halves endorsed the [previous loss](held.md#confirmation-panels) of 0.01116. All rules that preserve nonzero pair evidence kept the [gain at 8921074](omit.md#a-rare-gain-on-the-cliff).

## Additional Work

The shared search and verification used 114,816 real pairs on confirmation and 471,424 on replay. Split and Mean added no observations. They shuffled 268,928 existing observations on confirmation and 1,111,744 on replay. Their costs below describe one deployment of either rule. The matched comparison reuses both half estimates.

| Suite | Held Calls | Extra Calls | Extra Row Cap | Extra Live Row Cap | Extra Outcome Cap | Split Unchanged Calls | Mean Unchanged Calls |
|---|---:|---:|---:|---:|---:|---:|---:|
| Confirmation | 584 | 488 | 11,206,656 | 8,605,696 | 24,813,568 | 188 | 368 |
| Replay | 2,524 | 1,996 | 46,301,184 | 35,575,808 | 102,583,808 | 780 | 1,592 |

The 488 extra evaluations on confirmation brought the total to 1,072. Split preserved Held on 47 of 122 probes. Mean preserved it on 92. The unchanged columns count calls already in the extra total. The three limits measure different aspects of the same work. Early convergence can reduce actual work. The separate Fit and Sample diagnostics do not enter these totals.

## Archived Comparisons

The [154 comparisons](../../../crates/bench/measurements/index.md#budget-verification) cover all 22 task and panel groups against seven references. Each row includes losses, misses, all four changes in outcome, the amounts per fit, and failure seeds. Multiply amounts by `n` to recover totals. The [621 probes](../../../crates/bench/measurements/index.md#budget-verification) preserve the tie type, full estimate H, both half estimates A and B, true gain Δ, decision path, and incremental work. Join by panel, task, and seed. Accepted means both rules switched. MeanOnly means Split vetoed the proposal. BothRejected means the equal-cost rule also rejected it.

**Rounding check.** Replaying all 5,184 fits with the shared single-rounding reduction preserved all 41,472 decisions across eight rules and every loss, miss, and recovery seed. Values changed on 181 fits. The largest absolute change was 2.84e-14 in verifier error at cliff seed 8940091. Differences peaked at 2.13e-14 for true gains, 1.07e-14 for individual regrets, and 4.16e-17 for paired mean regret changes. Both CSV files retain the original measurements. All five tables reproduce at the displayed precision.
