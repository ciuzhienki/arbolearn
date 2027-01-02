# Test a Depth Limit Against Continued Search

**On Contracts the tail rule saved 29.7% of recurrent predictions and kept every full-search action.** It cleared the [criterion for further study](tail-protocol.md#comparisons-and-costs). The results on both grids call for caution. At matched expected cost, random freezing beat the calibrated rule on both. Three large CliffWalking losses persisted under every tested continuation. Keep unrestricted depth as the default.

The [protocol](tail-protocol.md) starts every nontrivial search with a 128-visit budget. After eight visits the controller can freeze expansion at the deepest resolved node. The remaining 120 visits use the same tree and allocation schedule in either case. A singleton takes its only action immediately. Every comparison includes these roots.

The [previous gate](gate.md) compared each candidate's first two returns. The tail test asks whether the leader would still win if the first change repeated with geometric decay. That extrapolation caught the earlier [Contracts reversal](gate.md#how-a-stable-ranking-reversed), which lies outside this evaluation. The calibrated version also requires a margin above a threshold fitted to the values an independent verifier assigns to the two continuations.

## How to Read the Comparisons

Regret is the true value of the best action minus the true value of the chosen action. Negative differences favor the first rule. We average paired differences over 128 test roots within each fit and report the mean and one standard error across 32 independent fits per task. Win and loss counts use a tolerance of `1e-9`.

The random control freezes non-singletons with probability equal to the rule's recurrent rows saved divided by the savings from freezing all active roots. We compute this expectation separately for each fit using both outcomes of every root. This matches expected work within the fit. The rule never sees the counterfactual outcomes.

## Online Work and Decision Quality

These are mean recurrent predictions per root. Each arm includes its own prefix. A non-singleton needs one additional initial prediction. The 4,096 test roots per task included 739 singletons on FrozenLake, 1,886 on CliffWalking, and 1,304 on Contracts. Every active continuation used all 128 visits, including visits that needed no new prediction.

| Task | Prefix | Full | Always Freeze | Previous Gate | Tail | Calibrated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FrozenLake | 6.55 | 86.66 | 11.74 | 52.35 | 63.65 | 63.77 |
| CliffWalking | 4.32 | 68.72 | 7.92 | 39.84 | 48.16 | 56.20 |
| Contracts | 5.45 | 87.25 | 5.72 | 32.86 | 61.31 | 61.31 |

Compare each rule to unrestricted search. The full search had mean regret 0.006719, 0.042432, and 0.115889 in table order. Changed actions can tie in regret. The last column identifies one largest loss by stream and test offset.

| Task | Rule | Frozen | Changed | Wins | Losses | Regret Difference | Worst Loss | Case |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| FrozenLake | Always freeze | 3,357 | 252 | 119 | 113 | −0.000365 ± 0.000171 | 0.113981 | 2, 31 |
| FrozenLake | Previous gate | 1,591 | 84 | 31 | 52 | −0.000005 ± 0.000094 | 0.113981 | 31, 45 |
| FrozenLake | Tail | 1,099 | 62 | 25 | 36 | +0.000005 ± 0.000088 | 0.113981 | 31, 45 |
| FrozenLake | Calibrated | 1,094 | 61 | 25 | 35 | +0.000004 ± 0.000088 | 0.113981 | 31, 45 |
| CliffWalking | Always freeze | 2,210 | 538 | 418 | 117 | −0.001792 ± 0.000491 | 0.811708 | 13, 31 |
| CliffWalking | Previous gate | 1,044 | 234 | 163 | 71 | −0.000382 ± 0.000438 | 0.811708 | 23, 1 |
| CliffWalking | Tail | 741 | 176 | 122 | 54 | −0.000157 ± 0.000421 | 0.811708 | 23, 1 |
| CliffWalking | Calibrated | 453 | 91 | 67 | 24 | +0.000247 ± 0.000354 | 0.811708 | 23, 1 |
| Contracts | Always freeze | 2,792 | 573 | 230 | 343 | +0.025339 ± 0.004362 | 3.142565 | 12, 51 |
| Contracts | Previous gate | 1,861 | 500 | 207 | 293 | +0.017529 ± 0.004049 | 2.626255 | 0, 11 |
| Contracts | Tail | 887 | 0 | 0 | 0 | 0 ± 0 | 0 | None |
| Contracts | Calibrated | 887 | 0 | 0 | 0 | 0 ± 0 | 0 | None |

Subtracting the random control's expected regret instead gives the following paired differences. On Contracts the tail rule's upper endpoint at two standard errors is −0.004882. On each grid the two-standard-error range against full search includes zero for both tail rules. The calibrated rule's range **against random freezing** lies above zero on both grids. These are separate comparisons per task.

| Task | Previous Gate | Tail | Calibrated |
| --- | ---: | ---: | ---: |
| FrozenLake | +0.000184 ± 0.000071 | +0.000142 ± 0.000065 | +0.000142 ± 0.000065 |
| CliffWalking | +0.000508 ± 0.000279 | +0.000507 ± 0.000300 | +0.000576 ± 0.000279 |
| Contracts | +0.000986 ± 0.002147 | −0.007628 ± 0.001373 | −0.007628 ± 0.001373 |

## Which Gains Survive?

The first pair in each row counts improvements and losses from continuing the prefix with unrestricted depth. Each following pair counts how many of those improvements and losses became ties with the prefix. Unconditional freezing also turned two losses into wins on each grid. No other comparison reversed the sign of a change.

| Task | Full Wins and Losses | Always Freeze | Previous Gate | Tail | Calibrated |
| --- | ---: | ---: | ---: | ---: | ---: |
| FrozenLake | 409 / 83 | 99 / 58 | 52 / 30 | 36 / 24 | 35 / 24 |
| CliffWalking | 280 / 371 | 111 / 332 | 70 / 162 | 53 / 121 | 23 / 67 |
| Contracts | 405 / 234 | 343 / 230 | 293 / 207 | 0 / 0 | 0 / 0 |

Contracts has an unusually informative second return. If the critic and recurrent reward rates are `c` and `p`, the [first two returns](gate.md#how-a-stable-ranking-reversed) are `9c` and `9 × (0.9c + 0.1p)` up to solver error. The extrapolation recovers `9p`. This exposes a potential rank change even when the first two ranges look well separated. The tail rule left open 974 searches that the previous gate froze. This restored 293 useful changes and 207 harmful ones. At stream 0, offset 11, keeping search open recovered the optimal action 2 and avoided a loss of 2.626255 on action 7. General trees can change the continuation policy and encounter new chance outcomes.

## What Did Calibration Add?

Training used 127 additional roots per fit. The first two counts cover the 4,064 training roots of each task. They count positive margins and how often the independent verifier strictly preferred full depth on those roots. No fit produced an infinite radius.

During testing a pruning error means that the calibrated rule froze despite a strictly better verifier score for full depth. Both fractions use the same error count. The first denominator counts positive margins and the second counts actual freezes. These are pooled observations. The [risk statement](tail-protocol.md#calibrate-whether-to-eliminate-full-depth) concerns the first event on a new eligible root. The last column counts errors that also increased true regret.

| Task | Eligible in Training | Full Preferred | Zero Radii | Errors per Eligible Root | Errors per Freeze | Also True Losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FrozenLake | 1,064 | 37 | 29 / 32 | 31 / 1,099 | 31 / 1,094 | 26 |
| CliffWalking | 733 | 85 | 10 / 32 | 30 / 741 | 30 / 453 | 18 |
| Contracts | 893 | 0 | 32 / 32 | 0 / 887 | 0 / 887 | 0 |

Calibration had no incremental effect on Contracts. On FrozenLake it changed one action for a mean regret difference of −0.00000095 ± 0.00000095 against the uncalibrated tail rule. On CliffWalking it reduced verifier errors from 73 to 30 but changed 85 actions, improving 30 and worsening 55. Mean regret rose by 0.000404 ± 0.000191. At stream 12, offset 13, the margin 0.02046 fell below the radius 0.05823. The controller kept full depth and selected action 0. Freezing would have kept action 1, preferred by both the verifier and the true task, saving 0.361023 in regret. When both continuations remain eligible, the controller always plays full.

### Cost of the Extra Fit

Training stops after the pilot at zero margin and otherwise pays for two continuations with separate prefixes and one shared initial prediction. Each eligible root uses two verifier values. The table gives means per fit. The last two columns charge the extra recurrent rows to the calibrated rule. The recovery count rounds up the mean training rows divided by the mean online savings relative to full depth.

| Task | Initial Predictions | Visits | Recurrent Rows | Verifier Reads | Rows per Decision at 128 Uses | Decisions to Recover Rows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FrozenLake | 103.56 | 9,074.50 | 4,217.75 | 66.50 | 96.72 | 185 |
| CliffWalking | 67.78 | 6,223.00 | 3,568.63 | 45.81 | 84.08 | 286 |
| Contracts | 85.69 | 7,606.25 | 4,264.19 | 55.81 | 94.63 | 165 |

At 128 uses the extra fit consumed more recurrent rows than it saved on every task. The uncalibrated tail needs no such fit. These counts exclude collecting samples, fitting the verifier, evaluating the margin, scanning the tree, and elapsed time. Lower recurrent work alone cannot establish a speedup.

## When Both Continuations Fail

A [visit-by-visit replay](reversals.md) isolates the missed transition in the three largest CliffWalking losses. All three errors persist with the exact critic. Repairing just one transition distribution prevents them.

An additional check after evaluation compares each continuation with the eight-visit prefix. Sum only positive regret increases over that prefix. For the minimum take the smaller regret of the two continuations at each root before summing. Even a selector with exact labels restricted to full or frozen depth must incur at least this much positive loss. This calculation excludes gains elsewhere.

| Task | Both Worse | Same Wrong Action | Minimum Loss | Calibrated Loss |
| --- | ---: | ---: | ---: | ---: |
| FrozenLake | 23 | 20 | 0.64507 | 1.38628 |
| CliffWalking | 37 | 37 | 100.59977 | 109.57212 |
| Contracts | 4 | 4 | 3.22979 | 153.88680 |

This explains why changing only the cap has limited reach on CliffWalking. Both continuations made the same mistake on 37 roots, accounting for **91.8%** of the calibrated rule's positive losses. At streams and offsets `22,70`, `21,100`, and `18,70`, every 128-visit arm switched from optimal action 0 to action 3. Frozen depth stayed at three and full depth reached seven or eight. Those three changes added 99.25836 in regret. Full depth improved on the prefix by a combined 2.06592 across the other 4,093 roots.

The two candidates gave the verifier the same action on all three failures. It would have preferred the prefix in each case. A third choice still needs an independent test. Across all CliffWalking roots where the continuations agreed on a change and the verifier preferred the prefix, keeping the prefix would have recovered 23 losses, erased 30 gains, and left two ties.

## Reproduce

The [index](../../../../crates/bench/measurements/index.md#budget-menus) retains 1,955 disagreements among the six actions, including 37 where all regrets tied. Stream and offset identify a root within the [test split](tail-protocol.md#calibrate-whether-to-eliminate-full-depth). The two signed differences are full minus prefix and unconditional freeze minus full.

The [Rust experiment](../../../../examples/budget/adaptation/depth/tail.rs) runs the full and frozen controls after the online decision. The [checker](tail.py) recomputes every radius from the logged training margins and verifier values. It checks each selective rule against its chosen control for action, visits, recurrent rows, and depth. Use `--write-index` only to regenerate the index after validating a complete run.

```sh
cargo test --locked --release --example budget tail_ -- --test-threads=1
cargo test --locked --release --example budget tail_depth_panel -- --ignored --nocapture --test-threads=1 > target/tail.log
python3 -BS docs/performance/budget/menus/tail.py target/tail.log
cargo test --locked --release --example budget replay_tail_disagreements -- --ignored --test-threads=1
```
