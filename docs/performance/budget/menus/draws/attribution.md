# Which Better Moves Did the Search Miss?

**At 3,795 of 13,037 unchanged recommendations on larger menus, the menu still contained a true optimum.** Both recommendations missed it. Every search had visited all retained actions. In many cases, solving the fitted model exactly would still favor a worse move.

This is a retrospective study of the [same 24,576 roots](README.md). The [separate proposal for a new test](rival-protocol.md) fixes a challenger and two baselines on unused seeds. This replay cannot evaluate that proposal.

## Follow the Lost Value

Keep all true optima within `1e-9` of the best true action value. Let P be the move at visit eight and F the final move on the same 128-visit tree. A singleton plays directly. Split the best attainable regret with those two moves into two parts.

```text
excluded = best true value among all actions − best true value in the menu
inside   = best true value in the menu − better true value of P and F
pair minimum = excluded + inside
```

The same root can have both losses. For example, removing the unique optimum can still leave a better move in the menu than either recommendation. We therefore report mutually exclusive root counts separately from additive value losses. All counts and values include forced decisions and ties.

| Proposals | Roots | Both Optimal | Only P | Only F | Menu Excluded Every Optimum | Optimum Retained but Missed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Singleton | 7,911 | 7,090 | 0 | 0 | 821 | 0 |
| Larger menu, P = F | 13,037 | 9,082 | 0 | 0 | 160 | 3,795 |
| P ≠ F | 3,628 | 42 | 1,247 | 1,855 | 77 | 407 |

Two different recommendations covered both moves on a two-action menu. All 407 retained optima missed after a change therefore came from menus of at least three actions. With two-action menus and unchanged recommendations, the missed counts were 375 of 1,587 on FrozenLake, 347 of 842 on CliffWalking and 411 of 2,504 on Contracts. In these cases challenging the current move leaves no choice of rival.

Two large CliffWalking losses give different diagnoses. In block 0 at stream 16, offset 56, only action 2 remained. Excluding optimal action 0 cost 33.271. Correcting the dynamics could not recover it. At stream 3 (offset 110) both actions 0 and 1 remained. The fitted model favored 1 and both recommendations chose it, losing 33.006. After correcting the dynamics both recommendations switched to 0.

## Test the Fitted Ordering

Solve the fitted MDP to convergence and rank **every** retained move by its value under the fitted optimal continuation. Compare that set of best moves with the set of true menu winners. Use the same tolerance for both sets. A conflict means the sets are disjoint. A proposal that follows a fitted winner in a conflict can be wrong even if search computes the fitted solution exactly. A proposal can also beat every fitted winner.

The lowest possible true loss of an optimizer of the fitted model is the shortfall from the best true menu value to the best true value among the fitted winners. Subtract that loss from the observed inside loss to obtain a signed residual. Retain negative residuals when finite search succeeds despite a misleading model. The [alignment table](../../../../../crates/bench/measurements/samples.md) (`alignment.csv`) also checks the one-step forecast with the frozen critic. A conflict in that forecast can differ from a conflict in the fully solved model.

The first three counts below restrict attention to roots with inside loss above `1e-9`. They give, in order, the number of such roots, the subset with conflicting optimal sets and the subset of those where P or F was a fitted winner. The percentage weights conflicts by inside loss. The last three columns average the respective losses over all 4,096 roots.

| Task | Block | Inside Losses | Conflicts | Followed Fitted Winner | Conflict Share | Excluded | Inside | Signed Residual |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FrozenLake | 0 | 806 | 713 | 674 | 92.2% | 0.001261 | 0.004911 | −0.001506 |
| FrozenLake | 1 | 790 | 693 | 651 | 90.4% | 0.001429 | 0.004498 | −0.001459 |
| CliffWalking | 0 | 830 | 687 | 675 | 90.3% | 0.014688 | 0.016075 | −0.001807 |
| CliffWalking | 1 | 804 | 658 | 646 | 73.8% | 0.006316 | 0.009037 | −0.001753 |
| Contracts | 0 | 479 | 288 | 282 | 59.6% | 0.027154 | 0.050679 | −0.013816 |
| Contracts | 1 | 537 | 304 | 299 | 55.3% | 0.024104 | 0.056504 | −0.008827 |

Among roots with positive inside loss, Contracts had 185 and 229 cases where at least one proposal was a fitted winner tied with a true menu optimum. Neither grid had this combination. Ties themselves did occur on grids. At FrozenLake block 0, stream 2, offset 113, actions 0 and 2 tied in the fitted solution but both proposals chose the true winner, action 0.

The negative residual in every block means that the **better of two proposals under true labels** beat even favorable tie resolution among fitted optima on average. This comparison gives the pair an oracle. An online controller may pick the worse member.

## Change the Dynamics

Run a second tree at every root with the task transition and reward law. Keep the original candidate mask, calibrated prior, critic, and budget. Reread both recommendations. The corrected dynamics can change the actions visited below the root, the depth, and the number of recurrent predictions. Excluded actions stay unavailable. The contrast measures this combined effect on proposals. It does not alter the original simulator comparison.

Each difference is corrected minus original regret. The last column gives one standard error over 32 paired fit means. Counts compare the minimum regret within each pair, including original ties and gains in the panel.

| Task | Block | Improved / Worsened Pairs | P | F | Pair Minimum |
| --- | ---: | ---: | ---: | ---: | ---: |
| FrozenLake | 0 | 543 / 42 | −0.004119 | −0.005351 | −0.004717 ± 0.000262 |
| FrozenLake | 1 | 496 / 46 | −0.003643 | −0.004771 | −0.004274 ± 0.000269 |
| CliffWalking | 0 | 528 / 84 | −0.012779 | −0.018791 | −0.013730 ± 0.008021 |
| CliffWalking | 1 | 510 / 105 | −0.005751 | −0.001750 | −0.005968 ± 0.000552 |
| Contracts | 0 | 407 / 59 | −0.023500 | −0.078061 | −0.045186 ± 0.003601 |
| Contracts | 1 | 450 / 52 | −0.024993 | −0.086358 | −0.051752 ± 0.003113 |

Every average decreased, but the two-standard-error range for the first CliffWalking block includes zero. On Contracts, correcting the model worsened the best available proposal by as much as 0.940 in block 0. Changing the model also changes where search spends its visits.

## Reproduce

Use the first log from the [original commands](protocol.md#reproduce). The [second exporter](../../../../../examples/budget/adaptation/confirm/draws/attribution.rs) retains the original root IDs. The [checker](attribution.py) verifies the two original actions, regrets, menu width and inference counts at every root before comparing the reruns. It reconstructs each menu from its frozen radius and forecasts and checks all 18 published group totals. Use `--write-index` only to regenerate the tables.

```sh
cargo test --locked --release --example budget draw_attribution_ -- --test-threads=1
cargo test --locked --release --example budget draw_attribution_panel -- --ignored --nocapture --test-threads=1 > target/draw-attribution.log
python3 -BS docs/performance/budget/menus/draws/test_attribution.py
python3 -BS docs/performance/budget/menus/draws/attribution.py target/draws.log target/draw-attribution.log
```

The [coverage table](../../../../../crates/bench/measurements/samples.md) (`coverage.csv`) separates singletons, agreements and changes, then splits each by the number of actions in the menu. Its losses and recurrent row counts are totals. The [paired changes](../../../../../crates/bench/measurements/samples.md) (`dynamics.csv`) retain gains and losses. The [index](../../../../../crates/bench/measurements/index.md#budget-menu-draws) includes all 9,342 roots where at least one of the original or corrected recommendations was suboptimal. Bit `i` in each set identifies action `i`. The menu and fitted winners are computed within the original menu.
