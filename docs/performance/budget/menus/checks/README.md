# When Keeping the Early Action Hurts

**Checking only the new move missed the largest loss.** The early move hid a fall. A veto saved half the simulator draws on CliffWalking in the second block but kept that dangerous move. Reusing the critic's training observations caught this case without new samples. Neither rule met the [fixed criteria](protocol.md) for a consistent benefit across both grids.

Each task and block contains 32 independent fits with 128 roots per fit. P is the recommendation at eight visits and F the final action after 128 visits of the same search. Both remain available. Regret measures lost value under the optimal continuation after that one move. Tables show the mean paired difference and one standard error across fits, counting all roots. Negative differences favor the rule named first. Each primary comparison needs an upper endpoint below zero at two standard errors in both blocks on each grid. These are descriptive checks.

## Can a Second Reading of the Tree Save Draws?

When P and F differ, Draw16 asks a simulator for 16 draws per action and keeps P on a tie. Veto skips those draws if the best visited greedy continuation also chooses P. A third move leaves the simulator comparison intact. The first random control skips as many disagreements as Veto. The second cancels as many of Draw16's accepted changes. Each matches counts within a fit.

| Task | Block | Skipped / Disagreements | Against Skipping | Against Cancellation | Against Draw16 |
| --- | --- | ---: | ---: | ---: | ---: |
| FrozenLake | 0 | 84 / 567 | −0.000077 ± 0.000046 | −0.000053 ± 0.000036 | +0.000335 ± 0.000055 |
| CliffWalking | 0 | 324 / 705 | −0.000476 ± 0.000164 | −0.000396 ± 0.000160 | +0.000191 ± 0.000243 |
| Contracts | 0 | 0 / 630 | 0 | 0 | 0 |
| FrozenLake | 1 | 86 / 543 | −0.000014 ± 0.000042 | −0.000026 ± 0.000041 | +0.000381 ± 0.000065 |
| CliffWalking | 1 | 349 / 693 | +0.004200 ± 0.004882 | +0.004331 ± 0.004911 | +0.008270 ± 0.008056 |
| Contracts | 1 | 0 / 588 | 0 | 0 | 0 |

Veto beat random skipping clearly only in the first CliffWalking block. On FrozenLake it increased regret against Draw16 in both blocks. In the second block it canceled 65 changes, preventing one loss and discarding 62 improvements. Two had equal regret. Contracts never triggered the veto.

## Can the Critic's Observations Correct the Model?

Model takes F only if the original one-step forecast rates it strictly above P. Critic changes just the source of the root transitions, reusing the observations that trained the value function. Both use that same function at the successor. The random control switches to F as often as Critic does within each fit.

| Task | Block | Critic vs. Model | Critic vs. Full | Model vs. Full | Critic vs. Random |
| --- | --- | ---: | ---: | ---: | ---: |
| FrozenLake | 0 | −0.000203 ± 0.000122 | −0.000052 ± 0.000120 | +0.000151 ± 0.000124 | −0.000722 ± 0.000099 |
| CliffWalking | 0 | −0.000516 ± 0.000349 | −0.002385 ± 0.000352 | −0.001869 ± 0.000480 | −0.002006 ± 0.000244 |
| Contracts | 0 | 0 | +0.040192 ± 0.006281 | +0.040192 ± 0.006281 | 0 |
| FrozenLake | 1 | −0.000112 ± 0.000090 | +0.000062 ± 0.000126 | +0.000174 ± 0.000099 | −0.000596 ± 0.000096 |
| CliffWalking | 1 | −0.008711 ± 0.008041 | −0.002712 ± 0.000338 | +0.005999 ± 0.008138 | −0.004678 ± 0.002561 |
| Contracts | 1 | 0 | +0.036047 ± 0.005399 | +0.036047 ± 0.005399 | 0 |

Critic improved on F in both CliffWalking blocks. Its advantage over Model remained uncertain on both grids. On Contracts the first transition is deterministic. Both scores matched on every action as expected. Neither cache rule accepted any of the 1,218 changes. Rejecting all of them lost 744 improvements and avoided 474 losses. Later visits can reveal information about the contract's payment beyond the first transition.

We checked whether F had a lower minimum observed return in the critic sample than in the model fit. Only two of the 3,726 disagreements met this condition, both on CliffWalking. At `23/0` in block 0 the rules agreed. At `6/121` in block 1, the critic sample lowered the estimate of F but lowered P even more. Critic took F, adding 0.235887 in regret. This check found no explanation for the aggregate gain.

## Keep the Counterexamples

Compare Veto with Draw16 and Critic with Model. The worst losses give regret increases and stream/offset. The counts use a tolerance of `1e-9`.

| Task | Block | Veto Wins / Losses | Worst Veto Loss | Critic Wins / Losses | Worst Critic Loss |
| --- | --- | ---: | ---: | ---: | ---: |
| FrozenLake | 0 | 5 / 49 | 0.101821 (15/92) | 90 / 65 | 0.113981 (10/49) |
| CliffWalking | 0 | 95 / 59 | 0.811708 (29/39) | 119 / 161 | 0.160258 (15/57) |
| Contracts | 0 | 0 / 0 | 0 | 0 / 0 | 0 |
| FrozenLake | 1 | 1 / 62 | 0.113981 (3/12) | 83 / 66 | 0.101821 (14/12) |
| CliffWalking | 1 | 90 / 71 | 33.017210 (16/107) | 107 / 170 | 0.361023 (31/95) |
| Contracts | 1 | 0 / 0 | 0 | 0 / 0 | 0 |

### A Missing Fall on the Early Move

We selected `16/107` in the second CliffWalking block after observing the largest Veto loss. At state 25 the prefix chose action 2, the final search switched to optimal action 0, and the greedy continuation chose 2. The [earlier reversals](../reversals.md) had a missing fall on F. Here the model missed the fall on P. This one decision accounted for 97.5% of Veto's net increase in regret against Draw16 and 92.5% of Critic's net gain over Model in this block.

The [regression test](../../../../../examples/budget/adaptation/confirm/checks.rs) fixes the candidate actions and critic. The two samples contain the same ordinary outcomes for each action. Neither sample contains a fall for F. On P, the original transition fit has zero falls in 16 draws and the critic observations have seven. A fall has one-step return −108.867163 including the continuation. The two middle interventions on P change either the probability of falling or the conditional frequencies of ordinary outcomes, holding F fixed.

| Source | P | F | Choice |
| --- | ---: | ---: | --- |
| Model | −9.783882 | −9.788890 | P |
| Restore only the fall probability on P | −53.132817 | −9.788890 | F |
| Change only ordinary frequencies on P | −9.775748 | −9.788890 | P |
| Change only ordinary frequencies on F | −9.783882 | −9.770621 | F |
| Critic | −53.128242 | −9.770621 | F |
| Draw16 | −34.558362 | −9.776753 | F |

Restoring the missing fall was sufficient to change the cache decision. Updating F's ordinary frequencies alone also reversed the close original ordering. These interventions describe the cached comparison. They leave the search tree unchanged. Future tests of missing outcomes should examine both candidates before looking at the losses.

## Account for the Work

All rules in the two comparisons finish the same model search. Draw counts below are totals for both actions per test root. Each draw requires one simulator step on the grids or two steps and a Bernoulli observation on Contracts. Veto also reads an alternative continuation from the finished tree. The fitted-model reference used by the audit plays no role in the action ranking.

| Task | Block | Recurrent Rows | Draw16 Draws | Veto Draws | Critic Terms |
| --- | --- | ---: | ---: | ---: | ---: |
| FrozenLake | 0 | 87.13 | 4.43 | 3.77 | 11.98 |
| CliffWalking | 0 | 71.47 | 5.51 | 2.98 | 11.98 |
| Contracts | 0 | 86.31 | 4.92 | 4.92 | 8.00 |
| FrozenLake | 1 | 87.05 | 4.24 | 3.57 | 11.98 |
| CliffWalking | 1 | 70.21 | 5.41 | 2.69 | 11.98 |
| Contracts | 1 | 86.03 | 4.59 | 4.59 | 8.00 |

Model reuses the existing forecast. Critic caches four additional scores per grid root or eight on Contracts. The terms column counts positive outcomes aggregated across those actions, including on singletons. The [trial generator](../../../../../examples/budget/tasks.rs) discards the critic's transition table. The experiment reconstructs it by repeating the same training stream offline. Retaining that table during fitting would avoid this replay. These counts describe distinct observations, cache work, and model queries. They do not measure elapsed time.

## Reproduce

The [index](../../../../../crates/bench/measurements/index.md#budget-menus) contains 5,231 cases. P and F differ at 3,726 roots and greedy alone differs at 1,505 others. The `lower` bit records the comparison of the two minima on F, even on a greedy-only disagreement. The [costs](../../../../../crates/bench/measurements/samples.md) (`costs.csv`) and [paired effects](../../../../../crates/bench/measurements/samples.md) (`summary.csv`) restrict the lower-return subgroup to disagreements between P and F. The other subgroup includes all remaining roots. Each subgroup uses the same denominator of 4,096 for its contribution to the overall mean. The `saved` and `missed` fields sum regret decreases and increases. The random controls give expectations without individual winners.

Run the [checker](check.py) with `--write-index` to regenerate all three CSV files. The Rust replay checks every indexed decision and detects omitted disagreements.

```sh
cargo test --locked --release --example budget confirm_checks_ -- --nocapture --test-threads=1
cargo test --locked --release --example budget confirm_checks_panel -- --ignored --nocapture --test-threads=1 > target/checks.log
python3 -BS docs/performance/budget/menus/checks/check.py target/checks.log
cargo test --locked --release --example budget replay_confirm_checks_cases -- --ignored --test-threads=1
```
