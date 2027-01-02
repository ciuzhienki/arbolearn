# When Is Another Candidate Worth Checking?

**Only FrozenLake benefited consistently from a ranked challenger against both controls.** Most of the CliffWalking savings came from a handful of roots with just one alternative. On Contracts the ranking beat random selection, yet challenging the original recommendation gave no consistent gain. Keep this procedure experimental.

Use two independent blocks of fresh roots, separate from the [earlier diagnosis](attribution.md). The baseline compares P, the move at visit eight, with F, the final move, using 16 simulator draws each only when they differ. All rules make identical decisions in that case. When a larger menu produces the same recommendation twice, the ranked rule challenges it with the other visited move with highest Q. The random rule chooses a challenger uniformly from the same list. Both compare two moves with 16 draws each and keep the incumbent on a tie. Singletons play directly.

## Test Both Controls

The [protocol](rival-protocol.md) requires the mean regret difference plus two standard errors to be negative against both controls in both blocks of every task. Each row averages 32 paired fit means over 128 roots per fit. The last two columns give ranked minus the stated control, with one standard error. These are conditional expectations over the declared independent simulator distributions and, for the random rule, an exact uniform average over eligible candidates. All expectations use the [offline calculation](README.md). No true labels or probabilities enter the challenger selection.

| Task | Block | Baseline | Ranked | Against Baseline | Against Random |
| --- | ---: | ---: | ---: | ---: | ---: |
| FrozenLake | 0 | 0.006754 | 0.004625 | −0.002129 ± 0.000207 | −0.000541 ± 0.000081 |
| FrozenLake | 1 | 0.006226 | 0.004412 | −0.001813 ± 0.000194 | −0.000433 ± 0.000081 |
| CliffWalking | 0 | 0.022726 | 0.012665 | −0.010061 ± 0.008108 | +0.000035 ± 0.000089 |
| CliffWalking | 1 | 0.055909 | 0.036360 | −0.019548 ± 0.011142 | −0.000249 ± 0.000096 |
| Contracts | 0 | 0.106091 | 0.105867 | −0.000225 ± 0.002395 | −0.007083 ± 0.000826 |
| Contracts | 1 | 0.108656 | 0.109509 | +0.000852 ± 0.002391 | −0.006940 ± 0.001221 |

CliffWalking missed the check against baseline in both blocks. In block 0 at stream 8, offset 28, a switch from action 1 to 0 saved 33.303 in expected regret. This one root accounted for 80.8% of the net gain over baseline. In block 1 the roots at `5/77` and `16/15` accounted for 82.5% together. Each menu had two moves. The random and ranked rules therefore selected the same rival.

## Separate the Cost of Challenging from the Value of Ranking

The next two effects split the change from baseline by the number of eligible rivals. Each uses the full 4,096 roots as its denominator. Their sum gives the baseline difference above before rounding. Draws are additional simulator draws per root for either challenge.

| Task | Block | One Rival | More Than One | Effect with One | Effect with More | Extra Draws |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FrozenLake | 0 | 832 | 2,009 | −0.000933 | −0.001196 | 22.20 |
| FrozenLake | 1 | 841 | 1,933 | −0.000847 | −0.000966 | 21.67 |
| CliffWalking | 0 | 379 | 1,169 | −0.009578 | −0.000482 | 12.09 |
| CliffWalking | 1 | 396 | 1,157 | −0.018334 | −0.001215 | 12.13 |
| Contracts | 0 | 1,262 | 850 | +0.003608 | −0.003833 | 16.50 |
| Contracts | 1 | 1,196 | 926 | +0.003221 | −0.002368 | 16.58 |

On Contracts the cost from challenging with one rival offset much of the gain with several rivals. In block 1 at stream 2, offset 78, the incumbent paid with probability 0.7481 and the only rival with probability 0.4726. The actual 16 draws produced seven successes for the incumbent and eight for its rival. Both rules switched, losing 2.4794. That root's expected loss from challenging was 0.0832.

The two challenge policies each add 414,400 draws to the baseline's 117,824 across 24,576 roots. The additional cost is 549,888 simulator steps and 135,488 Bernoulli draws. Every retained move was visited when search ran. On unchanged recommendations the rules inspected 39,294 menu entries and considered 26,344 eligible rivals. Candidate counts describe the work required to make a decision. Diagnostic extraction, distribution enumeration, and reference solutions are offline. These counts do not measure elapsed time.

## Verify the Actual Decisions

Each challenge also ran with fixed simulator seeds. The following differences use the actual sampled outcomes and the single random rival drawn at each eligible root. The largest loss compares ranked with baseline.

| Task | Block | Against Baseline | Against Random | Largest Loss |
| --- | ---: | ---: | ---: | ---: |
| FrozenLake | 0 | −0.001927 | −0.000466 | 0.113981 |
| FrozenLake | 1 | −0.001802 | −0.000612 | 0.113981 |
| CliffWalking | 0 | −0.010208 | +0.000096 | 0.361023 |
| CliffWalking | 1 | −0.019419 | −0.000273 | 0.160258 |
| Contracts | 0 | −0.003592 | −0.008658 | 2.084183 |
| Contracts | 1 | +0.003432 | −0.007173 | 2.479377 |

The [index](../../../../../crates/bench/measurements/index.md#budget-menu-draws) retains all 16,632 roots with a comparison, including original disagreements. The [checker](rival.py) reconstructs random rival IDs from the separate candidate stream, validates ties and possible reported means, and verifies every decision. The [summary](../../../../../crates/bench/measurements/samples.md) (`rival-summary.csv`) counts wins and losses beyond `1e-9`. It retains positive and negative totals, largest losses and stream/offsets. The [means](../../../../../crates/bench/measurements/samples.md) (`rival-regret.csv`) and [costs](../../../../../crates/bench/measurements/samples.md) (`rival-costs.csv`) give the underlying totals and denominators.

Run from the repository root. Add `--write-index` to the last command only to regenerate the four tables.

```sh
cargo test --locked --release --example budget draw_rival_ -- --test-threads=1
cargo test --locked --release --example budget draw_rival_panel -- --ignored --nocapture --test-threads=1 > target/draw-rival.log
python3 -BS docs/performance/budget/menus/draws/test_rival.py
python3 -BS docs/performance/budget/menus/draws/rival.py target/draw-rival.log
```
