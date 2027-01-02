# Can Another Model Catch Bad Decisions?

**Agreement failed to protect real return.** On Pendulum with full observations, both models predicted improvement in seven cases. Four lost return. On CartPole data coverage prevented most comparisons. The evidence gives little reason to make agreement a default requirement.

## Choosing a Policy

The [protocol](crossfit-protocol.md) and [checksum](crossfit-protocol.sha256) predate these new fits. Each block contains 4,096 transitions from random actions. The [experiment](crossfit.rs) fits one `Standardizer` and 32 centers per [view](README.md) on the current observations. It [splits whole episodes](../../../../../src/learning/_folds.rs) between two models, keeping the final partial episode in one fold. Each fold takes a turn as the source of two action tables, using direct decisions and MCTS with 256 visits per cluster. The other fold evaluates those same tables.

Both models score the change from direct decisions to search over the task horizon, without discounting, from the same empirical distribution of training resets. The rule chooses the entire search table only if both gains exceed zero. It commits before seeing any of the 32 paired test starts. Changing the source gives a separate decision on the same starts.

**Direct** gives mean real return. **Raw**, **Source Only**, and **Both** give changes from Direct for unconditional search, requiring a positive source forecast, and requiring two positive forecasts. **Extra** measures Both minus Source Only. Average the two directions within each block first. Parentheses give standard errors across eight independent blocks.

| Task | View | Direct | Raw | Source Only | Both | Extra |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| CartPole | Position | 15.34 | −0.17 (0.56) | −0.19 (0.55) | 0.00 (0.00) | 0.19 (0.55) |
| CartPole | History | 34.87 | 1.14 (1.47) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) |
| CartPole | Full | 91.45 | −6.80 (3.17) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) |
| Pendulum | Position | −1,216.10 | 10.53 (12.85) | 10.53 (12.85) | 1.10 (10.46) | −9.43 (7.10) |
| Pendulum | History | −1,297.94 | −26.95 (35.52) | −6.16 (29.21) | 2.91 (27.64) | 9.06 (9.06) |
| Pendulum | Full | −1,224.42 | −90.45 (40.98) | −19.74 (24.39) | −2.51 (17.62) | 17.22 (17.22) |

The extra check on Pendulum helped History only in block 3 and Full only in block 1. With Position it vetoed seven changes, five of which would have increased return.

## Why the Rule Kept Direct Decisions

Count each rejection once in column order, across 16 decisions per row. An empty source cluster prevents a proposal. In this case all methods use direct decisions from pooled training data. A missing cluster and action pair required by either table prevents validation. With coverage, count a source gain of zero or less first, then a validation gain of zero or less. Each source column shows **accepted / harmful among accepted / mean change from Direct** across its eight decisions.

| Task | View | No Proposal | No Validation | Source Veto | Validation Veto | Source 0 | Source 1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CartPole | Position | 13 | 3 | 0 | 0 | 0 / 0 / 0.00 | 0 / 0 / 0.00 |
| CartPole | History | 8 | 4 | 4 | 0 | 0 / 0 / 0.00 | 0 / 0 / 0.00 |
| CartPole | Full | 11 | 5 | 0 | 0 | 0 / 0 / 0.00 | 0 / 0 / 0.00 |
| Pendulum | Position | 0 | 0 | 0 | 7 | 4 / 3 / −4.91 | 5 / 2 / 7.12 |
| Pendulum | History | 0 | 0 | 3 | 2 | 5 / 2 / 2.67 | 6 / 1 / 3.14 |
| Pendulum | Full | 0 | 0 | 8 | 1 | 4 / 1 / 22.25 | 3 / 3 / −27.27 |

- **CartPole.** Only four decisions had two forecasts. All four failed the source check. A zero change here says little about validation quality.
- **Pendulum Full, block 6.** With source 0 the models predicted gains of 54.83 and 79.21. Search lost 124.77 points on average and lost on all 32 starts. With source 1 the forecasts were 90.79 and 9.12. Search lost 92.42 points.
- **Pendulum History, block 7.** Both directions passed. Changing the source moved the actual gain from −271.12 to 217.25. The worst loss with source 0 was 858.50 on start 8. Block and start indices begin at zero.

## What the Clusters Miss

On the random trajectories, predict the next cluster or terminal outcome from the current cluster and action. **Gain** measures the reduction in Brier score when the predictor also sees the sign of current angular velocity. The diagnostic can read this coordinate even when the controller cannot. Validation uses the other training fold. **Drift** measures the mean squared distance between the two coarse outcome distributions, weighted by supported validation transitions. Of 32,768 validation transitions per row, exclude those missing a source pair. Fall back to the coarse prediction when only the sign lacks support.

| Task | View | Training Gain | Validation Gain | Drift | Excluded | Fallback |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| CartPole | Position | 0.0206 | 0.0058 (0.0015) | 0.0292 | 357 | 506 |
| CartPole | History | 0.0622 | 0.0446 (0.0043) | 0.0477 | 254 | 147 |
| CartPole | Full | 0.0347 | 0.0289 (0.0040) | 0.0403 | 319 | 93 |
| Pendulum | Position | 0.1500 | 0.0945 (0.0044) | 0.0871 | 19 | 109 |
| Pendulum | History | 0.0190 | 0.0125 (0.0017) | 0.0359 | 0 | 96 |
| Pendulum | Full | 0.0199 | 0.0131 (0.0013) | 0.0334 | 0 | 97 |

On CartPole with full observations, fewer than 1% of transitions lacked support for the diagnostic, yet none of the 16 decisions had enough coverage for two forecasts. Rare clusters can prevent validation of a whole table.

In every view, the sign helped less on new episodes than on the training episodes. The remaining gain on Pendulum was much smaller with History than with Position. CartPole showed the opposite pattern. Even with full observations the sign still improved predictions. Quantization can discard useful information. The prediction target changes with the partition, so the gains cannot rank the views for control.

The models share the partition, reset distribution, and random collection policy. Both can mix different movements within a cluster in the same proportions while a deployed controller changes those proportions. The [unit test](crossfit.rs) even reverses the relation between sign and successor with zero drift. Drift combines sampling noise with changes in the mix of trajectories. These checks cannot assign a particular loss to either cause.

## Reproduce

The [archive](../../../measurements/index.md#representation-aggregation) retains both directions and blank forecasts where coverage failed. The [checker](verify_crossfit.py) verifies decisions and recomputes contrasts. Across 96 directions direct decisions requested 7,668 recurrent predictions. Search requested 506,232 in the 64 directions with proposals. Validation adds model fitting and policy evaluation without extra search visits. Each proposal uses about half the transitions of the [earlier study](budgets.md), so compare policies within this experiment.

```sh
d=crates/bench/compare/representation/aggregation
(cd "$d" && sha256sum --check crossfit-protocol.sha256)
cargo test --locked -p arbolearn --example aggregation
csv=$(mktemp)
cargo run --locked --release -p arbolearn --example aggregation -- --crossfit > "$csv"
python3 -BS "$d/verify_crossfit.py" "$csv"
```
