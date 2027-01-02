# Correcting the Final Transfer in ReturnFit

For `K` horizons, [ReturnFit](../../design/adaptive-returns.md#estimate-correlated-errors) allows up to `53 × K` weight transfers. If the final transfer is needed, adjusting three weights together can preserve a cancellation that pair transfers repeatedly disturb. **We found no clear average improvement on fresh paths.** These are estimates under a fixed policy. Policy learning and solver latency were outside the experiment.

## Paired Changes in Mean Squared Error

We reran the [held-out](covariance-protocol.md) and [population](population-protocol.md) protocols on AArch64. Both columns subtract the pair-only solver's `full_mse`. Repeated correction tries a joint adjustment whenever the pair changes. The current solver reserves it for the final transfer. We averaged the paired differences within seed over 24 held-out or 36 population conditions, then calculated the mean ± one standard error over 64 seeds per task. The protocols use separate seeds.

| Evaluation | Task | Repeated | Final Transfer |
|---|---|---:|---:|
| Held-out | Lake | −3.57e-11 ± 3.08e-11 | −4.08e-11 ± 3.58e-11 |
| Held-out | Cliff | +0.000465 ± 0.0143 | +0.00123 ± 0.0138 |
| Held-out | Inventory | −4.96e-11 ± 5.31e-11 | −6.42e-11 ± 5.79e-11 |
| Population | Lake | +1.19e-9 ± 9.72e-10 | +1.19e-9 ± 9.57e-10 |
| Population | Cliff | −0.00796 ± 0.00820 | −0.00795 ± 0.00820 |
| Population | Inventory | +1.41e-10 ± 2.95e-10 | +1.96e-10 ± 2.75e-10 |

Under the protocols' tie rule, the final correction lowered calibration loss on 42 of 4,608 rows and raised it on none. It improved 74 held-out scores and worsened 60. Of 6,912 population scores, 86 improved while 62 worsened. All solvers selected the same single horizons and used the same numbers of transitions and held-out leaf queries.

On cliff seed **9114024** with a simulated tail, zero critic and 32 rollout labels, the final correction lowered calibration loss from 10048.67 to 10048.52 while held-out error rose from 5008.76 to 5023.51. With true cliff paths, zero critic and 32 exact labels, population error increased by 0.06046 ± 0.03087.

The maximum [first-order gap](population-protocol.md#compute-and-check-risk) on a separate fit using exact second moments was 0.001229 with pair transfers, 5.46e-12 with repeated correction and 0.0001524 with final correction. This bound measures optimization error for the reference fit. It does not account for uncertainty in sampled calibration data.

## Reproduction

Within each protocol, pair runs by task, seed, source, critic, label, and calibration size. In [`solve`](../../../src/rl/returns/_adaptive/_fit.rs), skip the `joint_step` block for the pair-only control. For repeated correction remove the `remaining == 0` guard. After an accepted transfer set `previous = [from, to]`, add `a * (cell(n, to) - cell(n, from)) + b * (cell(n, other) - cell(n, from))` to each gradient entry `n` and continue the loop.

The [regressions](../../../src/rl/returns/_adaptive/_tests/_extreme.rs) check a rare live cutoff and five players sharing one mixture. In the second test, feasible weights `[3, 3, 4, 3, 3] / 16` give a sum of squared errors of 1/32. The current solver must meet or beat that bound.

```sh
cargo test --locked -p arbolearn --lib --no-default-features --features rl -- \
  a_rare_live_cut_can_require_three_correlated_horizons \
  correlated_players_keep_a_feasible_mixture_on_sparse_errors
```
