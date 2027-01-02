# What Can a Shared Prefix Buy?

**Reuse the common part of paired episodes when the simulator permits it.** This saved 31% to 41% of real transition calls on the grids. Spending those savings on a fitted model changed many tied decisions. It failed the equal-cost comparison on both grids. No planner defaults change.

## Spend Only Saved Calls

Repeat the [visibility comparison](visibility.md) on 256 consecutive fits per panel starting at 9040000 and 9041000. Compare the same 16-visit incumbent S separately with continuing to 128 visits (M) and refreshing the model before restarting for 16 visits (C). Keep every fit. Freeze both policies, the original pooled model, and the original critic U before validation.

Raw switches on a strictly positive mean from 128 independent episode pairs. Share each pair's slip, payment, and survival draws. Simulate the common prefix once, saving one real call per step until the first different action. Both policies can then start from the same complete simulator state. Identical policies need no validation. This assumes reproducible external draws and cheap access to the full state. Copying an observation alone may omit hidden state or history.

On each subsequent step with different state-action pairs, Active buys a model sample and its exact expectation for each live side if the pair has enough credit. Decide before seeing the current draws. Use the same shock for the real and modeled steps from each real state. Add to each actual reward

```text
(0.9 − K) U(real successor) − [Y − E_model(Y | real state, action)]
Y = modeled reward + 0.9 U(modeled successor).
```

K records survival. Use zero continuation at terminals and the 512-step limit. Each adjustment has zero conditional mean. A centered model prediction can still increase noise or change the wrong ties. Clock uses just the first term. Independent uses unrelated model noise. FullClock and Full apply the clock or both corrections everywhere.

## What Changed

Each entry averages 256 fits. Direct is the true discounted gain of always switching. The next column compares the gains of Active and Raw with paired standard error. Tie counts the contribution to that difference from switching on exactly zero raw estimates. Gap compares Active with the best retrospective mixture of fixed alternatives within its mean validation budget.

| Task | Panel | Candidate | Direct | Active Minus Raw ± SE | Tie | Gap | Calls Saved by Sharing |
|---|---:|---|---:|---:|---:|---:|---:|
| Lake | 9040 | M | +.002376 | +.000148 ± .000132 | +.000066 | −.000225 | 32.46% |
| Lake | 9041 | M | +.002494 | +.000121 ± .000170 | +.000169 | −.000147 | 31.42% |
| Lake | 9040 | C | +.002900 | +.000424 ± .000203 | +.000370 | −.000402 | 36.07% |
| Lake | 9041 | C | +.002868 | +.000268 ± .000175 | +.000047 | −.000099 | 32.32% |
| Cliff | 9040 | M | −.008850 | −.001573 ± .000310 | −.001723 | −.002793 | 31.52% |
| Cliff | 9041 | M | −.008367 | −.002082 ± .000297 | −.002052 | −.003254 | 31.12% |
| Cliff | 9040 | C | +.001931 | +.000591 ± .000149 | +.000566 | −.000947 | 40.67% |
| Cliff | 9041 | C | +.002827 | +.000825 ± .000196 | +.000853 | −.001298 | 39.45% |

Contracts differs immediately or never. No savings accrue and Active reproduces Raw on all 1,024 comparisons.

The alternatives include keeping or replacing the frozen policy without validation, Raw and FullClock at 128 or 256 pairs, and Clock at 128. Each real step and model query costs one unit. Snapshot and cached critic reads are free. Charging per model outcome slot instead would exceed the original paired call budget in 387 of 2,048 grid comparisons. Work counts give no wall-clock guarantee.

## Why the Cliff Losses Grew

After scoring, enumerate all reachable transitions under each cliff policy. Every reachable step pays −1 and the goal is reachable in all three policies on all 512 fits. With T equal to the number of steps to the goal, capped at 512, the score is `−10 + 10 E[0.9^T]`. Longer search lowers the expected discount at arrival. The earlier [unobserved fall](../tails.md) describes another failure mode.

Active broke 66 raw ties in favor of M in each panel, including 56 and 60 harmful switches. Across all decisions the number of harmful switches grew from 40 to 93 and from 37 to 99. The [regressions](../../../../crates/bench/compare/budget/exit/visibility/active/tests.rs) preserve the worst tie reversal in each panel without forcing future searches to repeat the old actions.

| Seed | Active Estimate | Full Estimate | True Gain |
|---:|---:|---:|---:|
| 9040224 | +.006018 | −.033826 | −.029754 |
| 9041053 | +.006205 | −.009029 | −.026931 |

For C on Cliff, a retrospective check assigns the same number of switches uniformly among raw ties with funded queries. Its expected contributions are +.000523 and +.000805. The observed tie gains exceed those by less than one permutation standard deviation. Much of the benefit comes from switching more often when the candidate already tends to improve.

Full reduced mean squared error against FullClock by 44% to 63% on every grid panel. Even Full had larger mean squared error than simply predicting zero change. A reduction in noise alone provides little evidence for replacing a policy.

## Reproduce

```sh
cargo test --locked -p arbolearn --example budget pooled::exit::visibility::active::
cargo run --locked --release -p arbolearn --example budget -- --active-validation > active.csv
python3 -B -S crates/bench/compare/budget/exit/visibility/active.py active.csv
```

The [experiment](../../../../crates/bench/compare/budget/exit/visibility/active.rs) fixes random streams by task, fit, and candidate. The [summary](../../../../crates/bench/compare/budget/exit/visibility/active.py) checks the calling budget, frozen decision signs, and negative controls. It reports validation costs after candidate preparation, which the raw file lists separately. A gain below −1e−9 labels a harmful switch. This tolerance never changes the decision.
