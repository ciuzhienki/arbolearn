# Bias correction against a higher-precision learner

Matching the f32 powers removed an Inventory cross-worker discrepancy. An independent [float64 replay](../reference.py) put the native JAX endpoint closer to the nominal Adam trajectory. Separate agreement between workers from accuracy against a fixed mathematical algorithm.

## Hypothesis and controls

Keep both moment recurrences in f32, including their original betas. In the proposed arm widen **those same betas** to f64 before raising to an integer power, subtracting from one, taking a square root and forming the multiplier and scaled epsilon. Round both coefficients once to f32. The existing accelerated path performs all these operations in f32. Check both the isolated coefficients and their effect through the whole fit. Use the [confirmation](confirmation.md) Rust inventory. The original and proposed `crates/burn/src/_adam.rs` SHA-256 values are

```text
9fd2f60752bf3f1d93a5b80e4d8a3bc16e4347fd20d41ff065c7b5b0ad1d9cc0
d8b207f633b96c787d62593abf5405ea255a2238b417f32447c37e62845352ce
```

Compare identical release builds of q_control with cpu-fast, mlp-plan and search, on both the eager Burn and scheduled paths. Include an unaccelerated default-features Burn worker on the same replays. Use the raw initial weights, features, legal ordering, samples, rewards and discounts in a NumPy float64 implementation of the Huber gradient, target network and Adam. Use the configured f32 betas, rate and epsilon as real inputs in the primary oracle. Also report a sensitivity analysis with the nominal decimal inputs. For fixed Monte Carlo returns take the provided target. A separate scalar check uses decimal powers to audit the coefficient calculation. Include finite differences for gradients.

### Inputs and decision

Use Lake, Cliff and Inventory. Keep rate 0.004, discount 0.95, target sync eight and these fixed (updates, batch, hidden width) schedules.

| Objective | Updates | Batch | Hidden |
| --- | ---: | ---: | ---: |
| Double DQN | 64 | 64 | 64 |
| Double DQN | 128 | 63 | 95 |
| DQN | 35 | 17 | 31 |
| Returns | 129 | 13 | 47 |

Use [the same seed conversion](../screen.py). Development uses four new seeds plus two known numerical cases. Validation uses eight new seeds. Confirm on two unopened panels of 24 seeds each. Key commitments in order

```text
caed684d264f2fd9d54aa818113a4e51b05f102efd1a7cbac1971993bc5ef7de
334650aa0e691903ec0b072e4288eedb4b51a26b5227f11a4914799c2d71db4d
02c21c3906e8c4f3b30d5548282906c09424e2d17c4ae2075701b73c0ea4f282
c3e66bc094d4db0d909906e645f818528390d7fae0b4c464025e7484023c409b
```

For each seed and each accelerated engine take the geometric mean over the twelve cases of proposed/current for each of three endpoints. Use RMS error across final legal Q values, RMS error across final online parameters, and warm fit time (median of five calls following one warmup). Apply a floor of 1e−15 to each RMSE. Require median ratios under 0.85 on both errors and under 1.10 on timing at validation. For confirmation require those same limits on upper bounds. Use ranks 5 and 20 among 24 seed ratios in each panel. The simultaneous two-sided miss bound over twelve comparisons is 0.01853 under independent sampling. Shared host loads can introduce correlation. Maintain separate first, setup, power calculation, input preparation, build and end-to-end costs.

Record every changed greedy action and mean and start return. Flag any drop in either return above 0.001, any additional mismatched action against the oracle, and any additional absolute Q error above 0.001. Check target snapshots, entire loss traces and extreme cases. Even a passed typical error test needs a risk and compatibility review. Do not replace a fixed legacy reproduction mode from this study alone.

Allow one CPU per fit and up to two for builds. Budget two CPU hours per panel including builds. Rotate arm order deterministically with seed index and case. Compare returned inputs exactly, run each arm in a fresh process and keep raw traces compressed outside Git. Operational failures permit a documented correction and restart on identical inputs. An unexplained mismatch stops promotion. No adjustment after validation. A failed validation leaves later keys sealed.
