# Which Differences Affect the Policy

The [longer check](../../../crates/bench/measurements/index.md#burn-precision) measured how rounding differences accumulate over 512 updates with batch 17, hidden size 31, and a target refresh every eight steps. Each variant covered lake, cliff, and inventory with DQN, Double DQN, and return regression. The ten seeds were 11, 23, 37, 41, 53, 71, 89, 103, 131, and 173. Replay hashes matched across all four variants. Repeated reports within each worker were stable. Use shorter runs with strict numerical checks for timing.

| Rust Power | JAX Power | Median Max Q Gap | P95 Max Q Gap | Worst Q Gap | Cases above 0.001 | Worst Loss Gap |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Integer | Native | 2.05e-5 | 0.02511 | 1.721 | 13 | 0.10835 |
| Integer | Integer | 3.81e-6 | 1.72e-5 | 0.001703 | 1 | 6.47e-6 |
| Float | Native | 3.81e-6 | 1.14e-5 | 0.002537 | 1 | 9.39e-5 |
| Float | Integer | 2.24e-5 | 0.02511 | 1.721 | 11 | 0.10835 |

Each case contributes its largest absolute difference over final legal Q values. The table reports the median, nearest-rank P95, and maximum of those case differences. The threshold column counts cases whose maximum exceeded the threshold. The last column gives the largest absolute loss difference across updates and cases.

The [Rust optimizer](../../../crates/burn/src/_adam.rs) uses `f32::powi` for both Adam bias corrections. The float variant used a private CPU build that replaced both occurrences of `.powi(t)` with `.powf(t as f32)`. Native JAX computes the powers inside the update. With `--jax-powi`, the [oracle](../../../crates/bench/compare/training/control_jax.py) computes two coefficients per step in float32 by integer exponentiation during setup. It keeps them with the batches. This changes the compiled inputs, so native JAX remains the primary timing comparison.

Using similar power calculations in both workers reduced most of the large Q differences. The remaining outliers show why small rounding errors deserve a closer look. To investigate a single seed, build `q_control` with `cpu-fast` and run the following in the comparison environment.

```sh
python3 crates/bench/compare/training/control_drift.py crates/burn/target/release/examples/q_control \
    --task cliff --method dqn --seed 53 --steps 512
```

The [diagnostic](../../../crates/bench/compare/training/control_drift.py) reruns independent Rust prefixes and checks the complete inputs of each prefix. It compares the instrumented JAX scan with the ordinary resident scan on every final state tensor and every loss. The procedure takes quadratic work and runs outside the timers.

For each current state in a training batch, the diagnostic recomputes the inputs to the hidden ReLU in float64 from the weights entering that update. A change of sign near zero can switch the derivative between zero and one. These estimates cannot establish the exact rounding of the single-precision matrix products. They also leave successor activations unobserved.

In the [selected trajectories](../../../crates/bench/measurements/index.md#burn-precision), cliff DQN with seed 53 had its first estimated ReLU disagreement at update 108. Both estimates for one unit lay within 3e-7 of zero. The largest weight gap rose from 1.85e-6 to 6.23e-5 during that update and reached 0.573. With integer powers the diagnostic found no split, and the final gap was 1.85e-6. Even with integer powers, cliff return regression with seed 173 showed an estimated split at update 509.

**For each variant, the workers chose different greedy actions in two of 90 fits.** A fit can change the choice in several states. The [action margins](../../../crates/bench/measurements/index.md#burn-precision) use the original shuffled legal order. Each worker's margin compares its selected action with the other worker's selection using its own Q values. On lake the margins were within 6e-8. On cliff they reached 0.0223.

The two policies produced identical start and mean returns in all cases. The exact occupancy decomposition assigned zero change to every switched state. The largest difference in Q RMSE for the default comparison was 0.0324. Equal returns on these tasks can coexist with substantial differences in value estimates.

## A Wider Network and a Small Discrepancy

With 16 × 768 and seed 41 on inventory, a 35-step timing check rejected one of 55 Q values. Its absolute difference was 9.63e-6. The tolerance for each value was 5e-6 plus 5e-5 times the absolute reference value. We kept that tolerance and excluded the failed timing. The diagnostic found no estimated ReLU sign change in the current-state rows at any step of this fit. Matching integer powers reduced the maximum weight difference from 5.44e-7 to 3.73e-8.

The [same width at ten seeds](../../../crates/bench/measurements/index.md#burn-precision) gave 30 Double DQN comparisons. The worst Q difference was 0.002004 with native JAX powers. Three cases had a maximum weight difference above 0.001. The [first estimated ReLU disagreements](../../../crates/bench/measurements/index.md#burn-precision) occurred at step 22 on inventory with seed 131, step 22 on cliff with seed 53, and step 12 on cliff with seed 173. In the inventory case, the estimated input to one ReLU was −2.19e-10 for Burn on Arm and 4.88e-8 for JAX.

With integer powers the diagnostic found no split in those three cases. Over the 30 comparisons the worst Q difference fell to 1.91e-6, and the worst weight difference fell from 0.02131 to 3.37e-7. Both power conventions gave identical greedy actions and returns across learners on these tasks.

## A Controlled Change to One Derivative

The [supervised comparison](../../../crates/bench/compare/training/supervised/quality/README.md) adds regression and hard and soft classification. A [diagnostic replay](../../../crates/bench/compare/training/supervised/quality/gates/switches.md) used separate f32 forward passes to find the first inferred disagreement in a ReLU gate. It changed one JAX derivative at that coordinate and left the forward prediction intact. Of 52 wide fits, 18 originally failed. Fifteen passed after this change. Two still failed after a change and one had no inferred disagreement. These replays identify sensitivity at the kink. They do not recover the masks inside the original backward passes. Keep the original failures in the numerical comparison.
