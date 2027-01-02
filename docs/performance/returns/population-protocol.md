# Why Can One Step Beat a Fitted Mixture?

## Freeze a New Panel

The [first comparison](covariance.md) found that one step often beat the full covariance fit. Now remove test trajectory noise while retaining uncertainty in both calibration and model fitting. Keep the [same tasks and policy](covariance-protocol.md), 13 decisions, discount 0.9, true first step, two independent fitted models, three critics, and two forms of calibration label. Use new seeds 9116000 through 9116063 for the lake, 9117000 through 9117063 for the cliff, and 9118000 through 9118063 for inventory.

Use nested prefixes of 32, 512, and 8192 paths per seed. Freeze all choices at each prefix. Evaluate population MSE by summing over transition branches after calibration. No scoring sample, fit selection, or extra model draws enter these comparisons. Each risk conditions on the realized models and plan. The independent reset value in the true task is the common target.

The primary prediction is that with **real paths, a fitted critic, and independent rollout labels**, increasing calibration from 32 to 8192 reduces the mean excess MSE over one step on each task. Report the paired change and its standard error, even if the difference reverses. A second comparison holds these settings fixed and substitutes the simulated tail. Keep the exact critic on true paths as a mathematical control. Report all 108 conditions. These are descriptive comparisons of prediction error for a fixed policy.

## Split the Effect of Using More Steps

Let V denote the exact reset value and G the one-step forecast. For a frozen weighted estimate W, define D = W − G. Replace the critic at every stopping depth with the true remaining value on the same path. Keep the weights and simulated states fixed. Denote the resulting difference by Q. Split excess risk into three terms.

```text
MSE(W) − MSE(G) = E[D²] + 2 E[(G − V) Q] + 2 E[(G − V) (D − Q)]
```

The first term is the size of the change. The second measures how the dynamics after the first transition correlate with the initial error. It vanishes on true paths by conditional expectation. The third measures the contribution of critic errors to this correlation and vanishes with an exact critic. When both vanish the mixture cannot beat one step in population. The terms interact through D and the frozen weights. Comparing the same nominal horizons across perturbed tasks need not preserve their values.

## Compute and Check Risk

The [enumeration](../../../crates/validation/examples/return_covariance/population.rs) tracks the mean error and the matrix M of second moments of all five errors relative to the true remaining value. Condition on each action and successor. The error at a continuing depth is the one-step error under the true value plus the discounted child error. At its stopping depth use the supplied critic. Average the resulting products over the legal actions and branches. A parallel mean using only true leaf values yields the conditional mean needed for the second term above.

Factor M into at most five rank-one terms. Pass those vectors through identity edges and the original `ReturnFit` solver to obtain a population reference. The unscaled vectors preserve the objective up to a common multiplier. Check the factorization residual and evaluate each plan directly against M. For a nonnegative unit-sum reference w, set R = wᵀ M w. Convexity places the minimum between R − g and R, where g = 2 (R − minᵢ (M w)ᵢ). Record g to expose any uncertainty in the reference. Compare the calibrated plan, its chosen single horizon, and one step against this interval.

Use the seed as the unit of replication within each condition. Average the 64 paired differences and divide their sample standard deviation by eight. Use the previous tie tolerance for counts. Retain the worst seed, the mean of each decomposition term, the maximum reference gap, and the paired changes with calibration size. Never count overlapping prefixes or shared critic and model draws as independent observations.

```sh
cargo test --locked -p mcts-validation --example return_covariance
cargo run --locked --release -p mcts-validation --example return_covariance -- --population > population.csv
```
