# Do Simulated Steps Help When the Critic Uses the Same Model?

**Using a second model helped on Cliff and Inventory. Averaging the two one-step forecasts gave lower mean squared error on all three tasks.** The [predeclared screen](coupling-protocol.md#metrics-and-decisions) failed on every task. These results give no reason to start a control experiment with this procedure.

The [earlier study](population.md) used separate models for the simulated path and the leaf value. Here each seed provides two independent fitted models (A and B). Both learn from four true draws per legal state and action. Each forecast starts with one true transition. **Same** continues in A with its own remaining value, or in B with its own value. **Cross** swaps the two critics. **Real** continues under true dynamics with either fitted critic. **One** stops after the first transition and reads one fitted critic. These four scores average the two directions' risks within seed. Only the **ensemble** averages both critics' predictions before squaring the error.

We score the expected return from reset under a uniform policy with a horizon of 13 decisions and discount 0.9. Calibration uses independent true rollout labels. Each frozen plan is scored by integrating over fresh trajectories. The 64 independent seeds per task capture variation in the two model fits and calibration. The paired standard error (SE) is the sample standard deviation of the 64 differences divided by eight.

## What the Second Model Buys

The primary comparison uses 512 calibration starts. Negative differences favor Cross. The screen requires the last column below zero on each task. Wins, ties, and losses use the [declared tolerance](coupling-protocol.md#metrics-and-decisions). Means and SEs use all differences at full precision.

| Task | Cross MSE | Ensemble MSE | Difference ± SE | W / T / L | Mean + 2 SE |
|---|---:|---:|---:|---:|---:|
| Lake | 0.00002162 | 0.000005487 | +0.00001613 ± 0.00000439 | 0 / 0 / 64 | +0.00002491 |
| Cliff | 3483.28 | 3424.81 | +58.47 ± 74.61 | 11 / 0 / 53 | +207.70 |
| Inventory | 4.88867 | 4.65233 | +0.23633 ± 0.02523 | 1 / 0 / 63 | +0.28678 |

Cliff had large swings. On seed **109334506176816** Cross beat the ensemble by 2611.92. On **109334506176815** it lost by 649.79. The median difference was +131.80. The average difference was smaller than one SE, so even the direction of the average on new Cliff seeds remains uncertain.

Cross beat Same in 63 of 64 Cliff pairs and 61 of 64 Inventory pairs. Against One, the improvement was smaller. For the two one-step forecasts X and Y on a shared first transition, the ensemble reduces their mean risk by E[(X − Y)²] / 4. That gain exceeded the improvement from crossing models on both tasks.

| Task | Cross − Same ± SE | Cross − Real ± SE | Cross − One ± SE | One − Ensemble |
|---|---:|---:|---:|---:|
| Lake | +0.00000586 ± 0.00000386 | +0.00000511 ± 0.00000582 | +0.00001215 ± 0.00000408 | 0.00000398 |
| Cliff | −737.75 ± 165.95 | −196.22 ± 49.86 | −712.61 ± 166.39 | 771.08 |
| Inventory | −0.11247 ± 0.02650 | −0.02989 ± 0.01889 | −0.07121 ± 0.02738 | 0.30754 |

At the nested 32-start prefix the differences between Cross and the ensemble were +0.000696 ± 0.000081 on Lake, +542.86 ± 100.39 on Cliff and +0.902 ± 0.109 on Inventory. Additional calibration reduced each gap. Both prefixes use the same fitted models and share the first 32 samples.

## How Much Can More Calibration Recover?

As a diagnostic after scoring, we asked how far a perfect choice of weights could go on the same fitted models. For each direction, the [population reference](population-protocol.md#compute-and-check-risk) bounds the minimum MSE over all frozen convex combinations of the five depths. Its risk R and first-order gap g put the optimum between R − g and R. Average the bounds within seed, then subtract the ensemble MSE. This calculation never chooses the deployed weights.

| Task | Cross at 512 − R | Lower Bound on Optimum − Ensemble | Mean `g` |
|---|---:|---:|---:|
| Lake | 0.00001314 | +0.00000299 | 7.18e−21 |
| Cliff | 32.76 | +25.72 | 1.43e−7 |
| Inventory | 0.04783 | +0.18850 | 7.48e−14 |

Even eliminating all calibration error could not reverse the average ordering on these seeds. This bound applies to the five depths, one simulated suffix and a frozen mixture in each direction. A procedure that averages multiple simulated paths, uses extra observations or changes how it combines critics has a different prediction law.

## Why the Same Model Cannot Correct Itself Here

When the critic exactly solves its simulator's remaining problem, every deeper forecast has the one-step forecast as its conditional mean given the first transition. [The identity](coupling-protocol.md#why-a-matched-critic-cannot-improve-with-depth) holds even for a biased simulator. If the mixture changes the prediction by D, it adds E[D²] to the MSE. The model and critic terms cancel. At 512 starts these terms averaged +99.41 and −99.41 on Cliff. The remaining excess was 25.14. Across both prefixes and all tasks Same recorded 0 wins, 53 ties, and 331 losses against One.

The weights must be independent of the scored suffix. In a [two-step test](../../../crates/validation/examples/return_covariance/coupling.rs) the true value is zero and the simulator predicts +0.9 with probability 0.75 and −0.9 otherwise. Its one-step forecast of 0.45 has MSE 0.2025. On a negative outcome a mixture of two thirds of 0.45 and one third of −0.9 gives zero. On a positive outcome one step is best. Selecting weights after seeing each outcome gives an apparent MSE of 0.151875. Either frozen choice scores at least 0.2025 on fresh paths.

## Costs and Reproduction

Cross and the ensemble spend the same two model fits. The ensemble uses one true transition and two live leaf values per target, with no calibration. Cross also uses one true transition per target. The last two columns give its expected additional simulation and its total leaf reads. Calibration costs are per direction at 512 starts. All counts exclude the solver and population audit.

| Task | Model Draws | Label Steps | Real Calibration Steps | Simulated Calibration Steps | Calibration Leaves | Simulated Steps per Target | Leaves per Target |
|---|---:|---:|---:|---:|---:|---:|---:|
| Lake | 352 | 3545.33 | 512 | 3057.80 | 1466.69 | 2.36 | 1.53 |
| Cliff | 1184 | 6656 | 512 | 6144 | 2048 | 8.31 | 1.71 |
| Inventory | 440 | 6656 | 512 | 6144 | 2048 | 7.02 | 1.96 |

The panel used 126464 model draws, 1078869 label steps, 1077927 true prediction steps, and 1964263 simulated steps. Shared first steps and nested prefixes count once. The six calibration fits need 1742306 logical live leaf reads if each critic shares its first value across all three tails. The [example](../../../crates/validation/examples/return_covariance/sampling.rs) eagerly fetches a table entry at every transition in every fit, covering 6477596 entries. The logical counts describe required predictions. They do not measure memory traffic or runtime.

The [paired results](../../../crates/bench/measurements/index.md#returns-coupling) retain each direction and seed, including all adverse outcomes and the crossed reference bounds. The [36 comparisons](../../../crates/bench/measurements/samples.md) (`coupling-summary.csv`) report the paired errors, counts, and worst seed at both prefixes. The [arm means](../../../crates/bench/measurements/samples.md) (`coupling-arms.csv`) include risk components and work per direction. The calibration MSE uses noisy labels. Its scale differs from the population risk against the true reset value.

Run from the repository root. The [analysis](coupling.py) checks all 2304 rows and compares the three archives byte for byte. Pass `--write` to regenerate them.

```sh
cargo test --locked -p arbolearn-validation --example return_covariance
cargo run --locked --release -p arbolearn-validation --example return_covariance -- --coupling > coupling.csv
python3 -BS docs/performance/returns/test_coupling.py
python3 -BS docs/performance/returns/coupling.py coupling.csv
```
