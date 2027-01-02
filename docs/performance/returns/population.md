# One Step, Calibration Noise, and Model Error

**More calibration helped all three tasks in the primary comparison. One step still held its ground on the lake.** With true paths and an exact critic, a longer estimate cannot improve the population MSE at reset. With a fitted critic, a longer estimate can correct errors. Whether the fit finds such a correction depends on the information in its labels.

The [protocol](population-protocol.md) fixes 64 fresh seeds per task. It uses the [same policy and horizon](covariance-protocol.md) as the earlier comparison. First freeze the weights on calibration paths. Then enumerate the transition law for the mean squared error (MSE) of each plan. The scores include training randomness and uncertainty in the fitted models. They have no additional noise from sampled test paths.

## How Much Does More Calibration Help?

The primary comparison uses true paths, a critic fitted on four observations per legal state and action pair, and independent true rollout labels. Each size uses a prefix of the same data. Entries are population MSE averaged across seeds. The final column gives the paired change from 32 to 8192 paths with its standard error. Since the one-step prediction remains fixed within seed, this also measures the change in excess MSE over one step.

| Task | One Step | 32 Paths | 512 Paths | 8192 Paths | Change ± SE |
|---|---:|---:|---:|---:|---:|
| Lake | 0.000006137 | 0.001215 | 0.00003379 | 0.000006255 | −0.001208 ± 0.000080 |
| Cliff | 4051.1 | 4180.9 | 3690.9 | 3660.2 | −520.8 ± 80.7 |
| Inventory | 4.8580 | 5.4670 | 4.8440 | 4.7855 | −0.6815 ± 0.118 |

The population reference fits the same mixture to the entire error distribution. Its advantage over one step estimates how much improvement is available before paying for calibration. The table compares that opportunity with the residual error after 8192 paths. The last column counts wins, ties, and losses against one step at that size.

| Task | Available Reduction | MSE above Population Reference | MSE Minus One Step ± SE | W / T / L |
|---|---:|---:|---:|---:|
| Lake | 0.000000284 | 0.000000402 | +0.000000118 ± 0.000000136 | 19 / 10 / 35 |
| Cliff | 392.7 | 1.78 | −391.0 ± 112.0 | 56 / 6 / 2 |
| Inventory | 0.07664 | 0.00412 | −0.07252 ± 0.0197 | 43 / 9 / 12 |

On the lake, the opportunity was smaller than the remaining cost of estimating the weights. With the same prediction paths, replacing rollout labels with exact values reduced MSE by 0.000000392 ± 0.000000077. The two other tasks had a larger opportunity relative to the remaining calibration error.

## A Sparse Reward Can Favor Either Endpoint

For the [lake](../../../crates/envs/src/grid.rs), evaluate the uniform policy for 13 decisions with discount one to get the probability of reaching the goal, 0.008664. A batch of 32 independent rollouts has a 75.7% chance of no success. In such a batch, a depth-13 forecast can match every zero label if the prediction paths also miss the goal. A more accurate short forecast with a small nonzero continuation then looks worse on this sample. With the fitted critic and rollout labels, 50 of 64 real-path fits put all weight at 13 after 32 paths. None did after 512.

With a zero critic, all depths can instead tie. The fit favors the shortest depth in a tie. On both real and simulated tails all 64 zero-critic fits with rollout labels chose one step after 32 paths. These were the **only two of 36 conditions** in which 8192 paths had higher mean MSE than 32. The changes were +0.000000170 ± 0.000000057 on real paths and +0.000000139 ± 0.000000089 on simulated tails. Both improved between 512 and 8192 paths. An apparently strong small-sample result can reflect the fallback.

## Separate the Dynamics and Critic

With true paths and exact values at all live leaves, the one-step forecast is the conditional mean of every later forecast given the first transition. The difference D between any frozen mixture and one step then has conditional mean zero. Excess MSE is exactly the mean of D². Of 1152 such comparisons, 863 lost to one step and 289 tied within the declared tolerance. None won. The opportunity to improve in this family is zero even with unlimited calibration.

For a fitted critic and simulated tail, both cross terms in the [decomposition](population-protocol.md#split-the-effect-of-using-more-steps) can matter. With 8192 paths and rollout labels the following terms sum to the excess over one step up to rounding. The last column instead compares the entire fitted procedure with the corresponding real-path procedure, using the same first transitions, labels, and fitted critic.

| Task | Mean of D² | Model Term | Critic Term | Excess over One Step | Simulated Minus Real ± SE |
|---|---:|---:|---:|---:|---:|
| Lake | 0.000000939 | −0.000000366 | −0.000000775 | −0.000000202 | −0.000000320 ± 0.000000180 |
| Cliff | 527.6 | −190.0 | −857.4 | −519.7 | −128.8 ± 66.2 |
| Inventory | 0.09850 | −0.04088 | −0.1518 | −0.09423 | −0.02171 ± 0.01080 |

An inaccurate model can reduce prediction error when the changes it induces oppose errors in the first prediction. This effect depends on the weights and the task. On inventory seed **9118023**, the model term was +0.01935, the critic term was −0.01036, and mean D² was 0.00410. The resulting MSE was 4.6231 against 4.6101 for one step. Simulated transitions also replace noisy rewards with conditional means for each observed successor. These results give no general reason to prefer a less accurate simulator.

## Checks and Reproduction

The [108 summaries](../../../crates/bench/measurements/samples.md) (`population-summary.csv`) report all conditions and the worst paired seeds. Use the [command](population-protocol.md#compute-and-check-risk) to regenerate the 6912 rows. Group by task, source, critic, label, and calibration size. Each `vs_` column subtracts the named control from the current full fit within seed. For example, `vs_real` compares the tails, and `vs_exact_label` changes only the label. Standard errors divide the sample standard deviation of the differences by eight. Counts of one-step and last-step plans require unit mass on that depth. The bounds on excess over the population optimum include the first-order gap of the reference plan.

The largest such gap in the original run was 0.00123 at cliff seed **9117041**, with a reference MSE of 2873.05. A [later solver comparison](solver.md) reports the updated bound and paired prediction errors. On true paths the model term stayed below 5.2 × 10⁻¹² in absolute value. With exact leaves the critic term stayed below 2.3 × 10⁻¹². An independent forward calculation checked the 1152 true-path, exact-critic mixtures. Propagate state probabilities and add the conditional variance of each discounted value increment times the squared total mass reaching that decision. The largest difference from the backward calculation divided by one plus the forward MSE was below 8.5 × 10⁻¹⁶.

The panel used 126464 model observations, 17259232 true prediction steps, 17252859 additional label steps, and 15809784 simulated steps after the shared first transitions. The increase from 32 to 8192 paths multiplies the number of calibration resets by 256. These prediction gains alone do not justify that cost for any particular learner. Evaluate the training objective and policy on independent data before adopting a mixture.
