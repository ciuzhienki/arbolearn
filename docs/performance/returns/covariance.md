# When Is It Worth Mixing Return Horizons?

**Keep the correlations when fitting a mixture. Compare that mixture with one step before using it.** The full covariance fit had lower held-out mean squared error (MSE) than the diagonal fit in 69 of 72 conditions. It beat the best single depth chosen during calibration in 48. Against a fixed one-step estimate it won only 28. In 70 conditions the mixture needed more transitions per prediction than the calibrated single depth.

The [protocol](covariance-protocol.md) fixes the policy, seeds, sample counts, and comparisons. Each condition averages 64 independent seeds. The same seeds appear in several conditions. The counts below describe directions of mean differences across conditions. They do not measure the probability that a new fit will improve.

| Comparison for the Full Fit | Lower MSE | Equal | Higher MSE |
|---|---:|---:|---:|
| Mixture fitted without cross-horizon covariance | 69 | 0 | 3 |
| Single horizon selected in calibration | 48 | 1 | 23 |
| Fixed one step | 28 | 1 | 43 |
| Full rollout | 72 | 0 | 0 |

## Hold the Prediction Problem Fixed

These six conditions use true trajectories, a critic estimated from four observations per legal state and action pair, and independent rollout labels. Test scores use the exact reset value. The last column gives the paired difference in MSE and its standard error, full minus diagonal.

| Task | Calibration Paths | One Step | Selected Depth | Full Fit | Diagonal Fit | Difference ± SE |
|---|---:|---:|---:|---:|---:|---:|
| Lake | 32 | 0.00001064 | 0.001075 | 0.001068 | 0.001097 | −0.0000292 ± 0.0000099 |
| Lake | 512 | 0.00001064 | 0.00003695 | 0.00003476 | 0.00013635 | −0.0001016 ± 0.0000163 |
| Cliff | 32 | 4345 | 4498 | 4069 | 5200 | −1131 ± 82 |
| Cliff | 512 | 4345 | 4085 | 3731 | 5229 | −1498 ± 47 |
| Inventory | 32 | 4.799 | 5.510 | 5.303 | 7.689 | −2.386 ± 0.084 |
| Inventory | 512 | 4.799 | 4.799 | 4.783 | 7.668 | −2.884 ± 0.044 |

On the cliff with 512 paths, the full fit spent 9.59 transitions and 1.84 live leaf queries per target. The selected single depth spent 1.72 and 0.95. The extra work bought a reduction in MSE of 355 ± 98. The diagonal fit spent 13 transitions and four leaf queries. Its mean calibration variance from diagonal entries alone was 3301. The omitted cross terms added another 11580. The full fit chose weights with a higher diagonal contribution of 9830 and a smaller cross contribution of 3202.

Inventory shows a limit to this benefit. With 512 paths the difference from the selected single depth was only −0.0156 ± 0.0142. The full fit needed 7.48 transitions per target and the single depth needed one. On the lake, one step beat both fitted mixtures in the table at both sample sizes. The [complete summary](../../../crates/bench/measurements/samples.md) (`covariance-summary.csv`) also covers a zero critic, an exact critic, exact labels, and tails from an independent fitted simulator.

## Keep the Failures

The [follow-up with exact population risk](population.md) separates calibration noise from model and critic errors on new seeds. With true paths and an exact critic it explains why one step is already optimal in the candidate family.

All three reversals against the diagonal fit occurred with 32 calibration paths and true tails. On the lake, exact labels gave differences of +0.00000268 ± 0.00000333 with the fitted critic and +0.000000484 ± 0.000000328 with the exact critic. On the cliff, rollout labels with a zero critic gave +107 ± 91. Each mean reversal was smaller than two paired standard errors. Even with 512 calibration paths, individual losses can be large.

The [regression tests](../../../crates/validation/examples/return_covariance/tests.rs) replay the largest individual loss against the diagonal fit for each task. All three used independent rollout labels. In every case the full fit had lower calibration MSE under the observed correlations.

| Seed | Paths | One Step | Selected Depth | Full Fit | Diagonal Fit |
|---|---:|---:|---:|---:|---:|
| Lake 9113001 | 512 | 0.00000103 | 0.001522 | 0.001333 | 0.0003013 |
| Cliff 9114062 | 32 | 11785 | 10206 | 10259 | 7135 |
| Inventory 9115007 | 32 | 6.976 | 11.128 | 8.822 | 7.312 |

The lake fit put 91% of its weight on depths eight and 13 despite an exact critic. On a true path with an exact critic, each forecast is the conditional expectation of the same final return given the observed prefix. Every additional observation can add variance to a reset prediction. The cliff fit with a zero critic put over 99% on the first two depths. Its held-out signed bias was +88.20 against +59.89 for the diagonal fit. The inventory fit used a simulated tail and a separately fitted critic. It put 83% on depth 13. It beat the selected depth of 13 and lost to one step.

## Audit the Paired Results

The [4608 rows](../../../crates/bench/measurements/index.md#returns-covariance) retain every seed, weight, cost, and score from the original run. A [solver comparison](solver.md) repeats this protocol with a joint adjustment to three horizon weights. Group by task, trajectory source, critic, calibration label, and calibration count. Subtract each comparison MSE from the full fit within seed. Divide the sample standard deviation of these differences by eight. The summary reports these paired errors, median differences, win and loss counts, and worst seeds. Each cost column ending in `_per_target` divides the counted work by 1024. Training MSE averages the per-seed sum of squared bias, diagonal variance, and cross terms. Test variance and squared bias use the same order of operations.

Across all tasks, building A and B required 126464 true transitions in total. The real calibration and scoring paths required 1078517 and 2157867 true transitions. Independent labels used 1079359 more. Reusing the first real transition on each hybrid path left 989611 and 1977086 simulated transitions for calibration and scoring. These are prediction comparisons under one fixed policy. They do not establish a policy improvement or a default for learning.
