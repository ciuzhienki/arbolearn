# How Much Can Selecting an Average Recover?

**Both existing empirical planners beat the mean return attainable by choosing one of the 21 recorded full training averages.** This held on each task, at each budget, and in both [phase panels](../phase/README.md). They used the same observations at the five original training coordinates. Improving which of these models gets selected cannot close that gap.

This is a post hoc analysis of previously examined fits. The panels provided independent seeds in the original study. Reusing them here provides no independent confirmation of a new hypothesis. We collected no new labels, fitted no new networks, and made no change to the original protocol or the library.

## Bound on One Model per Fit

For each fit and budget, compute the exact expected discounted return of each final parameter average over 96 equally weighted deployment starts. These cover all three stages and both conditions at 16 unseen coordinates. A single model makes all decisions in the policy. Taking the maximum **after averaging over starts** gives T21. It grants the selector knowledge of all deployment returns. Any rule picking one of these 21 models, including a randomized choice before deployment, is bounded by that maximum on the fit. T21 is unavailable to the learner. The bound leaves open different training, additional averages, combinations of models, and decisions that choose a model separately for each state.

The candidates cross the three full training grids TR, TM, and TA with the seven fixed averages from the [original protocol](../phase/protocol.md). T7 restricts the maximum to TA. N21 is the analogous maximum at three quarters of the training budget. Each cell below has 2,048 paired fits. Each panel contributes 1,024. The two budgets share training prefixes. Differences subtract T21 from the original local interpolation or quadratic regression planner. Each uses empirical optimal Q values at the five training anchors.

| Task | Updates | T21 | Local Difference | Local Declines | Quadratic Difference | Quadratic Declines |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Recovery | 336 | 0.989238 | +0.003135 | 685 | +0.002387 | 786 |
| Recovery | 672 | 0.991870 | +0.003628 | 487 | +0.002810 | 645 |
| Throughput | 336 | 0.027104 | +0.003439 | 626 | +0.004632 | 408 |
| Throughput | 672 | 0.030158 | +0.002106 | 577 | +0.003183 | 273 |

The planners' advantage holds in the mean. On Recovery at 336 updates, the quadratic planner fell below T21 on 786 of 2,048 fits (38.4%). A selector allowed to switch between the planner and a neural model could therefore have a higher ceiling than either alone. The count does not show how to recognize these fits without deployment labels.

The worst differences for the local and quadratic planners were −0.017787 and −0.020430 respectively. Neither lost 0.025 on any fit. This is an empirical count with limited power for rare losses. N21 fell short of T21 by 0.000891 to 0.002225 in the four means. A selector limited to these 21 short models would face this lower mean ceiling even with perfect information. Spending observations on improving a model or changing the training support is a different intervention.

## Using the Same Information at Deployment

The full fits observe every legal action at each of five coordinates. The support contains 0, 1/4, 3/4, 1, and either 1/8 or 7/8. An algorithm may know the 16 deployment coordinates and starting weights in advance. It receives no labels in the open interval from 1/4 to 3/4.

Estimate the immediate reward and probability of the upper successor for each stage, condition, and action from the full training counts. Linearly interpolate those two quantities between 1/4 and 3/4. On this estimated model, evaluate each policy by backward induction. Pick the policy with highest mean estimated return. Break ties within 1e−10 in favor of uniform averaging on TA, then by recorded order. The direct planner instead optimizes over all three actions in the same estimated model, with the first action winning exact ties.

The [results](../../../../measurements/samples.md) (`ceiling.tsv`) use `model7` for selection on TA and `model21` for all three grids. The original `reuse` ranks TA by its estimated return on the training grid. The privileged diagnostic `anchors` ranks TA by its exact return on that grid. Exact training returns can still give the wrong order at deployment. Every difference below uses deployment return.

| Task | Updates | Model7 Minus Reuse | Model7 Minus Anchors | Direct Minus Model7 | Direct Minus Model21 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Recovery | 336 | +0.001944 | +0.001467 | +0.005899 | +0.004887 |
| Recovery | 672 | +0.001887 | +0.001564 | +0.006239 | +0.004843 |
| Throughput | 336 | +0.002415 | +0.002133 | +0.005845 | +0.004786 |
| Throughput | 672 | +0.001534 | +0.001498 | +0.004220 | +0.003059 |

These gains require modeling assumptions. Smooth interpolation between observed coordinates worked here. Training data alone cannot identify changes confined to the gap, as the [paired worlds](../twins/README.md) illustrate. The learner also needs an ordered coordinate, a known successor structure, and complete action coverage. These results do not rank methods for unstructured observations, large state spaces, or unknown deployment distributions.

## Costs and Interpretation

All full methods have 90 observations per sweep, totaling 30,240 at 336 updates and 60,480 at 672. An implementation can reuse its two endpoint tables of 18 reward and successor totals each for all three new procedures. The original ranking on training starts needs 7 × 30 neural predictions. At the deployment starts, selecting among seven models requires 672 predictions and 672 policy backups. Selecting among 21 requires 2,016 of each. Both require access to all corresponding averages during selection. Retaining 227 double precision weights for each takes 12,712 or 38,136 bytes before metadata. Once selected, each neural policy can use a single forward pass per decision or cache the 96 decisions on a fixed grid. The direct planner needs 288 action backups on that grid, can store 96 action indices, and skips neural training entirely. The study reused stored actions for this comparison. Equal observation budgets leave different costs for computation and memory.

In the table, `mean` is the method's return. Each `difference` is the method minus its stated reference, with separate panel means in `a` and `b`. A decline is a difference below −1e−10. The five `le_` columns count differences at or below −0.025, −0.005, 0, 0.005, and 0.025 respectively, allowing 1e−10 for ties. Dividing each by 2,048 gives points on the empirical cumulative distribution. The first counts severe losses. The rows for K_TA, S, H, and tuned_NR use the [earlier definitions](../phase/README.md).

## Reproduce

Use Python 3.11 or newer. The ordinary tests require no archive.

```sh
study=crates/bench/compare/compute/history/ceiling
python3 -BS "$study/test_review.py"
```

This additional check uses a unit reward at the upper successor. Action zero reaches it with probability rising from 0.2 to 0.8 between anchors. Action one has a constant probability of 0.4. Direct planning should favor action one at the first five midpoints, while the best constant policy uses action zero.

```sh
python3 -BS - "$study" <<'PY'
import math, sys
sys.path.insert(0, sys.argv[1])
import review as r

samples = [(0.0, 0.0)] * 90
for i, p in [(18, 0.2), (36, 0.8)]:
    samples[i] = (0.0, p)
    samples[i + 1] = (0.0, 0.4)
    samples[i + 9:i + 12] = [(1.0, 0.0)] * 3
grid = list(r.interpolate(samples, 1))
assert math.isclose(grid[0][0][1], 0.21875)
assert math.isclose(grid[-1][0][1], 0.78125)
assert math.isclose(r.solve(grid[0], bytes(6))[0], 1 + 0.95 * 0.21875)
policies = [bytes([1, 0, 0, 0, 0, 0]) * 16] * 21
policies[0] = policies[14] = bytes(96)
ta, full, direct = r.rank(samples, 1, policies)
assert (ta, full) == (0, 14)
assert direct[::6] == bytes([1] * 5 + [0] * 11)
PY
```

Point `records` to the original phase archive. Run the [phase checks](../phase/README.md#reproduce) for full training and sampling verification. This narrower review reads only `a.bin.gz` and `b.bin.gz`, checks both compressed and decompressed fingerprints, and independently evaluates the saved decisions. It skips the witness scores and parameters. It reconstructs 28 existing mean returns before verifying the new summary. A separate implementation in Rust agreed on all 72 rows. The Python review took about 12 seconds on one x86-64 worker.

```sh
python3 -BS "$study/review.py" --records "$records"
```

For a fresh [phase run](../phase/README.md#reproduce) point `fresh` to its output. This comparison still requires identical decompressed payloads and summary values.

```sh
python3 -BS "$study/review.py" --records "$fresh" --fresh
```
