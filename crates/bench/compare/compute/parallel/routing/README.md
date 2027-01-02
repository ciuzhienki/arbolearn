# Random Counts in a Fixed Batch

**Keep the calculation for studying training targets. Defer single-request deployment.** A planner can ask for all returns in one batch and estimate exponential action weights without taking the exponential of a noisy estimate. The expected weight preserves the ordering of actions by mean reward. Normalizing each batch can reverse that order.

## Which Expectation?

Assign each of B returns independently to a uniformly chosen proposal. Multiply a positive linear factor into its weight. Untouched proposals keep weight one. The [derivation](moments.md) gives the distribution of counts, an approximation bound, and the dependence between labels. The [exact check](audit.py) enumerates a case with two proposals and four returns. With the noise on the better action, its expected probability falls from a prior of 0.5 to 0.47544. Pooling weights across independent requests before normalization instead approaches 0.51242.

The [protocol](protocol.md) specifies five laws of returns, three rates, and four budgets. The [additional controls](controls.md) distinguish the single request, a pool of 16 independent requests, and the limit of many requests at the **same** decision. Each law has a continuous set of possible proposals. The scores are probabilities of the upper region or expected coordinates. All inputs are public development cases.

## What Passed?

- **Expected weights.** The [screen](../../../../measurements/samples.md) (`screen.tsv`) passes at all three rates for the pooling limit. The largest absolute error at B = 2,048 was 0.000342. The bound already guarantees the error threshold there. The improvement over the exponential of sample means diagnoses a failure of that control.
- **One request.** No rate qualifies for engineering. In the best of 60 comparisons with Fixed, which multiplies factors after equal allocation, the reduction in root mean square error was 4.36%. Even the point estimates miss the required 20%. The largest loss of expected return on a paired draw was 0.25171 against Series on Slope at rate 8 and B = 128. The mean difference there was −0.00825 with a simultaneous normal interval of [−0.01016, −0.00633].
- **Sixteen requests.** Two conditions meet the potential threshold against all four controls. Both use rate 2 and spend 32,768 returns per pool. The table shows root mean square errors at B = 2,048 per request. One spends all B returns on its first proposal. Series averages products over subsets up to the fixed number of observations per proposal.

| Law and Requests | Random | Mean | Fixed | Series | One |
| --- | ---: | ---: | ---: | ---: | ---: |
| Noise, 1 | 0.01758 | 0.06307 | 0.01838 | 0.01976 | 0.50289 |
| Noise, 16 | 0.00416 | 0.06081 | 0.00611 | 0.01103 | 0.12489 |
| Slope, 1 | 0.01032 | 0.01558 | 0.00937 | 0.03282 | 0.32523 |
| Slope, 16 | 0.00254 | 0.01283 | 0.00334 | 0.03153 | 0.06895 |

For Noise and Slope, the [best fixed replication for Mean](../../../../measurements/samples.md) (`../replicas/choices.tsv`) gives single-request errors of 0.03522 and 0.01361. It uses 256 and 512 proposals respectively, compared with 1,024 here. It has access to the law. Neither the proposal counts nor the cost of selecting that split match.

On Noise, the more accurate pooled label earned **less** than Fixed, 0.44529 against 0.44582. On Slope it earned 0.65652 against 0.65390. Return uses a new outcome under the resulting policy. A label closer to an exponential target need not favor higher rewards.

## Precision and Cost

The [paired analysis](statistics_check.py) uses 4,096 independent requests per condition and 256 disjoint pools. It controls each family separately at 0.05 by Bonferroni adjustment. There are 360 single-request comparisons, 180 tests of the size of the reduction, and 240 pool comparisons. The normal intervals describe simulation uncertainty. For the two pool results, the upper endpoints for the difference in mean squared error against Fixed are −0.00001108 and −0.00000176. Neither case beats all four controls using the wider Hoeffding intervals. The 20% requirement for pools concerns a point estimate.

The [worker](worker.rs) made 167,116,800 routing choices. Of 32,215,040 proposals, 3,757,836 received no returns. The expected count is 3,758,342. On Scarce at rate 16 and B = 2,048, **2,450 of 4,096** proposal lists missed the upper region entirely. Adding weight to a proposal cannot recover an absent action.

Coupling the five rules saved draws in the experiment. The physical total was 350,986,861 returns against 835,584,000 if run separately. An independent counter implementation reproduced every allocation count, first proposal score, and coverage indicator. A separate reader agreed on all 780 contrast decisions. This tests the operator and its accounting. No neural training or GPU timing was involved.

The next question is whether pooling improves decisions after learning at a fixed total cost. Compare against independent extra states, deterministic allocation, and reusing the same returns in a direct objective. Include a case where states never recur. A gain restricted to repeatedly sampling the same known state would give little reason to change the learner.

## Reproduce

Check the formulas offline with Python 3.11 or newer. The [seed reader](records.py) reconstructs the original registration bytes before serial comma and table heading edits. The [source list](source.sha256) locks the published inputs independently.

```sh
d=crates/bench/compare/compute/parallel/routing
python3 -BS -m unittest discover -s "$d"
python3 -BS "$d/pooled.py"
```

Use `scripts/test/compute routing` to verify the matching archive. For a fresh run with Rust 1.91 or newer, use a new directory. The [reader](review.py) emits the matrix, paired intervals, work counts, calibration checks, and decisions.

```sh
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/routing.XXXXXXXX")
python3 -BS "$d/collect.py" --output "$w/records"
python3 -BS "$d/review.py" --records "$w/records" --out "$w/tables"
cmp "$d/screen.tsv" "$w/tables/screen.tsv"
```
