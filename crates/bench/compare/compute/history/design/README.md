# Spending a Small Simulator Budget

**Use one request per state and action as a strong baseline when the simulator allows it.** At 90 requests, this simple schedule beat independent action draws on average in the [registered screen](protocol.md). At 540 requests the estimated advantage fell below the practical threshold. Neither schedule we tested justified cutting the request budget by 25%. The risk of a poor first policy remains substantial.

The question here is how to collect observations for one fixed [linear planner](../first/protocol.md#six-fixed-methods). Training visits five positions. Each position has three stages and two conditions. The simulator returns a reward and a successor or terminal marker for a requested state and action. The planner knows no probabilities. After the last fit we measured expected return from 16 equally weighted starts at eight unseen positions. We kept the three earlier source tasks and added Series, where two independent gates must both succeed for the higher Throughput payment. We simulated their joint outcome in one request.

## What Passed

**I** draws actions independently and uniformly at each state. **B** gives every action at every state an equal number of requests. **D** uses the same three actions together but chooses each next state by the determinant gain of the training features. A sweep costs 30 requests. The schedules, features, unit penalty, planning rule, and checks were fixed before collection. Each row below uses 160 paired units. One unit averages four independent task histories, one per task, after dividing each return difference by the gap between optimal and uniform play on its task.

| Candidate | Calls | I Calls | Mean Gain | Adjusted Lower Bound | Block A | Block B | Pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| B | 90 | 90 | +0.03148 | +0.01040 | +0.02204 | +0.04091 | Yes |
| B | 90 | 120 | −0.01676 | −0.03856 | −0.02489 | −0.00864 | No |
| B | 540 | 540 | +0.00180 | −0.00663 | +0.00598 | −0.00237 | No |
| B | 540 | 720 | −0.02627 | −0.03468 | −0.02147 | −0.03107 | No |
| D | 90 | 90 | +0.00024 | −0.02776 | −0.01541 | +0.01589 | No |
| D | 90 | 120 | −0.04800 | −0.07421 | −0.06234 | −0.03365 | No |
| D | 540 | 540 | −0.05544 | −0.06970 | −0.05093 | −0.05996 | No |
| D | 540 | 720 | −0.08352 | −0.09576 | −0.07838 | −0.08865 | No |

The [decision table](../../../../measurements/samples.md) (`summary.tsv`) requires a mean gain above 0.02 and a positive one-sided paired Student t lower bound at 0.05 / 8. It also checks both blocks, each task's mean, its own lower tenth, and high regret. D also had to beat B by over 0.01. Its mean differences against B were −0.03124 and −0.05725. Only B at 90 equal requests passed. Its lower bound falls below 0.02, so the magnitude remains uncertain.

The ordinary 95% intervals for B against I at equal budgets were [0.01500, 0.04796] and [−0.00479, 0.00839]. At 540 calls, even the upper endpoint is small. At 90 versus 120 calls the interval [−0.03380, 0.00028] leaves some uncertainty about the sign. Recovery alone added nine high-regret histories there, above the allowed four. At 540 versus 720 calls B lost ground in all four tasks.

## Same Budget, Different Requests

The [paired comparisons](../../../../measurements/samples.md) (`pairs.tsv`) use original return units and two-sided 95% Student t intervals. The adjusted intervals cover 40 comparisons by Bonferroni correction. Counts show gains and losses of at least 0.025 out of 160 histories. The [joint counts](../../../../measurements/samples.md) (`joint.tsv`) track these changes at either and both stops.

| Task | Calls | B Minus I | Ordinary Interval | Adjusted Interval | Gains / Losses | Worst Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Recovery | 90 | −0.00093 | [−0.00760, 0.00573] | [−0.01202, 0.01015] | 32 / 43 | −0.10268 |
| Recovery | 540 | +0.00030 | [−0.00294, 0.00355] | [−0.00510, 0.00570] | 13 / 15 | −0.05303 |
| Throughput | 90 | +0.00662 | [0.00039, 0.01286] | [−0.00376, 0.01700] | 48 / 30 | −0.10498 |
| Throughput | 540 | +0.00026 | [−0.00222, 0.00274] | [−0.00387, 0.00438] | 7 / 12 | −0.05972 |
| Buffer | 90 | +0.00830 | [0.00398, 0.01262] | [0.00111, 0.01549] | 28 / 10 | −0.08316 |
| Buffer | 540 | −0.00013 | [−0.00096, 0.00070] | [−0.00152, 0.00125] | 1 / 1 | −0.04156 |
| Series | 90 | +0.01625 | [0.00701, 0.02550] | [0.00087, 0.03164] | 64 / 34 | −0.17800 |
| Series | 540 | +0.00091 | [−0.00141, 0.00324] | [−0.00296, 0.00478] | 10 / 9 | −0.03817 |

Series contributed the largest gain at 90 calls. As a descriptive sensitivity check, the earlier three tasks alone average +0.01782 in normalized units, below 0.02. Together, Throughput and its variant Series carry half the weight. Its positive result depends on the mix. The four tasks constitute a fixed test suite.

I covers an expected 90 × (1 − (2/3)ᵏ) state and action pairs after k sweeps. That gives 63.33 pairs at three sweeps and 89.94 at 18. B covers all 90 at both stops. Balancing changes both coverage and replication counts, so we cannot isolate their contributions. Shuffling each state's actions without replacement per triple gives B exactly under our coupling by state, action, and occurrence. Complete triples give identical integer totals and the same deterministic batch fit, bit for bit. Independent labels give equality in distribution. A partial triple or an order-sensitive learner would require a separate comparison.

D visited only the 12 endpoint states on both layouts and at both budgets. The determinant criterion rewards variation in features. It ignores the curvature of rewards and transitions between endpoints. On Series, D at 540 calls lost at least 0.025 to B in 92 histories and gained that much in three. Geometry alone offers little reason to take on this extra search here.

## Risk of the First Policy

The [absolute results](../../../../measurements/samples.md) (`policies.tsv`) include every method. Below, B's low tenth averages its own 16 lowest expected returns. A high-regret history loses at least half the gap from uniform to optimal play. The last column gives a one-sided 95% exact binomial upper limit for each cell. The worst start is the largest regret at any of the 16 starts across all histories.

| Task | Calls | Mean | Low Tenth | Worst | Mean Regret | Worst Start | High / 160 | Upper Limit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Recovery | 90 | 1.44556 | 1.34853 | 1.30025 | 0.09063 | 0.65096 | 81 | 57.4% |
| Recovery | 540 | 1.49069 | 1.43759 | 1.38953 | 0.04551 | 0.32917 | 25 | 21.1% |
| Throughput | 90 | 0.16320 | 0.08620 | 0.03124 | 0.09323 | 0.46673 | 81 | 57.4% |
| Throughput | 540 | 0.21452 | 0.16712 | 0.10250 | 0.04191 | 0.37627 | 8 | 8.8% |
| Buffer | 90 | 0.27826 | 0.22207 | 0.16876 | 0.02012 | 0.14626 | 0 | 1.9% |
| Buffer | 540 | 0.28802 | 0.27079 | 0.19575 | 0.01036 | 0.14626 | 0 | 1.9% |
| Series | 90 | −0.21249 | −0.30875 | −0.37809 | 0.09973 | 0.55813 | 56 | 41.7% |
| Series | 540 | −0.16204 | −0.20024 | −0.23145 | 0.04928 | 0.41546 | 1 | 2.9% |

At 90 calls, B improved every task's own lower tenth over I. Yet B still had 81 high-regret histories each in Recovery and Throughput. At 540, Recovery had 25 such histories with B and 19 with I. These results support a small-budget collection baseline only. They leave the [earlier deployment decision](../first/README.md) and all defaults unchanged. We tested no changes in dynamics after training.

## Accounting and Reproduction

The [block counts](../../../../measurements/samples.md) (`costs.tsv`) charge every method for the longest prefix used on each history. I used 460,800 calls. B and D each used 345,600. Across all 640 histories, coupling took 650,663 distinct draws for 1,152,000 charged requests. The eight cumulative readouts per history processed totals representing 1,747,200 observations. All 5,120 models used six `Cholesky` factorizations each and retained 36 binary64 coefficients each.

[Planning D](../../../../measurements/samples.md) (`design.tsv`) required zero factorizations. For one new layout, the short prefix scored 900 reward vectors and 600 transition vectors, with 30 and 26 integer matrix updates. The full schedule scored 5,400 and 3,600, with 180 and 158 updates. Precomputing both schedules took 0.153 seconds. A fresh layout took 12 to 13 milliseconds for the short prefix and 75 to 78 milliseconds for the full schedule.

Local timestamps on 29 December 2026 UTC put the [protocol](protocol.sha256) and [commitments](commitment.sha256) at 18:09:49 and the [code lock](lock.sha256) at 18:20:45. The run started at 18:21:35. We verified both files at 18:21:55 and began scoring at 18:22:14. The hashes identify the inputs. On Linux x86-64 with glibc 2.39 and Python 3.12.3, four workers collected eight complete task blocks in 2.20 seconds including design and compression. Worker CPU time totaled 7.49 seconds, including 2.33 seconds for 44-digit numerical checks. The coordinator used another 0.24 CPU seconds. The run took 21.59 seconds including provisioning, retrieval, and shutdown. These figures describe the full run and do not compare method speeds.

The [independent audit](audit_design.py) reconstructed the request schedules, observations, 44-digit coefficients, and all 737,280 deployed action scores. Maximum numerical error was below 1.78e−15. All greedy decisions agreed. A single CPU took 18.42 seconds with Python 3.15.3. Python 3.12.12 reproduced the uncompressed records byte for byte and matched the deterministic tables.

Run the small tests from the project root using the standard library. The second command checks restored records.

```sh
g=crates/bench/compare/compute/history/design
python3 -BS "$g/test_design.py"
python3 -BS "$g/review_design.py" --records "$g/records"
```

To reproduce the measurements from the disclosed roots, use Python 3.12 on Linux. Compressed digests and timings may change.

```sh
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/design-repeat.XXXXXXXX")
python3 -BS "$g/worker.py" "$g" "$w/records" --workers 4
python3 -BS "$g/review_design.py" --records "$w/records" --retrained
```
