# Can a Model Check Protect a Short Search Policy?

**The robust check eliminated observed losses by accepting only four of 8364 proposed changes.** It kept less than 1% of the long policy's gains on Lake panel 9300 and none elsewhere. Choosing the greedy action in the pooled model cost less and scored higher on average in every task and panel. The [screen](protocol.md#outcomes-and-cost) failed. These historical results give no reason to promote the robust filter to a fresh control experiment.

## What the Filters Can See

This [retrospective comparison](protocol.md) reuses all 1536 fits of the [leaf study](../leaf-cross/README.md). We start from the decisions MCTS actually recommended at eight visits. Each check considers only the 128-visit alternative in states where the recommendations differ. No true return enters the choice.

* **Pooled** switches if the long action improves on the short action in the combined model AB, continuing with the short policy.
* **Pair** requires that improvement in A and B separately.
* **Robust** tests a conservative lower bound on the advantage across combinations of A and B transition rows. The model can differ across states and actions. The [bound](protocol.md#account-for-a-common-continuation) uses a common continuation for the two actions at each successor. Every accepted switch must also pass both earlier checks.

The primary group (**cross**) averages two directions per fit. A supplies the dynamics and B the critic, then they exchange roles. **AB** uses the pooled model for both and adds two new searches per fit. **One** acts greedily in the solved AB model. It pays for the entire solve. All searches use the same AB prior.

J is the expected discounted return from reset through 512 steps. Downside is the positive part of the short policy's advantage over the evaluated policy. Retained gain credits improvements over short up to the positive gain from long. Compute both before averaging the directions within each fit. The paired standard error (SE) divides the sample standard deviation of the 256 fit differences by 16. Loss events use a threshold of 1e−9. Every difference enters the means.

## Primary Comparison

Each contrast subtracts the named control from Robust. The last column counts action changes among all disagreements, including states unreachable from reset. The downside reduction cleared the two-SE requirement in every cell. None cleared the two-SE improvement requirement over Short. Only Cliff matched or exceeded Long on mean J, entirely by keeping Short.

| Task | Panel | Downside vs Long ± SE | J vs Long ± SE | J vs Short ± SE | Accepted / Proposed |
|---|---:|---:|---:|---:|---:|
| Lake | 9300 | −0.000905 ± 0.000125 | −0.005973 ± 0.000433 | +0.000055 ± 0.000033 | 3 / 718 |
| Lake | 9301 | −0.001189 ± 0.000179 | −0.005723 ± 0.000462 | 0 | 1 / 701 |
| Cliff | 9300 | −0.005671 ± 0.000262 | +0.004419 ± 0.000351 | 0 | 0 / 3425 |
| Cliff | 9301 | −0.010423 ± 0.005163 | +0.009163 ± 0.005148 | 0 | 0 / 3360 |
| Contracts | 9300 | −0.040285 ± 0.008263 | −0.009621 ± 0.009095 | 0 | 0 / 85 |
| Contracts | 9301 | −0.042622 ± 0.009310 | −0.017579 ± 0.008626 | 0 | 0 / 75 |

Across 3072 historical model directions, Long lost to Short 974 times. Pooled accepted 2905 changes and lost 215 times. Pair accepted 1127 and lost 87 times. Each percentage divides the sum of retained gains by the sum of available positive gains within that cell. Each event count covers 512 directions.

| Task | Panel | Pooled Retained | Pair Retained | Pooled Losses | Pair Losses | One Losses |
|---|---:|---:|---:|---:|---:|---:|
| Lake | 9300 | 72.9% | 33.9% | 23 | 14 | 72 |
| Lake | 9301 | 73.9% | 32.5% | 27 | 15 | 66 |
| Cliff | 9300 | 85.0% | 54.8% | 72 | 25 | 46 |
| Cliff | 9301 | 86.7% | 43.5% | 77 | 33 | 48 |
| Contracts | 9300 | 49.4% | 0% | 10 | 0 | 18 |
| Contracts | 9301 | 55.7% | 0% | 6 | 0 | 14 |

On [Cliff seed 9301247 A](../leaf-cross/README.md#why-the-two-cliff-panels-disagree), Long scored −12.6141 after Short scored −9.9628. Robust stayed at −9.9628. Pooled and Pair both avoided the large loss and reached about −9.9573. One reached −9.9551. Preventing this one severe failure alone would have given an incomplete picture of the many gains rejected elsewhere.

## Searching the Pooled Model

The separate AB searches changed 4256 actions. Robust accepted just one and recorded zero losses across 1536 fits. Long had 321 losses, Pooled 33, and Pair 22. On Contracts all AB searches and One agreed. On Lake, AB Long had the highest mean return among these alternatives. On Cliff, One had the highest mean and the lowest cost. This variation rules out selecting the best arm retrospectively as a single general result.

| Task | Panel | AB Short J | AB Long J | AB Robust J | One J | Cross Robust Cost / One Cost |
|---|---:|---:|---:|---:|---:|---:|
| Lake | 9300 | 0.043956 | 0.055068 | 0.043981 | 0.054603 | 2.67 |
| Lake | 9301 | 0.044665 | 0.054910 | 0.044665 | 0.054585 | 2.65 |
| Cliff | 9300 | −9.96455 | −9.96616 | −9.96455 | −9.95501 | 3.08 |
| Cliff | 9301 | −9.96435 | −9.96567 | −9.96435 | −9.95555 | 3.07 |
| Contracts | 9300 | 7.91036 | 7.91036 | 7.91036 | 7.91036 | 2.41 |
| Contracts | 9301 | 8.03913 | 8.03913 | 8.03913 | 8.03913 | 2.37 |

One is the same policy in both groups. Its loss counts depend on the short policy used for comparison. One had higher mean J and lower cost than Robust in every cross group, though some individual policies lost to Short.

## Work and Checks

The experiment reused 3276800 observations and the original 614400 pilot draws. The new AB searches used 50176 initial rows, 3411968 root visits, and 3247914 recurrent rows. All 4608 comparisons passed the policy improvement checks on the specified fitted models. The largest reported violation was zero. Losses under Pooled and Pair show why those checks alone do not establish improvement in the true task.

The cost proxy counts positive outcome slots inspected by the solvers, prior, and filters, plus actual initial and recurrent inference rows. It counts deployment work independently for each method, including both searches for every filter. Only identical short and long proposals skip filter work. The proxy does not measure latency. The [protocol](protocol.md#outcomes-and-cost) separates offline validation, model construction, and calibration.

The [independent audit](verify.py) regenerates the two observation streams. On the grids it counts positive slots before pooling and after taking the union of observed slots. This preserves the cost of distinct slips with identical successors. It checks the prior, model solves, pooled policy evaluation, and robust bounds against the corresponding row and slot counts. The pair log combines both policy evaluations, so the audit requires at least one integer split of their sweeps consistent with the counted work.

On Contracts the repeated payment is proportional to the fitted success count. Pooled compares the sums, Pair compares both counts separately, and Robust requires the smaller long count to exceed the larger short count. All 512 fits agreed with the independent checks of choices and true payments. One always selected the first maximizer of the pooled success count. This independent calculation applies only after the policies are frozen.

The [fit index](../../../../crates/bench/measurements/index.md#budget-paired-guard) includes all directional scores, the common One score, costs and a checksum of the A, B, and AB rows. The [summaries](../../../../crates/bench/measurements/samples.md) (`summary.csv`) report means, standard errors, loss counts, and worst fits after averaging directions. The [contrasts](../../../../crates/bench/measurements/samples.md) (`contrasts.csv`) compare each Robust arm with each other arm. Positive cost differences identify cheaper controls using mean work within a task and panel. The two One entries share J and cost.

## Reproduce

Run the [input preparation and Rust experiment](protocol.md#reproduction), then these commands from the repository root.

```sh
python3 -BS crates/bench/compare/budget/test_paired_guard.py
python3 -BS docs/performance/budget/paired-guard/test_verify.py
python3 -BS crates/bench/compare/budget/paired_guard.py analyze leaf-cross-cases.csv paired-guard.csv
python3 -BS docs/performance/budget/paired-guard/verify.py leaf-cross-cases.csv paired-guard.csv
```

The [analysis](../../../../crates/bench/compare/budget/paired_guard.py) checks the archived leaf fits before matching both historical search budgets to their actions, scores, and row counts. Add `--write` to the analysis command to regenerate the tables.
