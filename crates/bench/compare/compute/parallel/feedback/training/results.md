# When a Better Label Reaches the Learner

**The paired label passed the error screen on seven tasks. It passed the training comparison against Budget on two. It never passed both training comparisons on the same task.** Keep this as a research option. The [sharp worst-case guarantee](../sharp.md) and its scope stand independently of that product decision.

## Fixed Students

Means over both held-out panels at exponent 0.9, in squared Euclidean label error. Each panel had 48 independent worlds per task, with 128 menus averaged inside a world. All sparse methods received exactly the same lists. Pair uses one ordered pair, Pairs averages all ordered pairs, and Static uses a fixed prior proxy. The [protocol](../protocol.md) defines the competing signals.

| Task | Budget | Pairs | Pair | Static | Feedback | Inverse | Hajek |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| flat | 7.80e−7 | 2.22e−8 | 6.12e−8 | 2.24e−6 | 1.03e−8 | 7.33e−9 | 7.73e−9 |
| choice | 0.00237 | 4.60e−5 | 0.000115 | 0.00497 | 2.52e−5 | 1.84e−5 | 1.72e−5 |
| small | 0.000159 | 2.32e−6 | 6.79e−6 | 0.000232 | 1.81e−6 | 1.74e−6 | 1.23e−6 |
| skew | 0.000270 | 2.00e−5 | 4.45e−5 | 0.00196 | 4.82e−6 | 6.53e−6 | 3.36e−6 |
| shift | 0.00125 | 2.83e−5 | 7.02e−5 | 0.00307 | 1.49e−5 | 1.11e−5 | 1.03e−5 |
| storage | 0.000685 | 2.12e−5 | 5.34e−5 | 0.00227 | 8.00e−6 | 7.37e−6 | 6.07e−6 |
| airfoil | 0.0118 | 0.000263 | 0.000681 | 0.0231 | 0.000121 | 9.43e−5 | 7.35e−5 |

The held-out ratios of mean errors for Budget over Pairs ranged from 13.2 to 69.2 across tasks and panels. The simultaneous lower endpoint on the predeclared 50% reduction margin was positive in all 14 tests. Using the prior as a fixed proxy instead of the student erased the effect. The [reciprocal alternatives](../learning.md) and biased Hajek were even more accurate here. Inverse can have arbitrarily large risk when the predicted probability of a rare action is too high.

### Shared Training

Mean forward KL after 512 contexts. Each world has 64 separate readouts. `Full-fit` can query the entire teacher. The selection column identifies the strongest charged alternative chosen by **validation** performance across steps 64 and 512. It need not minimize final loss on a new panel.

| Task | Prior | Budget | Pairs | Feedback | `Logfit` | Quota | `Full-fit` | Selection |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| flat | 1.01e−5 | 7.04e−8 | 1.81e−16 | 1.63e−16 | 1.48e−16 | 1.50e−16 | 1.48e−16 | `Logfit` |
| choice | 0.02321 | 0.000215 | 2.44e−16 | 1.88e−16 | 1.46e−16 | 1.84e−16 | 1.46e−16 | `Logfit` |
| small | 0.000575 | 0.000240 | 0.000235 | 0.000233 | 0.000223 | 0.000239 | 0.000223 | `Logfit` |
| skew | 0.03428 | 0.01278 | 0.01282 | 0.01277 | 0.01253 | 0.01354 | 0.01253 | `Logfit` |
| shift | 0.01446 | 0.005847 | 0.005852 | 0.005834 | 0.01446 | 0.006366 | 0.01443 | Quota |
| storage | 0.01040 | 0.001206 | 0.001044 | 0.000993 | 0.000815 | 0.001205 | 0.000815 | `Logfit` |
| airfoil | 0.1195 | 0.05705 | 0.05692 | 0.05809 | 0.05729 | 0.05768 | 0.05728 | Quota |

For each world subtract Pairs loss and the larger of 5% of comparator loss and 1e−8 from comparator loss. Report the median margin with simultaneous lower and upper endpoints. The 42-test binomial family includes the 14 label comparisons. A negative margin can mean a small gain below threshold. Loss counts are actual rises over 10% and 1e−8 across the 96 worlds.

| Task and Control | Panel `a` | Panel `b` | Losses |
| --- | ---: | ---: | ---: |
| flat vs Budget, ×1e−8 | 5.35 [2.36, 8.20] | 5.00 [3.60, 6.49] | 0 |
| choice vs Budget, ×1e−6 | 161 [116, 271] | 181 [114, 286] | 0 |
| small vs Budget, ×1e−6 | −5.40 [−12.2, 0.065] | −8.88 [−13.8, −3.82] | 1 |
| skew vs Budget, ×1e−6 | −702 [−773, −582] | −671 [−784, −620] | 0 |
| shift vs Budget, ×1e−6 | −298 [−352, −268] | −308 [−338, −249] | 0 |
| storage vs Budget, ×1e−6 | 48.8 [−73.8, 188] | 17.4 [−87.1, 118] | 17 |
| airfoil vs Budget, ×1e−6 | −2,886 [−5,133, −1,516] | −2,577 [−4,315, −304] | 4 |
| shift vs Quota, ×1e−6 | 202 [57.2, 309] | 178 [82.4, 308] | 0 |
| storage vs `Logfit`, ×1e−6 | −120 [−293, −73.9] | −245 [−392, −153] | 62 |

The remaining five selected controls also failed to show a gain for Pairs. See [reproduction](../README.md) for all 42 comparisons. The largest increase against Budget was 0.00927 on Airfoil. No held-out fit needed the parameter ball projection. There was no extra tuning pass.

At the two nearly realizable tasks the remaining error includes integer rounding. A single winner learner had losses 0.00506 and 0.00487 respectively. Several strong controls reached the same numerical scale as Pairs. On choice, exact teacher mode agreement increased from 95.64% for Budget to 100% for Pairs, yet mean multiplier regret rose from 0.1836 to 0.1838. The prior in the target can prefer something other than the highest multiplier. The role reversal in shift defeats a single static regression even with full information. The apparent gain over Quota there disappears against Budget.

### Decision

Continue the mathematical and low-query work. Keep a level 2 research implementation and the existing example unchanged. Stop using winner frequencies or Budget alone to judge a new label. Retain the exact same-query controls and regression. Investigate a smaller, deliberately chosen menu for learning, including a model that can discard stale evidence under drift. Test in a real action planner with held-out dynamics before making action or deployment claims.
