# Do Better Return Forecasts Improve Search?

**Matching the calibration policy reduced prediction error on both grids. Neither fitted mixture met the [control criterion](../../../../crates/bench/compare/budget/return_plan/protocol.md#evaluate-policies-and-mismatch).** Keep ordinary search as the default. Counting how often a larger budget hurts can hide the improvements that a different backup gives up.

## Compare Frozen Policies

In each fit, ordinary search (A) uses dynamics from observation stream A, a critic from B, and fixed priors. MU and MS replace the backup with a mixture of returns from 1 through 128 decisions at powers of two. They fit the mixture on simulations from A with independent labels from C. After a forced first action, U continues uniformly and S follows the ordinary 128-visit policy. LS selects one constant lambda on the same S data. AC pools A and C for dynamics and retains the same critic and priors.

Each search makes 8 or 128 visits per root with the same schedule and explicit chance nodes. A chance outcome consumes no extra decision depth. Backups can change where visits go. J is the expected return of the resulting policy from reset under true dynamics over 512 decisions at discount 0.9. The [protocol](../../../../crates/bench/compare/budget/return_plan/protocol.md) fixed both panels in advance. Each row below covers 256 paired fits. The standard error (SE) is the sample standard deviation of the within-fit differences divided by 16. Paths, states, and visits share the fit.

| Task and Panel | J128 of A | MS − A ± SE | MS − LS ± SE | MS − MU ± SE |
|---|---:|---:|---:|---:|
| [Lake, first](../../../../crates/bench/measurements/index.md#returns-search-plan) | 0.048774 | +0.000266 ± 0.000478 | +0.000166 ± 0.000091 | −0.000227 ± 0.000181 |
| [Lake, confirmation](../../../../crates/bench/measurements/index.md#returns-search-plan) | 0.049108 | +0.000230 ± 0.000480 | +0.000225 ± 0.000137 | +0.000119 ± 0.000319 |
| [Cliff, first](../../../../crates/bench/measurements/index.md#returns-search-plan) | −10.34842 | +0.04323 ± 0.04076 | −0.00068 ± 0.00018 | +0.03937 ± 0.04078 |
| [Cliff, confirmation](../../../../crates/bench/measurements/index.md#returns-search-plan) | −10.01197 | −0.00416 ± 0.00735 | +0.00213 ± 0.01496 | +0.00502 ± 0.00538 |
| [Contracts, first](../../../../crates/bench/measurements/index.md#returns-search-plan) | 7.78864 | +0.03428 ± 0.01856 | +0.01651 ± 0.01135 | 0 ± 0 |
| [Contracts, confirmation](../../../../crates/bench/measurements/index.md#returns-search-plan) | 7.89801 | −0.04502 ± 0.02329 | +0.02528 ± 0.01090 | 0 ± 0 |

On confirmation, MS trailed AC by 0.00567 ± 0.00066 on Lake, 0.04865 ± 0.03813 on Cliff, and 0.08473 ± 0.02141 on Contracts. Using true labels for MS also failed to improve J128 consistently on the grids. The [paired results](../../../../crates/bench/measurements/samples.md) (`paired.csv`) include both controls and the [earlier pooling rule](../../budget/pooled.md) that reuses B.

## Account for Missed Gains

On confirmation, A and MS gave identical J8 on every fit. Split each change from 8 to 128 visits into gain max(0, J128 − J8) and loss max(0, J8 − J128). The breakdown includes zeros. We count a loss above 1e-9 and retain full precision for means. Adding loss saved to the change in gain recovers MS − A at 128 visits.

| Task | Losing Fits A → MS | Loss Saved ± SE | Change in Gain ± SE |
|---|---:|---:|---:|
| Lake | 25 → 14 | +0.000382 ± 0.000161 | −0.000152 ± 0.000445 |
| Cliff | 163 → 101 | +0.001517 ± 0.000192 | −0.005672 ± 0.007338 |
| Contracts | 20 → 4 | +0.03527 ± 0.01228 | −0.08029 ± 0.01922 |

Cliff seed **31835145** started at −13.205 for both rules. A reached −10.357 and MS reached −12.233. Both improved. Its contribution to the mean difference was −1.876 / 256 = −0.00733, larger in magnitude than the overall deficit. Rare changes make even the direction of the Cliff mean uncertain.

## Check the Policy Mismatch

On independent simulation paths, the squared error penalty for using MU in place of MS under S was 0.00804 ± 0.00031 on Lake and 0.545 ± 0.067 on Cliff in confirmation. Using MS in place of MU under U cost 0.00721 ± 0.00039 and 1944 ± 69 respectively. Both penalties exceeded two standard errors in both panels. On Contracts every continuation was forced. U and S agreed exactly in all 512 fits.

S only approximated the decisions inside ordinary search. Visit-weighted total variation distance to S was 0.25 on Lake and 0.27 on Cliff, versus 0.55 and 0.56 to U. The deepest decision in each fit averaged 3.86 and 4.07 steps from the root. The forecasts can cover much longer paths. [Substituting groups of actions](changes/README.md) shows how often MS restores an earlier decision and how changes interact along the resulting paths.

## Separate Backups, Visits, and Play

[Replaying two backups on the same trees](cross/README.md) kept predictions and visits fixed. The direct change in greedy return had a larger mean absolute effect than reallocating visits in all six fresh comparisons. The [readout study](readout/README.md) shows why this can miss large losses in actual play. A smaller difference between two Q values can let the prior flip a tied visit leader. For Cliff seed 31835145 the direct effect was +0.01438, reallocation contributed zero, and the change in play contributed −1.89051.

[Stopping at the last positive weight](cap/README.md) saved 22.40% to 29.62% of recurrent rows on two new panels. Including the pilot reduced the saving to 11.20% to 14.81%. It changed 26 Cliff policies, losing return on 12. The deepest forecasts can affect the shared noise estimate even when their continuation has zero weight. Keep this limit explicit.

The [sparse lookup comparison](lookup/README.md) times only the conditional weight query and an accumulator. Skipping unnecessary sums preserves the fitted weights. It does not change the number of model calls.

## Count Work and Recheck Failures

Each stream cost 704, 2,368, or 128 observations per fit on Lake, Cliff, or Contracts respectively. A used two streams. MS and AC used three. In confirmation, MS additionally needed an ordinary 128-visit search with 11, 37, or 1 initial rows and about 1,136, 4,677, or 128 recurrent rows. Its 176, 592, or 64 training paths used about 2,429, 24,147, or 8,192 simulated steps. Labels required a 511-step policy evaluation on C plus the first action. The [fit summaries](../../../../crates/bench/measurements/samples.md) (`fits.csv`) separate training and scoring work. The [policy summaries](../../../../crates/bench/measurements/samples.md) (`arms.csv`) count recurrent rows for each deployed search.

Run the following check from the repository root to recover paired differences, standard errors, and [all failure masks](../../../../crates/bench/measurements/index.md#returns-search-plan) from the six tables above. For complete action sequences and cost measurements, follow the [Rust replay instructions](../../../../crates/bench/compare/budget/return_plan/README.md) and filter either log by task and seed, such as `grep '^arm,Cliff,31835145,' confirmation.log`.

```sh
python3 -BS crates/bench/compare/budget/return_plan/check.py docs/performance/returns/search-plan
```
