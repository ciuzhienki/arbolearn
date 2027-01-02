# When Does Binary Log Loss Change a Decision?

**Stop at the terminal reward screen.** Binary log loss lowered regret against unit Huber on the original payments. Squared error on the same sigmoid predictions gave lower average regret at both observation budgets. At the smaller budget it also gave more stable returns across histories and stop dates. These results do not justify changing the [DQN loss](../../../../../burn/src/dqn.rs) or starting a larger experiment.

## A Wrong Ranking and a Control

Suppose the safe action pays 2.8 and the risky action pays three with probability 0.9 and zero otherwise. The risky mean is 2.7. Between two and three the expected unit Huber derivative for a prediction q equals 0.9(q − 3) + 0.1. Its zero at 2.889 favors the risky action.

This example depends on scale. Divide the payments by three and fit a prediction in [0, 1]. The unit Huber derivative there is the squared error derivative up to a constant factor. Both target the mean. [Binary log loss](protocol.md) also targets the mean on this interval. This property alone gives no reason to prefer the logarithmic loss to squared error.

In the [single-context calculation](../../../../measurements/samples.md) (`single.tsv`), all three mean estimators gave identical decisions. After 32 observations per action and 32 updates, each chose the risky action with probability 36.67%. Huber on the original scale did so with probability 90.56%. Even with eight observations the risky action shows no failure in 43.05% of histories.

The agreement has a simple explanation. Start the two scores at zero with one independent score per action. Let p be the sigmoid of a score, t the average normalized payment, and g the derivative with respect to the score. At step size two the next score is the current score minus 2g. For Log and the normalized affine Square the slope of g in the score is at most 1/4. For Link, the sigmoid squared loss, g = 4p(1 − p)(p − t). When p ≤ 1/2 its slope is at most 4p(1 − p)p(2 − 3p) ≤ 1/3. Reflection gives the same bound for p above 1/2. Each update therefore increases with both the old score and t. Induction preserves empirical ordering in exact arithmetic. The script checks the actual decisions at steps four and 32 with the fixed numerical tie tolerance.

## Sharing Two Coefficients across Contexts

[The screen](protocol.md#three-observed-contexts) gives each action a slope and intercept. We train on three locations and score two unseen locations under six new laws. Outcomes are independent conditional on each law. We enumerate all 125 or 729 possible triples of success counts. Exact integer binomial weights give each triple its proper probability. The same fitted models serve all laws by changing those weights.

[Development](../../../../measurements/samples.md) (`selection.tsv`) selected the lowest tested step size, 0.5, for all four losses. It also selected ordinary least squares among three direct estimates. The original grid stopped there. We examine smaller rates below. The models share their initial prediction and slope. Log, Link, and Square also share their initial derivative. All three gave the same early mean regret at each budget. Their later predictions differ.

The table shows [screening results](../../../../measurements/samples.md) (`matrix.tsv`) averaged over laws. Of the 24 or 48 observations, only 12 or 24 are random. The other half come from the deterministic safe action. Regret is the difference in expected payment from the best action, averaged over the two locations and divided by three. Drift is the expected absolute difference in this regret between updates four and 32 on one history. SD is the mean within-law standard deviation across histories. The final column gives the probability of regret at least 0.025. Except for drift, these summaries average the two stop dates.

| Samples | Method | Regret | Drift | SD | Severe |
| ---: | --- | ---: | ---: | ---: | ---: |
| 24 | Log | 0.016236 | 0.003036 | 0.027684 | 29.14% |
| 24 | Link | 0.015709 | 0.000243 | 0.027405 | 27.86% |
| 24 | Square | 0.015841 | 0.001905 | 0.027537 | 28.26% |
| 24 | Huber | 0.018476 | 0.021504 | 0.028402 | 31.25% |
| 24 | Least squares | 0.016011 | 0 | 0.027701 | 28.76% |
| 48 | Log | 0.009024 | 0.003087 | 0.019136 | 17.37% |
| 48 | Link | 0.008997 | 0.003507 | 0.019253 | 17.18% |
| 48 | Square | 0.008961 | 0.003589 | 0.019241 | 17.10% |
| 48 | Huber | 0.013414 | 0.019760 | 0.020245 | 24.92% |
| 48 | Least squares | 0.009386 | 0 | 0.020326 | 18.08% |

The [decision table](../../../../measurements/samples.md) (`decision.tsv`) measures gains as control regret minus Log regret. We required at least 0.001 against every control at each budget. The gain against Link was −0.000527 and −0.000028. With 48 observations under the logistic laws alone, Log gained 0.000021 against Link. It also reduced overall drift and SD at that budget. Neither observation rescues the screen. At 24 observations Log increased severe regret by 1.29 percentage points against Link. The untuned Log rule at step size two had regret 0.016218 and 0.009682.

The calculation covers random observations and deterministic full-batch optimization. The rates here apply only to these output models and loss scales. It says nothing about random initialization, the behavior policy, target refreshes, or Adam. It uses two fixed shapes of probability curves. With bootstrapping, the normalized target would also need to stay within its bounds. Clipping an out-of-range target can change its mean. The current results cannot establish a benefit for the learner in that setting.

## Post Hoc Checks of the Reversal

The original comparison changed both evaluation positions and starting odds. The [crossed calculation](../../../../measurements/samples.md) (`crossover.tsv`) holds the step size at 0.5 and varies one factor at a time. The table gives Link regret minus Log regret, averaged over both budgets, both stops, and both families. A positive value favors Log.

| Starting Odds | Three Observed Positions | Two Unseen Midpoints |
| --- | ---: | ---: |
| Development | +0.000316 | −0.000148 |
| Screening | +0.000531 | −0.000278 |

Moving to the midpoints reversed the ranking under either set of odds. Changing the odds alone preserved it on either set of positions. The interaction was −0.000345. This result compares two specific sets of positions, which differ in number as well as training coverage. It cannot isolate the effect of withholding a position. Log and Link agreed at both midpoints on every history at update four. At update 32 they differed on four of 250 history and location pairs at the lower budget and 18 of 1,458 at the higher budget. These counts weight each triple equally. Regret uses the binomial weights.

We then added step sizes 1/4, 1/8, and 1/16 to the [development comparison](../../../../measurements/samples.md) (`lower.tsv`), keeping a single rate per loss across budgets. Log, Link, and Square again chose the lower edge, 1/16. At this rate all three agreed on every midpoint decision at both stops. Their screening regret averaged 0.012251. The reversal depends on the optimization schedule. Link multiplies the Log derivative by 4p(1 − p), only 0.36 at p = 0.9. Matching initial gradients does not equalize later update sizes or establish an ordering at convergence.

Huber kept 0.5. To isolate the threshold, Scaled retains the affine output and its local gradient scale but applies unit Huber after dividing payments by three. This expands the derivative limit from 1/3 to one. At 0.5 Scaled made exactly the same choices as Square on every observed and unseen position at both stops. This equality concerns decisions. Affine predictions can leave [0, 1]. Simply moving the threshold sufficed to eliminate the observed Log advantage over Huber on these midpoints. Neither diagnostic changes the registered decision or supports replacing the library default.

## Work and Reproduction

The original shared-context calculation uses 16 rate and objective combinations for each history. It reuses 32 fits of the deterministic action across 13,664 fits of the risky action. At 32 steps each this costs 438,272 updates of an intercept and slope. The single-context control adds 5,632 scalar updates. All 19 development options share the same histories. The direct estimates use three sample means per action with no gradient steps. One deployed learner needs four coefficients and two scores per decision. The ordering of the raw scores suffices. The direct estimators can retain three means per action or fewer. The enumeration script caches candidate fits to avoid recomputation across laws. The separate diagnostic fits 20 combinations including Scaled, using another 547,840 updates. It reads the original tables for consistency checks.

From the repository root, run the following commands with standard-library Python 3.11 or later. The first checks [the frozen design](protocol.sha256), [the source files](source.sha256), and all four tables. The [tests](test_bounded.py) also enumerate every ordered payment sequence in a smaller example, fit individual observations with an independent gradient calculation, and compare expected regrets.

```sh
f=crates/bench/compare/compute/history/bounded
python3 -BS "$f/bounded.py"
python3 -BS "$f/test_bounded.py"
python3 -BS "$f/test_crossover.py"
python3 -BS "$f/crossover.py"
```

The [last command](crossover.py) checks both post hoc tables and the counts of matching actions. We reproduced the rounded tables with Python 3.12.12 and 3.15.3. The program uses double precision for optimization. The finite probability calculation requires no seed, raw measurements, network, or external data.
