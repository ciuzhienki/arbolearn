# Can a Changing Baseline Help the Next Decision?

**Keep the learning defaults.** On the stable task, calibrating a feature from past outcomes improved return at both budgets over the best fixed coefficient chosen without seeing the shift direction. It also beat the planned comparison using all other rows, Leave. It lost to a zero baseline in six of the other eight comparisons. A separate exploration after the main calculation found stronger ways to process a completed log.

## The Decision

Learn one common action from four or eight independent states with two legal actions and binary returns. The better action always earns 1/4 more in expectation. An observed feature predicts a shift common to both actions. The direction of this effect can be unknown, absent, persistent, or changing. There is no known relationship between the feature and the correct action.

The [protocol](protocol.md) compares independent uniform sampling with two ways of assigning actions in blocks. Let A represent the action and X the feature. Both variables take values −1 and +1. Write Y = 2R − 1 for the signed return. **Zero** sums AY. **Ridge** tries to remove the common shift using two scalars, S = 0 and H = 1.

1. Before sampling the action, predict c = XS/H.
2. Add A(Y − c) to the running score.
3. Add XY to S and one to H.

All rules choose by the final sign and split ties fairly. **Fixed** uses one real coefficient in place of S/H, tuned for the best possible expected return separately for each schedule and budget. It knows the prior but cannot see the task's hidden sign. **Leave** uses the average XY of the other observations. **Pair** and **Four** assign actions in blocks of two and four respectively. They use the uncorrected score. **Exact** knows the full observation law under independently randomized actions. It gives a [decision bound](decision.md) for those observations.

All these methods can use the available log to choose one final action. They differ in what they can estimate before later observations arrive.

| Method | Information for Each Contribution |
| --- | --- |
| Zero, Raw, Ridge | Only the current feature and prior observations before taking the action |
| Fixed, Predict | The same feedback and advance knowledge of the law and schedule |
| Informed | The law, schedule, and actual shift sign |
| Leave | Observations on both sides of the row |
| Exact | The complete log, known law, and schedule for the final estimate |
| Pair, Four | Control over action assignments, with a guarantee averaged over random blocks |

## Expected Return on a New State

| Schedule | Calls | Ridge | Fixed | Leave | Pair | Four | Exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Flat | 4 | 0.545898 | 0.545898 | 0.536499 | 0.545898 | 0.545898 | 0.545898 |
| Stable | 4 | 0.549805 | 0.545898 | 0.540894 | 0.549805 | 0.549805 | 0.551758 |
| Switch | 4 | 0.545898 | 0.545898 | 0.535034 | 0.549805 | 0.549805 | 0.551758 |
| Alternate | 4 | 0.543945 | 0.545898 | 0.535034 | 0.541992 | 0.549805 | 0.551758 |
| Block | 4 | 0.543945 | 0.545898 | 0.535034 | 0.541992 | 0.534180 | 0.551758 |
| Flat | 8 | 0.561858 | 0.564245 | 0.560353 | 0.564245 | 0.564245 | 0.564245 |
| Stable | 8 | 0.569058 | 0.564344 | 0.567803 | 0.571819 | 0.571819 | 0.573307 |
| Switch | 8 | 0.561805 | 0.564245 | 0.559462 | 0.571819 | 0.571819 | 0.573307 |
| Alternate | 8 | 0.560646 | 0.564245 | 0.559462 | 0.558639 | 0.571819 | 0.573307 |
| Block | 8 | 0.560345 | 0.564245 | 0.559462 | 0.558639 | 0.550708 | 0.573307 |

Ridge passes the first test in the protocol. On Stable it earns 0.003906 and 0.004714 more than Fixed. It fails the broader tests. Against Zero the worst loss is 0.003900 on Block with eight calls. Against Pair the largest loss is 0.010014 on Switch with eight calls. Even with stable shifts Pair ties Ridge at four calls and beats it at eight. Four handles Alternate well but does especially poorly when the shifts follow the same pattern as its assignments.

The [complete table](../../../../measurements/samples.md) (`decisions.tsv`) includes mean squared gap error, regret, accuracy, tie probability, and the sign of the exact return difference between Ridge and each row (`ridge_cmp`). The coefficient for Informed is for the positive shift sign. Informed also gets to see that sign, so can exceed Exact. On Stable it beats Ridge with returns of 0.555359 and 0.574972. Predict uses the prior to minimize the squared error of predictable contrasts. With eight calls on Stable, Leave has lower squared error than Ridge (0.100446 versus 0.105854) and lower return.

Fixed optimizes return. For example, at eight calls on Stable, its squared error is 0.138889 against 0.117188 for Zero. Under the symmetric prior the coefficients −5/12 and +5/12 give the same accuracy. The specified tie order selects the negative one. Ridge never ties here. Multiply its score by the least common multiple of 1 through N. For N ≥ 2 only the denominator at the largest power of two through N leaves an odd multiplier. Its sum of earlier XY values is odd, so the scaled score is odd.

## Exploratory Comparisons After the Main Calculation

An [exploratory check after the comparison](ties.md) uses the feature only when the ordinary votes tie. This gives the optimal choice on a tie under a stable shift of unknown direction. It needs three sums, a count, and no fitted coefficient. With four observations on Stable this rule attains the exact decision bound. With eight it selects the right action 78.70% of the time, exceeding Ridge at 77.62%. Its return still falls below Zero on the three reversing schedules.

In a [separate calculation for longer logs](ties.md#how-the-ranking-changes-with-more-observations), Ridge beats the tied-vote rule at 32 and 64 calls. A different fixed rule that uses three quarters of the correction in Leave still beats Ridge. We chose that fraction after seeing the short budgets. All these final decisions use only data available when the log ends. Reusing the corrections as gradients for earlier rows would cross that information boundary.

The [worst-case argument](decision.md#a-worst-case-limit-even-with-informative-features) explains the broader obstacle. If each feature effect can reverse without warning, even a real effect at every step gives no guarantee of beating Zero.

## What Transfers to a Learner

The [gradient calculation](causal.md) covers multiple actions with known sampling probabilities. The feature can be an earlier value prediction. The coefficient and policy must be fixed for the current decision before sampling its action. A constant amount of extra storage suffices. A bound on cumulative squared gradients compares the correction with any one fixed coefficient on the same history. It says nothing about the decisions of a separately trained network.

This distinction matters for implementation. [Indexed prediction](../../../../../burn/src/planning/_indexed.rs) already returns policy and value estimates together. A policy gradient would need the correct action probabilities and fresh feedback. A separate prediction per state costs N model calls if those estimates were unavailable. The [batch policy update](../../../../../burn/src/ppo/_batch.rs) also normalizes advantages and clips probability ratios. Its full update has no such guarantee. No network, optimizer, or search ran here.

A useful next case would need a decision on each row before later feedback arrives, an existing predictor with a persistent relationship to the return midpoint, and a measured advantage over a fixed baseline after charging any additional predictions. A completed independent log already admits inexpensive alternatives.

## Reproduce

This is a finite calculation using the Python standard library. All paths contribute with their exact probabilities. The implementation uses integers and rational numbers before display. The [source hashes](source.sha256) cover the protocol, primary calculator, and independent tests before the table. The tied-vote and longer-budget checks are exploratory. The latter computes bounds on decision accuracy by including every path that rounding could affect. No experimental archive is required.

```sh
cd crates/bench/compare/compute/history/calibration
sha256sum -c source.sha256
python3 -BS test_calibration.py
python3 -BS test_ties.py
python3 -BS test_limits.py
python3 -BS screen.py | diff -u decisions.tsv -
```
