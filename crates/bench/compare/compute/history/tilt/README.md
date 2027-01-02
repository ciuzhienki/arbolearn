# When Weighting Changes Which Action a Student Learns

**Keep the current training defaults.** Two effects limit using positive product weights as policy labels. Their expected differences can give a shared model the wrong action. Spending several returns on those weights can also hide information that one return on a new state would reveal. The finite examples below leave no room to improve the best direct control on each task. Stop before fitting a network.

## Why an Accurate Weight Can Teach the Wrong Action

[Routing](../../parallel/routing/README.md) studied one decision and repeated requests at that same decision. Here the model has to share its prediction across states. Each new state has a unique identifier. Neither the identifier nor any observed feature predicts the hidden payoff law. One head must decide which action is better on average.

With two equally likely payoff pairs (0.20, 0) and (0.29, 0.43), the first action earns 0.03 more on average. After four returns per state, the expected product weights favor the second action under both fixed and random counts. Add 0.55 to every reward. The same two rules now favor the first action. Even an exact exponential, which keeps the same decision after a common shift, favors the second action at both offsets.

The [projection argument](projection.md) shows that preserving the greedy decision of a shared binary head for **all mixtures** requires an expected label difference proportional to the mean gap with one common factor. A correct order at each state does not suffice. Dividing by a random row sum changes the objective again. In a separate example the best fit to exact normalized labels assigns probability 0.4863 to the better action. Minimizing the opposite KL divergence assigns it 0.5167. The first projection gives up 1/30 of expected greedy return.

## When to Ask for a Second Action

The [exact table](../../../../measurements/samples.md) (`decisions.tsv`) records greedy accuracy, tie probability, expected reward, and regret under a common prior on two possible orientations. At 32 paid outcomes the decision accuracies are as follows.

| Method | Distinct States | Contrast | Offset |
| --- | ---: | ---: | ---: |
| One randomly chosen action | 32 | 0.998698 | 0.997724 |
| Pair of distinct actions | 16 | 0.982700 | 1.000000 |
| Two independent actions as baselines for each other | 16 | 0.930062 | 0.999992 |
| Two fixed calls per action | 8 | 0.929443 | 1.000000 |
| Four fixed calls per action | 4 | 0.843750 | 1.000000 |
| Random assignment of four calls | 8 | 0.929437 | 0.997020 |

In Contrast each call on a new state reveals an independent noisy sign of the correct action. Majority reaches the [Bayes bound](budget.md#a-decision-bound). Repeating a state adds no further evidence about this sign. At eight calls the direct single-observation rule already gets 92.94% correct against 75.00% for either four-call allocation.

In Offset, one pair of distinct actions on the same state removes a random common reward shift exactly. It always reveals the better action. This is an upper bound on attainable accuracy. The comparison allows a different direct method on each task.

A further information check after the calculation shows why two calls are unnecessary if the learner knows the exact reward alphabet. In Offset the only returns are 1/8, 3/8, 5/8, and 7/8. The fractional part of twice the reward is either 1/4 or 3/4. Give these two cases signs −1 and +1 respectively. Multiplying by the chosen action's sign recovers the orientation from a single observation. Contrast gives only 1/4 or 3/4 as the original reward. Thus a single rule knowing both alphabets can recognize the task and use the optimal test on either. This depends on the chosen reward encoding and gives no general method for allocating calls.

The [variance calculation](budget.md#variance-at-equal-return-counts) includes independent outcome noise. At equal return counts, extra balanced replication beyond one pair cannot lower the variance of a direct estimate of the average gap. This result depends on independent samples and free resets. Reaching a new state, projecting its features, or sharing randomness across actions can change the comparison.

## A Worst-Case Reference

A [separate argument](minimax.md) covers arbitrary independent outcomes in [0, 1] when the goal is one global action, fresh states are free, and the two action means differ by a fixed amount after averaging over states. Turn each observation into an independent bit with success probability equal to the reward. A success votes for the chosen action and a failure votes against it. A fair tie and uniformly random actions on fresh states give the exact minimax error by a binomial tail. Balancing the actions on different fresh states also attains that bound. Balancing on a common state need not attain it once there are three or more calls.

This separates balancing actions from repeating states. With at least three paid calls, the direction of the change in accuracy from sharing a state within each balanced pair equals the sign of the covariance of the two conditional means under the assumptions in the supplement. At four calls the minimax accuracy for an average gap of 1/4 is 0.68359375. Rounding and balancing on fresh states gives this accuracy in both examples. Sharing states lowers it to 0.671875 on Contrast and raises it to 0.69921875 on Offset. The known reward alphabets can do better without rounding. This reference does not apply to a policy choosing a different action at each state.

## Consequences for a Learning System

A training system can keep the information about the action difference separate from how often a state contributes to the loss. When the reference prior p and policy q have common positive support, [a detached probability row](projection.md#a-unit-mass-target-without-the-partition-function) can supply the gradient of `τ KL(q || ν)` up to a fixed scale. Here ν weights p by the exponential of the mean return divided by τ. The gradient requires no estimate of the normalizing constant. A single on-policy return suffices for an unbiased gradient at the current policy.

This is a way to encode an existing policy gradient in a unit-mass target. It cannot improve that same gradient by itself. [Affine](../affine/README.md) compared fixed supervised labels with a restricted output margin. The construction here depends on the current prediction and becomes stale after an update. A state-dependent scale can even reverse a shared gradient. The [stale-label test](test_tilt.py) gives opposite gradient signs on a second use of the same label.

For a future implementation, compare with direct advantages first. A useful test would need an actual cost for visiting a different state, measurable uncertainty in action differences, and a policy projection that the training step can safely reuse. Count separate forwards for collecting and consuming labels if necessary. Track the relative weight of the value loss. Measure return and the additional cost of asking about both actions. A smaller error in approximating a target distribution would be insufficient evidence for promotion.

## Reproduce

The [protocol](protocol.md) and [source hashes](source.sha256) predate the finite table. The illustrative counterexamples and qualitative upper bounds were known at design time. The tables use exact fractions until display. Tests independently enumerate the local assignments, bound the exponential function at the relevant points, check a noisy variance example, and compare gradients with finite differences. No archive, random key, network training, or download is needed.

```sh
cd crates/bench/compare/compute/history/tilt
sha256sum -c source.sha256 minimax.sha256
python3 -BS test_tilt.py
python3 -BS test_minimax.py
python3 -BS projection.py
python3 -BS screen.py | diff -u decisions.tsv -
```
