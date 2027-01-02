# When a Private Coin Can Improve

A reporter who keeps a fair private bit throughout a game earns an expected **0.5 per stage** against every guesser in the [four-round game](../response/README.md#the-value-of-a-private-coin). With the same bit on the first three rounds, changing the last report can add at most **1/64 per stage** against a guesser who knows the law and tries to avoid matches. Even this small opportunity can disappear when the law changes. We derive the limit and give an example of a decision using completed games.

## Scope and Timing

Fix the completed history available before a batch. A reporter privately observes a bit X for the current game. It draws an independent fair bit B and reports B on the first three rounds. The simultaneous guesser sees neither bit. A public cue follows each of those rounds. The cue sequence depends only on X and external randomness independent of B. Neither player's actions affect it. Both players see all three cues before the fourth round. Neither player sees the other's moves or any payoffs until the game ends.

The reporter can use X, B, the cues, the completed history, and private randomness to choose its final report. Fix its whole policy before the batch. Each stage pays the reporter 0.75 per match and 0.25 for truth, with a cost of 0.125 for switching reports. Average over all four stages.

For an offline lower bound let the guesser know the policy and the distribution and minimize the reporter's expected score. Its other observations give no information about X or B beyond the public cues and that policy. Guessing has no effect on future actions, so it can minimize matching separately at every public history. The reporter never receives the true probabilities. We compare policies with the same first three reports. This calculation leaves open how to play earlier rounds or reach an equilibrium.

## The Last Report

Condition on a public cue sequence with positive probability. Write p for the conditional probability of X being one. Suppose the reporter can correct a false report at the last stage. Let a be its probability of switching when X is one and B is zero, and b the probability when X is zero and B is one. Set `u = p a` and `v = (1 − p) b`.

The probability of a correction is `(u + v)/2`. Each correction earns 0.25 for truth and costs 0.125. The probability of reporting one becomes `(1 + u − v)/2`. The guesser can therefore cut the matching probability by `|u − v|/2` from its earlier one half. The change from keeping B, in points per stage, is

```text
D = (u + v − 6 |u − v|) / 64.
```

The numerator is `2 min(u, v) − 5 |u − v|`. Thus `D ≤ min(p, 1 − p) / 32`. The offline choice `u = v = min(p, 1 − p)` attains equality. A group with zero probability can keep its original report. At p equal to 1/2, always correcting the last report attains the ceiling of 1/64.

Allowing switches away from truth cannot raise the ceiling. Let r and s be the probabilities of switching when B and X both equal one and both equal zero, respectively. Replace a by its original value minus r, and b by its original value minus s. These signed choices give the same formulas for the truth gain and change in report probability. But switching now has probability `(u + v)/2 + p r + (1 − p) s`. The exact gain is `D − (p r + (1 − p) s)/32`. A policy reaches the ceiling exactly when `u = v = min(p, 1 − p)` and it never switches away from truth on a reachable path. At p equal to zero or one, this requires keeping B whenever the path can occur.

A guesser who always guesses one at this cue gives the correction rule `(u + v + 6 (u − v)) / 64`. Guessing zero reverses the sign of the last term. The original cue majority fixes this sign. When p is 4/5 and the reporter always corrects, the majority guessing one gives +0.071875. The minimizing guesser gives −0.040625. The two objectives can favor different rules.

## What an Estimate Must Resolve

For an estimate z strictly between zero and one, use `m = max(z, 1 − z)`, `a = (1 − z)/m`, and `b = z/m`. This balances the two flows under the estimate. The actual gain is

```text
D = (p + z − 2 p z − 6 |p − z|) / (64 m).
```

For interior p this is positive exactly when the ratio of estimated to actual odds lies strictly between 5/7 and 7/5. This follows by requiring both `7 u > 5 v` and `7 v > 5 u`. A guesser who shares the estimate and randomizes fairly on a predicted tie misses the penalty from imbalance. A gain against that guesser can coexist with a loss against a guesser who knows the law.

### One Rule Based on Completed Games

As a simple stationary model, assume independent games given a common p at the specified cue sequence. Fit each sequence separately. Start with a uniform prior. Let A and C count past ones and zeros at this sequence with one added to each. The reporter knows its own past X and the public cues. Use only games completed before the batch. Set `N = A + C` and `z = A/N`. The posterior for the unknown probability P is beta with parameters A and C.

Apply the correction only if the posterior average of D is positive. Its numerator, before dividing by `64 m`, has expectation `2 z (1 − z) − 6 E|P − z|`. To evaluate the absolute deviation, integrate twice the shortfall below z. The derivative of `t^A (1 − t)^C` equals `N (z − t) t^(A−1) (1 − t)^(C−1)`. Integrating from zero to z and dividing by the beta normalizer gives

```text
E|P − z| = 2 z (1 − z) binom(N, A) z^A (1 − z)^C.
```

The decision therefore needs two counts and a comparison of integers. Correct only if `6 binom(N, A) A^A C^C < N^N`. With ten observations of each bit the rule keeps B. With eleven of each it permits correction. This is a posterior average for one rule. It gives no guarantee for a fixed p or a changing source. More data can reduce uncertainty about the wrong distribution.

## The First Batch after a Change

Suppose two environments share exactly the same completed history. In the next batch the prior probability of X being one either stays at 4/5 or drops to 1/5. The conditional cue law given X remains the same. The reporter cannot observe which regime applies before choosing its policy. It still sees X and all three cues before its final choice. The offline guesser can use the correct distribution in each case.

For a particular cue sequence c define `L = Pr(c | X = 1) a` and `R = Pr(c | X = 0) b`. These numbers are the same in both environments. Weight the conditional gain by the probability of c, so the denominator of the conditional probability cancels. At prior t the contribution multiplied by 64 is bounded by

```text
t L + (1 − t) R − 6 |t L − (1 − t) R|.
```

Sum across cues. Write U for the sum of L and V for the sum of R. By the triangle inequality the same upper bound holds with U and V replacing L and R. The extra cost of switching away from truth still applies. For a strictly positive gain both sums must be positive and their ratio must satisfy

```text
(5/7) t/(1 − t) < V/U < (7/5) t/(1 − t).
```

Consider two possible priors strictly between zero and one. If the larger prior odds divided by the smaller odds is at least `49/25`, the two open intervals do not intersect. **No policy in this family can improve on keeping B in both environments.** With a strictly larger ratio, even the closed intervals are disjoint. A nonnegative bound requires either two positive sums with a ratio in the closed interval or `U = V = 0`. Only zero sums can work in both environments. The extra switching cost must then vanish. This rules out switching away from truth on any reachable path. All remaining terms in the two sums are nonnegative, so they must vanish individually. The reporter must always keep B.

For symmetric priors t and `1 − t` the strict threshold is `|2 t − 1| > 1/6`. At 4/5 and 1/5 the odds ratio is 16. At 7/12 and 5/12, with cues independent of X, always correcting just breaks even in both. The difference in probabilities alone can mislead. At 0.90 and 0.82 the difference is only 0.08 but the odds ratio is `81/41`, above the threshold.

Conversely, if the odds ratio is below the threshold and some cue sequence can occur under both values of X, a common improvement exists. Choose a ratio in the intersection. Correct only at that sequence. Scale a and b so that R/L equals the chosen ratio and neither probability exceeds one. Then the triangle inequality is exact. With disjoint cue supports every sequence reveals X and the earlier ceiling is zero. This existence argument uses the two candidate laws offline.

This impossibility result requires the same hidden fair bit B on all three opening rounds. It leaves open whether a different opening strategy can improve in both environments. It covers the cold start and the first affected batch with the policy frozen throughout. No number of simulations from the identical old history can distinguish the cases. A public signal about a regime change or a newly completed batch can change the information available.

### When Additional Games Help

Consider a separate majority rule with uninformative cues. The current prior is either 4/5 or 1/5 and persists through calibration and deployment. Play an odd number of independent calibration games using the unchanged private coin. After completing that batch, choose z equal to 3/4 if the majority of past X values were ones and 1/4 otherwise. The reporter uses no true probability.

Choosing the right direction earns an extra `1/960` per stage. The opposite choice loses `53/960`. Thus the expected gain is positive when the chance of a wrong majority is below `1/54`. For either prior, the exact binomial probability is 0.01958144 with nine games and 0.01165420544 with eleven. Only the latter clears the threshold. The gain for one deployment after eleven games is about 0.000386 per stage. Including all twelve games reduces this to about 0.000032 per stage.

This example counts the calibration games and assumes no further drift. It demonstrates how new observations can help. It gives no general sample requirement or evidence that paying for these games is worthwhile in other settings.

## If the First Report Becomes Public

Reveal B immediately after the first simultaneous move. The guesser can oppose B on rounds two and three. Keeping B now earns `7/32` per stage. Even a perfect final action cannot restore the original score. Given B and the cues, let h be the probability of a switch on the last round. The gain in truth probability is at most h, and the guesser can hold matching to `min(h, 1 − h)`. The increase per stage is at most `(h + 6 min(h, 1 − h))/32 ≤ 7/64`.

The whole family earns at most `21/64` under this observation rule. Drawing a fresh private fair bit every round gives `29/64`, even if the opponent learns all earlier reports. Each stage still matches and tells the truth with probability one half, and the last three each pay the switch cost half the time.

## Check the Arithmetic

Run the [exact checks](test_bounds.py) from the repository root.

```sh
python3 -BS crates/bench/compare/compute/transfer/private/test_bounds.py
```

The checks enumerate small games using rational probabilities and expand the beta integral as a polynomial. They need no samples or archives. This note makes no claim about observed performance or a change to any default.
