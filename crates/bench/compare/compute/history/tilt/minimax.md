# One Action for All States Under a Fixed Budget

## Decision and Information

This supplement follows the [original cases](protocol.md). It addresses the worst case over a larger family. It does not change the methods or accuracy entries in [the table](../../../../measurements/samples.md) (`decisions.tsv`).

Fix N ≥ 1 and two available actions +1 and −1. A query pays for one outcome in [0, 1] on one chosen state and action. Fresh states are independent draws from a fixed offline population and cost nothing to obtain. The learner can also ask for additional outcomes on a previously sampled state. Outcome noise is independent conditional on the states and chosen actions. An identifier allows matching a pair but carries no free information about which action is better. There are no free demonstration labels or known features that identify the answer.

Write the conditional action means as μ₊ and μ₋. Assume `E[μ₊ − μ₋] = θδ` for unknown orientation θ in {−1, +1} and fixed gap 0 < δ ≤ 1. Conditional gaps can have either sign and can cancel. After at most N calls choose **one action for the whole population**. The loss is the probability of choosing the wrong global action. Expected regret relative to the best common action is δ times that probability. No statement here compares policies that can choose a different action at each deployment state.

## Exact Minimax Error

Set p = (1 + δ)/2. With K binomial with N trials and probability p, the least possible worst-case error is

```text
P(K < N/2) + P(K = N/2)/2.
```

**Upper bound.** On each new state independently draw the action A uniformly. Given the outcome R, draw a fresh bit C with probability R of one. Keep the signed vote `D = A(2C − 1)`. Its expectation is the population gap θδ. The vote is binary with signs ±1, so the probability it agrees with θ is p. The N votes are independent. Use the sign of their sum with a fair independent tie. This needs one signed count with range −N through N and no fitted model. It uses no knowledge of δ.

**Lower bound.** Fix the same uninformative state law under both orientations. Give action a an independent binary return with probability `(1 + θaδ)/2` of one at every state. This pair of problems is in the family. Arbitrary adaptive algorithms, including ones that repeat states, have access to at most N independent signs with correctness probability p. To see this, give a simulator those signs in advance. On each chosen action a and next sign D it returns `(1 + aD)/2`. It can reproduce the learner's entire interaction using separate randomness for state identifiers and the learner. Unused signs can be ignored.

Put equal prior probability on the two orientations. For k positive signs and 0 < δ < 1 the likelihood ratio of +1 to −1 is `(p/(1 − p))^(2k − N)`. The best decision under that prior is majority, with arbitrary decisions on ties. Worst-case error is at least this average error. The fair tie in the upper bound gives equal errors under both orientations. When δ = 1 a single vote is always correct.

Multiplying the bound by δ and maximizing over δ gives the corresponding worst-case expected regret over all gaps because the same rule works for every gap. This uses established ideas. [Propositions 1 through 3 in the 2007 treatment study](https://homepage.univie.ac.at/karl.schlag/research/decision/ElevenR.pdf#page=16) gives the binary transformation and exact minimax regret in a two-treatment experiment, including the relation between odd and even budgets. Compare also the [general fixed-budget lower bounds](https://proceedings.mlr.press/v49/carpentier16.html) and [asymptotic two-arm analysis](https://arxiv.org/abs/2412.17753). The argument above specifies the information available here and conditions on a fixed gap. It makes no claim of priority.

## Exactly When Pairing Helps

Continue to draw an independent bit for each outcome. Assume first that +1 is better, exchanging names otherwise. Compare three designs under the **same number of paid outcomes**.

1. Draw an independent action on each fresh state as above.
2. Balance the actions in pairs. Use two independent fresh states per pair.
3. Balance the actions in pairs. Use one common state per pair.

Different pairs are independent. An odd budget leaves one last independent uniform action on a new state in all designs. The rule remains majority of N signed votes. The comparison concerns the **rounded** votes. The [earlier variance comparison](budget.md) uses the observed reward magnitudes directly.

Group two votes into their half-sum X. For the balanced designs X is the difference of the two bits. The possible values are 1, −1, and 0. Write u, v, and w for their respective probabilities. Every design has

```text
u = p² − t
v = (1 − p)² − t
w = 1 − u − v
u − v = δ.
```

For independent actions t = 0. Let b = (μ₊ + μ₋)/2 and d = μ₊ − μ₋. Balancing on different states gives `t = (E[b] − 1/2)²` by multiplying the two marginal bit probabilities. Balancing on a common state gives `u = E[μ₊(1 − μ₋)]`, so the change in t from sharing a state is

```text
Cov(μ₊, μ₋) = Var(b) − Var(d)/4.
```

This step needs conditional independence. A simulator that shares shocks across action outcomes can add another covariance term.

### Monotonicity at Finite N

For m complete pairs let S be the sum of the first m − 1 pair values. Put h(k) equal to sign(k) away from zero. At zero use h(0) = 0 for even N and h(0) = δ for odd N, integrating out the final vote. The correct decision probability equals one half plus half the expected h of the sum of m pair values.

That expectation is a polynomial in t. Differentiating each identical factor gives the derivative

```text
m E[2h(S) − h(S + 1) − h(S − 1)].
```

For even N this is `m[P(S = 1) − P(S = −1)]`. Interchanging the signs of the pair values gives `v P(S = 1) = u P(S = −1)`. Since u > v, the derivative is nonnegative. For m ≥ 2 and w > 0 it is positive. At m = 1 the accuracy is constant in t.

For odd N with m ≥ 1 the derivative divided by m is

```text
2δ P(S = 0) + (1 − δ) P(S = 1) − (1 + δ) P(S = −1).
```

The final two terms together are nonnegative since `(1 − δ)u − (1 + δ)v = δw`. This includes v = 0, when S cannot be negative. The first term is positive when w > 0. Thus for N ≥ 3 and 0 < δ < 1 accuracy increases strictly between distinct feasible values of t, including endpoints by continuity and strict improvement in the interior. At N = 1 there is no pair and at N = 2 the designs tie.

Consequently balanced actions on **different** states also attain the minimax value. They improve on independent assignments away from E[b] = 1/2 when N ≥ 3. Using the **same** state instead helps precisely for positive covariance, ties for zero covariance, and hurts for negative covariance under those same strict conditions. This distinguishes the value of balancing the labels from the value of repeating a state.

## What the Bound Does Not Recommend

Both illustrative laws have δ = 1/4 and E[b] = 1/2. With four calls, balanced fresh states give accuracy 0.68359375 after rounding. Sharing states gives 0.671875 on Contrast and 0.69921875 on Offset. Under their known discrete laws the actual reward magnitudes carry useful information. With no rounding, four independent One observations on Contrast give 0.84375. In Offset one complete Pair is always correct. A learner given the [exact support](README.md#when-to-ask-for-a-second-action) needs just one observed reward there.

Random rounding can throw away signal. Its role here is to prove a worst-case bound and give a reference decision rule. The result supplies no reason to replace the rewards in a general learner by bits. It does not price reaching a state, fitting a shared encoder, varying legal menus, choosing more than two actions, unknown behavior propensities, or learning a policy that depends on the state.
